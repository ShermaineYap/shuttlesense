"""Robustness check: repeat the comparison over 5 different match-level splits.

Run:  python seeds.py --data path/to/train.csv
Writes docs/seeds.json with mean and standard deviation of top-1 accuracy.
"""
import argparse
import json
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier

import train as T


def run(df, seed):
    T.set_seed(seed)
    matches = sorted(df["match_id"].unique())
    rng = np.random.RandomState(seed)
    rng.shuffle(matches)
    n = len(matches)
    test_m = set(matches[: round(0.15 * n)])
    val_m = set(matches[round(0.15 * n): round(0.30 * n)])
    Xtr, ytr, ptr = T.build_samples(df[~df.match_id.isin(test_m | val_m)])
    Xva, yva, _ = T.build_samples(df[df.match_id.isin(val_m)])
    Xte, yte, pte = T.build_samples(df[df.match_id.isin(test_m)])
    out = {}
    out["Trigram"] = float((T.ngram_probs(ptr, ytr, pte, 2).argmax(1) == yte).mean())
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=seed, n_jobs=-1)
    rf.fit(Xtr.reshape(len(Xtr), -1), ytr)
    out["Random forest"] = float((rf.predict(Xte.reshape(len(Xte), -1)) == yte).mean())
    model = T.GRUNet(Xtr.shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    xt, yt, xv, yv = map(torch.tensor, (Xtr, ytr, Xva, yva))
    best, state, pat = 1e9, None, 0
    for _ in range(60):
        model.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            lossf(model(xt[b]), yt[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = lossf(model(xv), yv).item()
        if vl < best - 1e-4:
            best, pat, state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            pat += 1
            if pat >= 8:
                break
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        out["GRU"] = float((model(torch.tensor(Xte)).argmax(1).numpy() == yte).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    df = pd.read_csv(args.data)
    seeds = [1, 2, 3, 4, 5]
    runs = [run(df, s) for s in seeds]
    for s, r in zip(seeds, runs):
        print(s, {k: round(v, 4) for k, v in r.items()})
    summary = {k: {"mean": round(float(np.mean([r[k] for r in runs])), 4),
                   "std": round(float(np.std([r[k] for r in runs])), 4)} for k in runs[0]}
    wins = sum(r["GRU"] > r["Random forest"] for r in runs)
    summary["gru_beats_rf_in"] = f"{wins} of {len(runs)} splits"
    summary["per_split"] = runs
    print(json.dumps({k: v for k, v in summary.items() if k != "per_split"}, indent=1))
    json.dump(summary, open("docs/seeds.json", "w"), indent=1)


if __name__ == "__main__":
    main()
