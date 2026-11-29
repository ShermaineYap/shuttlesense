"""ShuttleSense training script.

Trains a GRU that predicts the NEXT stroke type in a badminton singles rally
from the previous two strokes, and compares it with simple baselines.

Data: ShuttleSet22 (Wang et al., IJCAI-24 Demo), MIT licence,
https://github.com/wywyWang/CoachAI-Projects
Only the official train.csv is used, split by MATCH so that no match appears
in more than one of train / validation / test.

Run:  python train.py --data path/to/train.csv
Outputs (in ./docs/): model.json, metrics.json, rallies.json
"""
import argparse
import json
import os
import random
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

SEED = 42
WINDOW = 2
TYPES = ["short service", "long service", "net shot", "push/rush", "lob",
         "clear", "drop", "smash", "defensive shot", "drive"]
T2I = {t: i for i, t in enumerate(TYPES)}
N_AREA = 10  # landing_area and player_location_area are coded 1..10


def set_seed(s=SEED):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def stroke_features(row):
    """One-hot stroke type + one-hot landing area + one-hot hitter location
    + backhand + around-the-head flags. Length 10 + 10 + 10 + 2 = 32."""
    v = np.zeros(len(TYPES) + 2 * N_AREA + 2, dtype=np.float32)
    v[T2I[row["type"]]] = 1
    v[len(TYPES) + int(row["landing_area"]) - 1] = 1
    v[len(TYPES) + N_AREA + int(row["player_location_area"]) - 1] = 1
    v[-2] = float(row["backhand"])
    v[-1] = float(row["aroundhead"])
    return v


def build_samples(df):
    X, y, prev_types = [], [], []
    for _, r in df.groupby("rally_id", sort=False):
        r = r.sort_values("ball_round")
        feats = [stroke_features(row) for _, row in r.iterrows()]
        types = [T2I[t] for t in r["type"]]
        for i in range(WINDOW, len(types)):
            X.append(np.stack(feats[i - WINDOW:i]))
            y.append(types[i])
            prev_types.append(tuple(types[i - WINDOW:i]))
    return np.array(X), np.array(y), prev_types


class GRUNet(nn.Module):
    def __init__(self, n_in, hidden=64, n_out=len(TYPES)):
        super().__init__()
        self.gru = nn.GRU(n_in, hidden, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden, n_out)

    def forward(self, x):
        _, h = self.gru(x)
        return self.fc(self.drop(h[-1]))


def topk_acc(probs, y, k):
    top = np.argsort(-probs, axis=1)[:, :k]
    return float(np.mean([y[i] in top[i] for i in range(len(y))]))


def evaluate(name, probs, y):
    pred = probs.argmax(1)
    return {
        "model": name,
        "top1": round(float((pred == y).mean()), 4),
        "top3": round(topk_acc(probs, y, 3), 4),
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
    }


def ngram_probs(train_prev, train_y, test_prev, order):
    """order=1: bigram (last stroke type), order=2: trigram (last two)."""
    counts = defaultdict(Counter)
    prior = Counter(train_y)
    for p, t in zip(train_prev, train_y):
        counts[p[-order:]][t] += 1
    out = np.zeros((len(test_prev), len(TYPES)))
    for i, p in enumerate(test_prev):
        c = counts.get(p[-order:]) or prior
        tot = sum(c.values())
        for t, n in c.items():
            out[i, t] = n / tot
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="docs")
    args = ap.parse_args()
    set_seed()
    os.makedirs(args.out, exist_ok=True)

    df = pd.read_csv(args.data)
    matches = sorted(df["match_id"].unique())
    rng = np.random.RandomState(SEED)
    rng.shuffle(matches)
    n = len(matches)
    test_m = set(matches[: round(0.15 * n)])
    val_m = set(matches[round(0.15 * n): round(0.30 * n)])
    tr = df[~df.match_id.isin(test_m | val_m)]
    va = df[df.match_id.isin(val_m)]
    te = df[df.match_id.isin(test_m)]

    Xtr, ytr, ptr = build_samples(tr)
    Xva, yva, pva = build_samples(va)
    Xte, yte, pte = build_samples(te)
    split = {
        "matches": [len(set(tr.match_id)), len(val_m), len(test_m)],
        "rallies": [tr.rally_id.nunique(), va.rally_id.nunique(), te.rally_id.nunique()],
        "samples": [len(ytr), len(yva), len(yte)],
    }
    print("split", split)

    results = []
    # Majority class
    maj = np.zeros((len(yte), len(TYPES)))
    maj[:, Counter(ytr).most_common(1)[0][0]] = 1
    results.append(evaluate("Majority class", maj, yte))
    # N-grams on stroke type only
    results.append(evaluate("Bigram (last stroke type)", ngram_probs(ptr, ytr, pte, 1), yte))
    results.append(evaluate("Trigram (last two types)", ngram_probs(ptr, ytr, pte, 2), yte))
    # Random forest on the same features as the GRU (flattened)
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                random_state=SEED, n_jobs=-1)
    rf.fit(Xtr.reshape(len(Xtr), -1), ytr)
    # Serves never occur as a "next stroke", so the forest only sees some
    # classes; map its probability columns back onto all 10 stroke types.
    rf_probs = np.zeros((len(yte), len(TYPES)))
    rf_probs[:, rf.classes_] = rf.predict_proba(Xte.reshape(len(Xte), -1))
    results.append(evaluate("Random forest (same features)", rf_probs, yte))

    # GRU
    model = GRUNet(Xtr.shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    xt, yt = torch.tensor(Xtr), torch.tensor(ytr)
    xv, yv = torch.tensor(Xva), torch.tensor(yva)
    best, best_state, patience = 1e9, None, 0
    for epoch in range(60):
        model.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            loss = lossf(model(xt[b]), yt[b])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = lossf(model(xv), yv).item()
        if vl < best - 1e-4:
            best, patience = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 8:
                break
    print("GRU stopped at epoch", epoch, "best val loss", round(best, 4))
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        gru_probs = torch.softmax(model(torch.tensor(Xte)), 1).numpy()
    results.append(evaluate("GRU (2-stroke window)", gru_probs, yte))

    # Per-class recall for the GRU
    pred = gru_probs.argmax(1)
    per_class = {TYPES[c]: {"n": int((yte == c).sum()),
                            "recall": round(float((pred[yte == c] == c).mean()), 4)
                            if (yte == c).any() else None}
                 for c in range(len(TYPES))}
    for r in results:
        print(r)

    # Export weights for the in-browser forward pass
    sd = {k: v.numpy().tolist() for k, v in model.state_dict().items()}
    json.dump({"types": TYPES, "n_area": N_AREA, "window": WINDOW,
               "hidden": model.gru.hidden_size, "weights": sd},
              open(os.path.join(args.out, "model.json"), "w"))

    # Reference outputs so the JS implementation can be checked
    ref = {"x": Xte[:20].tolist(), "probs": gru_probs[:20].tolist()}
    json.dump(ref, open("reference_outputs.json", "w"))

    # Bigram table for the side-by-side comparison in the app
    big = defaultdict(Counter)
    for p, t in zip(ptr, ytr):
        big[p[-1]][t] += 1
    bigram = {TYPES[k]: [c[i] / sum(c.values()) for i in range(len(TYPES))]
              for k, c in big.items()}

    json.dump({"results": results, "split": split, "per_class_gru": per_class,
               "bigram": bigram, "seed": SEED, "window": WINDOW},
              open(os.path.join(args.out, "metrics.json"), "w"), indent=1)

    # Held-out test rallies for replay (only the columns the app needs)
    rallies = []
    for rid, r in te.groupby("rally_id", sort=False):
        r = r.sort_values("ball_round")
        if not 6 <= len(r) <= 30:
            continue
        rallies.append({
            "id": int(rid), "match": int(r.match_id.iloc[0]), "set": int(r.set.iloc[0]),
            "strokes": [{"type": row["type"], "landing_area": int(row["landing_area"]),
                         "player_location_area": int(row["player_location_area"]),
                         "backhand": int(row["backhand"]), "aroundhead": int(row["aroundhead"]),
                         "player": "A" if i % 2 == 0 else "B"}
                        for i, (_, row) in enumerate(r.iterrows())],
        })
    random.Random(SEED).shuffle(rallies)
    json.dump(rallies[:60], open(os.path.join(args.out, "rallies.json"), "w"))
    print("exported", len(rallies[:60]), "replay rallies")


if __name__ == "__main__":
    main()
