# ShuttleSense

**Predict the next shot in a badminton rally.** Set the last two shots and a recurrent neural network trained on professional singles matches predicts the reply. You can also replay real rallies from unseen matches and watch it guess each shot before it happens.

**Live demo:** https://shermaineyap.github.io/shuttlesense/

The model runs entirely in your browser in plain JavaScript. There's no server, no API key and no sign-up.

## Results

The model learned from 20,611 strokes in 31 training matches. Scores are on 7 held-out matches (4,082 predictions). The data was split **by match**, so no match appears in more than one of the train, validation and test sets.

| Model | Top-1 | Top-3 | Macro F1 |
|---|---|---|---|
| Majority class | 15.6% | 35.7% | 0.034 |
| Bigram (last stroke type) | 48.3% | 90.8% | 0.330 |
| Trigram (last two types) | 49.3% | 90.9% | 0.365 |
| Random forest (same features) | 50.8% | 93.0% | 0.400 |
| **GRU, 2-stroke window** | **52.3%** | **93.2%** | **0.413** |

**Robustness:** repeated over 5 other match splits (`seeds.py`), top-1 averaged **51.6% ± 1.0** for the GRU, 50.8% ± 0.5 for the random forest and 49.2% ± 1.3 for the trigram. The GRU beat the random forest in 4 of 5 splits. Its lead is real but small.

**Per-shot recall (GRU):** defensive shot 91%, lob 70%, net shot 62%, smash 58%, clear 36%, drop 29%, drive 4%, push/rush 1%.

## How it works

- **Input:** the last two shots. Each is encoded as 32 features: shot type (10), landing zone (10), hitter zone (10), backhand, and around-the-head.
- **Model:** a single-layer GRU with 64 hidden units, dropout 0.2 and a linear layer over 10 shot types. It's trained with Adam and early stopping on the validation matches.
- **Baselines:** majority class, bigram and trigram frequency tables, and a 300-tree random forest on the same features.
- **In the browser:** `train.py` exports the weights to `docs/model.json`. `docs/gru.js` reimplements PyTorch's GRU equations. `tests/test_gru.js` checks that the JavaScript output matches PyTorch on held-out samples, with a maximum probability difference of 3 × 10⁻⁷ and 20 of 20 identical top-1 predictions.

## Reproduce

```bash
git clone https://github.com/wywyWang/CoachAI-Projects   # ShuttleSet22, MIT licence
pip install torch scikit-learn pandas
python train.py --data "CoachAI-Projects/CoachAI-Challenge-IJCAI2023/Track 2: Stroke Forecasting/data/train.csv"
python seeds.py --data "<same path>"
node tests/test_gru.js
cd docs && python -m http.server   # open http://localhost:8000
```

`train.py` uses a fixed seed (42), and a full run takes about 20 seconds on a laptop CPU.

## Honest limitations

- It was trained on professional singles from 2022. Club play and doubles will differ.
- It predicts shot type only, not where the shuttle lands.
- It sees only the last two shots, not the score, the players or their habits.
- It rarely predicts push/rush or drive, which are the rarer reply types.
- Zones use the dataset's 1–10 court-area codes. The app doesn't draw them on a court, because the published coordinates are mirrored by side.

## Credits and disclosure

- **Data:** ShuttleSet22 by Wei-Yao Wang, Wei-Wei Du, Wen-Chih Peng and Tsi-Ui Ik, *Benchmarking Stroke Forecasting with Stroke-Level Badminton Dataset*, IJCAI 2024 Demo Track ([paper](https://www.ijcai.org/proceedings/2024/1042), [repo](https://github.com/wywyWang/CoachAI-Projects), MIT licence). This repo includes only the trained weights and 60 sample rallies from the held-out test matches, not the raw dataset.
- **Prior work:** the idea of forecasting next-stroke type with a 2-stroke recurrent model comes from my university coursework (Optimisation and Deep Learning, APU). For this hackathon I wrote a new training script and baselines, the browser implementation, the web app and the robustness study. All numbers above come from this repo's code.
- **AI assistance:** I used Claude (Anthropic) to help write code and documentation.
- **Fonts:** Barlow and Barlow Condensed, SIL Open Font License (`docs/fonts/OFL-LICENSE.txt`).

Built by Shermaine Yap for the Creators AI Winter Challenge 2026.

## Licence

MIT, see `LICENSE`.
