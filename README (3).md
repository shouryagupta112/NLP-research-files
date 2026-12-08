# G34 — Confidence Calibration of Transformer-Based Sentiment Classifiers

Code, locked splits, seeds and results for the paper
*Confidence Calibration of Transformer-Based Sentiment Classifiers: Temperature, Vector and Isotonic Scaling on a Locked Validation Split* (`paper/main.pdf`).

**Research question.** How do temperature scaling, vector scaling and isotonic regression compare on ECE, Brier, NLL and accuracy when fit on a locked validation split?

**Headline (observed, SST-2 test, mean over 3 seeds).** Uncalibrated ECE 17.52% → TS 3.32%, VS 3.18%, isotonic 4.61%, Platt (strongest baseline) 3.12%. The proposed TTI hybrid scored 4.33% and did **not** beat the strongest baseline (ΔECE vs. TS +1.01 pp, 95% CI [+0.04, +1.60]). All numbers in the paper are produced by the scripts below; none are predicted or copied from other work.

## Protocol rules enforced in code
- **Calibration is never fit on test.** Calibrators see only the `calib` split (the official SST-2 dev set), which is fixed before training. `test` labels are used only in the metric functions.
- Early stopping uses a separate `es_dev` split (10% of train), so the calibration split is not used for model selection.
- Pre/post-calibration accuracy and the share of flipped predictions are logged for every method (`results/prepost.json`).
- Three model seeds; paired bootstrap 95% CI (2,000 resamples, shared across seeds) for the main delta.

## Layout
```
seeds.json                 split seed, model seeds, bootstrap seed/resamples
splits/sst2.json           index lists + SHA-256 of train / es_dev / calib / test
splits/tweeteval.json      prepared but NOT used in the paper (training stopped, see Limitations)
data/raw/                  original files (SST-2 sentence-level TSVs, TweetEval)
data/processed/*.jsonl     cleaned text with split labels
src/prepare_data.py        builds splits + processed data
src/train.py               Transformer encoder (2 layers, d=128, 1.13M params), CPU training, dumps logits
src/calibrators.py         10 baselines + proposed TTI
src/metrics.py             ECE (15 bins), Brier, NLL, accuracy, risk–coverage, AURC
src/run_experiments.py     fit/evaluate all methods, ablation, slices, robustness, runtime, bootstrap
src/make_tables.py         writes paper/tables/*.tex from results/*.json
src/make_figures.py        writes figures/*.pdf|png
results/                   all per-seed results (JSON), logits, test probabilities
paper/                     main.tex, refs.bib, pipeline.tex (Fig. 1), tables/, main.pdf
```

## Reproduce
```bash
pip install torch numpy scipy scikit-learn matplotlib     # tested: torch 2.15, numpy 2.5, scipy 1.18, sklearn 1.9, mpl 3.11
python src/prepare_data.py
for s in 13 42 2026; do python src/train.py --dataset sst2 --seed $s; done   # ~3 min/seed on 2 CPU cores
cd src && python run_experiments.py && python make_tables.py && python make_figures.py && cd ..
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```
Raw data sources: SST-2 sentence-level splits from `github.com/clairett/pytorch-sentiment-classification` (data/SST2), TweetEval from `github.com/cardiffnlp/tweeteval`. Verify with the SHA-256 values in `splits/`.

## Methods
B0 Uncalibrated · B1 Temperature scaling · B2 Vector scaling · B3 Matrix scaling (L2) · B4 Isotonic (OvR) · B5 Histogram binning (10 equal-mass) · B6 Platt · B7 Beta · B8 Ensemble TS (Mix-n-Match) · B9 Dirichlet ODIR (λ by 5-fold CV inside calib) · **P: TTI** = temperature scaling → interpolated isotonic map on top-label confidence → mass redistributed so the arg-max never changes.

## Limitations
Models are trained from scratch (pre-trained checkpoints were unavailable in the build environment), so accuracy (~71%) is below fine-tuned BERT. Only SST-2 (binary) is reported: TweetEval training was stopped before completion and its partial runs were discarded (`results/train_log.txt` shows the stopped run).
