# Which Product Are These Reviews About?

DATA304 Big Data Analysis (2026 Fall) — Final Project
Student: 2022320317

Given five reviews of the same product, retrieve the top-10 candidate products from a catalog of 50,000 items. Evaluation metric: Recall@10.

## Repository structure

```
├── data/            # dataset files (not tracked, see data/README.md)
├── src/             # source code
├── scripts/         # pipeline scripts
├── outputs/         # intermediate files (not tracked)
└── submissions/     # Kaggle submission files (not tracked)
```

## Setup

1. Place the provided dataset files in `data/` (see `data/README.md`).
2. Install dependencies: _TBD_

## Reproducing the final results

_TBD_

## Experiment log

Validation: 2,000 instances held out from `train_gold.json` (seed 42), Recall@10.
"Exclude train" removes the gold products of the remaining training instances from the candidates.

| Method | Val R@10 | Val R@10 (exclude train) | Kaggle R@10 |
|---|---|---|---|
| BM25, 5 reviews concatenated (k1=1.5, b=1.0) | 0.4370 | 0.5240 | |

Run: `python src/run_bm25.py [--exclude-train]`
