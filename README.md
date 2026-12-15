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
2. Python 3.11, one CUDA GPU (8 GB is enough). Install dependencies: `pip install -r requirements.txt`
   (PyTorch from the CUDA wheel index, e.g. `--index-url https://download.pytorch.org/whl/cu128`).

## Reproducing the final results

```bash
bash run.sh            # set PY=/path/to/python if `python` is not the right interpreter
```

`run.sh` runs the whole pipeline from the raw data to the final submission (`submissions/2022320317_final.csv`,
Kaggle public Recall@10 0.8758), about 22 hours on one 8 GB GPU plus ~36 GPU-hours on a SageMaker L4 (24 GB) for the DeBERTa-v3-large re-ranker. Steps (logs in `outputs/log_*.txt`):

1. Fine-tuned Contriever bi-encoder + BM25 hybrid retrieval; cached candidates (`train_biencoder.py`, `stage1.py`).
2. Cross-encoder re-rankers: MiniLM-L12 list-wise, review-aware rev2, ELECTRA-base.
3. Self-training round 1 (pseudo-labels for the bi-encoder).
4. v6: GCN product embeddings + time-aware candidate pool, cross-encoder scores, LambdaRank fusion; pseudo-labels for round 2.
5. Round 2 (v7 pool): all encoders re-trained with pseudo-labels; extra re-ranker and per-review features; tuned LambdaRank.
6. Round 3 (v8 pool), same pipeline with the round-2 pseudo-labels.
7. Round-3 ELECTRA-base re-rankers (meta and review-aware) as extra LambdaRank features (`ce_electra3`).
8. DeBERTa-v3-large list-wise re-rankers trained on SageMaker: metadata (`aws_bigce.py --model meta`) and review-aware
   (`--model rev`; query = 3 reviews, item = metadata + known reviews). Test scoring can be split across machines with
   `--chunks a-b` (resumable part files); bundle from `scripts/make_aws_bundle.py`.
   **Without a 24 GB GPU:** `precomputed/` holds our DeBERTa-v3-large scores (with the catalog indices they belong to,
   18 MB). After step 6, run `python scripts/use_precomputed.py` to write `outputs/big_{meta,rev}_{v7,v8}_{split}.npy`
   aligned to your pools (a candidate without a precomputed score gets the lowest score of its query); `run.sh` does
   this automatically when the AWS files are missing.
9. LambdaRank with these scores (250 and 150 rounds, z-score averaged by `avg_ltr.py`) for two feature sets
   (without / with the review-aware DeBERTa score: xlE3Bm, xlE3BRm), and a list-wise MLP ranker on the same features
   (`v6_ltr.py --mlp 20 --bag 5`: 2 hidden layers, softmax cross-entropy over the candidate list, 5 seeds; NxlE3B, NxlE3BR).
10. Final fusion xlMIXN = z-score average of xlE3Bm, xlE3BRm, NxlE3B, NxlE3BR; round-2/round-3 average (weight 0.7 on
   round 3) and test-scale dual softmax (gamma 1, tau 0.6; `ens_compete.py`) -> `submissions/2022320317_final.csv`.

All random seeds are fixed (`common.SEED = 42`); GPU non-determinism can still move scores by a few 0.001.
No LLM API is used. Only the provided dataset and generic pre-trained models (Contriever-msmarco,
ms-marco cross-encoders, microsoft/deberta-v3-large / -base; none fine-tuned on Amazon product data) are used.

| Checkpoint | Documented training data |
|---|---|
| facebook/contriever-msmarco | contrastive pre-training on Wikipedia + CCNet, fine-tuned on MS MARCO |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | MiniLM (Wikipedia + BookCorpus), fine-tuned on MS MARCO |
| cross-encoder/ms-marco-electra-base | ELECTRA-base (Wikipedia + BookCorpus), fine-tuned on MS MARCO |
| microsoft/deberta-v3-large, -base | general web/book text (replaced-token detection pre-training only) |

## Experiment log

Validation: 2,000 instances held out from `train_gold.json` (seed 42), Recall@10.
"Exclude train" removes the gold products of the remaining training instances from the candidates.

| Method | Val R@10 | Val R@10 (exclude train) | Kaggle R@10 |
|---|---|---|---|
| BM25, 5 reviews concatenated (k1=1.5, b=1.0) | 0.4370 | 0.5240 | 0.4605 |
| BM25, each review searched separately, scores summed | 0.4000 | 0.4860 | |
| Contriever (msmarco) zero-shot | 0.4165 | | 0.4290 |
| Bi-encoder fine-tuned (CachedMNRL + BM25 hard negative, 2 ep) | 0.5885 | | |
| + per-review truncation of the query (60 words/review) | 0.6035 | | 0.5895 |
| Hybrid z(BM25)*0.2 + z(dense)*0.8 | 0.6405 | | 0.6421 |
| + category match from label propagation (k-NN + store graph) | 0.6405 (no gain) | | |
| + cross-encoder re-rank, ListNet (MiniLM-L6, top-50), fused with stage-1 | 0.6700 | | |
| Bi-encoder v2 (stage-1 mined hard negatives) -> hybrid | 0.6365 | | |
| Re-ranker MiniLM-L12, per-review truncation (40 words), fused | 0.6880 | | |
| Self-training: bi-encoder + 4,212 pseudo-labeled test instances (val precision 0.80) -> hybrid | 0.6465 | | |
| + L12 re-rank (top-50), fused | 0.6905 | | |
| Re-rank depth 100 instead of 50 | 0.6885 | | |
| 3 bi-encoder ensemble in stage-1 | 0.6450 | | |
| Re-ranker ELECTRA-base | 0.6910 | | |
| L12 + ELECTRA re-ranker ensemble | 0.6980 | | |
| L12 fused + dual-softmax competition across instances (tau=2, gamma=1) | 0.7050 | | |
| L12 + ELECTRA ensemble + dual softmax (`final.py`) | 0.7035 | | 0.7195 |
| Re-ranker loss ablation (L12): point-wise BCE / pair-wise RankNet / list-wise ListNet | 0.6880 / 0.6850 / 0.6905 | | |

### Review expansion (products seen in train_gold are also represented by their known reviews)

valA = held-out products without known reviews, valB = held-out products whose other reviews are known (3/2 split).

| Method | valA | valB | Kaggle R@10 |
|---|---|---|---|
| BM25 on metadata + appended training reviews | | | 0.5538 |
| v3 stage-1 (metadata features only) | 0.6455 | 0.5440 | 0.6509 |
| v3 stage-1 + thresholded review bonus (weak) | 0.6375 | 0.5580 | 0.6726 |
| v3 stage-1 + review bonus (mid) | 0.5830 | 0.5820 | 0.7027 |
| + L12 re-ranker (metadata only) | 0.6360 | 0.6085 | 0.7377 |
| + dual softmax | | | 0.7478 |
| dedicated review-review encoder for dense_rev | 0.5810 | 0.5790 (no gain) | |
| Review-aware L12 re-ranker (item side = metadata + known reviews), fused | 0.7210 | 0.8025 | 0.6510 (shortcut leak) |
| Review-aware re-ranker v2 (leak fixed: always 3-review queries, 2 known reviews) + dual | | | 0.7191 |
| v3 stage-1 + L12 CE + review-aware CE v2 + dual (`v3ens`) | 0.6345 | 0.6240 | 0.7589 |
| v4: GCN/PinSage-style product embeddings + hubness correction (`v4.py`) | 0.6425 | 0.6715 | 0.7484 |
| v5: v4 + review timestamp / rating agreement with known reviews (`v5.py --base v4`) | 0.6130 | 0.7705 | 0.7967 |
| v5 on v3 base (`v5.py --base v3`) | 0.6055 | 0.7195 | 0.7821 |
| v6: time-aware candidate pool + LambdaRank fusion (`v6.py`, `v6_ltr.py`) | 0.6735* | 0.7490* | 0.8000 |
| v7: self-training round 2 (5,022 test pseudo-labels; bi-encoder + both CEs re-trained), v6 pipeline | 0.6810* | 0.7465* | 0.8027 |
| v8: v7 + scores of 3 more re-rankers (v6 L12, v6 review-aware, ELECTRA) as LambdaRank features (`v8_extra_ce.py`, `v6_ltr.py --extra-ce`) | 0.6925* | 0.7470* | |
| + per-review matching features: dense / BM25 max & mean, title coverage, store mention (`v8_lex.py`, `--lex`) | 0.6970* | 0.7510* | 0.8095 |
| + smaller LambdaRank trees (15 leaves, feature fraction 0.5, 250 rounds), 5-seed bagging | 0.7085* | 0.7720* | 0.8244 |
| v9: self-training round 3 (6,110 pseudo-labels from v8), same pipeline | 0.7000* | 0.7850* | 0.8216 |
| v8 + v9 LambdaRank score average over the union of pools (`ens_rounds.py 0.5`) | 0.7065* | 0.7845* | 0.8262 |
| v10: round-3 models re-trained on all 20,000 training instances (+ pseudo-labels), test only (`--full`, `--test-only`, `--test-prefix`) | | | 0.8225 |
| v8 + v10 LambdaRank score average (`ens_rounds.py 0.5 v10`) | | | 0.8257 |
| round ensemble + test-scale dual softmax (`ens_compete.py 1 0.5`) | | | 0.8308 |
| + round-3 ELECTRA-base re-rankers and DeBERTa-v3-large list-wise re-ranker (SageMaker) as LambdaRank features (`--more`, tag xlE3B), round 3 only | | | 0.8652 |
| round ensemble of xlE3B, dual softmax tau 0.6 | | | 0.8698 |
| xlE3Bm: z-score average of 250- and 150-round LambdaRank (`avg_ltr.py`), round-3 weight 0.7, tau 0.6 | | | 0.8702 |
| same, tau 0.75 (tau 0.7 / 0.8 / 0.9: 0.8706 / 0.8714 / 0.8702) | | | 0.8717 |
| xlE3BRm: + review-aware DeBERTa-v3-large re-ranker score (CV mean 0.7290 -> 0.7388 on round 3), tau 0.75 | | | 0.8710 |
| xlMIX: z-score average of xlE3Bm and xlE3BRm, tau 0.75 (final; tau 0.65 / 0.85: 0.8727 / 0.8733) | | | **0.8734** |
| xlMIX3: + round-4 ELECTRA re-rankers (pseudo-labels from xlE3Bm) | | | 0.8734 |
| xlNMIX: list-wise MLP rankers only (NxlE3B + NxlE3BR; CV 0.7400 / valA 0.767 for E3BR), tau 0.75 | | | 0.8751 |
| **xlMIXN: LambdaRank + MLP (xlE3Bm, xlE3BRm, NxlE3B, NxlE3BR), tau 0.6 (final, `2022320317_final.csv`; tau 0.75: 0.8757)** | | | **0.8758** |
| xlMIXNT: + list-attention ranker (`--arch attn`, valA 0.783) | | | 0.8753 |
| MLP/attention rankers also trained on test pseudo-label lists (`--pseudo-lists`), mixed with LambdaRank | | | 0.8754 |
| same, pseudo-list rankers only (valA 0.775, best on validation) | | | 0.8732 |
| greedy one-product-one-query claim after dual softmax (`hard_excl.py`) | | | 0.8755 / 0.8758 |
| Class baselines re-submitted for the report: Contriever zero-shot / hybrid BM25 + fine-tuned dense | 0.4165 / 0.6405 | | 0.4290 / 0.6421 |

More LambdaRank variants (7/15/31 leaves, XE-NDCG, binary objective; `ltr_multi.py`) averaged over both rounds: 0.6935 CV mean, no gain over the two-member average (0.6943).

\* v6 numbers are 5-fold cross-validated. The LambdaRank model is trained on valA3 (3-review queries, product
unknown) + valB (same queries, product known); with 5-review valA queries instead, the model could tell the
two splits apart (77% accuracy) and the CV score was inflated (0.757 mean). With matched queries the
split-identification accuracy is 0.55. valA column = the original 5-review valA scored out-of-fold.

Negative results: query-type (seen/unseen product) classifier + mixture ranking (`v8_type.py`; AUC 0.77, no gain, oracle type would give +8 points), sparse Sinkhorn instead of dual softmax (no change), encoder ensemble, re-ranking depth 100,
category label propagation features, review-review encoder.
Later negative results: review-aware DeBERTa-v3-base re-ranker as an extra feature next to the -large one (no gain);
adding a 7-leaf LambdaRank to the xlMIX average (0.8729); Sinkhorn at test scale (0.8627);
removing training products from the candidates (0.4167: about half of the test products also occur in training).

Run: `python src/run_bm25.py [--exclude-train]`
