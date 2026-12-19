# Which Product Are These Reviews About?

DATA304 Big Data Analysis (Fall 2026), final project. Student ID 2022320317.

Given five reviews of one product, return the ten most likely products from a catalog of 50,000.
Metric: Recall@10. **Final Kaggle public score: 0.8758** (`submissions/2022320317_final.csv`).

## Method

1. **Retrieval** (50,000 → ~130 candidates): BM25 + fine-tuned Contriever bi-encoder, GCN-smoothed product vectors,
   hubness correction, BM25 over the known reviews of products that appear in the training set, and a time-aware pool
   (review dates of the query vs. the product's known reviews).
2. **Re-ranking** (top 50): six list-wise cross-encoders (MiniLM-L12, ELECTRA-base, DeBERTa-v3-large), each in a
   metadata-only and a review-aware version.
3. **Learned fusion**: ~80 per-query normalised features per candidate; LambdaRank (LightGBM) and a list-wise MLP,
   z-score averaged.
4. **Self-training** (3 rounds on confident test predictions), **round ensemble** and a **test-scale dual softmax**
   that lets test queries compete for products.

Details and analysis are in the report (`report/report.tex`).

## Results

| | Method (rows add to the previous one) | Kaggle public |
|---|---|---|
| Retrieval | BM25 | 0.4605 |
| | Dense retrieval, zero-shot (Contriever) | 0.4290 |
| | Dense retrieval, fine-tuned | 0.5895 |
| | Hybrid BM25 + fine-tuned dense | 0.6421 |
| Re-ranking | + cross-encoders (MiniLM, ELECTRA) and dual softmax | 0.7195 |
| | + known-review bonus, review-aware cross-encoder | 0.7589 |
| | + review date and rating features | 0.7967 |
| Learning to rank | LambdaRank fusion | 0.8000 |
| | + self-training, more features, tuning | 0.8244 |
| | + round ensemble and test-scale dual softmax | 0.8308 |
| Larger models | + DeBERTa-v3-large re-rankers | 0.8734 |
| | **+ list-wise MLP ranker (final)** | **0.8758** |

The full chronological log of all experiments, including the ones that did not work, is in
[`docs/experiment_log.md`](docs/experiment_log.md).

## Reproducing the final submission

**Requirements**: Python 3.11, one CUDA GPU with 8 GB, ~22 hours.

```bash
pip install -r requirements.txt   # PyTorch from the CUDA wheel index, e.g. --index-url https://download.pytorch.org/whl/cu128
# put the four dataset files into data/ (see data/README.md)
bash run.sh                       # set PY=/path/to/python if `python` is not the right interpreter
```

`run.sh` runs every step from the raw data to `submissions/2022320317_final.csv` and writes logs to
`outputs/log_*.txt`:

| Step | What | Main scripts |
|---|---|---|
| 0 | Bi-encoder fine-tuning, BM25 + dense candidates | `train_biencoder.py`, `stage1.py` |
| 1–2 | Base cross-encoders, self-training round 1 | `train_reranker_cli.py`, `rerank_rev.py`, `make_pseudo.py` |
| 3 | Round-1 pool: GCN vectors, time-aware pool, LambdaRank | `v6.py`, `v6_ltr.py` |
| 4–5 | Self-training rounds 2 and 3 (all encoders re-trained) | `v7_pseudo.py`, `v7_train.py`, `v8_extra_ce.py`, `v8_lex.py` |
| 6 | Round-3 ELECTRA cross-encoders | `v7_train.py`, `v8_extra_ce.py` |
| 7 | DeBERTa-v3-large cross-encoders | `aws_bigce.py` (see below) |
| 8–9 | LambdaRank and MLP rankers, averaged | `v6_ltr.py`, `avg_ltr.py` |
| 10 | Round ensemble + dual softmax (γ=1, τ=0.6) | `ens_compete.py` |

**DeBERTa-v3-large (step 7)** needs a 24 GB GPU; we trained it on an AWS SageMaker L4 (~36 GPU-hours,
`python src/aws_bigce.py --model meta` and `--model rev`). Without such a GPU, `run.sh` automatically uses our
precomputed scores in `precomputed/` (18 MB), mapped onto your candidate pools by `scripts/use_precomputed.py`.

All random seeds are fixed to 42 (`src/common.py`). GPU non-determinism can still change scores by a few 0.001.

## Repository layout

```
├── run.sh            full pipeline
├── src/              all code (entry points listed in the table above; shared helpers in common.py, text.py, dense.py)
├── scripts/          submit.sh (Kaggle submission), use_precomputed.py, make_aws_bundle.py
├── precomputed/      DeBERTa-v3-large scores for reproduction without a 24 GB GPU
├── report/           report.tex (ACM format) and case_study.py
├── docs/             full experiment log
├── data/             dataset (not tracked)
└── outputs/, models/, submissions/   generated (not tracked)
```

## Data and model compliance

- Only the provided dataset is used. No LLM API is called anywhere in the pipeline.
- Pre-trained checkpoints, none trained on Amazon product data:

| Checkpoint | Documented training data |
|---|---|
| facebook/contriever-msmarco | Wikipedia + CCNet, fine-tuned on MS MARCO |
| cross-encoder/ms-marco-MiniLM-L-12-v2 | Wikipedia + BookCorpus, fine-tuned on MS MARCO |
| cross-encoder/ms-marco-electra-base | Wikipedia + BookCorpus, fine-tuned on MS MARCO |
| microsoft/deberta-v3-large, -base | general web and book text, no task fine-tuning |
