#!/usr/bin/env bash
# Reproduces the final submission (submissions/*_v9ens_dual.csv, Kaggle 0.826) from the raw data.
# Usage: bash run.sh            (expects data/ as described in data/README.md and a CUDA GPU with >= 8 GB)
# Every step writes its logs to outputs/log_*.txt. Total time on one RTX-class 8 GB GPU: roughly 20 hours.
set -euo pipefail
cd "$(dirname "$0")/src"
PY=${PY:-python}
O=../outputs
mkdir -p $O ../models ../submissions
L12=cross-encoder/ms-marco-MiniLM-L-12-v2
LTR="--extra-ce --lex --leaves 15 --feature-fraction 0.5 --rounds 250 --bag 5"
run() { echo "[$(date +%H:%M:%S)] $*"; local log=$1; shift; "$PY" "$@" > "$O/log_$log.txt" 2>&1; }

# ---- 0. base retrieval: fine-tuned Contriever bi-encoder + BM25 hybrid, cached candidates ----
run be           train_biencoder.py --epochs 2                       # -> models/biencoder_val
run stage1       stage1.py                                            # -> outputs/cand_{train,val,test}.npy

# ---- 1. base re-rankers (MiniLM-L12 list-wise; review-aware rev2; ELECTRA-base) ----
run rr_L12       train_reranker_cli.py --loss listwise --base $L12 --n-neg 7 --batch-lists 4 --tag _L12
run rr_rev2      rerank_rev.py                                        # -> models/reranker_rev2_L12
run rr_electra   train_reranker_cli.py --loss listwise --base cross-encoder/ms-marco-electra-base \
                 --n-neg 7 --batch-lists 1 --grad-accum 4 --tag _electra

# ---- 2. self-training round 1: pseudo-labels from stage-1 + L12, bi-encoder re-trained ----
run stage2_L12   stage2.py --reranker reranker_listwise_L12
run pseudo1      make_pseudo.py --reranker reranker_listwise_L12 --lam 1.0 --precision 0.8   # -> pseudo_test.json
run be_st        train_biencoder.py --pseudo $O/pseudo_test.json --tag _st                 # -> biencoder_val_st

# ---- 3. v6: GCN product embeddings + time-aware pool (130) + CE scores, LambdaRank fusion ----
run v6           v6.py                                                # prefix v6
run v6_ltr       v6_ltr.py                                            # -> v6_ltr_{oof,test}
run pseudo2      v7_pseudo.py --precision 0.85                        # -> pseudo_v6.json (round-2 labels)

# ---- 4. self-training round 2 (v7 pool) + extra LTR features -> v8tune ----
run be_st2       train_biencoder.py --pseudo $O/pseudo_v6.json --tag _st2
run rr_meta_st2  v7_train.py --model meta --pseudo $O/pseudo_v6.json --tag _st2
run rr_rev_st2   v7_train.py --model rev --pseudo $O/pseudo_v6.json --tag _st2 --batch-lists 2 --grad-accum 2
run v7           v6.py --prefix v7 --encoder biencoder_val_st2 --meta-ce reranker_listwise_L12_st2 --rev-ce reranker_rev2_L12_st2
run v7_extra     v8_extra_ce.py --prefix v7                           # v6 L12 / v6 rev2 / ELECTRA scores
run v7_lex       v8_lex.py --prefix v7 --encoder biencoder_val_st2    # per-review matching features
run v7_ltr       v6_ltr.py --prefix v7 $LTR --name v8tune_dual        # Kaggle 0.824

# ---- 5. self-training round 3 (v8 pool) ----
run pseudo3      v7_pseudo.py --src v7 --ltr v7xl --precision 0.85 --out pseudo_v8
run be_st3       train_biencoder.py --pseudo $O/pseudo_v8.json --tag _st3
run rr_meta_st3  v7_train.py --model meta --pseudo $O/pseudo_v8.json --tag _st3
run rr_rev_st3   v7_train.py --model rev --pseudo $O/pseudo_v8.json --tag _st3 --batch-lists 2 --grad-accum 2
run v8           v6.py --prefix v8 --encoder biencoder_val_st3 --meta-ce reranker_listwise_L12_st3 --rev-ce reranker_rev2_L12_st3
run v8_extra     v8_extra_ce.py --prefix v8
run v8_lex       v8_lex.py --prefix v8 --encoder biencoder_val_st3
run v8_ltr       v6_ltr.py --prefix v8 $LTR --name v9st3_dual         # Kaggle 0.822

# ---- 6. final: average of the round-2 and round-3 LambdaRank scores over the union of pools ----
run ens          ens_rounds.py 0.5                                    # -> submissions/*_v9ens_dual.csv (0.826)
grep -a "VAL\|Saved" $O/log_ens.txt
