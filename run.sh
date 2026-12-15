#!/usr/bin/env bash
# Reproduces the final submission (submissions/2022320317_final.csv, Kaggle public 0.87581).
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

# ---- 6. round-3 ELECTRA-base re-rankers (meta / review-aware) ----
E=cross-encoder/ms-marco-electra-base
run rr_electra_st3    v7_train.py --model meta --pseudo $O/pseudo_v8.json --tag _st3 --base $E --name reranker_listwise_electra --batch-lists 1 --grad-accum 4
run rr_revelectra_st3 v7_train.py --model rev --pseudo $O/pseudo_v8.json --tag _st3 --base $E --name reranker_rev2_electra --batch-lists 1 --grad-accum 4
M=meta:reranker_listwise_electra_st3:v9_pairs_electra_meta,rev:reranker_rev2_electra_st3:v9_pairs_electra_rev
for p in v7 v8; do run electra3_$p v8_extra_ce.py --prefix $p --out ce_electra3 --models $M; done

# ---- 7. DeBERTa-v3-large list-wise re-ranker (SageMaker GPU, see notebooks/bda_bigce.ipynb) ----
# python aws_bigce.py --model meta   -> outputs/big_meta_{v7,v8}_{valA,valB,valA3,test}.npy   (~24 GB GPU)
# python aws_bigce.py --model rev    -> outputs/big_rev_{v7,v8}_{valA,valB,valA3,test}.npy
#   test scoring split across machines: --splits test --chunks 0-4 (one GPU), --chunks 5-10 (another), then rerun
#   with --splits test once all part files are in outputs/ to assemble them
# Without a 24 GB GPU, use our precomputed DeBERTa scores (precomputed/*.npz, aligned to the current pools):
[ -f $O/big_rev_v8_test.npy ] || "$PY" ../scripts/use_precomputed.py

# ---- 8. LambdaRank with the extra scores, two round counts averaged, round ensemble + dual softmax ----
MORE="{p}_ce_electra3_{s},big_meta_{p}_{s}"
for p in v7 v8; do
  run ltrE3B_$p  v6_ltr.py --prefix $p $LTR --more "$MORE" --more-tag E3B
  run ltrE3Bs_$p v6_ltr.py --prefix $p --extra-ce --lex --leaves 15 --feature-fraction 0.5 --rounds 150 --bag 5 --more "$MORE" --more-tag E3Bs
done
run avg          avg_ltr.py xlE3Bm xlE3B xlE3Bs
MORE="{p}_ce_electra3_{s},big_meta_{p}_{s},big_rev_{p}_{s}"
for p in v7 v8; do
  run ltrE3BR_$p  v6_ltr.py --prefix $p $LTR --more "$MORE" --more-tag E3BR
  run ltrE3BRs_$p v6_ltr.py --prefix $p --extra-ce --lex --leaves 15 --feature-fraction 0.5 --rounds 150 --bag 5 --more "$MORE" --more-tag E3BRs
done
run avgR         avg_ltr.py xlE3BRm xlE3BR xlE3BRs
run mix          avg_ltr.py xlMIX xlE3Bm xlE3BRm                    # Kaggle 0.8734 (tau 0.75)

# ---- 9. list-wise MLP ranker on the same features (softmax cross-entropy, 5 seeds), averaged with LambdaRank ----
for M in "{p}_ce_electra3_{s},big_meta_{p}_{s}:E3B" "{p}_ce_electra3_{s},big_meta_{p}_{s},big_rev_{p}_{s}:E3BR"; do
  for p in v7 v8; do
    run mlp${M##*:}_$p v6_ltr.py --prefix $p --extra-ce --lex --bag 5 --mlp 20 --more "${M%:*}" --more-tag ${M##*:}
  done
done
run mixN         avg_ltr.py xlMIXN xlE3Bm xlE3BRm NxlE3B NxlE3BR

# ---- 10. round ensemble (weight 0.7 on round 3) + test-scale dual softmax -> final submission ----
ENS_W=0.7 ENS_TAGS=xlMIXN,xlMIXN ENS_NAME=final run ens ens_compete.py 1 0.6   # -> submissions/2022320317_final.csv (0.8758)
grep -a "Saved" $O/log_ens.txt
