"""Full pipeline: hybrid stage-1 retrieval -> LTR cross-encoder re-ranking -> Kaggle submission.

Prerequisite: models/biencoder_val (python src/train_biencoder.py).
The re-ranker is trained here if models/reranker is missing.
Writes submissions for each stage (dense_ft, hybrid, final) and prints validation Recall@10.
"""
import argparse

import numpy as np

from common import OUTPUT_DIR, ROOT, TOP_K, load_data, recall_at_k, set_seed, split_train_val, write_submission
from rerank import build_listwise_dataset, load_reranker, rerank, train_reranker
from retrieve import HybridRetriever, tune_weight, zscore

BIENCODER_DIR = ROOT / "models" / "biencoder_val"
N_CAND = 100       # stage-1 candidates kept per instance
DEPTH = 50         # candidates re-scored by the cross-encoder


def to_ids(idx, item_ids):
    return [[item_ids[j] for j in row] for row in idx]


def fuse(ce, stage1, lam):
    """Final score: z(cross-encoder) + lam * z(stage-1 hybrid) over the re-ranked depth."""
    return zscore(ce) + lam * zscore(stage1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exclude-train", action="store_true",
                        help="drop train_gold products from test candidates")
    parser.add_argument("--reranker-loss", default="listwise", choices=["pointwise", "pairwise", "listwise"])
    parser.add_argument("--val-only", action="store_true", help="skip test re-ranking (for ablations)")
    args = parser.parse_args()
    reranker_dir = ROOT / "models" / f"reranker_{args.reranker_loss}"

    set_seed()
    OUTPUT_DIR.mkdir(exist_ok=True)
    catalog, train, test = load_data()
    tr, va = split_train_val(train)
    item_ids = [c["item_id"] for c in catalog]
    id2idx = {x: i for i, x in enumerate(item_ids)}
    gold_va = [x["item_id"] for x in va]

    # ---------------- Stage 1: hybrid retrieval ----------------
    retriever = HybridRetriever(catalog, BIENCODER_DIR)
    w, _ = tune_weight(retriever, va)
    print(f"Selected BM25 weight w={w}")

    cand = {}
    for name, inst in [("train", tr), ("val", va), ("test", test)]:
        mask = None
        if name == "test" and args.exclude_train:
            mask = np.zeros(len(item_ids), bool)
            mask[[id2idx[x["item_id"]] for x in train]] = True
        cand[name] = retriever.candidates(inst, w, n=N_CAND, exclude_mask=mask)
        np.save(OUTPUT_DIR / f"cand_{name}.npy", cand[name][0])

    val_idx, val_s1 = cand["val"]
    print(f"[VAL] stage-1 hybrid Recall@10 = {recall_at_k(to_ids(val_idx, item_ids), gold_va):.4f}"
          f" | Recall@{DEPTH} = {recall_at_k(to_ids(val_idx, item_ids), gold_va, k=DEPTH):.4f}")

    # Stage-wise test submissions (for the report's comparison table)
    suffix = "_excl" if args.exclude_train else ""
    qids = [x["query_id"] for x in test]
    w_dense = 0.0
    dense_idx, _ = retriever.candidates(test, w_dense, n=TOP_K)
    write_submission(qids, to_ids(dense_idx, item_ids), name=f"dense_ft{suffix}")
    write_submission(qids, to_ids(cand["test"][0], item_ids), name=f"hybrid{suffix}")

    # ---------------- Stage 2: LTR cross-encoder ----------------
    if not reranker_dir.exists():
        ds = build_listwise_dataset(tr, cand["train"][0], catalog)
        train_reranker(ds, reranker_dir, loss_name=args.reranker_loss)
    reranker = load_reranker(reranker_dir)

    ce_val = rerank(reranker, va, val_idx, catalog, depth=DEPTH)
    best_lam, best_r = 0.0, -1
    for lam in [0.0, 0.25, 0.5, 1.0, 2.0]:
        order = np.argsort(-fuse(ce_val, val_s1[:, :DEPTH], lam), axis=1)
        ranked = np.take_along_axis(val_idx[:, :DEPTH], order, axis=1)
        r = recall_at_k(to_ids(ranked, item_ids), gold_va)
        print(f"[VAL] rerank lam={lam}: Recall@10 = {r:.4f}")
        if r > best_r:
            best_lam, best_r = lam, r
    print(f"Selected lam={best_lam} (val Recall@10 = {best_r:.4f})")
    if args.val_only:
        return

    test_idx, test_s1 = cand["test"]
    ce_test = rerank(reranker, test, test_idx, catalog, depth=DEPTH)
    order = np.argsort(-fuse(ce_test, test_s1[:, :DEPTH], best_lam), axis=1)
    ranked = np.take_along_axis(test_idx[:, :DEPTH], order, axis=1)
    path = write_submission(qids, to_ids(ranked, item_ids), name=f"final_{args.reranker_loss}{suffix}")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
