"""Stage 2: re-rank cached stage-1 candidates with a trained cross-encoder.

Tunes the fusion weight lam (final = z(CE) + lam * z(stage-1)) on val, then writes the test submission.
"""
import argparse

import numpy as np

from common import OUTPUT_DIR, ROOT, load_data, recall_at_k, set_seed, split_train_val, write_submission
from rerank import load_reranker, rerank
from retrieve import zscore


def fused_order(ce, s1, lam):
    return np.argsort(-(zscore(ce) + lam * zscore(s1)), axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reranker", required=True, help="directory name under models/")
    parser.add_argument("--depth", type=int, default=50)
    parser.add_argument("--val-only", action="store_true")
    parser.add_argument("--max-words", type=int, default=40, help="per-review word cap for the CE query")
    args = parser.parse_args()

    set_seed()
    catalog, train, test = load_data()
    _, va = split_train_val(train)
    item_ids = [c["item_id"] for c in catalog]
    to_ids = lambda idx: [[item_ids[j] for j in row] for row in idx]
    model = load_reranker(ROOT / "models" / args.reranker)
    d = args.depth

    idx = np.load(OUTPUT_DIR / "cand_val.npy")[:, :d]
    s1 = np.load(OUTPUT_DIR / "cand_val_scores.npy")[:, :d]
    ce = rerank(model, va, idx, catalog, depth=d, max_words=args.max_words)
    np.save(OUTPUT_DIR / f"ce_val_{args.reranker}_d{d}.npy", ce)
    gold = [x["item_id"] for x in va]
    best = (None, -1)
    for lam in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]:
        r = recall_at_k(to_ids(np.take_along_axis(idx, fused_order(ce, s1, lam), 1)), gold)
        print(f"[VAL] {args.reranker} depth={d} lam={lam}: Recall@10 = {r:.4f}")
        if r > best[1]:
            best = (lam, r)
    print(f"Selected lam={best[0]} (val Recall@10 = {best[1]:.4f})")
    if args.val_only:
        return

    idx = np.load(OUTPUT_DIR / "cand_test.npy")[:, :d]
    s1 = np.load(OUTPUT_DIR / "cand_test_scores.npy")[:, :d]
    ce = rerank(model, test, idx, catalog, depth=d, max_words=args.max_words)
    np.save(OUTPUT_DIR / f"ce_test_{args.reranker}_d{d}.npy", ce)
    ranked = np.take_along_axis(idx, fused_order(ce, s1, best[0]), 1)
    print("Saved", write_submission([x["query_id"] for x in test], to_ids(ranked), name=f"rerank_{args.reranker}"))


if __name__ == "__main__":
    main()
