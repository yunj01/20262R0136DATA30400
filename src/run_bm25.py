"""BM25 baseline: validation Recall@10 and Kaggle submission.

Usage: python src/run_bm25.py [--exclude-train]
  --exclude-train : drop catalog items that are gold products of train_gold.json from the candidates
"""
import argparse

import numpy as np

from bm25 import BM25, topk_indices
from common import TOP_K, load_data, recall_at_k, set_seed, split_train_val, write_submission
from text import item_text, query_text

K1, B = 1.5, 1.0     # tuned on the validation split (see README)
CHUNK = 2000         # queries scored per batch to bound memory


def retrieve(bm25, instances, item_ids, exclude_mask=None):
    ranked = []
    for start in range(0, len(instances), CHUNK):
        batch = instances[start:start + CHUNK]
        scores = bm25.score([query_text(x) for x in batch], binary=False)
        top = topk_indices(scores, TOP_K, exclude_mask)
        ranked.extend([[item_ids[j] for j in row] for row in top])
    return ranked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exclude-train", action="store_true")
    args = parser.parse_args()

    set_seed()
    catalog, train, test = load_data()
    item_ids = [c["item_id"] for c in catalog]
    id2idx = {x: i for i, x in enumerate(item_ids)}
    bm25 = BM25(K1, B).fit([item_text(c) for c in catalog])

    # --- Validation (train split items excluded for val, mirroring the test-time setting) ---
    tr, va = split_train_val(train)
    val_mask = None
    if args.exclude_train:
        val_mask = np.zeros(len(item_ids), bool)
        val_mask[[id2idx[x["item_id"]] for x in tr]] = True
    val_ranked = retrieve(bm25, va, item_ids, val_mask)
    print(f"[VAL] BM25 Recall@10 = {recall_at_k(val_ranked, [x['item_id'] for x in va]):.4f}")

    # --- Test submission ---
    test_mask = None
    if args.exclude_train:
        test_mask = np.zeros(len(item_ids), bool)
        test_mask[[id2idx[x["item_id"]] for x in train]] = True
    test_ranked = retrieve(bm25, test, item_ids, test_mask)
    name = "bm25_excl" if args.exclude_train else "bm25"
    path = write_submission([x["query_id"] for x in test], test_ranked, name=name)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
