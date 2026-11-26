"""Final ranking from cached stage-1 / re-ranker scores -> submissions/2022320317_final.csv

score = sum_r w_r * z(CE_r) + lam * z(stage-1 hybrid)       (re-ranker ensemble, top-50)
      + gamma * log softmax over instances (dual softmax, tau)  (products are not shared across instances)
"""
import argparse

import numpy as np

from common import OUTPUT_DIR, load_data, recall_at_k, set_seed, split_train_val, write_submission
from dedup import dual_softmax
from retrieve import zscore

DEPTH = 50
RERANKERS = {"reranker_listwise_L12": 0.5, "reranker_listwise_electra": 0.5}
LAM, TAU, GAMMA = 0.75, 2.0, 1.0      # tuned on the validation split


def final_scores(split, rerankers, exclude_mask=None):
    idx = np.load(OUTPUT_DIR / f"cand_{split}.npy")[:, :DEPTH]
    score = LAM * zscore(np.load(OUTPUT_DIR / f"cand_{split}_scores.npy")[:, :DEPTH])
    for name, w in rerankers.items():
        score = score + w * zscore(np.load(OUTPUT_DIR / f"ce_{split}_{name}_d{DEPTH}.npy"))
    if exclude_mask is not None:
        score = np.where(exclude_mask[idx], -1e9, score)
    return idx, dual_softmax(idx, score, GAMMA, TAU)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exclude-train", action="store_true",
                        help="drop products that are gold items of train_gold.json")
    parser.add_argument("--only", default=None, help="use a single re-ranker (name under models/)")
    args = parser.parse_args()
    rerankers = {args.only: 1.0} if args.only else RERANKERS

    set_seed()
    catalog, train, test = load_data()
    _, va = split_train_val(train)
    item_ids = [c["item_id"] for c in catalog]
    to_ids = lambda idx: [[item_ids[j] for j in row] for row in idx]

    idx, sc = final_scores("val", rerankers)
    top = np.take_along_axis(idx, np.argsort(-sc, 1)[:, :10], 1)
    print(f"[VAL] final Recall@10 = {recall_at_k(to_ids(top), [x['item_id'] for x in va]):.4f}")

    mask = None
    if args.exclude_train:
        id2idx = {x: i for i, x in enumerate(item_ids)}
        mask = np.zeros(len(item_ids), bool)
        mask[[id2idx[x["item_id"]] for x in train]] = True
    idx, sc = final_scores("test", rerankers, mask)
    top = np.take_along_axis(idx, np.argsort(-sc, 1)[:, :10], 1)
    print("Saved", write_submission([x["query_id"] for x in test], to_ids(top), name="final"))


if __name__ == "__main__":
    main()
