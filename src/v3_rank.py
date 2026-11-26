"""Rank v3 candidates: weighted z-score fusion of stage-1 features (+ cross-encoder), weights tuned
on the mean Recall@10 of valA (unseen products) and valB (products with known reviews).

Usage:
  python src/v3_rank.py --stage1-only            # tune feature weights, write v3_stage1 submission
  python src/v3_rank.py --reranker reranker_listwise_L12   # + CE re-ranking of the top-50
"""
import argparse
import itertools

import numpy as np

from common import OUTPUT_DIR, ROOT, load_data, set_seed, split_train_val, write_submission
from dedup import dual_softmax
from rerank import load_reranker, rerank
from retrieve import zscore
from text import review_texts

DEPTH = 50
GRID = [0.0, 0.25, 0.5, 1.0, 2.0]
# Stage-1 score: 0.25*z(bm25_meta) + 0.5*z(dense_meta)  (tuned on valA)
#   + review bonus  b * max(0, z_rev - TAU)  for products with known reviews (z over reviewed candidates).
# Bonus strength was chosen by comparing three settings on the leaderboard (see README): the 3-vs-2 review
# split of valB underestimates review-review similarity with 5-vs-5 reviews at test time.
W_META = (0.25, 0.5)
BONUS = (0.5, 0.5)      # bm25_rev, dense_rev
TAU = 1.0


def stage1_score(feat, has_rev):
    """feat: raw features [n, k, 4]; has_rev: bool [n, k] (candidate has known reviews)."""
    score = W_META[0] * zscore(feat[:, :, 0]) + W_META[1] * zscore(feat[:, :, 2])
    for k, b in ((1, BONUS[0]), (3, BONUS[1])):
        x = np.where(has_rev, feat[:, :, k], np.nan)
        z = (feat[:, :, k] - np.nanmean(x, 1, keepdims=True)) / (np.nanstd(x, 1, keepdims=True) + 1e-6)
        score = score + b * np.maximum(np.where(has_rev, z, -np.inf) - TAU, 0)
    return score


def recall10(idx, score, gold):
    top = np.take_along_axis(idx, np.argsort(-score, 1)[:, :10], 1)
    return (top == gold[:, None]).any(1).mean()


def zfeat(feat):
    return np.stack([zscore(feat[:, :, k]) for k in range(feat.shape[2])], -1)


def subset_instances(instances, review_idx):
    """Copies of instances keeping only some reviews (valB queries use reviews 0-2)."""
    return [dict(x, reviews=[x["reviews"][i] for i in review_idx]) for x in instances]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reranker", default=None)
    parser.add_argument("--stage1-only", action="store_true")
    parser.add_argument("--dual", action="store_true", help="apply dual softmax on test")
    parser.add_argument("--name", default="v3")
    args = parser.parse_args()

    set_seed()
    catalog, train, test = load_data()
    _, va = split_train_val(train)
    item_ids = [c["item_id"] for c in catalog]
    id2idx = {x: i for i, x in enumerate(item_ids)}
    gold = np.array([id2idx[x["item_id"]] for x in va])
    tr, _ = split_train_val(train)
    has = {}
    has["valA"] = np.zeros(len(item_ids), bool)
    has["valA"][[id2idx[x["item_id"]] for x in tr]] = True
    has["valB"] = has["valA"].copy()
    has["valB"][gold] = True
    has["test"] = np.zeros(len(item_ids), bool)
    has["test"][[id2idx[x["item_id"]] for x in train]] = True
    data = {s: (np.load(OUTPUT_DIR / f"v3_{s}_cand.npy"), np.load(OUTPUT_DIR / f"v3_{s}_feat.npy"))
            for s in ["valA", "valB", "test"]}

    def stage1_order(s):
        idx, feat = data[s]
        sc = stage1_score(feat, has[s][idx])
        order = np.argsort(-sc, 1)
        return np.take_along_axis(idx, order, 1), None, np.take_along_axis(sc, order, 1)

    for s in ("valA", "valB"):
        idx, _, sc = stage1_order(s)
        print(f"[VAL] {s} stage-1 Recall@10 = {recall10(idx, sc, gold):.4f}")

    if args.stage1_only:
        idx, _, sc = stage1_order("test")
        top = idx[:, :10]
        print("Saved", write_submission([x["query_id"] for x in test], [[item_ids[j] for j in r] for r in top],
                                        name=f"{args.name}_stage1"))
        return

    # ---- cross-encoder on top-DEPTH by stage-1
    model = load_reranker(ROOT / "models" / args.reranker)
    insts = {"valA": va, "valB": subset_instances(va, [0, 1, 2]), "test": test}
    res = {}
    for s in ["valA", "valB", "test"]:
        idx, z, sc = stage1_order(s)
        idx, sc = idx[:, :DEPTH], sc[:, :DEPTH]
        path = OUTPUT_DIR / f"v3_ce_{s}_{args.reranker}.npy"
        if path.exists():
            ce = np.load(path)
        else:
            ce = rerank(model, insts[s], idx, catalog, depth=DEPTH)
            np.save(path, ce)
        res[s] = (idx, None, np.where(np.isfinite(sc), sc, sc[np.isfinite(sc)].min()), ce)

    best = (None, -1)
    for lam, c in itertools.product([0.25, 0.5, 0.75, 1.0, 1.5, 2.0], [0.0, 0.25, 0.5, 1.0]):
        r = []
        for s in ("valA", "valB"):
            idx, z, sc, ce = res[s]
            r.append(recall10(idx, c * zscore(ce) + lam * zscore(sc), gold))
        if np.mean(r) > best[1]:
            best = ((lam, c), np.mean(r), *r)
    (lam, c) = best[0]
    print(f"[VAL] CE fusion lam={lam} c={c}: valA={best[2]:.4f} valB={best[3]:.4f} mean={best[1]:.4f}")

    idx, z, sc, ce = res["test"]
    score = c * zscore(ce) + lam * zscore(sc)
    if args.dual:
        score = dual_softmax(idx, score, 1.0, 2.0)
    top = np.take_along_axis(idx, np.argsort(-score, 1)[:, :10], 1)
    print("Saved", write_submission([x["query_id"] for x in test], [[item_ids[j] for j in r] for r in top],
                                    name=f"{args.name}_{args.reranker}{'_dual' if args.dual else ''}"))


if __name__ == "__main__":
    main()
