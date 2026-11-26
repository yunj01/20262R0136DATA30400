"""Final v3 ranking with the review-aware re-ranker.

stage-1 (metadata + review bonus, v3_rank.stage1_score) -> top-50 -> review-aware CE
final = c * z(CE) + lam * z(stage-1)  [+ dual softmax], (lam, c) tuned on mean(valA, valB).
"""
import argparse
import itertools

import numpy as np

import v3_rank as V
from common import OUTPUT_DIR, ROOT, load_data, set_seed, split_train_val, write_submission
from dedup import dual_softmax
from rerank import load_reranker
from rerank_rev import query_side, score
from retrieve import zscore
from text import review_texts

DEPTH = 50


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reranker", default="reranker_rev2_L12")
    parser.add_argument("--name", default="v3rev2")
    args = parser.parse_args()

    set_seed()
    catalog, train, test = load_data()
    tr, va = split_train_val(train)
    item_ids = [c["item_id"] for c in catalog]
    id2idx = {x: i for i, x in enumerate(item_ids)}
    gold = np.array([id2idx[x["item_id"]] for x in va])

    known_tr = {id2idx[x["item_id"]]: review_texts(x) for x in tr}
    known_b = dict(known_tr)
    for x in va:
        known_b[id2idx[x["item_id"]]] = review_texts(x)[3:]
    known_all = {id2idx[x["item_id"]]: review_texts(x) for x in train}
    setups = {
        "valA": (known_tr, [query_side(review_texts(x)) for x in va]),
        "valB": (known_b, [query_side(review_texts(x)[:3]) for x in va]),
        "test": (known_all, [query_side(review_texts(x)) for x in test]),
    }
    model = load_reranker(ROOT / "models" / args.reranker)

    res = {}
    for s, (known, queries) in setups.items():
        has = np.zeros(len(item_ids), bool)
        has[list(known)] = True
        cand, feat = np.load(OUTPUT_DIR / f"v3_{s}_cand.npy"), np.load(OUTPUT_DIR / f"v3_{s}_feat.npy")
        s1 = V.stage1_score(feat, has[cand])
        order = np.argsort(-s1, 1)[:, :DEPTH]
        idx, s1 = np.take_along_axis(cand, order, 1), np.take_along_axis(s1, order, 1)
        s1 = np.where(np.isfinite(s1), s1, s1[np.isfinite(s1)].min())
        path = OUTPUT_DIR / f"v3rev_ce_{s}_{args.reranker}.npy"
        ce = np.load(path) if path.exists() else score(model, queries, idx, catalog, known)
        np.save(path, ce)
        res[s] = (idx, s1, ce)
        if s != "test":
            print(f"[VAL] {s}: stage-1 {V.recall10(idx, s1, gold):.4f} | CE only {V.recall10(idx, ce, gold):.4f}")

    best = (None, -1)
    for lam, c in itertools.product([0.0, 0.25, 0.5, 0.75, 1.0, 1.5], [0.25, 0.5, 1.0]):
        r = [V.recall10(res[s][0], c * zscore(res[s][2]) + lam * zscore(res[s][1]), gold) for s in ("valA", "valB")]
        if np.mean(r) > best[1]:
            best = ((lam, c), np.mean(r), *r)
    lam, c = best[0]
    print(f"[VAL] fusion lam={lam} c={c}: valA={best[2]:.4f} valB={best[3]:.4f} mean={best[1]:.4f}")

    idx, s1, ce = res["test"]
    qids = [x["query_id"] for x in test]
    for dual in (False, True):
        sc = c * zscore(ce) + lam * zscore(s1)
        if dual:
            sc = dual_softmax(idx, sc, 1.0, 2.0)
        top = np.take_along_axis(idx, np.argsort(-sc, 1)[:, :10], 1)
        print("Saved", write_submission(qids, [[item_ids[j] for j in r] for r in top],
                                        name=f"{args.name}{'_dual' if dual else ''}"))


if __name__ == "__main__":
    main()
