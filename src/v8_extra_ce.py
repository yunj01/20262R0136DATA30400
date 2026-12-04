"""v8: extra cross-encoder scores on the v7 re-ranking pool, used as additional LambdaRank features.

  ce_meta_v6  : metadata L12 re-ranker without self-training (pairs reused from the v6 cache)
  ce_rev_v6   : review-aware L12 re-ranker without self-training (pairs reused from the v6 cache)
  ce_electra  : metadata ELECTRA-base re-ranker (different architecture)
Output: outputs/{prefix}_ce_extra_{split}.npy  [n, DEPTH, 3]
"""
import argparse

import numpy as np

from common import OUTPUT_DIR, ROOT, load_data, set_seed, split_train_val
from rerank import QUERY_MAX_WORDS, load_reranker
from rerank_rev import cap_reviews, item_side, query_side
from text import item_text, query_text, review_texts
from v6 import PairCache

EXTRA = [("meta", "reranker_listwise_L12", "v6_pairs_meta"),
         ("rev", "reranker_rev2_L12", "v6_pairs_rev"),
         ("meta", "reranker_listwise_electra", "v8_pairs_electra")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="v7")
    parser.add_argument("--splits", default="valA,valB,valA3,test")
    parser.add_argument("--models", default=None,
                        help="kind:model:cache,... (default: the three v8 extras); output name from --out")
    parser.add_argument("--out", default="ce_extra")
    args = parser.parse_args()
    set_seed()
    catalog, train, test = load_data()
    tr, va = split_train_val(train)
    id2idx = {c["item_id"]: i for i, c in enumerate(catalog)}
    item_texts = [item_text(c) for c in catalog]
    revA = {id2idx[x["item_id"]]: review_texts(x) for x in tr}
    revB = dict(revA)
    for x in va:
        revB[id2idx[x["item_id"]]] = review_texts(x)[3:]
    revT = {id2idx[x["item_id"]]: review_texts(x) for x in train}
    splits = {"valA": (revA, va, None), "valB": (revB, va, [0, 1, 2]), "valA3": (revA, va, [0, 1, 2]),
              "test": (revT, test, None)}
    splits = {s: splits[s] for s in args.splits.split(",")}

    extra = [tuple(m.split(":")) for m in args.models.split(",")] if args.models else EXTRA
    out = {s: [] for s in splits}
    for kind, model_name, cache in extra:
        model = load_reranker(ROOT / "models" / model_name)
        for s, (rev, insts, sub) in splits.items():
            idx = np.take_along_axis(np.load(OUTPUT_DIR / f"{args.prefix}_{s}_cand.npy"),
                                     np.load(OUTPUT_DIR / f"{args.prefix}_{s}_top.npy"), 1)
            q = insts if sub is None else [dict(x, reviews=[x["reviews"][i] for i in sub]) for x in insts]
            pc = PairCache(OUTPUT_DIR / f"{cache}_{s}.npy")
            if kind == "meta":
                qt = [query_text(x, QUERY_MAX_WORDS) for x in q]
                sc = pc.fill(idx, lambda i, j: (qt[i], item_texts[j]), model)
            else:
                qs = [query_side(review_texts(x)) for x in q]
                sc = pc.fill(idx, lambda i, j: (qs[i], item_side(catalog[j], cap_reviews(rev.get(j)))), model)
            out[s].append(sc)
        del model
    for s in splits:
        np.save(OUTPUT_DIR / f"{args.prefix}_{args.out}_{s}.npy", np.stack(out[s], -1))
        print(f"saved {args.prefix}_{args.out}_{s}.npy", flush=True)


if __name__ == "__main__":
    main()
