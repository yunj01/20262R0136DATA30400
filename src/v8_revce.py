"""v8: per-review cross-encoder scores on the v7 re-ranking pool.

Each review is scored against the product metadata on its own (metadata re-ranker, self-trained round 2),
then aggregated over the query's reviews (max, mean). Validation splits share one cache keyed by
(instance, review index, product): valA3 / valB use reviews 0-2 of the same held-out instances as valA.
Output: outputs/{prefix}_revce_{split}.npy  [n, DEPTH, 2]
"""
import argparse

import numpy as np

from common import OUTPUT_DIR, ROOT, load_data, set_seed, split_train_val
from rerank import load_reranker
from text import item_text, review_texts

MAX_WORDS = 120


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="v7")
    parser.add_argument("--model", default="reranker_listwise_L12_st2")
    args = parser.parse_args()
    set_seed()
    catalog, train, test = load_data()
    _, va = split_train_val(train)
    item_texts = [item_text(c) for c in catalog]
    model = load_reranker(ROOT / "models" / args.model)
    cut = lambda t: " ".join(t.split()[:MAX_WORDS])

    for group, splits in (("val", {"valA": None, "valB": [0, 1, 2], "valA3": [0, 1, 2]}), ("test", {"test": None})):
        insts = va if group == "val" else test
        revs = [[cut(r) for r in review_texts(x)] for x in insts]
        idx = {s: np.take_along_axis(np.load(OUTPUT_DIR / f"{args.prefix}_{s}_cand.npy"),
                                     np.load(OUTPUT_DIR / f"{args.prefix}_{s}_top.npy"), 1) for s in splits}
        keys = set()
        for s, sub in splits.items():
            for i, row in enumerate(idx[s].tolist()):
                for k in (range(len(revs[i])) if sub is None else sub):
                    keys.update((i, k, j) for j in row)
        keys = sorted(keys)
        print(f"{group}: {len(keys)} pairs", flush=True)
        sc = model.predict([(revs[i][k], item_texts[j]) for i, k, j in keys], batch_size=256,
                           show_progress_bar=True, convert_to_numpy=True)
        d = dict(zip(keys, map(float, sc)))
        for s, sub in splits.items():
            out = np.zeros(idx[s].shape + (2,), np.float32)
            for i, row in enumerate(idx[s].tolist()):
                ks = range(len(revs[i])) if sub is None else sub
                m = np.array([[d[(i, k, j)] for j in row] for k in ks])
                out[i, :, 0], out[i, :, 1] = m.max(0), m.mean(0)
            np.save(OUTPUT_DIR / f"{args.prefix}_revce_{s}.npy", out)
            print(f"saved {args.prefix}_revce_{s}.npy", flush=True)


if __name__ == "__main__":
    main()
