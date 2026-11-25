"""Self-training step: select confident test predictions as pseudo-labels.

Confidence = softmax over the fused top-`depth` scores (temperature 1). The threshold is chosen on
the validation split so that the top-1 precision of the selected instances is >= --precision.
"""
import argparse
import json

import numpy as np

from common import OUTPUT_DIR, load_data, set_seed, split_train_val
from fusion import fuse


def confidence(score):
    e = np.exp(score - score.max(1, keepdims=True))
    p = e / e.sum(1, keepdims=True)
    return p.max(1), score.argmax(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reranker", required=True)
    parser.add_argument("--lam", type=float, required=True)
    parser.add_argument("--depth", type=int, default=50)
    parser.add_argument("--precision", type=float, default=0.9)
    args = parser.parse_args()

    set_seed()
    catalog, train, test = load_data()
    _, va = split_train_val(train)
    item_ids = [c["item_id"] for c in catalog]
    d = args.depth

    def load(split):
        idx = np.load(OUTPUT_DIR / f"cand_{split}.npy")[:, :d]
        s1 = np.load(OUTPUT_DIR / f"cand_{split}_scores.npy")[:, :d]
        ce = np.load(OUTPUT_DIR / f"ce_{split}_{args.reranker}_d{d}.npy")
        return idx, fuse(s1, ce, lam=args.lam)

    idx, sc = load("val")
    conf, top1 = confidence(sc)
    correct = np.array([item_ids[idx[i, top1[i]]] == x["item_id"] for i, x in enumerate(va)])
    order = np.argsort(-conf)
    prec = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    ok = np.where(prec >= args.precision)[0]
    thr = conf[order][ok.max()] if len(ok) else 1.0
    sel = conf >= thr
    print(f"[VAL] threshold={thr:.3f}: coverage={sel.mean():.3f}, top-1 precision={correct[sel].mean():.3f}")

    idx, sc = load("test")
    conf, top1 = confidence(sc)
    pseudo = [{"query_id": x["query_id"], "item_id": item_ids[idx[i, top1[i]]]}
              for i, x in enumerate(test) if conf[i] >= thr]
    out = OUTPUT_DIR / "pseudo_test.json"
    json.dump(pseudo, open(out, "w", encoding="utf-8"))
    print(f"Selected {len(pseudo)} / {len(test)} test instances -> {out}")


if __name__ == "__main__":
    main()
