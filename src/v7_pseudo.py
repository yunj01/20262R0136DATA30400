"""Self-training: confident LambdaRank test predictions -> pseudo-labels (round 2: v6, round 3: v8).

Confidence = top-1 softmax probability of the LambdaRank scores over the re-ranking pool. The threshold is
chosen on the out-of-fold validation scores (valA + valB) so that top-1 precision >= --precision.
Pseudo-labels pointing at a validation product are dropped so that validation stays clean.
Also writes hard-negative pools (the v6 candidates without the pseudo gold) for re-ranker training.
"""
import argparse
import json

import numpy as np

from common import OUTPUT_DIR, load_data, set_seed, split_train_val


def conf_top1(score):
    e = np.exp(score - score.max(1, keepdims=True))
    return (e / e.sum(1, keepdims=True)).max(1), score.argmax(1)


def pool(s, src):
    return np.take_along_axis(np.load(OUTPUT_DIR / f"{src}_{s}_cand.npy"), np.load(OUTPUT_DIR / f"{src}_{s}_top.npy"), 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision", type=float, default=0.9)
    parser.add_argument("--src", default="v6", help="prefix of the re-ranking pool")
    parser.add_argument("--ltr", default="v6", help="prefix of the LambdaRank scores")
    parser.add_argument("--out", default="pseudo_v6")
    args = parser.parse_args()
    set_seed()
    catalog, train, test = load_data()
    _, va = split_train_val(train)
    ids = [c["item_id"] for c in catalog]
    id2idx = {x: i for i, x in enumerate(ids)}
    gold = np.array([id2idx[x["item_id"]] for x in va])

    conf, ok = [], []
    for s in ("valA", "valB"):
        idx = pool(s, args.src)
        c, t = conf_top1(np.load(OUTPUT_DIR / f"{args.ltr}_ltr_oof_{s}.npy"))
        conf.append(c)
        ok.append(idx[np.arange(len(idx)), t] == gold)
    conf, ok = np.concatenate(conf), np.concatenate(ok)
    order = np.argsort(-conf)
    prec = np.cumsum(ok[order]) / np.arange(1, len(order) + 1)
    thr = conf[order][np.where(prec >= args.precision)[0].max()]
    sel = conf >= thr
    print(f"[VAL] threshold={thr:.3f}: coverage={sel.mean():.3f} top-1 precision={ok[sel].mean():.3f}")

    idx = pool("test", args.src)
    c, t = conf_top1(np.load(OUTPUT_DIR / f"{args.ltr}_ltr_test.npy"))
    va_items = set(gold.tolist())
    pseudo, negs = [], []
    for i, x in enumerate(test):
        g = int(idx[i, t[i]])
        if c[i] >= thr and g not in va_items:
            pseudo.append({"query_id": x["query_id"], "item_id": ids[g]})
            negs.append([j for j in idx[i].tolist() if j != g][:30])
    json.dump(pseudo, open(OUTPUT_DIR / f"{args.out}.json", "w", encoding="utf-8"))
    np.save(OUTPUT_DIR / f"{args.out}_cand.npy", np.array(negs))
    seen = {x["item_id"] for x in train}
    print(f"Selected {len(pseudo)} / {len(test)} test instances "
          f"({np.mean([p['item_id'] in seen for p in pseudo]):.2f} point at training products)")


if __name__ == "__main__":
    main()
