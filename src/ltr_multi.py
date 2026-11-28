"""Multi-config LambdaRank ensemble over both self-training rounds.

For each re-ranking pool (v7 = round 2, v8 = round 3) several LightGBM rankers that differ in tree size,
objective and seed are trained (5-fold CV on valA3 + valB, then on all of it for test). Each member's scores
are z-scored per query and averaged with equal weights over the union of the pools, then dual softmax.
Output: outputs/multi_{prefix}_{cfg}_{split}.npy, submissions/<id>_v10multi_dual.csv
"""
import argparse

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import GroupKFold

import v6_ltr as L
from common import OUTPUT_DIR, SEED, load_data, set_seed, split_train_val, write_submission
from dedup import dual_softmax
from retrieve import zscore
from v4 import recall10
from v5 import review_meta

CONFIGS = {
    "lv15": dict(num_leaves=15, feature_fraction=0.5),
    "lv7": dict(num_leaves=7, feature_fraction=0.5),
    "lv31": dict(num_leaves=31, feature_fraction=0.5, min_data_in_leaf=100),
    "xendcg": dict(objective="rank_xendcg", num_leaves=15, feature_fraction=0.5),
    "binary": dict(objective="binary", metric="auc", num_leaves=15, feature_fraction=0.5, scale_pos_weight=5.0),
}
ROUNDS = {"lv15": 250, "lv7": 400, "lv31": 200, "xendcg": 250, "binary": 300}
N_SEEDS = 5
VAL = ("valA3", "valB", "valA")
SPLITS = VAL + ("test",)


def train(params, rounds, X, y):
    n, k, d = X.shape
    keep = y.any(1)
    ds = lgb.Dataset(X[keep].reshape(-1, d), y[keep].reshape(-1), group=[k] * int(keep.sum()), free_raw_data=False)
    return [lgb.train(dict(params, seed=SEED + b), ds, num_boost_round=rounds) for b in range(N_SEEDS)]


def features(prefix, train_, test, tr, va, id2idx):
    L.PREFIX = prefix
    m2 = {id2idx[x["item_id"]]: review_meta(x, [0, 1]) for x in tr}
    d2 = {id2idx[x["item_id"]]: L.days(x, [0, 1]) for x in tr}
    m2B, d2B = dict(m2), dict(d2)
    for x in va:
        m2B[id2idx[x["item_id"]]] = review_meta(x, [3, 4])
        d2B[id2idx[x["item_id"]]] = L.days(x, [3, 4])
    q3, qd3 = [review_meta(x, [0, 1, 2]) for x in va], [L.days(x, [0, 1, 2]) for x in va]
    m5 = {id2idx[x["item_id"]]: review_meta(x) for x in tr}
    d5 = {id2idx[x["item_id"]]: L.days(x) for x in tr}
    mT = {id2idx[x["item_id"]]: review_meta(x) for x in train_}
    dT = {id2idx[x["item_id"]]: L.days(x) for x in train_}
    return {"valA3": L.build("valA3", m2, q3, qd3, d2), "valB": L.build("valB", m2B, q3, qd3, d2B),
            "valA": L.build("valA", m5, [review_meta(x) for x in va], [L.days(x) for x in va], d5),
            "test": L.build("test", mT, [review_meta(x) for x in test], [L.days(x) for x in test], dT)}


def union(pools, scores, K=60):
    """Average z-scores over the union of candidate pools; a candidate missing from a pool gets that
    member's row minimum."""
    n = len(pools[0])
    I, S = np.zeros((n, K), np.int64), np.full((n, K), -1e9, np.float32)
    zs = [zscore(s) for s in scores]
    for i in range(n):
        maps = [dict(zip(p[i].tolist(), z[i].tolist())) for p, z in zip(pools, zs)]
        mins = [float(z[i].min()) for z in zs]
        cands = set().union(*maps)
        top = sorted(((c, sum(m.get(c, lo) for m, lo in zip(maps, mins)) / len(maps)) for c in cands),
                     key=lambda t: -t[1])[:K]
        I[i, :len(top)] = [t[0] for t in top]
        S[i, :len(top)] = [t[1] for t in top]
    return I, S


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefixes", default="v7,v8")
    parser.add_argument("--configs", default=",".join(CONFIGS))
    parser.add_argument("--reuse", action="store_true", help="load saved member scores instead of training")
    parser.add_argument("--submit", default="all", help="ensemble used for the submission: lv15|rankers|all")
    args = parser.parse_args()
    set_seed()
    L.EXTRA_CE = L.LEX = True
    L.FEATURES.extend(f"{k}_{n}" for n in L.EXTRA_NAMES for k in ("z", "rank"))
    L.FEATURES.extend([f"{k}_{n}" for n in L.LEX_NAMES for k in ("z", "rank")] + ["store_frac"])
    catalog, train_, test = load_data()
    tr, va = split_train_val(train_)
    ids = [c["item_id"] for c in catalog]
    id2idx = {x: i for i, x in enumerate(ids)}
    gold = np.array([id2idx[x["item_id"]] for x in va])
    n = len(va)
    folds = list(GroupKFold(5).split(np.arange(n), groups=np.arange(n)))
    members, pools = {}, {}
    for prefix in args.prefixes.split(","):
        D = features(prefix, train_, test, tr, va, id2idx)
        pools[prefix] = {s: D[s][0] for s in SPLITS}
        Y = {s: (D[s][0] == gold[:, None]).astype(np.float32) for s in ("valA3", "valB")}
        for cfg in args.configs.split(","):
            path = lambda s: OUTPUT_DIR / f"multi_{prefix}_{cfg}_{s}.npy"
            if args.reuse and all(path(s).exists() for s in SPLITS):
                members[(prefix, cfg)] = {s: np.load(path(s)) for s in SPLITS}
            else:
                params = dict(L.PARAMS, **CONFIGS[cfg])
                if params["objective"] == "binary":
                    params.pop("ndcg_eval_at", None)
                    params.pop("lambdarank_truncation_level", None)
                sc = {s: np.zeros(D[s][0].shape, np.float32) for s in VAL}
                for tri, tei in folds:
                    ms = train(params, ROUNDS[cfg], np.concatenate([D["valA3"][1][tri], D["valB"][1][tri]]),
                               np.concatenate([Y["valA3"][tri], Y["valB"][tri]]))
                    for s in VAL:
                        sc[s][tei] = L.predict(ms, D[s][1][tei])
                ms = train(params, ROUNDS[cfg], np.concatenate([D["valA3"][1], D["valB"][1]]),
                           np.concatenate([Y["valA3"], Y["valB"]]))
                sc["test"] = L.predict(ms, D["test"][1])
                for s in SPLITS:
                    np.save(path(s), sc[s])
                members[(prefix, cfg)] = sc
            r = {s: recall10(D[s][0], members[(prefix, cfg)][s], gold) for s in VAL}
            print(f"[VAL] {prefix}/{cfg}: " + " ".join(f"{s}={v:.4f}" for s, v in r.items())
                  + f" mean={(r['valA3'] + r['valB']) / 2:.4f}", flush=True)

    keys = sorted(members)
    groups = {"lv15": [k for k in keys if k[1] == "lv15"],
              "rankers": [k for k in keys if k[1] != "binary"], "all": keys}
    for name, ks in groups.items():
        r = {}
        for s in VAL:
            I, S = union([pools[p][s] for p, _ in ks], [members[k][s] for k in ks])
            r[s] = recall10(I, S, gold)
            if s == "valA":
                r["valA_dual"] = recall10(I, dual_softmax(I, S, 1.0, 2.0), gold)
        print(f"[VAL] ENS {name} ({len(ks)} members): " + " ".join(f"{s}={v:.4f}" for s, v in r.items())
              + f" mean={(r['valA3'] + r['valB']) / 2:.4f}", flush=True)
    ks = groups[args.submit]
    I, S = union([pools[p]["test"] for p, _ in ks], [members[k]["test"] for k in ks])
    sc = dual_softmax(I, S, 1.0, 2.0)
    top = np.take_along_axis(I, np.argsort(-sc, 1)[:, :10], 1)
    print("Saved", write_submission([x["query_id"] for x in test], [[ids[j] for j in r] for r in top],
                                    name=f"v10{args.submit}_dual"))


if __name__ == "__main__":
    main()
