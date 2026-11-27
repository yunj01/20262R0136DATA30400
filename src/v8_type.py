"""v8: query-level "is the product already known?" classifier + mixture ranking.

About half of the test products also appear in train_gold (seen) and half do not (unseen). Knowing the type
of a query would let the ranker drop the 20k training products for unseen-type queries (and vice versa):
with an oracle type, validation Recall@10 rises by ~8 points. We predict
    p = P(gold product is seen | query)
from per-query summaries of the LambdaRank pool (how strongly the best seen candidate matches in time,
review-aware CE and LTR score, compared with the best unseen candidate), and rank by the mixture
    P(item) = p * softmax_seen(s/T)(item)       for products with known reviews
            = (1-p) * softmax_unseen(s/T)(item)  otherwise.
Training: valA3 (label 0) vs valB (label 1), identical 3-review queries, 5-fold CV grouped by instance.
Checks: mean p on the 5-review valA (all unseen, test-like) and on test (estimated ~0.5 by BBSE).
"""
import argparse

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import v6_ltr as L
from common import OUTPUT_DIR, SEED, load_data, set_seed, split_train_val, write_submission
from dedup import dual_softmax
from v4 import recall10
from v5 import review_meta

QFEATS = ["ltr_max_seen", "ltr_max_unseen", "ltr_gap", "ltr_mass_seen", "top1_seen", "top10_seen",
          "z_time_max", "z_min_gap_max", "z_ce_rev_max_seen", "z_ce_rev_max_unseen", "z_ce_meta_gap", "n_has"]


def masked_max(x, m):
    return np.where(m, x, -np.inf).max(1)


def query_features(X, p):
    F = {n: X[:, :, L.FEATURES.index(n)] for n in L.FEATURES}
    h = F["has_reviews"] > 0
    e = np.exp(p - p.max(1, keepdims=True))
    e /= e.sum(1, keepdims=True)
    ms, mu = masked_max(p, h), masked_max(p, ~h)
    order = np.argsort(-p, 1)
    hs = np.take_along_axis(h, order, 1)
    cols = [ms, mu, ms - mu, (e * h).sum(1), hs[:, 0], hs[:, :10].mean(1),
            masked_max(F["z_time"], h), masked_max(F["z_min_gap"], h),
            masked_max(F["z_ce_rev"], h), masked_max(F["z_ce_rev"], ~h),
            masked_max(F["z_ce_meta"], h) - masked_max(F["z_ce_meta"], ~h), F["n_has"][:, 0]]
    Q = np.stack(cols, 1).astype(np.float32)
    Q[~np.isfinite(Q)] = -10
    return Q


def mixture(p_item, has, p_seen, T):
    s = p_item / T
    out = np.empty_like(s)
    for m, w in ((has, p_seen), (~has, 1 - p_seen)):
        x = np.where(m, s, -np.inf)
        lse = np.log(np.exp(x - x.max(1, keepdims=True)).sum(1)) + x.max(1)
        lse = np.where(np.isfinite(lse), lse, 0)
        out = np.where(m, x - lse[:, None] + np.log(np.clip(w, 1e-6, 1))[:, None], out)
    return out


CPARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=40, feature_fraction=0.8,
               bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=SEED)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="v7")
    args = parser.parse_args()
    set_seed()
    L.PREFIX = args.prefix
    catalog, train, test = load_data()
    tr, va = split_train_val(train)
    ids = [c["item_id"] for c in catalog]
    id2idx = {x: i for i, x in enumerate(ids)}
    gold = np.array([id2idx[x["item_id"]] for x in va])

    m5 = {id2idx[x["item_id"]]: review_meta(x) for x in tr}
    m2 = {id2idx[x["item_id"]]: review_meta(x, [0, 1]) for x in tr}
    m2B = dict(m2)
    d5 = {id2idx[x["item_id"]]: L.days(x) for x in tr}
    d2 = {id2idx[x["item_id"]]: L.days(x, [0, 1]) for x in tr}
    d2B = dict(d2)
    for x in va:
        m2B[id2idx[x["item_id"]]] = review_meta(x, [3, 4])
        d2B[id2idx[x["item_id"]]] = L.days(x, [3, 4])
    q3, qd3 = [review_meta(x, [0, 1, 2]) for x in va], [L.days(x, [0, 1, 2]) for x in va]
    mT = {id2idx[x["item_id"]]: review_meta(x) for x in train}
    dT = {id2idx[x["item_id"]]: L.days(x) for x in train}
    D = {"valA3": L.build("valA3", m2, q3, qd3, d2), "valB": L.build("valB", m2B, q3, qd3, d2B),
         "valA": L.build("valA", m5, [review_meta(x) for x in va], [L.days(x) for x in va], d5),
         "test": L.build("test", mT, [review_meta(x) for x in test], [L.days(x) for x in test], dT)}
    P = {s: np.load(OUTPUT_DIR / f"{args.prefix}_ltr_oof_{s}.npy") for s in ("valA3", "valB", "valA")}
    P["test"] = np.load(OUTPUT_DIR / f"{args.prefix}_ltr_test.npy")
    Q = {s: query_features(D[s][1], P[s]) for s in D}
    H = {s: D[s][1][:, :, L.FEATURES.index("has_reviews")] > 0 for s in D}

    n = len(va)
    ps = {s: np.zeros(n) for s in ("valA3", "valB", "valA")}
    for tri, tei in GroupKFold(5).split(np.arange(n), groups=np.arange(n)):
        X = np.concatenate([Q["valA3"][tri], Q["valB"][tri]])
        y = np.r_[np.zeros(len(tri)), np.ones(len(tri))]
        m = lgb.train(CPARAMS, lgb.Dataset(X, y, feature_name=QFEATS), num_boost_round=200)
        for s in ps:
            ps[s][tei] = m.predict(Q[s][tei])
    auc = roc_auc_score(np.r_[np.zeros(n), np.ones(n)], np.r_[ps["valA3"], ps["valB"]])
    print(f"[VAL] type classifier AUC (valA3 vs valB, CV) = {auc:.4f}; mean p: valA3={ps['valA3'].mean():.3f} "
          f"valB={ps['valB'].mean():.3f} valA(test-like, all unseen)={ps['valA'].mean():.3f}", flush=True)

    best = (None, -1)
    for T in (0.5, 1.0, 2.0, 4.0):
        r = {s: recall10(D[s][0], mixture(P[s], H[s], ps[s], T), gold) for s in ps}
        if (r["valA3"] + r["valB"]) / 2 > best[1]:
            best = (T, (r["valA3"] + r["valB"]) / 2, r)
        print(f"[VAL] T={T}: " + " ".join(f"{s}={v:.4f}" for s, v in r.items()), flush=True)
    base = {s: recall10(D[s][0], P[s], gold) for s in ps}
    print("[VAL] LTR alone: " + " ".join(f"{s}={v:.4f}" for s, v in base.items()))
    T = best[0]

    m = lgb.train(CPARAMS, lgb.Dataset(np.concatenate([Q["valA3"], Q["valB"]]), np.r_[np.zeros(n), np.ones(n)],
                                       feature_name=QFEATS), num_boost_round=200)
    pt = m.predict(Q["test"])
    print(f"[TEST] mean p(seen) = {pt.mean():.3f} (BBSE estimate of the seen share ~0.45-0.54)", flush=True)
    idx = D["test"][0]
    sc = mixture(P["test"], H["test"], pt, T)
    np.save(OUTPUT_DIR / f"{args.prefix}_mix_test.npy", sc)
    sc = dual_softmax(idx, sc, 1.0, 2.0)
    top = np.take_along_axis(idx, np.argsort(-sc, 1)[:, :10], 1)
    print("Saved", write_submission([x["query_id"] for x in test], [[ids[j] for j in r] for r in top],
                                    name=f"{args.prefix}mix_dual"))


if __name__ == "__main__":
    main()
