"""v6 step 2: learned fusion with LightGBM LambdaRank (lecture: learning to rank).

Training data = re-ranking pools of held-out queries, labels = gold product.
  valA3 : 3-review query, held-out product has no known reviews        (simulates unseen test products)
  valB  : same 3-review query, held-out product has 2 known reviews    (simulates seen test products)
Evaluation = 5-fold cross-validation grouped by held-out instance.

Two shortcut guards:
 1. Split identification. A ranker trained on a mixture of "gold never has reviews" (A) and "gold has reviews"
    (B) queries learns opposite rules for the two; if it can tell the splits apart (e.g. 5-review vs 3-review
    queries change score scales) its CV score is inflated and the rule it applies to test is arbitrary.
    Both training splits therefore use identical 3-review queries, only per-query normalised features
    (z-scores / ranks) are used, and the split-identification accuracy is reported (should be ~0.5).
 2. Known-review count. In valB the held-out product has 2 known reviews while others have 5, so features that
    grow with the number of known reviews are excluded (no BM25 over known reviews) and the time/rating
    features of every product are computed from 2 known reviews.
The original valA (5-review queries, 5 known reviews, like test) is scored out-of-fold as a shift check.
"""
import argparse

import lightgbm as lgb
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score

from common import OUTPUT_DIR, SEED, load_data, set_seed, split_train_val, write_submission
from dedup import dual_softmax
from retrieve import zscore
from v4 import recall10
from v5 import bonus_z, meta_features, review_meta

FEATURES = ["z_bm25_meta", "z_dense_gcn", "has_reviews", "z_time", "rank_time", "rating",
            "z_ce_meta", "z_ce_rev", "rank_ce_meta", "rank_ce_rev", "stage1_rank", "n_has",
            "z_min_gap", "rank_min_gap", "near30", "near7"]


def days(x, sub=None):
    return np.array([r["timestamp"] / 8.64e7 for i, r in enumerate(x["reviews"]) if sub is None or i in sub])


def pair_time_features(idx, q_days, known_days):
    """Per candidate with known reviews: min pairwise log-gap, fraction of query reviews within 30 / 7 days
    of a known review. Known-review counts are equal within a split (2 in validation, 5 in test), and the
    features are used as per-query z-scores / ranks or fractions."""
    mg = np.full(idx.shape, np.nan, np.float32)
    n30 = np.full(idx.shape, np.nan, np.float32)
    n7 = np.full(idx.shape, np.nan, np.float32)
    for i, qd in enumerate(q_days):
        for j, c in enumerate(idx[i].tolist()):
            kd = known_days.get(c)
            if kd is None:
                continue
            g = np.abs(qd[:, None] - kd[None, :]).min(1)
            mg[i, j] = -np.log1p(g.min())
            n30[i, j] = (g <= 30).mean()
            n7[i, j] = (g <= 7).mean()
    return mg, n30, n7


def rank_in_row(x):
    """Rank (0 = best) among finite entries in each row, nan where x is nan."""
    r = np.argsort(np.argsort(-np.where(np.isfinite(x), x, -np.inf), 1), 1).astype(np.float32)
    return np.where(np.isfinite(x), r, np.nan)


def build(s, known_meta, qmeta, q_days, known_days):
    cand, feat = np.load(OUTPUT_DIR / f"{PREFIX}_{s}_cand.npy"), np.load(OUTPUT_DIR / f"{PREFIX}_{s}_feat.npy")
    o = np.load(OUTPUT_DIR / f"{PREFIX}_{s}_top.npy")
    idx = np.take_along_axis(cand, o, 1)
    f = np.take_along_axis(feat, o[:, :, None], 1)
    ce = np.load(OUTPUT_DIR / f"{PREFIX}_ce_{s}.npy")
    t, r = meta_features(idx, qmeta, known_meta)
    has = np.isin(idx, list(known_meta)).astype(np.float32)
    pos = np.broadcast_to(np.arange(idx.shape[1], dtype=np.float32), idx.shape)
    cols = [zscore(f[:, :, 0]), zscore(f[:, :, 2]), has, bonus_z(t), rank_in_row(t), r,
            zscore(ce[:, :, 0]), zscore(ce[:, :, 1]), rank_in_row(ce[:, :, 0]), rank_in_row(ce[:, :, 1]), pos,
            np.broadcast_to(has.sum(1, keepdims=True), idx.shape)]
    mg, n30, n7 = pair_time_features(idx, q_days, known_days)
    cols += [bonus_z(mg), rank_in_row(mg), n30, n7]
    if EXTRA_CE:  # extra cross-encoders (v8_extra_ce.py): z-score and rank of each
        ex = np.load(OUTPUT_DIR / f"{PREFIX}_ce_extra_{s}.npy")
        for c in range(ex.shape[-1]):
            cols += [zscore(ex[:, :, c]), rank_in_row(ex[:, :, c])]
    if LEX:  # per-review matching features (v8_lex.py)
        lx = np.load(OUTPUT_DIR / f"{PREFIX}_lex_{s}.npy")
        for c in range(lx.shape[-1] - 1):
            cols += [zscore(lx[:, :, c]), rank_in_row(lx[:, :, c])]
        cols += [lx[:, :, -1]]
    if REVCE:  # per-review cross-encoder max / mean (v8_revce.py)
        rc = np.load(OUTPUT_DIR / f"{PREFIX}_revce_{s}.npy")
        for c in range(rc.shape[-1]):
            cols += [zscore(rc[:, :, c]), rank_in_row(rc[:, :, c])]
    for t in MORE:  # further score files, e.g. big_meta_{p}_{s} (aws_bigce.py), {p}_ce_electra3_{s}
        mx = np.load(OUTPUT_DIR / (t.format(p=PREFIX, s=s) + ".npy"))
        mx = mx[:, :, None] if mx.ndim == 2 else mx
        for c in range(mx.shape[-1]):
            cols += [zscore(mx[:, :, c]), rank_in_row(mx[:, :, c])]
    return idx, np.stack(cols, -1).astype(np.float32)


PREFIX = "v6"
MORE = []
EXTRA_CE = False
LEX = False
REVCE = False
N_BAG = 1
LEX_NAMES = ["dense_max", "dense_mean", "bm25_max", "bm25_mean", "title_cov"]
EXTRA_NAMES = ["ce_meta_v6", "ce_rev_v6", "ce_electra"]

PARAMS = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[10], learning_rate=0.05, num_leaves=31,
              min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              lambdarank_truncation_level=20, verbose=-1, seed=SEED)


def fit(X, y, n_rounds):
    """Bag of LambdaRank models (one per seed); predict() averages their scores."""
    if MLP:
        return fit_mlp(X, y)
    n, k, d = X.shape
    keep = y.any(1)  # queries without the gold in the pool carry no ranking signal
    ds = lgb.Dataset(X[keep].reshape(-1, d), y[keep].reshape(-1), group=[k] * int(keep.sum()),
                     feature_name=FEATURES, free_raw_data=False)
    return [lgb.train(dict(PARAMS, seed=SEED + b), ds, num_boost_round=n_rounds) for b in range(N_BAG)]


def predict(ms, X):
    if not isinstance(ms, list):
        ms = [ms]
    if MLP:
        return predict_mlp(ms, X)
    return np.mean([m.predict(X.reshape(-1, X.shape[-1])) for m in ms], 0).reshape(X.shape[:2])


MLP = False
MLP_EPOCHS = 30


MLP_ARCH = "mlp"


def ListAttn(d, h=64):
    """Candidates of one query attend to each other (2 transformer layers, no positional encoding)."""
    import torch

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.ReLU())
            layer = torch.nn.TransformerEncoderLayer(h, 4, 2 * h, dropout=0.1, batch_first=True)
            self.enc = torch.nn.TransformerEncoder(layer, 2)
            self.out = torch.nn.Linear(h, 1)

        def forward(self, x):
            return self.out(self.enc(self.inp(x)))
    return Net()


def fit_mlp(X, y):
    """List-wise MLP ranker on the same features (alternative to LambdaRank, for ensembling).
    Features: nan -> 0 plus standardisation; loss: softmax cross-entropy over each query's pool (ListNet)."""
    import torch
    keep = y.any(1)
    X, y = np.nan_to_num(X[keep]), y[keep]
    mu, sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-6
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32, device=dev)
    yt = torch.tensor(y.argmax(1), device=dev)
    models = []
    for b in range(N_BAG):
        torch.manual_seed(SEED + b)
        net = (ListAttn(X.shape[-1]) if MLP_ARCH == "attn" else
               torch.nn.Sequential(torch.nn.Linear(X.shape[-1], 128), torch.nn.ReLU(), torch.nn.Dropout(0.2),
                                   torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, MLP_EPOCHS)
        for _ in range(MLP_EPOCHS):
            net.train()
            for i in torch.randperm(len(Xt), device=dev).split(128):
                loss = torch.nn.functional.cross_entropy(net(Xt[i]).squeeze(-1), yt[i])
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        models.append((net.eval().cpu(), mu, sd))
    return models


def predict_mlp(ms, X):
    import torch
    with torch.no_grad():
        return np.mean([net(torch.tensor((np.nan_to_num(X) - mu) / sd, dtype=torch.float32)).squeeze(-1).numpy()
                        for net, mu, sd in ms], 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=300)
    parser.add_argument("--leaves", type=int, default=31)
    parser.add_argument("--feature-fraction", type=float, default=0.8)
    parser.add_argument("--bag", type=int, default=1, help="number of seeds averaged")
    parser.add_argument("--cv-only", action="store_true")
    parser.add_argument("--mlp", type=int, default=0, help="train a list-wise MLP ranker for this many epochs instead")
    parser.add_argument("--pseudo-lists", default=None,
                        help="also train on confident test queries (pseudo-label json in outputs/), e.g. pseudo_ltr_p0.9")
    parser.add_argument("--pseudo-exclude", default="pseudo_v8",
                        help="pseudo-labels the re-rankers were trained on (their scores are inflated): not used")
    parser.add_argument("--arch", default="mlp", choices=["mlp", "attn"], help="mlp: per-candidate; attn: candidates attend to each other")
    parser.add_argument("--prefix", default="v6")
    parser.add_argument("--extra-ce", action="store_true")
    parser.add_argument("--lex", action="store_true")
    parser.add_argument("--revce", action="store_true")
    parser.add_argument("--more", default="", help="comma-separated score-file templates with {p} and {s}")
    parser.add_argument("--more-tag", default="m", help="tag of the --more feature set in output names")
    parser.add_argument("--name", default=None)
    parser.add_argument("--test-prefix", default=None, help="test features from the final (full-data) models")
    args = parser.parse_args()
    global PREFIX, EXTRA_CE, LEX, REVCE, N_BAG, MLP, MLP_EPOCHS, MLP_ARCH
    PREFIX = args.prefix
    PARAMS.update(num_leaves=args.leaves, feature_fraction=args.feature_fraction)
    N_BAG = args.bag
    if args.extra_ce:
        EXTRA_CE = True
        FEATURES.extend(f"{k}_{n}" for n in EXTRA_NAMES for k in ("z", "rank"))
    if args.lex:
        LEX = True
        FEATURES.extend([f"{k}_{n}" for n in LEX_NAMES for k in ("z", "rank")] + ["store_frac"])
    if args.revce:
        REVCE = True
        FEATURES.extend(f"{k}_revce_{n}" for n in ("max", "mean") for k in ("z", "rank"))
    if args.more:
        MORE.extend(args.more.split(","))
        for t in MORE:
            sample = np.load(OUTPUT_DIR / (t.format(p=PREFIX, s="valA") + ".npy"))
            for c in range(1 if sample.ndim == 2 else sample.shape[-1]):
                FEATURES.extend(f"{k}_{t.format(p='', s='').strip('_')}_{c}" for k in ("z", "rank"))
    if args.mlp:
        MLP, MLP_EPOCHS, MLP_ARCH = True, args.mlp, args.arch
    tag = ({"mlp": "N", "attn": "T"}[args.arch] if args.mlp else "") + ("P" if args.pseudo_lists else "") + ("x" if EXTRA_CE else "") + ("l" if LEX else "") + ("r" if REVCE else "") + (args.more_tag if MORE else "")
    set_seed()
    catalog, train, test = load_data()
    tr, va = split_train_val(train)
    ids = [c["item_id"] for c in catalog]
    id2idx = {x: i for i, x in enumerate(ids)}
    gold = np.array([id2idx[x["item_id"]] for x in va])

    m5 = {id2idx[x["item_id"]]: review_meta(x) for x in tr}
    m2 = {id2idx[x["item_id"]]: review_meta(x, [0, 1]) for x in tr}  # 2 known reviews for every product
    m2B = dict(m2)
    for x in va:
        m2B[id2idx[x["item_id"]]] = review_meta(x, [3, 4])
    q3 = [review_meta(x, [0, 1, 2]) for x in va]
    d5 = {id2idx[x["item_id"]]: days(x) for x in tr}
    d2 = {id2idx[x["item_id"]]: days(x, [0, 1]) for x in tr}
    d2B = dict(d2)
    for x in va:
        d2B[id2idx[x["item_id"]]] = days(x, [3, 4])
    qd3 = [days(x, [0, 1, 2]) for x in va]
    D = {"valA3": build("valA3", m2, q3, qd3, d2), "valB": build("valB", m2B, q3, qd3, d2B),
         "valA": build("valA", m5, [review_meta(x) for x in va], [days(x) for x in va], d5)}
    Y = {s: (D[s][0] == gold[:, None]).astype(np.float32) for s in D}

    qmean = lambda X: np.nan_to_num(np.nanmean(X, 1))
    acc = cross_val_score(LogisticRegression(max_iter=3000), np.r_[qmean(D["valA3"][1]), qmean(D["valB"][1])],
                          np.r_[np.zeros(len(va)), np.ones(len(va))], cv=5).mean()
    print(f"[CHECK] split-identification accuracy from query-level features: {acc:.3f} (0.5 = indistinguishable)")

    mT = {id2idx[x["item_id"]]: review_meta(x) for x in train}
    dT = {id2idx[x["item_id"]]: days(x) for x in train}
    test_built = None
    Xp, Yp = np.zeros((0,) + D["valB"][1].shape[1:], np.float32), np.zeros((0, D["valB"][1].shape[1]), np.float32)
    if args.pseudo_lists:  # confident test queries as extra training lists (5-review queries, like test)
        test_built = build("test", mT, [review_meta(x) for x in test], [days(x) for x in test], dT)
        lab = {d["query_id"]: id2idx[d["item_id"]] for d in json.load(open(OUTPUT_DIR / f"{args.pseudo_lists}.json", encoding="utf-8"))}
        excl = {d["query_id"] for d in json.load(open(OUTPUT_DIR / f"{args.pseudo_exclude}.json", encoding="utf-8"))}
        rows = [i for i, x in enumerate(test) if x["query_id"] in lab and x["query_id"] not in excl]
        Xp = test_built[1][rows]
        Yp = (test_built[0][rows] == np.array([lab[test[i]["query_id"]] for i in rows])[:, None]).astype(np.float32)
        print(f"[INFO] {len(rows)} pseudo-labelled test lists added to every training fold", flush=True)

    n = len(va)
    oof = {s: np.zeros(D[s][0].shape, np.float32) for s in D}
    for tri, tei in GroupKFold(5).split(np.arange(n), groups=np.arange(n)):
        m = fit(np.concatenate([D["valA3"][1][tri], D["valB"][1][tri], Xp]),
                np.concatenate([Y["valA3"][tri], Y["valB"][tri], Yp]), args.rounds)
        for s in D:
            oof[s][tei] = predict(m, D[s][1][tei])
    for s in D:
        np.save(OUTPUT_DIR / f"{PREFIX}{tag}_ltr_oof_{s}.npy", oof[s])
    r = {s: recall10(D[s][0], oof[s], gold) for s in D}
    print(f"[VAL] LambdaRank 5-fold CV: valA3={r['valA3']:.4f} valB={r['valB']:.4f} "
          f"mean={(r['valA3'] + r['valB']) / 2:.4f} | test-like valA (shift check)={r['valA']:.4f}", flush=True)
    for s in D:
        print(f"[VAL] {s} + dual softmax: {recall10(D[s][0], dual_softmax(D[s][0], zscore(oof[s]), 1.0, 2.0), gold):.4f}")
    if args.cv_only:
        return

    m = fit(np.concatenate([D["valA3"][1], D["valB"][1], Xp]), np.concatenate([Y["valA3"], Y["valB"], Yp]), args.rounds)
    if not MLP:
        imp = sorted(zip(m[0].feature_importance("gain"), FEATURES), reverse=True)
        print("[INFO] feature gain:", [(f, int(g)) for g, f in imp])
    if args.test_prefix:
        PREFIX = args.test_prefix
        test_built = None
    idx, Xt = test_built or build("test", mT, [review_meta(x) for x in test], [days(x) for x in test], dT)
    pt = predict(m, Xt)
    np.save(OUTPUT_DIR / f"{PREFIX}{tag}_ltr_test.npy", pt)
    sc = dual_softmax(idx, zscore(pt), 1.0, 2.0)
    top = np.take_along_axis(idx, np.argsort(-sc, 1)[:, :10], 1)
    print("Saved", write_submission([x["query_id"] for x in test], [[ids[j] for j in r] for r in top],
                                    name=args.name or f"{PREFIX}ltr_dual"))


if __name__ == "__main__":
    main()
