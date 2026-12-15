"""One-product-one-query constraint, hard version, on top of the round ensemble + dual softmax.
Queries are visited in order of top-1 confidence (margin between rank-1 and rank-2 score); a confident query
'claims' its top-1 product, and the claimed product is pushed down by DELTA in every other query's list.
Usage: ENS_TAGS=xlMIXN,xlMIXN ENS_W=0.7 python hard_excl.py [tau thr delta NAME]
"""
import os, sys
import numpy as np
import ens_rounds as E
from common import write_submission
from dedup import dual_softmax
from v4 import recall10

E.TEST_B = "v8"
E.TAG_A, E.TAG_B = os.environ.get("ENS_TAGS", "xl,xl").split(",")
W = float(os.environ.get("ENS_W", "0.7"))


def claim(I, S, thr, delta):
    S = S.copy()
    o = np.argsort(-S, 1)
    t1 = np.take_along_axis(I, o[:, :1], 1)[:, 0]
    s1, s2 = np.take_along_axis(S, o[:, :2], 1).T
    marg = s1 - s2
    owner = {}
    for q in np.argsort(-marg):
        if marg[q] < thr:
            break
        owner.setdefault(int(t1[q]), int(q))
    if not owner:
        return S
    items = I.ravel()
    own = np.array([owner.get(int(x), -1) for x in items]).reshape(I.shape)
    qi = np.arange(len(I))[:, None]
    S[(own >= 0) & (own != qi)] -= delta
    return S


if __name__ == "__main__":
    VAL = {s: E.merge(s, W) for s in ("valA3", "valB", "valA")}
    It, St = E.merge("test", W, False)
    if len(sys.argv) > 4:
        tau, thr, delta = map(float, sys.argv[1:4])
        sc = claim(It, dual_softmax(It, St, 1, tau), thr, delta)
        top = np.take_along_axis(It, np.argsort(-sc, 1)[:, :10], 1)
        print("Saved", write_submission([x["query_id"] for x in E.test], [[E.ids[j] for j in r] for r in top], name=sys.argv[4]))
        sys.exit()
    for s, (I, S) in VAL.items():
        g = np.array([E.gold[i] if not isinstance(E.gold[i], (list, tuple)) else E.gold[i][0] for i in range(len(I))]) if False else None
    tau = 0.6
    base_t = np.take_along_axis(It, np.argsort(-dual_softmax(It, St, 1, tau), 1)[:, :10], 1)
    for thr in (99, 3, 2, 1.5, 1, 0.5, 0.25, 0.0):
        for delta in (0.5, 1, 3, 100):
            r = {s: recall10(I, claim(I, dual_softmax(I, S, 1, tau), thr, delta), E.gold) for s, (I, S) in VAL.items()}
            sc = claim(It, dual_softmax(It, St, 1, tau), thr, delta)
            top = np.take_along_axis(It, np.argsort(-sc, 1)[:, :10], 1)
            ch = np.mean([len(set(a) ^ set(b)) > 0 for a, b in zip(top, base_t)])
            print(f"thr={thr} d={delta}: " + " ".join(f"{s}={v:.4f}" for s, v in r.items()), f"| test top10 changed {ch:.3f}", flush=True)
            if thr == 99:
                break
