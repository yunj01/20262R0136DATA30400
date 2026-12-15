"""Competition strength between test instances on top of the round ensemble (ens_rounds.py).

Validation has 2,000 queries, test ~20,000: a product is retrieved by ~10x more competing queries at test time,
so dual-softmax parameters tuned on validation can be too weak. This script reports, for a grid of (gamma, tau),
the validation Recall@10 and how many test top-1 / top-10 lists change, and can write a submission.
Usage: [ENS_TAGS=xlE3,xlE3] python ens_compete.py [gamma tau]   (gamma = sinkhorn: Sinkhorn normalisation with temperature tau)
"""
import os
import sys
import numpy as np
import ens_rounds as E
from common import write_submission
from dedup import dual_softmax, sinkhorn
from v4 import recall10

E.TEST_B = "v8"
E.TAG_A, E.TAG_B = os.environ.get("ENS_TAGS", "xl,xl").split(",")  # LambdaRank tags of rounds 2 / 3
W = float(os.environ.get("ENS_W", "0.5"))  # weight of round 3 (v8) in the round average
SUFFIX = ("" if E.TAG_A == E.TAG_B == "xl" else f"_{E.TAG_A}_{E.TAG_B}") + ("" if W == 0.5 else f"_w{W:g}")
VAL = {s: E.merge(s, W) for s in ("valA3", "valB", "valA")}
It, St = E.merge("test", W, False)
base = np.take_along_axis(It, np.argsort(-dual_softmax(It, St, 1.0, 2.0), 1)[:, :10], 1)


def top10(I, S, g, t):
    sc = dual_softmax(I, S, g, t) if g > 0 else S
    return np.take_along_axis(I, np.argsort(-sc, 1)[:, :10], 1)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        t = float(sys.argv[2])
        if sys.argv[1] == "sinkhorn":
            g = "sk"
            top = np.take_along_axis(It, np.argsort(-sinkhorn(It, St, t, 10), 1)[:, :10], 1)
        else:
            g = float(sys.argv[1])
            top = top10(It, St, g, t)
        print("Saved", write_submission([x["query_id"] for x in E.test], [[E.ids[j] for j in r] for r in top],
                                        name=os.environ.get("ENS_NAME") or f"v13ens_g{g}_t{t:g}{SUFFIX}"))
    else:
        for g, t in [(0, 1), (1, 2), (1, 1), (2, 2), (1, 0.5), (2, 1), (3, 2), (0.5, 2)]:
            r = {s: recall10(I, dual_softmax(I, S, g, t) if g > 0 else S, E.gold) for s, (I, S) in VAL.items()}
            top = top10(It, St, g, t)
            u1 = len(set(top[:, 0].tolist())) / len(top)
            print(f"g={g} t={t}: " + " ".join(f"{s}={v:.4f}" for s, v in r.items()),
                  f"| test top1 changed {np.mean(top[:, 0] != base[:, 0]):.3f}, top1 unique {u1:.3f}", flush=True)
