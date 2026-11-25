"""Score fusion over cached candidates:
    final = z(CE) + lam * z(stage-1 hybrid) + beta * log(category match)
"""
import numpy as np

from retrieve import zscore


def fuse(s1, ce=None, cat=None, lam=1.0, beta=0.0):
    score = lam * zscore(s1)
    if ce is not None:
        score = score + zscore(ce)
    if cat is not None and beta:
        score = score + beta * np.log(cat + 1e-4)
    return score


def grid_search(idx, gold, s1, ce=None, cat=None, lams=(0.5, 1.0, 1.5, 2.0), betas=(0, 0.1, 0.2, 0.3, 0.5)):
    """Return (best_lam, best_beta, best_recall) on validation."""
    gold = np.asarray(gold)
    best = (None, None, -1)
    for lam in (lams if ce is not None else (1.0,)):
        for beta in (betas if cat is not None else (0,)):
            top = np.take_along_axis(idx, np.argsort(-fuse(s1, ce, cat, lam, beta), 1)[:, :10], 1)
            r = (top == gold[:, None]).any(1).mean()
            if r > best[2]:
                best = (lam, beta, r)
    return best
