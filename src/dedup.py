"""Transductive competition between test instances ("dual softmax").

Each instance has exactly one product and products are not shared between instances, so a
product that strongly matches another instance is less likely to be the answer here.
For the sparse score matrix F[query, candidate item]:
    final = F + gamma * log softmax_over_queries(F / tau)   (per item, over the queries that retrieved it)
"""
import numpy as np


def dual_softmax(idx, score, gamma=1.0, tau=1.0):
    n, k = idx.shape
    items = idx.ravel()
    s = (score / tau).ravel().astype(np.float64)
    # log-sum-exp per item over all (query, item) occurrences
    order = np.argsort(items, kind="stable")
    it_sorted, s_sorted = items[order], s[order]
    starts = np.r_[0, np.flatnonzero(np.diff(it_sorted)) + 1]
    mx = np.maximum.reduceat(s_sorted, starts)
    grp = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(s_sorted)]))
    lse = mx[grp] + np.log(np.add.reduceat(np.exp(s_sorted - mx[grp]), starts)[grp])
    col_logp = np.empty_like(s)
    col_logp[order] = s_sorted - lse
    return score + gamma * col_logp.reshape(n, k).astype(np.float32)
