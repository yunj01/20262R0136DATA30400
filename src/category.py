"""Category signal via relations (lectures 12-15).

1. Item side: only gold items of training instances have a known category. We build a catalog
   item graph (k-NN over bi-encoder item embeddings + edges between items of the same store) and
   run label propagation to obtain a category distribution for every catalog item.
2. Query side: a linear classifier on bi-encoder review embeddings predicts the category distribution.
3. Match score: inner product of the two distributions, used to re-weight retrieval candidates.
"""
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from dense import DEVICE


def load_taxonomy(path):
    with open(path, encoding="utf-8") as f:
        paths = [line.strip() for line in f if line.strip()]
    return {p: i for i, p in enumerate(paths)}


def knn_graph(emb, k=10, chunk=4096):
    """Symmetric k-NN adjacency (cosine) as a sparse matrix, self-loops excluded."""
    x = F.normalize(torch.from_numpy(emb).to(DEVICE), dim=1)
    rows, cols = [], []
    for s in range(0, len(x), chunk):
        sim = x[s:s + chunk] @ x.T
        sim[torch.arange(sim.shape[0]), torch.arange(s, s + sim.shape[0])] = -1
        nn = sim.topk(k, dim=1).indices.cpu().numpy()
        rows.append(np.repeat(np.arange(s, s + len(nn)), k)); cols.append(nn.ravel())
    r, c = np.concatenate(rows), np.concatenate(cols)
    a = sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(len(x), len(x)))
    return ((a + a.T) > 0).astype(np.float32)


def store_graph(stores, max_group=200):
    """Connect items sharing the same store (skip empty and very large stores)."""
    groups = {}
    for i, s in enumerate(stores):
        if s:
            groups.setdefault(s.strip().lower(), []).append(i)
    r, c = [], []
    for members in groups.values():
        if 1 < len(members) <= max_group:
            m = np.array(members)
            r.append(np.repeat(m, len(m))); c.append(np.tile(m, len(m)))
    r, c = np.concatenate(r), np.concatenate(c)
    keep = r != c
    n = len(stores)
    return sp.csr_matrix((np.ones(keep.sum(), np.float32), (r[keep], c[keep])), shape=(n, n))


def label_propagation(adj, labels, n_classes, n_iter=10, alpha=0.8):
    """labels: int array with -1 for unknown. Returns row-normalized class distributions [n, C].
    Y <- alpha * D^-1 A Y + (1 - alpha) * Y0, with known labels clamped each iteration."""
    n = adj.shape[0]
    deg = np.asarray(adj.sum(1)).ravel()
    p = sp.diags(1.0 / np.maximum(deg, 1)) @ adj
    known = labels >= 0
    y0 = np.zeros((n, n_classes), np.float32)
    y0[np.where(known)[0], labels[known]] = 1.0
    y = y0.copy()
    for _ in range(n_iter):
        y = alpha * (p @ y) + (1 - alpha) * y0
        y[known] = y0[known]
    y = y + 1e-6
    return y / y.sum(1, keepdims=True)


def train_query_classifier(q_emb, labels, n_classes, epochs=30, lr=1e-3, seed=42):
    """Linear softmax classifier on fixed review embeddings (as in P2)."""
    torch.manual_seed(seed)
    x = torch.from_numpy(q_emb).to(DEVICE)
    y = torch.from_numpy(np.asarray(labels)).to(DEVICE)
    clf = torch.nn.Linear(x.shape[1], n_classes).to(DEVICE)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        perm = torch.randperm(len(x), device=DEVICE)
        for s in range(0, len(x), 256):
            b = perm[s:s + 256]
            loss = F.cross_entropy(clf(x[b]), y[b])
            opt.zero_grad(); loss.backward(); opt.step()
    return clf


@torch.no_grad()
def predict_proba(clf, q_emb):
    return F.softmax(clf(torch.from_numpy(q_emb).to(DEVICE)), dim=1).cpu().numpy()
