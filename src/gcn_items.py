"""GCN-style product representations (lectures 13 & 15: aggregate neighbour information, PinSage).

Graph: product nodes (catalog) + review-group nodes (training instances, linked to their product),
product-product edges from k-NN over metadata embeddings and shared stores.
One propagation step without learned weights (bi-encoder embeddings as node features):
    h_item = norm( e_meta + a * mean(e_reviews linked to the item) + b * mean_{nbr}(e_meta[nbr]) )
Review groups are encoded with the query side of the bi-encoder, i.e. in the space that the
bi-encoder was trained to align with products.
"""
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from category import knn_graph, store_graph
from dense import DEVICE


def neighbour_mean(meta_emb, stores, k=10):
    adj = knn_graph(meta_emb, k=k) + store_graph(stores)
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(1)).ravel()
    p = sp.diags(1.0 / np.maximum(deg, 1)) @ adj
    return np.asarray(p @ meta_emb, dtype=np.float32), deg > 0


def aggregate(meta_emb, review_emb, has_review, nbr_emb, a=1.0, b=0.0):
    """meta_emb [N,d]; review_emb [N,d] (rows valid where has_review); nbr_emb [N,d]."""
    h = meta_emb + a * np.where(has_review[:, None], review_emb, 0) + b * nbr_emb
    return F.normalize(torch.from_numpy(h), dim=1).numpy()
