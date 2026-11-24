"""Sparse-matrix BM25 retriever (fast enough for 50k items x 20k queries)."""
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

from text import tokenize


class BM25:
    def __init__(self, k1=1.2, b=0.75):
        self.k1, self.b = k1, b

    def fit(self, docs):
        self.vectorizer = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
        tf = self.vectorizer.fit_transform(docs).tocsr().astype(np.float32)   # [N, V] term counts
        n_docs = tf.shape[0]
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        self.idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)

        # BM25 term weight per (doc, term): idf * tf*(k1+1) / (tf + k1*(1-b+b*len/avglen))
        doc_len = np.asarray(tf.sum(axis=1)).ravel()
        norm = self.k1 * (1 - self.b + self.b * doc_len / doc_len.mean())
        rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
        data = tf.data * (self.k1 + 1) / (tf.data + norm[rows])
        self.doc_weights = sp.csr_matrix((data * self.idf[tf.indices], tf.indices, tf.indptr), shape=tf.shape)
        return self

    def query_matrix(self, queries, binary=True):
        """Query term vectors. binary=True counts each query term once (robust for long review queries)."""
        q = self.vectorizer.transform(queries).astype(np.float32)
        if binary:
            q.data[:] = 1.0
        return q

    def score(self, queries, binary=True):
        """Dense [n_queries, n_docs] BM25 score matrix."""
        return (self.query_matrix(queries, binary) @ self.doc_weights.T).toarray()


def topk_indices(scores, k, exclude_mask=None):
    """Row-wise top-k column indices (descending). exclude_mask: bool [n_docs] of items to drop."""
    if exclude_mask is not None:
        scores = np.where(exclude_mask[None, :], -np.inf, scores)
    idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, idx, axis=1), axis=1)
    return np.take_along_axis(idx, order, axis=1)
