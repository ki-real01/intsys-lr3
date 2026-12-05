"""Плотный поиск ЛР2: кодировщик BAAI/bge-small-en-v1.5, матрица векторов корпуса, близость — скалярное произведение."""
import numpy as np


def rank_scores(scores, ids, top=20):
    """[(doc_id, оценка)] по убыванию оценки; при равенстве первым меньший doc_id."""
    keys = np.array([int(i) for i in ids])
    order = np.lexsort((keys, -scores))[:top]
    return [(ids[j], float(scores[j])) for j in order]


class Dense:
    def __init__(self, encoder, embeddings, doc_ids, query_prefix):
        self.encoder, self.emb, self.ids, self.prefix = encoder, embeddings, doc_ids, query_prefix

    def search(self, query, top=20):
        q = self.encoder.encode([self.prefix + query], normalize_embeddings=True, convert_to_numpy=True)[0]
        return rank_scores(self.emb @ q, self.ids, top)
