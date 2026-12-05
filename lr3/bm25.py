"""BM25 (вариант IDF из Lucene) по заголовку и аннотации; своя реализация, чтобы формула и токенизация были точно по заданию.

Оценка документа d для запроса q — сумма по РАЗЛИЧНЫМ словам запроса:
    IDF(t) * f(t,d) * (k1 + 1) / (f(t,d) + k1 * (1 - b + b * |d| / avgdl)),   IDF(t) = ln(1 + (N - df + 0,5) / (df + 0,5)).
Токены — последовательности латинских букв и цифр в нижнем регистре, без стемминга и стоп-слов.
"""
import math
import re
from collections import Counter

TOKEN = re.compile(r"[a-z0-9]+")
K1, B = 1.2, 0.75


def tokenize(text):
    return TOKEN.findall(text.lower())


class BM25:
    def __init__(self, docs, k1=K1, b=B):
        """docs — список пар (doc_id, текст)."""
        self.k1, self.b = k1, b
        self.ids = [d for d, _ in docs]
        self.tf = [Counter(tokenize(text)) for _, text in docs]
        self.length = [sum(c.values()) for c in self.tf]
        self.n = len(docs)
        self.avgdl = sum(self.length) / self.n
        self.postings = {}  # инвертированный индекс: слово -> номера документов
        for i, c in enumerate(self.tf):
            for term in c:
                self.postings.setdefault(term, []).append(i)

    def idf(self, term):
        df = len(self.postings.get(term, ()))
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def term_score(self, term, i):
        f = self.tf[i].get(term, 0)
        if f == 0:
            return 0.0
        norm = self.k1 * (1 - self.b + self.b * self.length[i] / self.avgdl)
        return self.idf(term) * f * (self.k1 + 1) / (f + norm)

    def search(self, query, top=20):
        """До top документов с положительной оценкой: [(doc_id, оценка)]; при равенстве первым меньший doc_id."""
        scores = {}
        for term in sorted(set(tokenize(query))):
            for i in self.postings.get(term, ()):
                scores[i] = scores.get(i, 0.0) + self.term_score(term, i)
        ranked = sorted(((self.ids[i], s) for i, s in scores.items() if s > 0), key=lambda x: (-x[1], int(x[0])))
        return ranked[:top]
