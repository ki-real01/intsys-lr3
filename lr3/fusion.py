"""Объединение выдач: Reciprocal Rank Fusion — складываются не оценки (шкалы разные), а позиции документов."""

C, DEPTH, TOP = 60, 20, 20


def rrf(lists, depth=DEPTH, c=C, top=TOP):
    """lists — {имя метода: [doc_id по убыванию оценки]}.

    Возвращает [{doc_id, score, ranks: {метод: ранг или None}, contrib: {метод: вклад 1/(c+ранг) или 0}}] по убыванию суммы;
    при равенстве первым меньший doc_id.
    """
    found = {}
    for name, ranked in lists.items():
        for rank, doc_id in enumerate(ranked[:depth], start=1):
            found.setdefault(doc_id, {})[name] = rank
    out = []
    for doc_id, ranks in found.items():
        contrib = {name: (1.0 / (c + ranks[name]) if name in ranks else 0.0) for name in lists}
        out.append({"doc_id": doc_id, "score": sum(contrib.values()), "ranks": {name: ranks.get(name) for name in lists}, "contrib": contrib})
    out.sort(key=lambda x: (-x["score"], int(x["doc_id"])))
    return out[:top]
