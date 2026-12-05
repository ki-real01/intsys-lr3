"""Метрики поиска: Hit@k, Recall@k, RR@k (оцениваются на утверждениях SUPPORT и CONTRADICT)."""


def retrieval_metrics(retrieved, relevant, k):
    """retrieved — doc_id по рангу, relevant — множество релевантных doc_id."""
    if not relevant:
        raise ValueError("У утверждения нет релевантных документов: оно не входит в метрики поиска")
    top = list(retrieved[:k])
    found = set(top) & set(relevant)
    rank = next((i + 1 for i, d in enumerate(top) if d in relevant), None)
    return {"hit": 1.0 if found else 0.0, "recall": len(found) / len(relevant), "rr": 1.0 / rank if rank else 0.0}


def mean_metrics(per_claim):
    n = len(per_claim)
    if n == 0:
        raise ValueError("Нет утверждений для усреднения")
    return {"hit": sum(m["hit"] for m in per_claim) / n, "recall": sum(m["recall"] for m in per_claim) / n,
            "mrr": sum(m["rr"] for m in per_claim) / n, "n": n}
