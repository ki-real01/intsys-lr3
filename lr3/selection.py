"""Правило выбора варианта (записано в configs/search.yaml и в hypothesis.md ДО опытов).

Из вариантов BM25, RRF и RRF + CE выбирается тот, у которого на dev наибольший MRR@3; при равенстве — наибольший
Recall@3, затем более простой (порядок простоты: bm25, rrf, rrf_ce).
"""
SIMPLICITY = ("bm25", "rrf", "rrf_ce")


def choose(metrics_at3):
    """metrics_at3 — {вариант: {"mrr":..., "recall":...}}; Dense в выборе не участвует."""
    missing = [v for v in SIMPLICITY if v not in metrics_at3]
    if missing:
        raise ValueError(f"Нет метрик вариантов: {missing}")
    return min(SIMPLICITY, key=lambda v: (-round(metrics_at3[v]["mrr"], 12), -round(metrics_at3[v]["recall"], 12), SIMPLICITY.index(v)))
