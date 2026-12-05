"""Разбор и проверка ответа модели.

Схема response_format гарантирует только синтаксис. Смысл проверяется здесь: метка из трёх, для SUPPORT и CONTRADICT
названы переданный документ и его переданные предложения, для NOINFO — null и пустой список. Любое нарушение — статус
не ok, и такой ответ считается неверным (в знаменателе остаётся).
"""
import json

LABELS = ("SUPPORT", "CONTRADICT", "NOINFO")
FIELDS = {"label", "doc_id", "sentences"}


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def parse_answer(raw, passed=None):
    """(разобранный объект или None, статус).

    passed — {doc_id: множество переданных номеров предложений}; None — режим без документов (ссылки не проверяются).
    Статусы: ok, invalid_json, bad_schema (не объект, лишнее или недостающее поле, неверный тип), unknown_label, bad_reference.
    """
    try:
        obj = json.loads(raw)
    except (TypeError, ValueError):
        return None, "invalid_json"
    if not isinstance(obj, dict) or set(obj) != FIELDS:
        return None, "bad_schema"
    label, doc_id, sentences = obj["label"], obj["doc_id"], obj["sentences"]
    if label not in LABELS:
        return None, "unknown_label"
    if not (doc_id is None or isinstance(doc_id, str)) or not isinstance(sentences, list) or not all(_is_int(s) for s in sentences):
        return None, "bad_schema"
    if passed is None:
        return obj, "ok"
    if label == "NOINFO":
        return (obj, "ok") if doc_id is None and sentences == [] else (None, "bad_reference")
    if doc_id not in passed or not sentences or not set(sentences) <= set(passed[doc_id]):
        return None, "bad_reference"
    return obj, "ok"
