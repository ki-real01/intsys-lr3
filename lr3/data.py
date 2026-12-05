"""Набор SciFact: чтение, метки утверждений, разбиение dev / holdout.

Эталон (evidence, метки) читает только модуль оценки (lr2/evaluate.py) и режим oracle;
поиск, сборка контекста и вызов модели получают только PublicClaim (id и текст утверждения).
"""
import hashlib
import json
from collections import namedtuple
from pathlib import Path

LABELS = ("SUPPORT", "CONTRADICT", "NOINFO")
PublicClaim = namedtuple("PublicClaim", ["id", "text"])


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def load_corpus(path):
    """Корпус: список {doc_id (строка), title, abstract (список предложений)}."""
    docs = []
    for d in read_jsonl(path):
        docs.append({"doc_id": str(d["doc_id"]), "title": d["title"], "abstract": list(d["abstract"])})
    return docs


def claim_label(claim):
    """Метка по правилу курса: пустой evidence — NOINFO; иначе общая метка обоснований; None — исключить."""
    if not claim["evidence"]:
        return "NOINFO"
    labels = {r["label"] for rs in claim["evidence"].values() for r in rs}
    return labels.pop() if len(labels) == 1 else None


def split_dev(claims, per_class=30):
    """В каждом классе утверждения упорядочены по SHA-256 строки scifact:<id>, первые per_class — в dev."""
    by_class = {}
    for c in claims:
        by_class.setdefault(claim_label(c), []).append(c["id"])
    dev, holdout = [], []
    for label in LABELS:
        ids = sorted(by_class[label], key=lambda i: hashlib.sha256(f"scifact:{i}".encode()).hexdigest())
        dev += ids[:per_class]
        holdout += ids[per_class:]
    return dev, holdout


def pick_train_check(claims, per_class=4):
    """Утверждения из claims_train для проверки форматов и прогрева: по per_class на класс (порядок по SHA-256)."""
    by_class = {}
    for c in claims:
        by_class.setdefault(claim_label(c), []).append(c["id"])
    ids = []
    for label in LABELS:
        ids += sorted(by_class[label], key=lambda i: hashlib.sha256(f"scifact-train:{i}".encode()).hexdigest())[:per_class]
    return ids


def public(claim):
    return PublicClaim(id=claim["id"], text=claim["claim"])


def gold_rationales(claim):
    """{doc_id (строка): [множество предложений-обоснования, ...]} — только для оценки и oracle."""
    out = {}
    for doc_id, rs in claim["evidence"].items():
        out[str(doc_id)] = [frozenset(r["sentences"]) for r in rs]
    return out


def doc_text(doc):
    """Текст документа для кодировщика: заголовок, перевод строки и предложения через пробел."""
    return doc["title"] + "\n" + " ".join(doc["abstract"])


def load_manifest(path="data/manifest.json"):
    return json.loads(Path(path).read_text(encoding="utf-8"))
