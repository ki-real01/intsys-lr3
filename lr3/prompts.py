"""Тексты промптов (лежат в prompts/), схема ответа (schema/verdict.json) и сборка сообщений.

Системное сообщение одинаково для всех запросов режима (его начало общее у всех режимов, это удобно кешу префикса),
пользовательское содержит документы и утверждение. Определения меток и формат ответа одинаковы во всех режимах.
"""
import json
from pathlib import Path

MODES = ("llm_only", "rag", "oracle")


def _read(name):
    return Path("prompts", name).read_text(encoding="utf-8").strip()


def system_text(mode):
    if mode not in MODES:
        raise ValueError(f"Неизвестный режим {mode!r}")
    extra = _read("mode_llm_only.txt") if mode == "llm_only" else _read("mode_rag.txt")  # oracle — тот же промпт, что RAG
    return _read("system_common.txt") + "\n\n" + extra


def response_format():
    return json.loads(Path("schema/verdict.json").read_text(encoding="utf-8"))


def render_doc(doc, sentence_ids):
    """Документ в промпте: doc_id, заголовок и предложения с их исходными номерами."""
    lines = [f"[doc_id: {doc['doc_id']}] {doc['title']}"]
    lines += [f"[{i}] {doc['abstract'][i]}" for i in sentence_ids]
    return "\n".join(lines)


def user_text(claim_text, passed=None):
    """passed — список (документ, [номера предложений]); None — режим без документов."""
    if passed is None:
        return f"Claim: {claim_text}"
    blocks = "\n\n".join(render_doc(d, ids) for d, ids in passed)
    return f"Documents:\n\n{blocks}\n\nClaim: {claim_text}"


def build_messages(mode, claim_text, passed=None):
    if (mode == "llm_only") != (passed is None):
        raise ValueError("Режим llm_only не получает документов, остальные режимы — получают")
    return [{"role": "system", "content": system_text(mode)}, {"role": "user", "content": user_text(claim_text, passed)}]
