"""Сборка контекста по бюджету входных токенов и подсчёт токенов токенизатором сервера.

Бюджет — число входных токенов ПОСЛЕ применения шаблона диалога (инструкция, утверждение и документы).
Документы идут по рангу; если очередной не помещается целиком, добавляется столько его предложений,
сколько войдёт, и сборка останавливается.
"""
import httpx

from .prompts import build_messages


class ServerCounter:
    """Считает токены так, как их видит модель: шаблон диалога (/apply-template) + токенизатор (/tokenize)."""

    def __init__(self, server_root, timeout=120.0):
        self.http = httpx.Client(base_url=server_root, timeout=timeout)

    def prompt_text(self, messages):
        r = self.http.post("/apply-template", json={"messages": messages})
        r.raise_for_status()
        return r.json()["prompt"]

    def __call__(self, messages):
        text = self.prompt_text(messages)
        r = self.http.post("/tokenize", json={"content": text, "add_special": False, "parse_special": True})
        r.raise_for_status()
        return len(r.json()["tokens"])


def assemble(mode, claim_text, docs, budget, count):
    """Возвращает (список (документ, [номера предложений]), число токенов итогового промпта).

    docs — документы в порядке ранга; count(messages) — число токенов промпта после шаблона диалога.
    """
    passed = []
    if count(build_messages(mode, claim_text, [])) > budget:
        raise ValueError("Бюджет меньше пустого промпта (инструкция и утверждение без документов): передавать нечего")
    for doc in docs:
        all_ids = list(range(len(doc["abstract"])))
        whole = passed + [(doc, all_ids)]
        if count(build_messages(mode, claim_text, whole)) <= budget:
            passed = whole
            continue
        part = []
        for i in all_ids:
            cand = passed + [(doc, part + [i])]
            if count(build_messages(mode, claim_text, cand)) <= budget:
                part.append(i)
            else:
                break
        if part:
            passed = passed + [(doc, part)]
        break  # документ не поместился целиком: останавливаемся
    n_tokens = count(build_messages(mode, claim_text, passed))
    return passed, n_tokens
