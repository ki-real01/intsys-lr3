"""Оценка: единственный модуль, который читает эталон (метки и обоснования).

Знаменатель — все запланированные утверждения: неразобранный ответ и ошибка вызова считаются неверными.
"""
from .data import LABELS, claim_label, gold_rationales


def contains_rationale(passed, gold_rats):
    """Обоснование передано: хотя бы одно эталонное обоснование документа целиком входит в переданные предложения.

    passed — {doc_id: переданные номера предложений}; gold_rats — {doc_id: [множества предложений-обоснований]}."""
    return any(doc in passed and any(rat <= set(passed[doc]) for rat in rats) for doc, rats in gold_rats.items())


def link_correct(parsed, gold_label, gold_rats):
    """Верная ссылка (для SUPPORT/CONTRADICT): метка верна и названные предложения включают эталонное обоснование того же документа."""
    if parsed is None or gold_label == "NOINFO" or parsed["label"] != gold_label:
        return False
    sentences = set(parsed["sentences"])
    return parsed["doc_id"] in gold_rats and any(rat <= sentences for rat in gold_rats[parsed["doc_id"]])


def per_claim(results, gold_claims, planned_ids):
    """{id: {...}} по всем запланированным утверждениям (прогрев не входит; нет записи — неуспех)."""
    by_id = {r["claim_id"]: r for r in results if not r["warmup"]}
    out = {}
    for cid in planned_ids:
        gold = gold_claims[cid]
        label, rats = claim_label(gold), gold_rationales(gold)
        rec = by_id.get(cid)
        parsed = rec["parsed"] if rec and rec["status"] == "ok" and rec["parse_status"] == "ok" else None
        passed = {p["doc_id"]: set(p["sentences"]) for p in rec["passed"]} if rec and rec.get("passed") is not None else None
        out[cid] = {
            "gold": label, "pred": parsed["label"] if parsed else None,
            "correct": bool(parsed and parsed["label"] == label),
            "parse_status": rec["parse_status"] if rec and rec["status"] == "ok" else ("missing" if rec is None else "call_error"),
            "link": link_correct(parsed, label, rats) if label != "NOINFO" else None,
            "contains": contains_rationale(passed, rats) if (passed is not None and label != "NOINFO") else None,
        }
    return out


def summarize(results, gold_claims, planned_ids):
    pc = per_claim(results, gold_claims, planned_ids)
    n = len(pc)
    out = {"n": n, "accuracy": sum(c["correct"] for c in pc.values()) / n}
    out["correct"] = sum(c["correct"] for c in pc.values())
    out["recall_by_class"] = {}
    for label in LABELS:
        cls = [c for c in pc.values() if c["gold"] == label]
        if cls:
            out["recall_by_class"][label] = {"n": len(cls), "correct": sum(c["correct"] for c in cls),
                                              "recall": sum(c["correct"] for c in cls) / len(cls)}
    sc = [c for c in pc.values() if c["gold"] != "NOINFO"]
    if sc:
        out["link"] = {"n": len(sc), "correct": sum(bool(c["link"]) for c in sc), "rate": sum(bool(c["link"]) for c in sc) / len(sc)}
        with_ctx = [c for c in sc if c["contains"] is not None]
        if with_ctx:
            out["contains_rationale"] = {"n": len(with_ctx), "yes": sum(bool(c["contains"]) for c in with_ctx),
                                         "share": sum(bool(c["contains"]) for c in with_ctx) / len(with_ctx)}
    statuses = {}
    for c in pc.values():
        statuses[c["parse_status"]] = statuses.get(c["parse_status"], 0) + 1
    out["parse_status"] = statuses
    out["unparsed"] = n - statuses.get("ok", 0)
    work = [r for r in results if not r["warmup"] and r["status"] == "ok"]
    if work:
        out["mean_prompt_tokens"] = sum(r["prompt_tokens"] for r in work) / len(work)
        out["max_prompt_tokens"] = max(r["prompt_tokens"] for r in work)
        passed_lists = [r["passed"] for r in work if r.get("passed") is not None]
        if passed_lists:
            out["mean_passed_docs"] = sum(len(p) for p in passed_lists) / len(passed_lists)
        out["token_mismatch"] = sum(1 for r in work if r.get("our_prompt_tokens") is not None and r["our_prompt_tokens"] != r["prompt_tokens"])
        out["mean_gen_time_s"] = sum(r["gen_time_s"] for r in work) / len(work)
    return out, pc


def pairwise(a, b):
    """Сколько ответов B исправил по сравнению с A и сколько испортил (на общих утверждениях)."""
    ids = [i for i in a if i in b]
    fixed = sum(1 for i in ids if not a[i]["correct"] and b[i]["correct"])
    broken = sum(1 for i in ids if a[i]["correct"] and not b[i]["correct"])
    return {"n": len(ids), "fixed": fixed, "broken": broken, "both_right": sum(1 for i in ids if a[i]["correct"] and b[i]["correct"]),
            "both_wrong": sum(1 for i in ids if not a[i]["correct"] and not b[i]["correct"])}
