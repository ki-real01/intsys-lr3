"""Серия вызовов модели: по одному вызову на утверждение, документы — первые k из списка выбранного варианта поиска.

Ни поиск, ни сборка контекста, ни вызов модели не видят эталон: они получают PublicClaim.
"""
import time

from openai import OpenAI

from .context import ServerCounter, assemble
from .data import PublicClaim
from .parse import parse_answer
from .prompts import build_messages, response_format


class Series:
    def __init__(self, cfg, rd, corpus, claims_public, retrieval):
        self.cfg, self.rd = cfg, rd
        self.corpus = corpus  # {doc_id: документ}
        self.claims = claims_public  # {id: PublicClaim}
        self.retrieval = retrieval  # {str(id): {"lists": {вариант: [{"doc_id", "score", "rank"}]}, "times": {...}}}
        ep = cfg["endpoint"]
        self.client = OpenAI(base_url=ep["base_url"], api_key=ep.get("api_key", "none"), timeout=ep["timeout_s"],
                             max_retries=0)  # повторы скрыли бы ошибки
        self.counter = ServerCounter(ep["server_root"])
        self.schema = response_format()

    def build(self, claim: PublicClaim):
        assert isinstance(claim, PublicClaim)
        top = self.retrieval[str(claim.id)]["lists"][self.cfg["variant"]][: self.cfg["k"]]
        docs = [self.corpus[t["doc_id"]] for t in top]  # у BM25 список может быть короче k или пустым
        passed, _ = assemble("rag", claim.text, docs, self.cfg["budget"], self.counter)
        return build_messages("rag", claim.text, passed), passed, top

    def call(self, messages):
        t0 = time.perf_counter()
        try:
            r = self.client.chat.completions.create(
                model=self.cfg["endpoint"]["model"], messages=messages, max_tokens=self.cfg["max_tokens"],
                temperature=self.cfg["generation"]["temperature"], response_format=self.schema)
            ch = r.choices[0]
            cached = getattr(getattr(r.usage, "prompt_tokens_details", None), "cached_tokens", None)
            return {"status": "ok", "error": None, "raw": ch.message.content, "finish_reason": ch.finish_reason,
                    "prompt_tokens": r.usage.prompt_tokens, "completion_tokens": r.usage.completion_tokens,
                    "cached_tokens": cached, "gen_time_s": time.perf_counter() - t0}
        except Exception as exc:  # noqa: BLE001 — отказ вызова сохраняем, а не теряем
            return {"status": "error", "error": f"{type(exc).__name__}: {exc}", "raw": None, "finish_reason": None,
                    "prompt_tokens": None, "completion_tokens": None, "cached_tokens": None,
                    "gen_time_s": time.perf_counter() - t0}

    def one(self, claim, warmup=False):
        messages, passed, retrieved = self.build(claim)
        our_tokens = self.counter(messages)
        res = self.call(messages)
        passed_map = {d["doc_id"]: set(ids) for d, ids in passed}
        parsed, parse_status = (parse_answer(res["raw"], passed_map) if res["status"] == "ok" else (None, "call_error"))
        rec = {
            "claim_id": claim.id, "mode": "rag", "variant": self.cfg["variant"], "k": self.cfg["k"], "warmup": warmup,
            "retrieved": retrieved,
            "passed": [{"doc_id": d["doc_id"], "sentences": list(ids)} for d, ids in passed],
            "messages": messages, "our_prompt_tokens": our_tokens,
            "parsed": parsed, "parse_status": parse_status, **res,
        }
        self.rd.append_result(rec)
        flag = "прогрев " if warmup else ""
        if res["status"] == "ok":
            print(f"  {flag}claim {claim.id}: {parse_status}, {parsed['label'] if parsed else '-'}, вход {res['prompt_tokens']}, "
                  f"{res['gen_time_s']:.1f} с", flush=True)
        else:
            print(f"  {flag}claim {claim.id}: ОШИБКА {res['error']}", flush=True)
        return rec

    def run(self, planned_ids, warmup_claim):
        self.one(warmup_claim, warmup=True)  # один прогревочный вызов перед серией, в статистику не входит
        for cid in planned_ids:
            self.one(self.claims[cid])
