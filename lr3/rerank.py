"""Переранжирование: cross-encoder читает пару «утверждение, документ» и выдаёт одну оценку (чем больше, тем выше).

Новых документов не добавляет: только переставляет кандидатов RRF.
"""
MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
MAX_LENGTH = 512  # обрезается только второй текст пары (документ)
FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"]


class CrossEncoder:
    def __init__(self, path, batch_size=20):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()
        self.batch_size = batch_size

    def encode_pairs(self, claim, texts):
        return self.tok([claim] * len(texts), texts, truncation="only_second", max_length=MAX_LENGTH, padding=True, return_tensors="pt")

    def score(self, claim, texts):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                batch = self.encode_pairs(claim, texts[i:i + self.batch_size])
                out += self.model(**batch).logits.squeeze(-1).tolist()
        return out


def rerank(claim_text, candidates, doc_texts, scorer):
    """candidates — [doc_id в порядке RRF]; scorer(claim, [тексты]) -> оценки. [{doc_id, score, rrf_rank}] по убыванию оценки."""
    if not candidates:
        return []
    scores = scorer(claim_text, [doc_texts[d] for d in candidates])
    items = [{"doc_id": d, "score": float(s), "rrf_rank": r} for r, (d, s) in enumerate(zip(candidates, scores), start=1)]
    items.sort(key=lambda x: (-x["score"], int(x["doc_id"])))
    return items
