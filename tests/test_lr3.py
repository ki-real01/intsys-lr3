"""Проверки реализации ЛР3 (п. 3.3 задания и устройство каркаса). Результаты в таблицы отчёта не входят.

    python -m pytest -q

Сервер модели и cross-encoder не нужны. Проверка «первые пять Dense совпадают с ЛР2» читает data/retrieval/dev.json
и пропускается, пока поиск на dev не выполнен.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fake_server import FakeLLM, count_words  # noqa: E402

from lr3 import retrieval  # noqa: E402
from lr3.bm25 import BM25, tokenize  # noqa: E402
from lr3.config import ConfigError, load_config  # noqa: E402
from lr3.context import ServerCounter, assemble  # noqa: E402
from lr3.data import PublicClaim  # noqa: E402
from lr3.dense import rank_scores  # noqa: E402
from lr3.fusion import rrf  # noqa: E402
from lr3.rerank import rerank  # noqa: E402
from lr3.selection import choose  # noqa: E402


@pytest.fixture(autouse=True)
def in_root(monkeypatch):
    monkeypatch.chdir(ROOT)  # промпты и схема читаются из каталога проекта


# ---------- BM25: корпус из трёх документов, расчёт «вручную» ----------

DOCS = [("1", "aldh1 marks stem cells"), ("2", "breast cancer cells cells grow"), ("3", "heart disease risk")]


def hand_idf(df, n=3):
    return math.log(1 + (n - df + 0.5) / (df + 0.5))


def hand_term(f, length, df, avgdl=(4 + 5 + 3) / 3, k1=1.2, b=0.75):
    return hand_idf(df) * f * (k1 + 1) / (f + k1 * (1 - b + b * length / avgdl))


def test_tokenizer_matches_task():
    assert tokenize("ALDH1 and IL-6 (p<0.05)") == ["aldh1", "and", "il", "6", "p", "0", "05"]


def test_bm25_hand_calculation_including_repeated_word():
    bm = BM25(DOCS)
    got = dict(bm.search("cells"))
    assert got["1"] == pytest.approx(hand_term(1, 4, 2))
    assert got["2"] == pytest.approx(hand_term(2, 5, 2))   # «cells» встречается в документе 2 дважды
    assert got["2"] > got["1"] and "3" not in got


def test_bm25_sums_distinct_query_words_only_once():
    bm = BM25(DOCS)
    once = dict(bm.search("aldh1 cells"))
    twice = dict(bm.search("aldh1 cells cells CELLS"))
    assert once == twice
    assert once["1"] == pytest.approx(hand_term(1, 4, 1) + hand_term(1, 4, 2))


def test_bm25_no_match_gives_empty_list():
    assert BM25(DOCS).search("quantum entanglement") == []


def test_bm25_ties_broken_by_smaller_doc_id():
    bm = BM25([("10", "alpha beta"), ("9", "alpha beta"), ("3", "gamma delta")])
    assert [d for d, _ in bm.search("alpha")] == ["9", "10"]


def test_dense_ties_broken_by_smaller_doc_id():
    got = rank_scores(np.array([0.5, 0.9, 0.5]), ["20", "7", "3"], top=3)
    assert [d for d, _ in got] == ["7", "3", "20"]


# ---------- RRF ----------

def test_rrf_document_in_both_lists_beats_single_first():
    out = rrf({"dense": ["100", "200"], "bm25": ["300", "400", "500", "200"]})
    assert out[0]["doc_id"] == "200"
    assert out[0]["score"] == pytest.approx(1 / 62 + 1 / 64)
    by = {x["doc_id"]: x for x in out}
    assert by["100"]["score"] == pytest.approx(1 / 61)
    assert by["100"]["ranks"] == {"dense": 1, "bm25": None} and by["100"]["contrib"]["bm25"] == 0.0


def test_rrf_depth_and_ties():
    lists = {"dense": [str(i) for i in range(1, 31)], "bm25": []}
    out = rrf(lists)
    assert len(out) == 20 and "21" not in {x["doc_id"] for x in out}
    assert [x["doc_id"] for x in rrf({"dense": ["9"], "bm25": ["4"]})] == ["4", "9"]  # равные суммы: меньший doc_id


# ---------- переранжирование ----------

def test_rerank_keeps_candidate_set_and_recall20():
    cands = [str(i) for i in range(1, 21)]
    texts = {c: "x" * int(c) for c in cands}
    out = rerank("claim", cands, texts, lambda claim, ts: [len(t) % 7 for t in ts])
    assert sorted(x["doc_id"] for x in out) == sorted(cands)
    relevant = {"13", "99"}
    before = retrieval.retrieval_metrics(cands, relevant, 20)["recall"]
    after = retrieval.retrieval_metrics([x["doc_id"] for x in out], relevant, 20)["recall"]
    assert before == after == 0.5
    assert out[0]["rrf_rank"] == 6  # оценка 6 (длина 6) — первой при равенстве идёт меньший doc_id
    assert rerank("claim", [], {}, lambda c, t: []) == []


# ---------- правило выбора ----------

def test_choose_by_mrr_then_recall_then_simplicity():
    m = lambda mrr, rec: {"mrr": mrr, "recall": rec}  # noqa: E731
    assert choose({"bm25": m(0.7, 0.9), "rrf": m(0.8, 0.7), "rrf_ce": m(0.75, 0.99)}) == "rrf"
    assert choose({"bm25": m(0.8, 0.7), "rrf": m(0.8, 0.9), "rrf_ce": m(0.1, 0.1)}) == "rrf"
    assert choose({"bm25": m(0.8, 0.9), "rrf": m(0.8, 0.9), "rrf_ce": m(0.8, 0.9)}) == "bm25"
    with pytest.raises(ValueError):
        choose({"bm25": m(1, 1)})


# ---------- конфигурации и сборка контекста ----------

@pytest.mark.parametrize("name", ["gen_dev_rrf", "gen_dev_rrf_ce", "gen_holdout_dense", "gen_holdout_selected", "checks"])
def test_configs_are_valid(name):
    cfg = load_config(f"configs/{name}.yaml", root=ROOT)
    assert cfg["k"] == 3 and cfg["budget"] == 2048


def test_config_rejects_other_budget():
    with pytest.raises(ConfigError):
        load_config("configs/gen_dev_rrf.yaml", {"budget": 1024}, root=ROOT)


def test_prompts_and_schema_identical_to_lr2():
    lr2 = ROOT.parent / "Лаба 2"
    if not lr2.exists():
        pytest.skip("рядом нет папки ЛР2")
    for rel in ("prompts/system_common.txt", "prompts/mode_rag.txt", "schema/verdict.json"):
        assert (ROOT / rel).read_text(encoding="utf-8") == (lr2 / rel).read_text(encoding="utf-8"), rel


def test_series_uses_first_three_of_variant_and_tolerates_empty_list(tmp_path):
    from lr3.experiments import Series
    from lr3.tracking import RunDir, read_results

    corpus = {str(i): {"doc_id": str(i), "title": f"T{i}", "abstract": [f"sentence {i} a.", f"sentence {i} b."]} for i in range(1, 6)}
    ret = {"1": {"lists": {"bm25": [], "rrf": [{"doc_id": d, "score": 1.0, "rank": r} for r, d in enumerate("54321", 1)]}},
           "2": {"lists": {"bm25": [], "rrf": []}}}
    claims = {1: PublicClaim(1, "claim one"), 2: PublicClaim(2, "claim two")}
    with FakeLLM() as fake:
        cfg = load_config("configs/gen_dev_rrf.yaml", {"endpoint": {"base_url": fake.root + "/v1", "server_root": fake.root}}, root=ROOT)
        rd = RunDir(tmp_path, "r1")
        Series(cfg, rd, corpus, claims, ret).run([1], claims[2])
        cfg["variant"] = "bm25"
        s = Series(cfg, rd, corpus, claims, ret)
        s.one(claims[1])
        rd.close()
    recs = read_results(rd.path)
    assert recs[0]["warmup"] and [p["doc_id"] for p in recs[1]["passed"]] == ["5", "4", "3"]
    assert recs[2]["passed"] == [] and recs[2]["parse_status"] == "ok"  # пустая выдача BM25: ответ NOINFO без документов
    assert recs[1]["our_prompt_tokens"] == recs[1]["prompt_tokens"]


def test_budget_applies_to_any_variant():
    with FakeLLM() as fake:
        count = ServerCounter(fake.root)
        docs = [{"doc_id": str(i), "title": "t", "abstract": ["word " * 50, "word " * 50]} for i in range(3)]
        passed, n = assemble("rag", "claim", docs, 300, count)
        assert n <= 300 and 1 <= len(passed) < 3
        assert count_words("a b") == 2


# ---------- настоящие данные ----------

def test_dev_dense_top5_matches_lr2():
    path = ROOT / "data/retrieval/dev.json"
    if not path.exists():
        pytest.skip("поиск на dev ещё не выполнен")
    new = json.loads(path.read_text(encoding="utf-8"))
    old = json.loads((ROOT / "data/lr2_dense_run/lr2_retrieval_top5.json").read_text(encoding="utf-8"))
    assert len(old) == 102
    for cid, rec in old.items():
        assert [x["doc_id"] for x in rec["top"]] == [x["doc_id"] for x in new[cid]["lists"]["dense"][:5]], cid
    for cid, rec in new.items():
        assert {x["doc_id"] for x in rec["lists"]["rrf"]} == {x["doc_id"] for x in rec["lists"]["rrf_ce"]}, cid
