"""Четыре варианта поиска для всех утверждений части выборки: Dense, BM25, RRF и RRF + cross-encoder.

    python search.py --split dev
    python search.py --split holdout        # только после того как selection.json закоммичен

Для каждого утверждения сохраняются все четыре списка по 20 документов с оценками и рангами (для RRF — вклады методов)
и время каждого этапа (реальный поиск, не чтение сохранённого). Эталон не читается.
Результат: data/retrieval/<split>.json и <split>_meta.json. Для dev туда же входят утверждения train_check (прогрев серий).
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from lr3.bm25 import BM25  # noqa: E402
from lr3.data import doc_text, load_corpus, load_manifest, read_jsonl, sha256_file  # noqa: E402
from lr3.dense import Dense  # noqa: E402
from lr3.fusion import rrf  # noqa: E402
from lr3.rerank import FILES, CrossEncoder, rerank  # noqa: E402
from lr3.tracking import cpu_load_percent, git_commit, git_dirty, library_versions, now_iso, require_clean_tree  # noqa: E402

OUT = Path("data/retrieval")
MAX_LOAD = 25.0


def ranked(items):
    return [{"doc_id": d, "score": s, "rank": r} for r, (d, s) in enumerate(items, start=1)]


def search_claim(text, dense, bm25, ce, doc_texts, cfg):
    """Все четыре списка и время этапов. Этапы меряются по отдельности."""
    times = {}
    t = time.perf_counter()
    d = dense.search(text, cfg["dense"]["top"])
    times["dense_s"] = time.perf_counter() - t  # кодирование запроса и поиск
    t = time.perf_counter()
    b = bm25.search(text, cfg["bm25"]["top"])
    times["bm25_s"] = time.perf_counter() - t
    t = time.perf_counter()
    fused = rrf({"dense": [x for x, _ in d], "bm25": [x for x, _ in b]}, depth=cfg["rrf"]["depth"], c=cfg["rrf"]["c"], top=cfg["rrf"]["top"])
    times["rrf_s"] = time.perf_counter() - t
    t = time.perf_counter()
    ce_list = rerank(text, [x["doc_id"] for x in fused], doc_texts, ce.score)
    times["rerank_s"] = time.perf_counter() - t
    lists = {
        "dense": ranked(d), "bm25": ranked(b),
        "rrf": [{**x, "rank": r} for r, x in enumerate(fused, start=1)],
        "rrf_ce": [{**x, "rank": r} for r, x in enumerate(ce_list, start=1)],
    }
    return {"lists": lists, "times": times}


def check_selection_committed():
    sel = Path("selection.json")
    if not sel.exists():
        raise SystemExit("Нет selection.json: сначала выбор варианта на dev (select_variant.py)")
    if subprocess.run(["git", "ls-files", "--error-unmatch", "selection.json"], capture_output=True).returncode != 0:
        raise SystemExit("selection.json не закоммичен: до поиска на holdout выбор должен быть зафиксирован в git")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "holdout"])
    ap.add_argument("--debug", action="store_true", help="отладка: можно с грязным деревом, результат в data/retrieval_debug/")
    ap.add_argument("--allow-busy", action="store_true", help="не требовать свободного процессора")
    args = ap.parse_args(argv)

    commit, dirty = git_commit(), git_dirty()
    if not args.debug:
        require_clean_tree()
    if args.split == "holdout":
        check_selection_committed()
    out_dir = Path("data/retrieval_debug") if args.debug else OUT
    out_file = out_dir / f"{args.split}.json"
    if out_file.exists() and not args.debug:
        raise SystemExit(f"{out_file} уже есть: повторный поиск не нужен (удалять без причины нельзя)")

    load = cpu_load_percent()
    if load is not None and load > MAX_LOAD and not args.allow_busy:
        raise SystemExit(f"Процессор загружен на {load:.0f} % (> {MAX_LOAD:.0f} %): время поиска будет искажено. Подождите или --allow-busy")

    import torch
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer

    cfg = yaml.safe_load(Path("configs/search.yaml").read_text(encoding="utf-8"))
    torch.set_num_threads(cfg["runtime"]["torch_threads"])
    manifest = load_manifest()
    for name, f in manifest["dataset"]["files"].items():
        if sha256_file(f["path"]) != f["sha256"]:
            raise SystemExit(f"SHA-256 файла {f['path']} не совпадает с манифестом")
    if sha256_file(manifest["split"]["file"]) != manifest["split"]["sha256"]:
        raise SystemExit("SHA-256 split.json не совпадает с манифестом")
    ip = manifest["index"]
    for key in ("matrix", "doc_ids"):
        if sha256_file(ip[f"{key}_file"]) != ip[f"{key}_sha256"]:
            raise SystemExit(f"{ip[key + '_file']} не совпадает с паспортом индекса ЛР2")

    corpus = load_corpus(manifest["dataset"]["files"]["corpus"]["path"])
    doc_texts = {d["doc_id"]: doc_text(d) for d in corpus}
    ids = json.loads(Path(ip["doc_ids_file"]).read_text(encoding="utf-8"))
    emb = np.load(ip["matrix_file"])
    encoder_path = snapshot_download(cfg["dense"]["encoder"], revision=cfg["dense"]["revision"], local_files_only=True)
    ce_path = snapshot_download(cfg["rerank"]["model"], revision=cfg["rerank"]["revision"], allow_patterns=FILES, local_files_only=True)

    dense = Dense(SentenceTransformer(encoder_path, device="cpu"), emb, ids, ip["query_prefix"])
    t = time.perf_counter()
    bm25 = BM25([(d["doc_id"], doc_texts[d["doc_id"]]) for d in corpus], k1=cfg["bm25"]["k1"], b=cfg["bm25"]["b"])
    bm25_build = time.perf_counter() - t
    ce = CrossEncoder(ce_path, cfg["rerank"]["batch_size"])

    split = json.loads(Path(manifest["split"]["file"]).read_text(encoding="utf-8"))
    dev_file = {c["id"]: c["claim"] for c in read_jsonl(manifest["dataset"]["files"]["claims_dev"]["path"])}
    train = {c["id"]: c["claim"] for c in read_jsonl(manifest["dataset"]["files"]["claims_train"]["path"])}
    # прогрев каждого этапа на утверждении train — в статистику не входит
    search_claim(train[split["train_check"][0]], dense, bm25, ce, doc_texts, cfg)

    todo = [(args.split, i, dev_file[i]) for i in split[args.split]]
    if args.split == "dev":
        todo += [("train_check", i, train[i]) for i in split["train_check"]]
    result = {}
    for n, (part, cid, text) in enumerate(todo, start=1):
        result[str(cid)] = {"split": part, **search_claim(text, dense, bm25, ce, doc_texts, cfg)}
        if n % 20 == 0 or n == len(todo):
            print(f"  {n}/{len(todo)}", flush=True)

    meta = {"split": args.split, "commit": commit, "dirty_files": dirty.splitlines() if dirty else [], "finished_at": now_iso(),
            "n_claims": len(split[args.split]), "cpu_load_before_pct": load, "cpu_load_after_pct": cpu_load_percent(1),
            "torch_threads": cfg["runtime"]["torch_threads"], "bm25_build_s": bm25_build, "versions": library_versions(),
            "search_config_sha256": sha256_file("configs/search.yaml"),
            "pairs_scored": sum(len(result[str(i)]["lists"]["rrf_ce"]) for i in split[args.split])}
    times = {}
    for key in ("dense_s", "bm25_s", "rrf_s", "rerank_s"):
        v = [result[str(i)]["times"][key] * 1000 for i in split[args.split]]
        times[key[:-2] + "_ms"] = {"median": statistics.median(v), "min": min(v), "max": max(v), "n": len(v)}
    meta["times"] = times

    if args.split == "dev":  # проверка задания: первые пять Dense совпадают с сохранёнными в ЛР2
        old = json.loads(Path("data/lr2_dense_run/lr2_retrieval_top5.json").read_text(encoding="utf-8"))
        same = [cid for cid in old if [x["doc_id"] for x in old[cid]["top"]] == [x["doc_id"] for x in result[cid]["lists"]["dense"][:5]]]
        meta["dense_top5_matches_lr2"] = {"same": len(same), "of": len(old)}
        if len(same) != len(old):
            raise SystemExit(f"Первые 5 документов Dense не совпадают с ЛР2: совпало {len(same)} из {len(old)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    meta["retrieval_sha256"] = sha256_file(out_file)
    (out_dir / f"{args.split}_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: meta[k] for k in meta if k not in ("versions", "dirty_files")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
