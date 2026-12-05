"""Выбор варианта поиска на dev по заранее записанному правилу → selection.json. Запускать ДО поиска на holdout и закоммитить.

    python select_variant.py
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

import yaml  # noqa: E402

from lr3 import retrieval as R  # noqa: E402
from lr3.data import claim_label, load_manifest, read_jsonl, sha256_file  # noqa: E402
from lr3.selection import choose  # noqa: E402
from lr3.tracking import now_iso, require_clean_tree  # noqa: E402

VARIANTS = ("dense", "bm25", "rrf", "rrf_ce")


def search_metrics(ret, gold, ids, variant, k):
    """Метрики поиска на утверждениях SUPPORT и CONTRADICT из ids."""
    per = []
    for i in ids:
        if claim_label(gold[i]) == "NOINFO":
            continue
        docs = [x["doc_id"] for x in ret[str(i)]["lists"][variant]]
        per.append(R.retrieval_metrics(docs, {str(d) for d in gold[i]["evidence"]}, k))
    return R.mean_metrics(per)


def main():
    commit = require_clean_tree()  # списки dev уже должны быть в git
    if Path("selection.json").exists():
        raise SystemExit("selection.json уже есть: выбор делается один раз")
    manifest = load_manifest()
    split = json.loads(Path(manifest["split"]["file"]).read_text(encoding="utf-8"))
    gold = {c["id"]: c for c in read_jsonl(manifest["dataset"]["files"]["claims_dev"]["path"])}
    path = Path("data/retrieval/dev.json")
    ret = json.loads(path.read_text(encoding="utf-8"))
    metrics = {v: {str(k): search_metrics(ret, gold, split["dev"], v, k) for k in (3, 20)} for v in VARIANTS}
    selected = choose({v: metrics[v]["3"] for v in VARIANTS if v != "dense"})
    cfg = yaml.safe_load(Path("configs/search.yaml").read_text(encoding="utf-8"))
    out = {"selected": selected, "rule": cfg["selection_rule"], "dev_metrics": metrics, "commit": commit, "selected_at": now_iso(),
           "search_config_sha256": sha256_file("configs/search.yaml"), "dev_retrieval_sha256": sha256_file(path),
           "holdout_config_sha256": sha256_file("configs/gen_holdout_selected.yaml")}
    Path("selection.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for v in VARIANTS:
        m = metrics[v]
        print(f"{v:7s} Hit@3 {m['3']['hit']:.3f}  Recall@3 {m['3']['recall']:.3f}  MRR@3 {m['3']['mrr']:.3f}  Recall@20 {m['20']['recall']:.3f}")
    print(f"Выбран: {selected}. Теперь закоммитьте selection.json и только после этого запускайте search.py --split holdout")
    return 0


if __name__ == "__main__":
    sys.exit(main())
