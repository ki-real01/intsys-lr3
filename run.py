"""Одна серия генерации: ответы модели на утверждениях части выборки с первыми тремя документами выбранного варианта поиска.

    python run.py --config configs/gen_dev_rrf.yaml [--debug] [--repeat]

Итоговый запуск (без --debug) требует чистого git-дерева и пишет в runs/ и эксперимент MLflow "lr3".
Holdout: только dense и выбранный вариант (selection.json), каждый — один раз; повторный запуск лишь с --repeat
(он помечается как повторный, исходный результат не удаляется).
Сервер должен быть запущен заранее (ЛР1: `python serve.py start --slots 1 --threads 12`).
"""
import argparse
import json
import os
import sys
import traceback
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

import httpx  # noqa: E402

from lr3 import evaluate  # noqa: E402
from lr3.config import ConfigError, load_config  # noqa: E402
from lr3.data import load_corpus, load_manifest, public, read_jsonl, sha256_file  # noqa: E402
from lr3.experiments import Series  # noqa: E402
from lr3.tracking import (  # noqa: E402
    RunDir, cpu_load_percent, flatten, git_commit, git_dirty, library_versions, now_iso, read_results,
    require_clean_tree, setup_mlflow,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="ЛР3: одна серия генерации")
    p.add_argument("--config", required=True)
    p.add_argument("--debug", action="store_true", help="отладочный запуск: можно с грязным деревом")
    p.add_argument("--repeat", action="store_true", help="повторный запуск на holdout (после исправления ошибки в коде)")
    return p.parse_args(argv)


def check_inputs(split_name):
    """Данные, разбиение и списки поиска совпадают с записанными в манифесте и паспорте поиска."""
    m = load_manifest()
    for f in m["dataset"]["files"].values():
        if sha256_file(f["path"]) != f["sha256"]:
            raise SystemExit(f"SHA-256 файла {f['path']} не совпадает с манифестом")
    if sha256_file(m["split"]["file"]) != m["split"]["sha256"]:
        raise SystemExit("SHA-256 split.json не совпадает с манифестом")
    part = "holdout" if split_name == "holdout" else "dev"  # списки train_check лежат в dev.json
    path, meta_path = Path(f"data/retrieval/{part}.json"), Path(f"data/retrieval/{part}_meta.json")
    if not path.exists():
        raise SystemExit(f"Нет {path}: сначала `python search.py --split {part}`")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if sha256_file(path) != meta["retrieval_sha256"]:
        raise SystemExit(f"SHA-256 {path} не совпадает с {meta_path}")
    return m, path, meta


def resolve_variant(cfg, runs_root, debug, repeat):
    """Подставляет выбранный вариант; на holdout пускает только dense и выбранный, и только один раз."""
    sel = json.loads(Path("selection.json").read_text(encoding="utf-8")) if Path("selection.json").exists() else None
    if cfg["variant"] == "selected":
        if not sel:
            raise SystemExit("Нет selection.json: вариант ещё не выбран")
        cfg["variant"] = sel["selected"]
    if cfg["split"] != "holdout":
        return sel, False
    if not sel:
        raise SystemExit("На holdout нельзя запускаться до выбора варианта (selection.json)")
    if cfg["variant"] not in ("dense", sel["selected"]):
        raise SystemExit(f"На holdout только dense и выбранный вариант ({sel['selected']}), получено {cfg['variant']}")
    done = []
    for meta in Path(runs_root).glob("*/metadata.json"):
        md = json.loads(meta.read_text(encoding="utf-8"))
        if md.get("split") == "holdout" and md.get("variant") == cfg["variant"]:
            done.append(md["run_id"])
    if done and not repeat and not debug:
        raise SystemExit(f"Holdout для варианта {cfg['variant']} уже запускался: {done}. Повторный запуск — только с --repeat")
    return sel, bool(done)


def server_info(cfg):
    root = cfg["endpoint"]["server_root"]
    props = httpx.get(f"{root}/props", timeout=30).json()
    info = {"total_slots": props.get("total_slots"), "model_path": props.get("model_path"), "build_info": props.get("build_info")}
    st = Path("../Лаба 1/server/server.json")  # сервер запущен из ЛР1
    if st.exists():
        s = json.loads(st.read_text(encoding="utf-8"))
        info.update(command=" ".join(s["command"]), ctx=s["ctx"], threads=s["threads"], slots=s["slots"])
    return info


def run(cfg, debug=False, repeat=False):
    commit, dirty = git_commit(), git_dirty()
    if not debug:
        require_clean_tree()
    runs_root = "runs_debug" if debug else "runs"
    manifest, ret_path, ret_meta = check_inputs(cfg["split"])
    selection, is_repeat = resolve_variant(cfg, runs_root, debug, repeat)
    split = json.loads(Path(manifest["split"]["file"]).read_text(encoding="utf-8"))

    corpus = {d["doc_id"]: d for d in load_corpus(manifest["dataset"]["files"]["corpus"]["path"])}
    dev_file = {c["id"]: c for c in read_jsonl(manifest["dataset"]["files"]["claims_dev"]["path"])}
    train = {c["id"]: c for c in read_jsonl(manifest["dataset"]["files"]["claims_train"]["path"])}
    pool = train if cfg["split"] == "train_check" else dev_file
    planned = list(split[cfg["split"]])
    gold = {i: pool[i] for i in planned}  # эталон: читает только evaluate
    warm_id = split["train_check"][0]
    claims_public = {i: public(pool[i]) for i in planned}
    claims_public[warm_id] = public(train[warm_id])
    retrieval = json.loads(ret_path.read_text(encoding="utf-8"))
    if str(warm_id) not in retrieval:  # holdout.json не содержит train: прогрев берётся из dev.json
        retrieval[str(warm_id)] = json.loads(Path("data/retrieval/dev.json").read_text(encoding="utf-8"))[str(warm_id)]

    load_before = cpu_load_percent()
    info = server_info(cfg)
    if cfg.get("expected_slots") is not None and info["total_slots"] != cfg["expected_slots"]:
        raise SystemExit(f"Нужен сервер с {cfg['expected_slots']} слотом, запущен с {info['total_slots']}")

    run_id = f"{datetime.now():%Y%m%d-%H%M%S}-{cfg['series']}-{uuid.uuid4().hex[:6]}"
    rd = RunDir(runs_root, run_id)
    rd.write_config(cfg)
    rd.update_metadata(
        run_id=run_id, experiment=cfg["experiment"], series=cfg["series"], variant=cfg["variant"], k=cfg["k"], status="running",
        debug=debug, repeat=is_repeat, started_at=now_iso(), finished_at=None, commit=commit,
        dirty_files=dirty.splitlines() if dirty else [], n_planned=len(planned), split=cfg["split"],
        split_sha256=manifest["split"]["sha256"], retrieval_file=ret_path.as_posix(), retrieval_sha256=ret_meta["retrieval_sha256"],
        retrieval_commit=ret_meta["commit"], selection=selection, model=cfg["endpoint"]["model"], generation=cfg["generation"],
        server=info, versions=library_versions(), command=" ".join(sys.argv), cpu_load_before_pct=load_before)

    mlflow = setup_mlflow("lr3_debug" if debug else "lr3")
    with mlflow.start_run(run_name=run_id) as mlrun:
        mlflow.set_tags({"experiment": cfg["experiment"], "series": cfg["series"], "variant": cfg["variant"], "split": cfg["split"],
                         "commit": commit, "model": cfg["endpoint"]["model"], "run_id": run_id})
        mlflow.log_params(flatten({k: v for k, v in cfg.items() if k != "endpoint"}))
        rd.update_metadata(mlflow_run_id=mlrun.info.run_id)
        try:
            series = Series(cfg, rd, corpus, claims_public, retrieval)
            series.run(planned, claims_public[warm_id])
            rd.close()
            results = read_results(rd.path)
            summary, _ = evaluate.summarize(results, gold, planned)
            (rd.path / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            flat = {k: v for k, v in flatten(summary, "").items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
            mlflow.log_metrics({k.replace(" ", "_")[:240]: float(v) for k, v in flat.items()})
            rd.update_metadata(status="completed", finished_at=now_iso(), cpu_load_after_pct=cpu_load_percent(1))
        except BaseException as exc:  # noqa: BLE001
            rd.close()
            rd.update_metadata(status="failed", finished_at=now_iso(), error=f"{type(exc).__name__}: {exc}",
                               traceback=traceback.format_exc())
            mlflow.set_tag("status", "failed")
            mlflow.log_artifacts(str(rd.path))
            raise
        mlflow.set_tag("status", "completed")
        mlflow.log_artifacts(str(rd.path))
    return rd.path


def main(argv=None):
    args = parse_args(argv)
    try:
        cfg = load_config(args.config, root=ROOT)
    except ConfigError as e:
        print(e, file=sys.stderr)
        return 2
    path = run(cfg, debug=args.debug, repeat=args.repeat)
    print(f"Запуск завершён: {path}\n{(path / 'metrics.json').read_text(encoding='utf-8')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
