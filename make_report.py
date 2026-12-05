"""Таблицы, графики, четыре разобранных случая и report/REPORT.md — только из сохранённых результатов.

    python make_report.py

Читает data/retrieval/*.json, selection.json, runs/, data/lr2_dense_run и эталон SciFact. Сервер и модели не нужны.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from lr3 import evaluate  # noqa: E402
from lr3 import retrieval as R  # noqa: E402
from lr3.data import claim_label, gold_rationales, load_corpus, load_manifest, read_jsonl  # noqa: E402
from lr3.prompts import build_messages  # noqa: E402
from lr3.tracking import read_results, setup_mlflow  # noqa: E402

VARIANTS = ("dense", "bm25", "rrf", "rrf_ce")
NAMES = {"dense": "Dense", "bm25": "BM25", "rrf": "RRF", "rrf_ce": "RRF + CE"}


def pc(x, nd=1):
    return f"{x * 100:.{nd}f}".replace(".", ",") + " %"


def f2(x, nd=3):
    return f"{x:.{nd}f}".replace(".", ",")


def md_table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(header)
        w.writerows(rows)


def load_runs(runs_dir):
    """Первый завершённый неповторный запуск каждой серии (повторы перечисляются отдельно и не подменяют исходный)."""
    series, repeats = {}, []
    for meta_path in sorted(Path(runs_dir).glob("*/metadata.json")):
        md = json.loads(meta_path.read_text(encoding="utf-8"))
        if md.get("status") != "completed":
            continue
        if md.get("repeat") or md["series"] in series:
            repeats.append(md["run_id"])
            continue
        series[md["series"]] = {"meta": md, "results": read_results(meta_path.parent)}
    return series, repeats


def docs_of(rec, variant, k=None):
    items = [x["doc_id"] for x in rec["lists"][variant]]
    return items if k is None else items[:k]


def search_metrics(ret, gold, ids, variant, k):
    per = [R.retrieval_metrics(docs_of(ret[str(i)], variant), {str(d) for d in gold[i]["evidence"]}, k) for i in ids]
    return R.mean_metrics(per)


def hit(ret, gold, i, variant, k):
    return bool(set(docs_of(ret[str(i)], variant, k)) & {str(d) for d in gold[i]["evidence"]})


def answers_table(summ, rows_spec):
    rows = []
    for name, s in rows_spec:
        m = summ[s]
        cls = m["recall_by_class"]
        rows.append([name, f"{m['correct']} из {m['n']} ({pc(m['accuracy'])})"]
                    + [f"{cls[c]['correct']} из {cls[c]['n']} ({pc(cls[c]['recall'])})" for c in ("SUPPORT", "CONTRADICT", "NOINFO")]
                    + [f"{m['contains_rationale']['yes']} из {m['contains_rationale']['n']} ({pc(m['contains_rationale']['share'])})",
                       f"{m['link']['correct']} из {m['link']['n']} ({pc(m['link']['rate'])})", str(m["unparsed"])])
    return md_table(["Вариант", "Accuracy", "SUPPORT", "CONTRADICT", "NOINFO", "Обоснование передано", "Верная ссылка", "Не разобрано"], rows)


def pair_table(pairs):
    return md_table(["Сравнение", "Исправил", "Испортил", "Верно в обоих", "Неверно в обоих"],
                    [[name, p["fixed"], p["broken"], p["both_right"], p["both_wrong"]] for name, p in pairs])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="report")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    manifest = load_manifest()
    split = json.loads(Path(manifest["split"]["file"]).read_text(encoding="utf-8"))
    corpus = {d["doc_id"]: d for d in load_corpus(manifest["dataset"]["files"]["corpus"]["path"])}
    gold = {c["id"]: c for c in read_jsonl(manifest["dataset"]["files"]["claims_dev"]["path"])}
    labels = {i: claim_label(gold[i]) for i in split["dev"] + split["holdout"]}
    rets = {p: json.loads(Path(f"data/retrieval/{p}.json").read_text(encoding="utf-8"))
            for p in ("dev", "holdout") if Path(f"data/retrieval/{p}.json").exists()}
    metas = {p: json.loads(Path(f"data/retrieval/{p}_meta.json").read_text(encoding="utf-8")) for p in rets}
    sel = json.loads(Path("selection.json").read_text(encoding="utf-8")) if Path("selection.json").exists() else None
    runs, repeats = load_runs(args.runs)
    lr2_dir = Path(manifest["lr2_dense_run"]["dir"])
    lr2_meta = json.loads((lr2_dir / "metadata.json").read_text(encoding="utf-8"))
    runs["gen_dev_dense"] = {"meta": lr2_meta, "results": read_results(lr2_dir)}

    N = {"series": {s: runs[s]["meta"]["run_id"] for s in runs}, "commit": {s: runs[s]["meta"]["commit"][:7] for s in runs},
         "repeats": repeats, "selected": sel["selected"] if sel else None, "selected_name": NAMES[sel["selected"]] if sel else None,
         "selection_commit": sel["commit"][:7] if sel else None}
    tables = {}
    dev, ret = split["dev"], rets["dev"]
    dev_sc = [i for i in dev if labels[i] != "NOINFO"]

    # ---- проверка: ответы Dense из ЛР2 получены с теми же документами, промптом, моделью
    reuse = {"claims": 0, "same_top3": 0, "same_messages": 0}
    for rec in runs["gen_dev_dense"]["results"]:
        if rec["warmup"]:
            continue
        cid = rec["claim_id"]
        reuse["claims"] += 1
        reuse["same_top3"] += [x["doc_id"] for x in rec["retrieved"]] == docs_of(ret[str(cid)], "dense", 3)
        passed = [(corpus[p["doc_id"]], p["sentences"]) for p in rec["passed"]]
        reuse["same_messages"] += build_messages("rag", gold[cid]["claim"], passed) == rec["messages"]
    new = next((runs[s]["meta"] for s in ("gen_dev_rrf", "gen_dev_rrf_ce") if s in runs), None)
    if new:
        reuse["same_model"] = (Path(new["server"]["model_path"]).name == Path(lr2_meta["server"]["model_path"]).name
                               and new["server"]["build_info"] == lr2_meta["server"]["build_info"] and new["generation"] == lr2_meta["generation"])
    assert reuse["same_top3"] == reuse["same_messages"] == reuse["claims"] == len(dev), reuse
    assert reuse.get("same_model", True), "модель или параметры генерации отличаются от ЛР2: Dense на dev надо запускать заново"
    N["dense_reuse"] = reuse

    # ---- поиск на dev
    N["dev_search"] = {v: {str(k): search_metrics(ret, gold, dev_sc, v, k) for k in (3, 20)} for v in VARIANTS}

    def search_rows(data):
        return [[NAMES[v], f2(m["3"]["hit"]), f2(m["3"]["recall"]), f2(m["3"]["mrr"]), f2(m["20"]["recall"])] for v, m in data.items()]

    head = ["Вариант", "Hit@3", "Recall@3", "MRR@3", "Recall@20"]
    tables["dev_search_table"] = md_table(head, search_rows(N["dev_search"]))
    write_csv(out / "dev_search.csv", head, search_rows(N["dev_search"]))

    # ---- дополнительность Dense и BM25
    N["complement"] = {}
    rows = []
    for depth in (3, 20):
        groups = {"оба": [], "только Dense": [], "только BM25": [], "ни один": []}
        for i in dev_sc:
            d, b = hit(ret, gold, i, "dense", depth), hit(ret, gold, i, "bm25", depth)
            groups["оба" if d and b else "только Dense" if d else "только BM25" if b else "ни один"].append(i)
        N["complement"][str(depth)] = {}
        for name, ids in groups.items():
            kept = sum(hit(ret, gold, i, "rrf", 3) for i in ids)
            kept_ce = sum(hit(ret, gold, i, "rrf_ce", 3) for i in ids)
            N["complement"][str(depth)][name] = {"n": len(ids), "rrf_top3": kept, "rrf_ce_top3": kept_ce}
            rows.append([depth, name, len(ids), f"{kept} из {len(ids)}", f"{kept_ce} из {len(ids)}"])
    head = ["Глубина", "Нашли релевантный документ", "Утверждений", "RRF: в первой тройке", "RRF + CE: в первой тройке"]
    tables["complement_table"] = md_table(head, rows)
    write_csv(out / "complementarity.csv", head, rows)

    # ---- ответы
    summ, claims = {}, {}
    for s, run in runs.items():
        planned = split["holdout"] if "holdout" in s else dev
        summ[s], claims[s] = evaluate.summarize(run["results"], gold, planned)
    N["summary"] = summ
    dev_series = [(v, f"gen_dev_{v}") for v in ("dense", "rrf", "rrf_ce") if f"gen_dev_{v}" in runs]
    tables["dev_answers_table"] = answers_table(summ, [(NAMES[v], s) for v, s in dev_series])
    pairs = []
    for a, b in (("dense", "rrf"), ("dense", "rrf_ce"), ("rrf", "rrf_ce")):
        sa, sb = f"gen_dev_{a}", f"gen_dev_{b}"
        if sa in claims and sb in claims:
            p = evaluate.pairwise(claims[sa], claims[sb])
            N[f"pair_{a}_{b}"] = p
            pairs.append((f"{NAMES[a]} → {NAMES[b]}", p))
    tables["dev_pairs_table"] = pair_table(pairs)

    # ---- время поиска (dev, 90 запросов)
    t = metas["dev"]["times"]
    labels_t = [("dense_ms", "Кодирование запроса и плотный поиск"), ("bm25_ms", "BM25"), ("rrf_ms", "RRF (объединение двух списков)"),
                ("rerank_ms", "Переранжирование 20 пар (cross-encoder)")]
    rows = [[name, f2(t[k]["median"], 2), f"{f2(t[k]['min'], 2)} – {f2(t[k]['max'], 2)}", t[k]["n"]] for k, name in labels_t]
    head = ["Этап", "Медиана, мс", "Минимум – максимум, мс", "Запросов"]
    tables["time_table"] = md_table(head, rows)
    write_csv(out / "search_time.csv", head, rows)
    full = {"dense": ["dense_s"], "bm25": ["bm25_s"], "rrf": ["dense_s", "bm25_s", "rrf_s"], "rrf_ce": ["dense_s", "bm25_s", "rrf_s", "rerank_s"]}
    rows = []
    for v, keys in full.items():
        vals = sorted(sum(ret[str(i)]["times"][k] for k in keys) * 1000 for i in dev)
        med = (vals[len(vals) // 2] + vals[(len(vals) - 1) // 2]) / 2
        N.setdefault("variant_time_ms", {})[v] = {"median": med, "min": vals[0], "max": vals[-1]}
        rows.append([NAMES[v], f2(med, 1), f"{f2(vals[0], 1)} – {f2(vals[-1], 1)}"])
    tables["variant_time_table"] = md_table(["Вариант (все этапы)", "Медиана, мс", "Минимум – максимум, мс"], rows)
    N["times"] = t
    N["pairs"] = {p: metas[p]["pairs_scored"] for p in metas}
    N["cpu_load_search_pct"] = metas["dev"]["cpu_load_before_pct"]

    # ---- отложенная проверка
    if sel and "holdout" in rets:
        hret, hold = rets["holdout"], split["holdout"]
        hold_sc = [i for i in hold if labels[i] != "NOINFO"]
        N["holdout_counts"] = {c: sum(labels[i] == c for i in hold) for c in ("SUPPORT", "CONTRADICT", "NOINFO")}
        N["holdout_sc"] = len(hold_sc)
        chosen = sel["selected"]
        N["holdout_search"] = {v: {str(k): search_metrics(hret, gold, hold_sc, v, k) for k in (3, 20)} for v in ("dense", chosen)}
        rows = []
        for v in ("dense", chosen):
            for part, data in (("dev", N["dev_search"]), ("holdout", N["holdout_search"])):
                m = data[v]
                rows.append([NAMES[v], part, m["3"]["n"], f2(m["3"]["hit"]), f2(m["3"]["recall"]), f2(m["3"]["mrr"]), f2(m["20"]["recall"])])
        head = ["Вариант", "Часть", "Утверждений", "Hit@3", "Recall@3", "MRR@3", "Recall@20"]
        tables["holdout_search_table"] = md_table(head, rows)
        write_csv(out / "holdout_search.csv", head, rows)
        if "gen_holdout_dense" in runs and "gen_holdout_selected" in runs:
            spec = [("Dense, dev", "gen_dev_dense"), ("Dense, holdout", "gen_holdout_dense"),
                    (f"{NAMES[chosen]}, dev", f"gen_dev_{chosen}"), (f"{NAMES[chosen]}, holdout", "gen_holdout_selected")]
            spec = [(n, s) for n, s in spec if s in summ]
            tables["holdout_answers_table"] = answers_table(summ, spec)
            p = evaluate.pairwise(claims["gen_holdout_dense"], claims["gen_holdout_selected"])
            N["pair_holdout"] = p
            hp = [(f"holdout: Dense → {NAMES[chosen]} (все {p['n']})", p)]
            for c in ("SUPPORT", "CONTRADICT", "NOINFO"):
                a = {i: x for i, x in claims["gen_holdout_dense"].items() if x["gold"] == c}
                q = evaluate.pairwise(a, claims["gen_holdout_selected"])
                N[f"pair_holdout_{c}"] = q
                hp.append((f"holdout, {c} ({q['n']})", q))
            tables["holdout_pairs_table"] = pair_table(hp)
            delta = {}
            for part, a, b, sd in (("dev", "gen_dev_dense", f"gen_dev_{chosen}", N["dev_search"]),
                                   ("holdout", "gen_holdout_dense", "gen_holdout_selected", N["holdout_search"])):
                if b not in summ:
                    continue
                delta[part] = {"mrr3": sd[chosen]["3"]["mrr"] - sd["dense"]["3"]["mrr"], "recall3": sd[chosen]["3"]["recall"] - sd["dense"]["3"]["recall"],
                               "accuracy_pp": (summ[b]["accuracy"] - summ[a]["accuracy"]) * 100,
                               "link_pp": (summ[b]["link"]["rate"] - summ[a]["link"]["rate"]) * 100,
                               "contains_pp": (summ[b]["contains_rationale"]["share"] - summ[a]["contains_rationale"]["share"]) * 100}
            N["delta"] = delta
            sign = lambda x, nd: ("+" if x > 0 else "") + f2(x, nd)  # noqa: E731
            rows = [[part, sign(d["mrr3"], 3), sign(d["recall3"], 3), sign(d["contains_pp"], 1), sign(d["accuracy_pp"], 1), sign(d["link_pp"], 1)]
                    for part, d in delta.items()]
            tables["delta_table"] = md_table(["Часть", "ΔMRR@3", "ΔRecall@3", "Δ обоснование передано, п.п.", "ΔAccuracy, п.п.", "Δ верная ссылка, п.п."], rows)

    # ---- четыре случая на dev
    def rel(i):
        return [str(d) for d in gold[i]["evidence"]]

    def position(i, variant, doc):
        docs = docs_of(ret[str(i)], variant)
        return docs.index(doc) + 1 if doc in docs else None

    def record(i):
        rats = gold_rationales(gold[i])
        info = {"claim_id": i, "claim": gold[i]["claim"], "gold": labels[i], "relevant": rel(i),
                "ranks": {d: {v: position(i, v, d) for v in VARIANTS} for d in rel(i)},
                "top3": {v: docs_of(ret[str(i)], v, 3) for v in VARIANTS},
                "rrf_top3_detail": ret[str(i)]["lists"]["rrf"][:3],
                "rrf_relevant_detail": [x for x in ret[str(i)]["lists"]["rrf"] if x["doc_id"] in rats],
                "ce_top3_detail": ret[str(i)]["lists"]["rrf_ce"][:3],
                "gold_sentences": {d: [sorted(r) for r in rats[d]] for d in rats}, "answers": {}}
        for v, s in dev_series:
            r = next(x for x in runs[s]["results"] if not x["warmup"] and x["claim_id"] == i)
            c = claims[s][i]
            info["answers"][v] = {"passed": r["passed"], "raw": r["raw"], "pred": c["pred"], "correct": c["correct"],
                                  "contains": c["contains"], "link": c["link"], "parse_status": c["parse_status"]}
        return info

    cats = {
        "bm25_only": [i for i in dev_sc if hit(ret, gold, i, "bm25", 3) and not hit(ret, gold, i, "dense", 3)],
        "dense_only": [i for i in dev_sc if hit(ret, gold, i, "dense", 3) and not hit(ret, gold, i, "bm25", 3)],
        "rrf_changed": [i for i in dev_sc if set(docs_of(ret[str(i)], "rrf", 3)) != set(docs_of(ret[str(i)], "dense", 3))
                        and hit(ret, gold, i, "rrf", 3) != hit(ret, gold, i, "dense", 3)],
    }
    if "gen_dev_rrf" in claims and "gen_dev_rrf_ce" in claims:
        changed = [i for i in dev if claims["gen_dev_rrf"][i]["pred"] != claims["gen_dev_rrf_ce"][i]["pred"]]
        # сначала случаи с релевантными документами, где изменилась верность ответа
        changed.sort(key=lambda i: (labels[i] == "NOINFO", claims["gen_dev_rrf"][i]["correct"] == claims["gen_dev_rrf_ce"][i]["correct"]))
        cats["ce_changed_answer"] = changed
        N["ce_changed"] = {"n": len(changed),
                           "fixed": sum(not claims["gen_dev_rrf"][i]["correct"] and claims["gen_dev_rrf_ce"][i]["correct"] for i in changed),
                           "broken": sum(claims["gen_dev_rrf"][i]["correct"] and not claims["gen_dev_rrf_ce"][i]["correct"] for i in changed)}
    N["case_counts"] = {k: len(v) for k, v in cats.items()}
    chosen_ids = {}  # первое по порядку утверждение категории, ещё не разобранное в другой
    for k, v in cats.items():
        free = [i for i in v if i not in chosen_ids.values()]
        if free:
            chosen_ids[k] = free[0]
    N["case_ids"] = chosen_ids
    cases = {k: record(i) for k, i in chosen_ids.items()}
    (out / "cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")

    # MRR вырос, а ответ нет: сколько утверждений получили релевантный документ выше, но ответ не изменился
    if "gen_dev_rrf_ce" in claims:
        up = []
        for i in dev_sc:
            r = {d for d in rel(i)}
            a = R.retrieval_metrics(docs_of(ret[str(i)], "dense"), r, 3)["rr"]
            b = R.retrieval_metrics(docs_of(ret[str(i)], "rrf_ce"), r, 3)["rr"]
            if b > a:
                up.append(i)
        N["mrr_up"] = {"n": len(up), "same_answer": sum(claims["gen_dev_dense"][i]["pred"] == claims["gen_dev_rrf_ce"][i]["pred"] for i in up)}

    # ---- графики
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    metrics = [("Hit@3", "3", "hit"), ("Recall@3", "3", "recall"), ("MRR@3", "3", "mrr"), ("Recall@20", "20", "recall")]
    colors = ["#9DC3E6", "#C5E0B4", "#FFD966", "#F4B183"]
    for j, v in enumerate(VARIANTS):
        vals = [N["dev_search"][v][k][m] for _, k, m in metrics]
        ax.bar([x + (j - 1.5) * 0.2 for x in range(4)], vals, 0.2, label=NAMES[v], color=colors[j], edgecolor="black", lw=0.5)
        for x, val in enumerate(vals):
            ax.text(x + (j - 1.5) * 0.2, val + 0.01, f"{val:.2f}", ha="center", fontsize=6.5)
    ax.set_xticks(range(4), [m[0] for m in metrics]); ax.set_ylim(0, 1.12); ax.set_title("Поиск на dev (60 утверждений SUPPORT и CONTRADICT)")
    ax.legend(fontsize=8, ncol=4, loc="upper center"); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(out / "fig_search.png", dpi=150); plt.close(fig)
    if "delta" in N and "holdout" in N["delta"]:
        chosen = sel["selected"]
        fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.4))
        data = [("MRR@3", [N["dev_search"][v]["3"]["mrr"] for v in ("dense", chosen)], [N["holdout_search"][v]["3"]["mrr"] for v in ("dense", chosen)]),
                ("Accuracy", [summ["gen_dev_dense"]["accuracy"], summ[f"gen_dev_{chosen}"]["accuracy"]],
                 [summ["gen_holdout_dense"]["accuracy"], summ["gen_holdout_selected"]["accuracy"]])]
        for ax, (title, d, h) in zip(axes, data):
            for j, v in enumerate(("dense", chosen)):
                vals = [d[j], h[j]]
                ax.bar([x + (j - 0.5) * 0.36 for x in range(2)], vals, 0.36, label=NAMES[v], color=("#9DC3E6", "#F4B183")[j], edgecolor="black", lw=0.5)
                for x, val in enumerate(vals):
                    ax.text(x + (j - 0.5) * 0.36, val + 0.01, f"{val:.2f}", ha="center", fontsize=8)
            ax.set_xticks(range(2), ["dev", "holdout"]); ax.set_ylim(0, 1.15); ax.set_title(title); ax.grid(alpha=0.3, axis="y")
            ax.legend(fontsize=8, loc="upper center", ncol=2)
        fig.tight_layout(); fig.savefig(out / "fig_holdout.png", dpi=150); plt.close(fig)

    (out / "numbers.json").write_text(json.dumps(N, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "tables.md").write_text("\n\n".join(f"### {k}\n\n{v}" for k, v in tables.items()) + "\n", encoding="utf-8")

    template = out / "REPORT_template.md"
    if template.exists():
        class T(Template):
            delimiter = "$"
        flat = {}

        def put(prefix, obj):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    put(f"{prefix}_{k}" if prefix else str(k), v)
            elif isinstance(obj, float):
                flat[prefix] = f2(obj, 0 if abs(obj) >= 100 else 1 if abs(obj) >= 10 else 3 if abs(obj) < 1 else 2)
            else:
                flat[prefix] = obj
        put("", N)
        flat.update(tables)
        flat["cases_md"] = render_cases(cases, corpus)
        (out / "REPORT.md").write_text(T(template.read_text(encoding="utf-8")).substitute(flat), encoding="utf-8")
        print("Собран report/REPORT.md")

    mlflow = setup_mlflow("lr3")
    for old in mlflow.search_runs(experiment_names=["lr3"], filter_string="tags.role = 'report'", output_format="list"):
        mlflow.delete_run(old.info.run_id)
    with mlflow.start_run(run_name="report"):
        mlflow.set_tag("role", "report")
        mlflow.log_artifacts(str(out), artifact_path="report")
    for key in ("dev_search_table", "complement_table", "dev_answers_table", "dev_pairs_table", "variant_time_table", "holdout_search_table",
                "holdout_answers_table", "holdout_pairs_table", "delta_table"):
        if key in tables:
            print(f"\n### {key}\n{tables[key]}")
    return 0


def spans(numbers):
    """[0,1,2,3,5] -> «0–3, 5»."""
    out = []
    for n in sorted(numbers):
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ", ".join(str(a) if a == b else f"{a}–{b}" for a, b in out)


def render_cases(cases, corpus):
    titles = {"bm25_only": "BM25 нашёл то, что пропустил плотный поиск", "dense_only": "Плотный поиск нашёл то, что пропустил BM25",
              "rrf_changed": "RRF изменил первую тройку", "ce_changed_answer": "Переранжирование изменило ответ модели"}
    pos = lambda r: "нет в списке" if r is None else f"{r}-е место"  # noqa: E731
    parts = []
    for key, title in titles.items():
        parts.append(f"#### {title}")
        c = cases.get(key)
        if not c:
            parts.append("Такого случая в dev нет.\n")
            continue
        lines = [f"**Утверждение {c['claim_id']}** (эталон **{c['gold']}**): «{c['claim']}»"]
        for d, r in c["ranks"].items():
            lines.append(f"Релевантный документ {d} («{corpus[d]['title'][:90]}»): Dense — {pos(r['dense'])}, BM25 — {pos(r['bm25'])}, "
                         f"RRF — {pos(r['rrf'])}, после переранжирования — {pos(r['rrf_ce'])}.")
        for d, sets in c["gold_sentences"].items():
            lines.append(f"Эталонное обоснование в {d}: предложения " + " или ".join(spans(s) for s in sets) + ".")
        for x in c["rrf_relevant_detail"]:
            lines.append(f"Вклады RRF для {x['doc_id']}: Dense {f2(x['contrib']['dense'], 5)} + BM25 {f2(x['contrib']['bm25'], 5)} = {f2(x['score'], 5)}; "
                         "у первой тройки RRF: " + ", ".join(f"{y['doc_id']} {f2(y['score'], 5)}" for y in c["rrf_top3_detail"]) + ".")
        lines.append("Порядок cross-encoder (оценка, место в RRF): "
                     + ", ".join(f"{x['doc_id']} {f2(x['score'], 2)} ({x['rrf_rank']})" for x in c["ce_top3_detail"]) + ".")
        for v, a in c["answers"].items():
            passed = "; ".join(f"{p['doc_id']} [{spans(p['sentences'])}]" for p in a["passed"]) or "ничего"
            ctx = "" if a["contains"] is None else f"; обоснование передано: {'да' if a['contains'] else 'нет'}"
            link = "" if a["link"] is None else f", ссылка {'верная' if a['link'] else 'неверная'}"
            lines.append(f"{NAMES[v]}: переданы {passed}{ctx}; ответ {a['pred'] or a['parse_status']} ({'верно' if a['correct'] else 'неверно'}{link}).")
        parts.append("\n".join(f"- {x}" for x in lines) + "\n")
    return "\n".join(parts)


if __name__ == "__main__":
    sys.exit(main())
