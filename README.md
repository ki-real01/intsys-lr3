# ЛР3. Улучшение поиска в RAG: BM25, объединение выдач и переранжирование

Курс «Интеллектуальные системы», задание: [dm780009/intsys](https://github.com/dm780009/intsys), `LR3_rag_retrieval.pdf`.

**Вопрос работы:** какие ошибки плотного поиска исправляют BM25, объединение выдач (RRF) и переранжирование cross-encoder — и доходит ли это до ответа модели?

Система, данные, разбиение, промпты, JSON Schema, бюджет 2048 токенов и k = 3 — из ЛР2 ([intsys-lr2](https://github.com/ki-real01/intsys-lr2)),
сервер модели — из ЛР1 ([intsys-lr1](https://github.com/ki-real01/intsys-lr1)). Прогноз и правило выбора — [hypothesis.md](hypothesis.md), отчёт — [report/REPORT.md](report/REPORT.md).

## Структура

| Файл | Что делает |
|------|------------|
| `search.py` | четыре списка по 20 документов (Dense, BM25, RRF, RRF + CE) и время каждого этапа → `data/retrieval/<split>.json` |
| `run.py` | **одна серия генерации** на dev или holdout с первыми тремя документами выбранного варианта |
| `select_variant.py` | выбор варианта на dev по правилу → `selection.json` (до поиска на holdout) |
| `make_report.py` | таблицы, графики, четыре разобранных случая и `report/REPORT.md` из сохранённых результатов |
| `lr3/bm25.py`, `lr3/fusion.py`, `lr3/dense.py`, `lr3/rerank.py` | четыре варианта поиска |
| `lr3/data.py`, `context.py`, `prompts.py`, `parse.py`, `evaluate.py` | перенесены из ЛР2 без изменения поведения |
| `configs/search.yaml` | параметры поиска и правило выбора; `configs/gen_*.yaml` — серии генерации |
| `data/lr2_dense_run/` | серия ЛР2 `exp1_rag_k3` (ответы с плотным поиском на dev) и первые 5 документов ЛР2 для проверки |
| `tests/` | проверки: BM25 на трёх документах «вручную», RRF, переранжирование, правило выбора |

## Установка (Windows, PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Данные SciFact (`data/scifact/`) и матрица векторов (`data/index/embeddings.npy`) — те же файлы, что в ЛР2 (SHA-256 в `data/manifest.json`):
скопировать из папки ЛР2 или получить там же командами `prepare_data.py` и `build_index.py`.
Cross-encoder (около 92 МБ) скачивается один раз:

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download('cross-encoder/ms-marco-MiniLM-L6-v2', revision='233902d25c440f23af6f7d6e94d2946bac0bee0a', allow_patterns=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt'])"
python -m pytest -q
```

## Запуск (порядок важен)

Сервер модели: в репозитории `intsys-lr1` — `python serve.py start --slots 1 --threads 12`. Итоговые запуски требуют закоммиченного кода.

```powershell
python search.py --split dev                       # закоммитить data/retrieval/dev*.json
python run.py --config configs/gen_dev_rrf.yaml    # 90 вызовов
python run.py --config configs/gen_dev_rrf_ce.yaml # 90 вызовов
python select_variant.py                           # закоммитить selection.json
python search.py --split holdout                   # закоммитить data/retrieval/holdout*.json
python run.py --config configs/gen_holdout_dense.yaml     # 210 вызовов, один раз
python run.py --config configs/gen_holdout_selected.yaml  # 210 вызовов, один раз
python make_report.py
```

Ответы с плотным поиском на dev берутся из ЛР2 (модель, промпты и бюджет не менялись; проверяется в `make_report.py`).

## MLflow

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Эксперимент `lr3`. `runs/`, `mlflow.db`, `mlruns/` в git не лежат и сдаются архивом `lr3_artifacts.zip`.
