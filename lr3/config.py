"""Загрузка и проверка конфигурации серии генерации."""
import copy
from pathlib import Path

import yaml

VARIANTS = ("dense", "bm25", "rrf", "rrf_ce", "selected")  # selected — вариант из selection.json
SPLITS = ("dev", "holdout", "train_check")


class ConfigError(ValueError):
    """Конфигурация некорректна: запуск не начинается."""


# бюджет, k, max_tokens и промпты — как в ЛР2: меняется только, какие три документа получает сборщик контекста
DEFAULTS = {
    "experiment": "lr3",
    "series": "debug",
    "mode": "rag",
    "variant": None,
    "k": 3,
    "budget": 2048,
    "max_tokens": 128,
    "split": "dev",
    "expected_slots": 1,
    "endpoint_file": "endpoint.yaml",
}


def deep_merge(base, override):
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def validate(cfg):
    errors = []
    if cfg.get("mode") != "rag":
        errors.append(f"mode в ЛР3 всегда rag, получено {cfg.get('mode')!r}")
    if cfg.get("variant") not in VARIANTS:
        errors.append(f"variant должен быть одним из {VARIANTS}, получено {cfg.get('variant')!r}")
    if cfg.get("k") != 3:
        errors.append(f"k в ЛР3 равен 3 (как в ЛР2), получено {cfg.get('k')!r}")
    if cfg.get("budget") != 2048:
        errors.append(f"budget в ЛР3 равен 2048 (как в ЛР2): сравнение при разных бюджетах некорректно, получено {cfg.get('budget')!r}")
    if not _is_int(cfg.get("max_tokens")) or cfg["max_tokens"] < 1:
        errors.append(f"max_tokens должен быть целым >= 1, получено {cfg.get('max_tokens')!r}")
    if cfg.get("split") not in SPLITS:
        errors.append(f"split должен быть одним из {SPLITS}, получено {cfg.get('split')!r}")
    ep = cfg.get("endpoint", {})
    for key in ("base_url", "server_root", "model"):
        if not isinstance(ep.get(key), str) or not ep[key]:
            errors.append(f"endpoint.{key} должен быть непустой строкой, получено {ep.get(key)!r}")
    t = cfg.get("generation", {}).get("temperature")
    if not isinstance(t, (int, float)) or isinstance(t, bool) or t < 0:
        errors.append(f"generation.temperature должна быть задана явно и >= 0, получено {t!r}")
    if errors:
        raise ConfigError("Некорректная конфигурация:\n  - " + "\n  - ".join(errors))
    return cfg


def load_config(path, overrides=None, root=None):
    root = Path(root) if root else Path.cwd()
    with open(Path(path), encoding="utf-8") as f:
        from_file = yaml.safe_load(f) or {}
    cfg = deep_merge(DEFAULTS, from_file)
    cfg = deep_merge(cfg, overrides or {})
    with open(root / cfg["endpoint_file"], encoding="utf-8") as f:
        endpoint = yaml.safe_load(f) or {}
    cfg["endpoint"] = deep_merge(endpoint.get("endpoint", {}), cfg.get("endpoint", {}))
    cfg["generation"] = deep_merge(endpoint.get("generation", {}), cfg.get("generation", {}))
    return validate(cfg)
