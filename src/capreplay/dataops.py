"""数据 I/O 与采样工具。

数据文件全部为 JSON/JSONL，放在与源码隔离的数据目录中。
读取一律用标准库 json，配合入口的 -I 模式，避免数据目录中的同名模块被导入。
"""

from __future__ import annotations

import gzip
import json
import math
import os
from typing import Iterator

from .model import InstanceEvent, SimConfig

# ---- 文件名约定 ----
REQ_LOG = "request_log.jsonl"
QUEUE_SAMPLES = "queue_samples.jsonl"
INSTANCE_EVENTS = "instance_events.jsonl"
METRICS = "metrics.jsonl"
GROUND_TRUTH = "ground_truth.json"
SCENARIO_JSON = "scenario.json"
COVERAGE = "coverage.jsonl"          # 缺失采样的覆盖标记


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_jsonl(path: str, rows: Iterator[dict]) -> int:
    n = 0
    with gzip.open(path, "wt", encoding="utf-8") if path.endswith(".gz") else \
            open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            fh.write("\n")
            n += 1
    return n


def read_jsonl(path: str) -> list[dict]:
    out = []
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def write_json(path: str, obj: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)


def read_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def event_to_dict(ev: InstanceEvent) -> dict:
    return {
        "id": ev.id,
        "decision_t": round(ev.decision_t, 3),
        "launch_t": round(ev.launch_t, 3),
        "ready_t": round(ev.ready_t, 3),
        "warmup": round(ev.warmup, 3),
        "source": ev.source,
    }


def event_from_dict(d: dict) -> InstanceEvent:
    return InstanceEvent(
        id=d["id"],
        decision_t=float(d["decision_t"]),
        launch_t=float(d["launch_t"]),
        ready_t=float(d["ready_t"]),
        warmup=float(d.get("warmup", 90.0)),
        source=d.get("source", "autoscaler"),
    )


def config_to_dict(cfg: SimConfig) -> dict:
    return {
        "duration": cfg.duration,
        "cap_per_instance": cfg.cap_per_instance,
        "warmup": cfg.warmup,
        "qmax": cfg.qmax,
        "timeout": cfg.timeout,
        "eval_interval": cfg.eval_interval,
        "metric_lag": cfg.metric_lag,
        "target_util": cfg.target_util,
        "scale_step": cfg.scale_step,
        "max_instances": cfg.max_instances,
        "cooldown": cfg.cooldown,
        "ema_alpha": cfg.ema_alpha,
        "warmup_bias_peak": cfg.warmup_bias_peak,
        "initial_instances": cfg.initial_instances,
        "stabilize_window": cfg.stabilize_window,
        "stabilize_qlen": cfg.stabilize_qlen,
    }


def config_from_dict(d: dict) -> SimConfig:
    fields = SimConfig.__dataclass_fields__
    return SimConfig(**{k: v for k, v in d.items() if k in fields})


def poisson(rng, lam: float) -> int:
    """Knuth 泊松采样（lam 在每秒请求量级，直接法足够快）。"""
    if lam <= 0:
        return 0
    L = math.exp(-lam)
    k = 0
    p = 1.0
    while True:
        k += 1
        p *= rng.random()
        if p <= L:
            return k - 1


def weighted_choice(rng, items: list, weights: list):
    total = sum(weights)
    r = rng.random() * total
    upto = 0.0
    for item, w in zip(items, weights):
        upto += w
        if r <= upto:
            return item
    return items[-1]
