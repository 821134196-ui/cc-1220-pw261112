"""时间线与失真量化：把调度延迟、指标失真、服务回稳串成可审计的事件链。"""

from __future__ import annotations

from dataclasses import dataclass

from .dataops import read_jsonl
from .model import SimConfig


@dataclass
class TimelineEvent:
    t: float
    kind: str
    detail: str


def build_timeline(data_dir: str, config: SimConfig) -> dict:
    metrics = read_jsonl(f"{data_dir}/metrics.jsonl")
    events = read_jsonl(f"{data_dir}/instance_events.jsonl")

    # ---- 指标失真量化：reported/ema 相对 true 的偏差 ----
    has_true = any("true_util" in m for m in metrics)
    distortion = _quantify_distortion(metrics, has_true)

    # ---- 调度延迟：decision -> launch 的差 ----
    schedule = [round(e["launch_t"] - e["decision_t"], 1)
                for e in events if e.get("source") != "initial"]
    # ---- 预热时长：launch -> ready ----
    warmups = [round(e["ready_t"] - e["launch_t"], 1)
               for e in events if e.get("source") != "initial"]

    # ---- 决策滞后链：真实越阈值 -> EMA越阈值 -> 决策 -> 启动 -> 就绪 ----
    chain = _decision_chain(metrics, events, config)

    return {
        "distortion": distortion,
        "schedule_delay": {
            "samples": len(schedule),
            "min": min(schedule) if schedule else None,
            "median": sorted(schedule)[len(schedule) // 2] if schedule else None,
            "max": max(schedule) if schedule else None,
            "mean": round(sum(schedule) / len(schedule), 1) if schedule else None,
        },
        "warmup_seconds": {
            "min": min(warmups) if warmups else None,
            "max": max(warmups) if warmups else None,
        },
        "decision_chain": chain,
    }


def _quantify_distortion(metrics: list[dict], has_true: bool) -> dict:
    if not has_true:
        # 事故组无 true_util，只能描述上报序列本身的特征
        rep = [m["reported_util"] for m in metrics]
        return {
            "true_available": False,
            "note": "事故组无真实利用率，失真幅度只能由对照组/引擎模型界定",
            "reported_mean": round(sum(rep) / len(rep), 4),
            "reported_saturated_seconds": sum(1 for x in rep if x >= 0.999),
        }
    diffs = [m["reported_util"] - m["true_util"] for m in metrics]
    abs_diffs = [abs(d) for d in diffs]
    pos = [d for d in diffs if d > 0.01]
    return {
        "true_available": True,
        "mean_abs_error": round(sum(abs_diffs) / len(abs_diffs), 4),
        "p90_abs_error": round(sorted(abs_diffs)[int(len(abs_diffs) * 0.9)], 4),
        "max_abs_error": round(max(abs_diffs), 4),
        "positive_bias_seconds": len(pos),
        "mean_positive_bias": round(sum(pos) / len(pos), 4) if pos else 0.0,
    }


def _decision_chain(metrics: list[dict], events: list[dict],
                    config: SimConfig) -> list[dict]:
    """还原首个扩容决策的完整滞后链。

    事故组指标无 true_util（采集侧本就看不到真实利用率），第一阶段标记为
    不可观测；此时用 reported 首次达到饱和(>=0.99)的时刻给出一个有依据的
    近似下界，并在 stage 名上显式区分，绝不冒充真值。
    """
    target = config.target_util
    has_true = any("true_util" in m for m in metrics)
    true_cross = None
    if has_true:
        true_cross = next((m["t"] for m in metrics
                           if m.get("true_util", 0) > target), None)
    ema_cross = next((m["t"] for m in metrics if m["ema_util"] > target), None)
    # 事故组的可观测近似：上报利用率首次饱和
    saturate_t = next((m["t"] for m in metrics
                       if m["reported_util"] >= 0.99), None)
    scaled = sorted((e for e in events if e.get("source") != "initial"),
                    key=lambda e: e["decision_t"])
    if not scaled:
        return []
    first = scaled[0]
    if has_true:
        first_stage = {"stage": "真实利用率越阈值", "t": true_cross,
                       "observable": True}
    else:
        first_stage = {
            "stage": "真实利用率越阈值（不可观测）",
            "t": None, "observable": False,
            "note": f"采集侧无真值；上报利用率首次饱和于 t={saturate_t}s，"
                    f"可作为越阈时刻的近似下界",
        }
    chain = [
        first_stage,
        {"stage": "失真EMA越阈值(可决策)", "t": ema_cross, "observable": True},
        {"stage": "扩容决策", "t": round(first["decision_t"], 1), "observable": True},
        {"stage": "实例启动(调度延迟结束)", "t": round(first["launch_t"], 1),
         "observable": True},
        {"stage": "预热结束开始承载", "t": round(first["ready_t"], 1),
         "observable": True},
    ]
    # 计算相邻滞后（None 不计算）
    for i in range(1, len(chain)):
        if chain[i]["t"] is not None and chain[i - 1]["t"] is not None:
            chain[i]["lag_from_prev"] = round(
                chain[i]["t"] - chain[i - 1]["t"], 1)
    return chain


def ascii_timeline(per_second: dict, config: SimConfig, width: int = 90) -> str:
    """把到达/队列/故障/就绪实例压成一条 ASCII 时间线，便于终端审阅。"""
    T = config.duration
    bucket = max(1, T // width)
    lines = []
    series = [
        ("到达/s", per_second["arrivals"], "#"),
        ("队列长度", per_second["qlen"], "█"),
        ("故障/s", [a + b for a, b in zip(per_second["timeouts"],
                                          per_second["rejected"])], "x"),
        ("就绪实例", per_second["ready"], "."),
    ]
    for name, vals, mark in series:
        peak = max(vals) or 1
        row = []
        for i in range(0, T, bucket):
            chunk = vals[i:i + bucket]
            v = sum(chunk) / len(chunk)
            row.append(mark if v > peak * 0.05 else " ")
        lines.append(f"{name:<8} |{''.join(row)}| peak={peak}")
    axis = "         " + " " + "".join(
        str((i * bucket) // 100 % 10) if (i * bucket) % 200 == 0 else " "
        for i in range(width))
    lines.append(axis)
    lines.append(f"         0s{' ' * (width - 12)}{T}s（每格≈{bucket}s）")
    return "\n".join(lines)
