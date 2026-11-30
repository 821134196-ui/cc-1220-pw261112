"""三类反事实场景的构造与配对回放。

所有反事实都与“基线回放”使用同一条重建到达曲线、同一份 work、同一个引擎，
只改动一个干预变量，从而得到干净的配对差（counterfactual - baseline）。

干预口径：
  1) 延迟扩容 scale_delay：把所有非初始实例的决策/启动/就绪整体后移 delta。
     归因含义——“调度链路再慢 delta 秒，会多损失多少”，即当前调度延迟
     已经解释掉的故障的边际敏感性。
  2) 提前扩容 early_scale：整体前移 delta，但预热时长不变（ready 随 launch
     一起前移），且不允许早于 t=0 启动。受预热约束，提前量小于预热残余时
     产能不会更早释放。
  3) 流量卸载 traffic_shed：在故障窗口按比例确定性丢弃到达流量。卸载本身
     是用户侧损失（计入 total_bad），资源代价体现为需要的实例秒变化。
"""

from __future__ import annotations

from dataclasses import dataclass

from .engine import make_initial_events, shift_events, simulate
from .model import InstanceEvent, SimConfig, SimulationResult


@dataclass
class CounterfactualSpec:
    name: str
    kind: str           # scale_delay | early_scale | traffic_shed
    param: float        # delta 秒，或卸载比例
    label: str


def _non_initial(events: list[InstanceEvent]) -> list[InstanceEvent]:
    return [e for e in events if e.source != "initial"]


def baseline_events(config: SimConfig, observed_events: list[InstanceEvent]) -> list[InstanceEvent]:
    """基线事件 = 观测到的初始实例 + 观测到的扩容事件（就绪表完整可靠）。"""
    initial = [e for e in observed_events if e.source == "initial"]
    if not initial:
        initial = make_initial_events(config)
    scaled = _non_initial(observed_events)
    return initial + scaled


def run_baseline(arrivals, work, config, events, rng) -> SimulationResult:
    return simulate(arrivals, work, config, explicit_events=events, rng=rng)


def run_scale_delay(arrivals, work, config, base_events, delta, rng) -> SimulationResult:
    """延迟扩容：仅平移非初始实例，初始实例不动。"""
    initial = [e for e in base_events if e.source == "initial"]
    scaled = _non_initial(base_events)
    shifted = shift_events(scaled, delta, config, id_prefix="delay")
    return simulate(arrivals, work, config,
                    explicit_events=initial + shifted, rng=rng)


def run_early_scale(arrivals, work, config, base_events, delta, rng) -> SimulationResult:
    """提前扩容：整体前移，预热时长保留，启动不早于 0。"""
    initial = [e for e in base_events if e.source == "initial"]
    scaled = _non_initial(base_events)
    shifted = shift_events(scaled, -delta, config, id_prefix="early")
    return simulate(arrivals, work, config,
                    explicit_events=initial + shifted, rng=rng)


def run_traffic_shed(arrivals, work, config, base_events, fraction,
                     window, rng) -> SimulationResult:
    """流量卸载：在 window=(start,end) 内按 fraction 确定性卸载。"""
    T = config.duration
    shed = [0.0] * T
    lo, hi = window
    for t in range(max(0, lo), min(T, hi)):
        shed[t] = fraction
    return simulate(arrivals, work, config, explicit_events=base_events,
                    shed_fraction_by_t=shed, rng=rng)


def failure_window(res: SimulationResult) -> tuple[int, int]:
    """故障窗口：第一个到最后一个故障秒（用于卸载窗口选择）。"""
    first = None
    for t in range(len(res.timeouts)):
        if res.timeouts[t] > 0 or res.rejected[t] > 0:
            first = t
            break
    last = res.last_failure_t
    if first is None or last is None:
        return (0, 0)
    return (first, last + 1)


def resource_delta(base: SimulationResult, cf: SimulationResult) -> dict:
    """资源代价的配对差。正值=反事实更贵。"""
    return {
        "instance_seconds_delta": round(cf.instance_seconds - base.instance_seconds, 1),
        "warm_instance_seconds_delta": round(
            cf.warm_instance_seconds - base.warm_instance_seconds, 1),
        "peak_instances_delta": cf.peak_instances - base.peak_instances,
        "shed_requests": cf.total_shed,
        "stabilization_t_delta": (
            (cf.stabilization_t - base.stabilization_t)
            if (cf.stabilization_t is not None and base.stabilization_t is not None)
            else None
        ),
    }
