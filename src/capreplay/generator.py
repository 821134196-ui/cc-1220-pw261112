"""本地数据集生成：事故组（观测有损）+ 对照组（完整记录）。

生成顺序保证“真值优先、观测后损”：
  1. 用完整到达流跑引擎，得到 ground truth（请求级状态、实例事件、逐秒序列）；
  2. 从 ground truth 投影出观测数据，再注入三类有损模式：
       - 请求日志：采集管道黑洞（整段丢失）+ 随机丢点；
       - 队列采样：周期性缺失 + 一整段缺口；
       - 指标：保留引擎产生的失真上报值（本身就带偏置与噪声）；
       - 实例事件：完整保留（就绪事件通常来自独立的控制面，可靠）。
  3. 对照组用不同种子生成结构相同的独立事件，全程完整记录，用于校准与检验。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .dataops import (
    COVERAGE,
    GROUND_TRUTH,
    INSTANCE_EVENTS,
    METRICS,
    QUEUE_SAMPLES,
    REQ_LOG,
    SCENARIO_JSON,
    config_to_dict,
    ensure_dir,
    event_to_dict,
    poisson,
    write_json,
    write_jsonl,
)
from .engine import simulate
from .model import RequestStatus, SimConfig, SimulationResult


@dataclass
class ArrivalPhase:
    start: int
    end: int
    rate: float          # 平均每秒到达数
    work_lo: float = 0.06
    work_hi: float = 0.14


@dataclass
class LossPattern:
    """观测数据缺失模式。"""
    log_blackouts: list[tuple[int, int]] = field(default_factory=list)  # 日志黑洞区间
    log_random_drop: float = 0.08            # 黑洞外的随机丢点率
    queue_gap: tuple[int, int] | None = None  # 队列采样整段缺口
    queue_random_drop: float = 0.15          # 队列采样随机缺失率


# ---- 事故场景：一次典型的容量不足 ----
INCIDENT_PROFILE = [
    ArrivalPhase(0, 240, 12.0),
    ArrivalPhase(240, 360, 28.0),     # 缓慢爬升
    ArrivalPhase(360, 540, 95.0),     # 尖峰：4 实例容量 40/s，严重过载
    ArrivalPhase(540, 780, 72.0),     # 高位平台
    ArrivalPhase(780, 1020, 40.0),    # 回落
    ArrivalPhase(1020, 1800, 14.0),   # 恢复正常
]
INCIDENT_LOSS = LossPattern(
    log_blackouts=[(430, 510), (610, 665)],   # 尖峰期两段日志管道黑洞
    log_random_drop=0.08,
    queue_gap=(470, 535),                      # 队列指标一整段缺口
    queue_random_drop=0.15,
)

# 对照组：结构相近但独立的完整记录事件
CONTROL_PROFILE = [
    ArrivalPhase(0, 240, 11.0),
    ArrivalPhase(240, 360, 26.0),
    ArrivalPhase(360, 540, 90.0),
    ArrivalPhase(540, 780, 68.0),
    ArrivalPhase(780, 1020, 38.0),
    ArrivalPhase(1020, 1800, 13.0),
]


def build_arrivals(profile: list[ArrivalPhase], duration: int, rng: random.Random):
    """按分段速率生成泊松到达流与每请求 work。"""
    arrivals = [[] for _ in range(duration)]
    work = []
    rid = 0
    for t in range(duration):
        phase = next((p for p in profile if p.start <= t < p.end), profile[-1])
        for _ in range(poisson(rng, phase.rate)):
            arrivals[t].append(rid)
            work.append(rng.uniform(phase.work_lo, phase.work_hi))
            rid += 1
    return arrivals, work


def schedule_delay(rng: random.Random, lo: float = 20.0, hi: float = 45.0):
    def _fn(decision_t: int, r: random.Random) -> float:
        return r.uniform(lo, hi)
    return _fn


def run_truth(profile, config: SimConfig, seed: int) -> tuple[SimulationResult, list, list]:
    """生成完整真值回放（内部自动扩缩容模式）。"""
    rng = random.Random(seed)
    arrivals, work = build_arrivals(profile, config.duration, rng)
    res = simulate(
        arrivals, work, config,
        schedule_delay_fn=schedule_delay(rng),
        rng=random.Random(seed + 999),
    )
    return res, arrivals, work


def _in_blackout(t: int, blackouts: list[tuple[int, int]]) -> bool:
    return any(lo <= t < hi for lo, hi in blackouts)


def emit_incident_observations(
    out_dir: str,
    res: SimulationResult,
    arrivals: list,
    work: list,
    loss: LossPattern,
    seed: int,
) -> dict:
    """从真值投影出有损观测数据，并写出覆盖标记。"""
    ensure_dir(out_dir)
    rng = random.Random(seed + 5000)
    n_req = len(work)

    # 重建每请求的观测行（真值状态 -> 观测日志）
    def req_rows():
        for rid in range(n_req):
            t = res.req_arrival[rid]
            if _in_blackout(t, loss.log_blackouts):
                continue  # 整段黑洞：这些请求在观测日志里彻底消失
            if rng.random() < loss.log_random_drop:
                continue  # 随机丢点
            status = res.req_status[rid]
            row = {
                "id": f"r{rid:07d}",
                "t": t,
                "work": round(work[rid], 4),
                "status": status,
            }
            if status == RequestStatus.SERVED.value:
                row["wait"] = round(res.req_wait[rid], 3)
            yield row

    n_log = write_jsonl(f"{out_dir}/{REQ_LOG}", req_rows())

    # 队列采样：每秒一个采样点，注入缺口与随机缺失
    def queue_rows():
        for t in range(res.config.duration):
            if loss.queue_gap and loss.queue_gap[0] <= t < loss.queue_gap[1]:
                continue
            if rng.random() < loss.queue_random_drop:
                continue
            yield {"t": t, "qlen": res.qlen_end[t],
                   "ready": res.ready_count[t], "warming": res.warming_count[t]}

    n_q = write_jsonl(f"{out_dir}/{QUEUE_SAMPLES}", queue_rows())

    # 实例事件：完整保留
    n_ev = write_jsonl(
        f"{out_dir}/{INSTANCE_EVENTS}",
        (event_to_dict(e) for e in res.events),
    )

    # 指标：保留失真上报序列（逐秒完整，体现偏置与噪声），同时给真值供对照
    def metric_rows():
        for t in range(res.config.duration):
            yield {
                "t": t,
                "reported_util": round(res.reported_util[t], 4),
                "ema_util": round(res.ema_util[t], 4),
                "true_util": round(res.true_util[t], 4),  # 对照组才有，事故组删除该字段
            }

    # 事故组只能看到 reported/ema，true_util 属于内部真值
    def metric_rows_observed():
        for row in metric_rows():
            yield {"t": row["t"], "reported_util": row["reported_util"],
                   "ema_util": row["ema_util"]}

    n_m = write_jsonl(f"{out_dir}/{METRICS}", metric_rows_observed())

    # 覆盖标记：显式记录哪些区间的哪类数据缺失（推断器据此给区间而非点估）
    def coverage_rows():
        for lo, hi in loss.log_blackouts:
            yield {"kind": "request_log", "start": lo, "end": hi, "reason": "pipeline_blackout"}
        if loss.queue_gap:
            yield {"kind": "queue_sample", "start": loss.queue_gap[0],
                   "end": loss.queue_gap[1], "reason": "collector_gap"}
        yield {"kind": "request_log", "start": 0, "end": res.config.duration,
               "reason": f"random_drop_{loss.log_random_drop}"}
        yield {"kind": "queue_sample", "start": 0, "end": res.config.duration,
               "reason": f"random_drop_{loss.queue_random_drop}"}

    write_jsonl(f"{out_dir}/{COVERAGE}", coverage_rows())
    return {"request_log_rows": n_log, "queue_sample_rows": n_q,
            "instance_event_rows": n_ev, "metric_rows": n_m}


def emit_control_observations(out_dir: str, res: SimulationResult,
                              arrivals: list, work: list) -> dict:
    """对照组：完整记录，无缺失。"""
    ensure_dir(out_dir)

    def req_rows():
        for rid in range(len(work)):
            t = res.req_arrival[rid]
            status = res.req_status[rid]
            row = {"id": f"r{rid:07d}", "t": t,
                   "work": round(work[rid], 4), "status": status}
            if status == RequestStatus.SERVED.value:
                row["wait"] = round(res.req_wait[rid], 3)
            yield row

    n_log = write_jsonl(f"{out_dir}/{REQ_LOG}", req_rows())
    n_q = write_jsonl(
        f"{out_dir}/{QUEUE_SAMPLES}",
        ({"t": t, "qlen": res.qlen_end[t], "ready": res.ready_count[t],
          "warming": res.warming_count[t]}
         for t in range(res.config.duration)),
    )
    n_ev = write_jsonl(
        f"{out_dir}/{INSTANCE_EVENTS}",
        (event_to_dict(e) for e in res.events),
    )
    # 对照组保留 true_util，作为校准基准
    n_m = write_jsonl(
        f"{out_dir}/{METRICS}",
        ({"t": t, "reported_util": round(res.reported_util[t], 4),
          "ema_util": round(res.ema_util[t], 4),
          "true_util": round(res.true_util[t], 4)}
         for t in range(res.config.duration)),
    )
    return {"request_log_rows": n_log, "queue_sample_rows": n_q,
            "instance_event_rows": n_ev, "metric_rows": n_m}


def emit_ground_truth(out_dir: str, res: SimulationResult,
                      arrivals: list, work: list, tag: str) -> None:
    """写出完整真值（仅本地分析/检验用，不作为观测数据）。"""
    ensure_dir(out_dir)
    gt = {
        "tag": tag,
        "summary": {
            "arrivals": res.total_arrivals,
            "served": res.total_served,
            "timeouts": res.total_timeouts,
            "rejected": res.total_rejected,
            "shed": res.total_shed,
            "failures": res.total_failures,
            "stabilization_t": res.stabilization_t,
            "last_failure_t": res.last_failure_t,
            "instance_seconds": round(res.instance_seconds, 1),
            "warm_instance_seconds": round(res.warm_instance_seconds, 1),
            "peak_instances": res.peak_instances,
        },
        "per_second": {
            "arrivals": res.arrivals,
            "served": res.served,
            "timeouts": res.timeouts,
            "rejected": res.rejected,
            "shed": res.shed,
            "qlen": res.qlen_end,
            "ready": res.ready_count,
            "warming": res.warming_count,
        },
        "request_status": res.req_status,
        "request_arrival": res.req_arrival,
    }
    write_json(f"{out_dir}/{GROUND_TRUTH}", gt)


def generate_dataset(base_dir: str, seed: int = 20261130) -> dict:
    """生成完整数据集：incident/（有损）+ control/（完整）+ 场景元数据。"""
    ensure_dir(base_dir)
    config = SimConfig()

    # 事故组真值
    inc_res, inc_arr, inc_work = run_truth(INCIDENT_PROFILE, config, seed)
    inc_dir = f"{base_dir}/incident"
    obs = emit_incident_observations(inc_dir, inc_res, inc_arr, inc_work,
                                     INCIDENT_LOSS, seed)
    emit_ground_truth(inc_dir, inc_res, inc_arr, inc_work, "incident")

    # 对照组真值（独立种子，完整记录）
    ctl_res, ctl_arr, ctl_work = run_truth(CONTROL_PROFILE, config, seed + 101)
    ctl_dir = f"{base_dir}/control"
    ctl_obs = emit_control_observations(ctl_dir, ctl_res, ctl_arr, ctl_work)
    emit_ground_truth(ctl_dir, ctl_res, ctl_arr, ctl_work, "control")

    meta = {
        "seed": seed,
        "config": config_to_dict(config),
        "incident": {
            "loss_pattern": {
                "log_blackouts": [list(x) for x in INCIDENT_LOSS.log_blackouts],
                "log_random_drop": INCIDENT_LOSS.log_random_drop,
                "queue_gap": list(INCIDENT_LOSS.queue_gap) if INCIDENT_LOSS.queue_gap else None,
                "queue_random_drop": INCIDENT_LOSS.queue_random_drop,
            },
            "observed_rows": obs,
            "truth_summary": _summary(inc_res),
        },
        "control": {
            "loss_pattern": None,
            "observed_rows": ctl_obs,
            "truth_summary": _summary(ctl_res),
        },
    }
    write_json(f"{base_dir}/{SCENARIO_JSON}", meta)
    return meta


def _summary(res: SimulationResult) -> dict:
    return {
        "arrivals": res.total_arrivals,
        "served": res.total_served,
        "timeouts": res.total_timeouts,
        "rejected": res.total_rejected,
        "failures": res.total_failures,
        "stabilization_t": res.stabilization_t,
        "peak_instances": res.peak_instances,
        "instance_seconds": round(res.instance_seconds, 1),
    }
