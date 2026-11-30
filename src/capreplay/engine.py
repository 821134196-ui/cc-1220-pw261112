"""离散时间回放引擎。

每秒按固定顺序推进：
  1) 清理队列中超时请求；
  2) 到达请求先经过反事实卸载，再尝试入队（队列满则拒收）；
  3) 就绪实例按容量从队首服务（FIFO，按 work 扣减）；
  4) 计算真实利用率与失真上报利用率（含抓取延迟与预热偏置），更新 EMA；
  5) 自动扩缩容基于“滞后的失真 EMA”做决策，新实例经调度延迟后启动、再经历预热。

引擎同时支持两种实例来源：
  - 内部自动扩缩容（生成真值 / 对照组用）；
  - 外部显式事件（对观测到的扩容做平移等反事实用，保证配对比较口径一致）。
"""

from __future__ import annotations

import math
from collections import deque

from .model import (
    InstanceEvent,
    RequestStatus,
    SimConfig,
    SimulationResult,
)


def _warmup_bias_factor(progress: float) -> float:
    """预热进程 [0,1] 上的偏置形状：两端为 0，中段最大。"""
    if not 0.0 < progress < 1.0:
        return 0.0
    return math.sin(math.pi * progress)


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def simulate(
    arrivals_by_t: list[list[int]],
    work: list[float],
    config: SimConfig,
    *,
    schedule_delay_fn=None,
    explicit_events: list[InstanceEvent] | None = None,
    shed_fraction_by_t: list[float] | None = None,
    rng=None,
) -> SimulationResult:
    """运行一次完整回放。

    arrivals_by_t[t]：第 t 秒到达的请求 id 列表；
    work[id]：请求占用一个实例的秒数；
    schedule_delay_fn(decision_t, rng) -> 调度延迟秒数（内部自动扩缩容时使用）；
    explicit_events：给定后关闭内部自动扩缩容，完全按事件驱动实例；
    shed_fraction_by_t[t]：第 t 秒按比例确定性卸载的到达流量。
    """
    import random as _random
    rng = rng or _random.Random(0)
    T = config.duration
    n_req = len(work)

    res = SimulationResult(config=config)
    for _ in range(T):
        res.arrivals.append(0)
        res.served.append(0)
        res.timeouts.append(0)
        res.rejected.append(0)
        res.shed.append(0)
        res.qlen_end.append(0)
        res.ready_count.append(0)
        res.warming_count.append(0)
        res.true_util.append(0.0)
        res.reported_util.append(0.0)
        res.ema_util.append(0.0)
    res.req_status = [RequestStatus.SERVED.value] * n_req
    res.req_arrival = [0] * n_req
    res.req_wait = [0.0] * n_req

    if explicit_events is not None:
        # 显式模式：调用方负责把初始实例放进事件列表，内部自动扩缩容关闭
        events = sorted(explicit_events, key=lambda e: e.launch_t)
    else:
        # 内部模式：按 config 创建初始就绪实例，后续由自动扩缩容追加
        events = make_initial_events(config)
    res.events = events

    # 队列元素：(请求 id, 到达秒)
    queue: deque[tuple[int, int]] = deque()

    ema = 0.0
    ema_seeded = False
    last_scale_decision = -10**9
    launch_seq = 0

    # 卸载的确定性余数累加器（Bresenham 风格），保证累计比例精确
    shed_acc = 0.0

    for t in range(T):
        # ---- 实例状态：按事件统计就绪/预热数量 ----
        ready = 0
        warming = 0
        for ev in events:
            if ev.ready_t <= t:
                ready += 1
            elif ev.launch_t <= t < ev.ready_t:
                warming += 1
        total_inst = ready + warming
        capacity = ready * config.cap_per_instance

        # ---- 1) 超时清理（等待时长 >= timeout 的请求判失败） ----
        while queue and (t - queue[0][1]) >= config.timeout:
            rid, _ = queue.popleft()
            res.req_status[rid] = RequestStatus.TIMEOUT.value
            res.timeouts[t] += 1

        # ---- 2) 到达：卸载 -> 入队 / 拒收 ----
        ids = arrivals_by_t[t] if t < len(arrivals_by_t) else []
        res.arrivals[t] = len(ids)
        frac = shed_fraction_by_t[t] if shed_fraction_by_t and t < T else 0.0
        n_shed_exact = len(ids) * frac
        n_shed = int(math.floor(n_shed_exact + shed_acc))
        shed_acc += n_shed_exact - n_shed
        for idx, rid in enumerate(ids):
            res.req_arrival[rid] = t
            if idx < n_shed:
                res.req_status[rid] = RequestStatus.SHED.value
                res.shed[t] += 1
                continue
            if len(queue) >= config.qmax:
                res.req_status[rid] = RequestStatus.REJECTED.value
                res.rejected[t] += 1
            else:
                queue.append((rid, t))

        # ---- 3) 服务：FIFO，按 work 扣减容量 ----
        # 用整数千分之一秒记账，避免浮点反复相减导致预算超支
        # （0.1 连减 400 次后仍为正的经典问题）。
        budget_ms = round(capacity * 1000)
        served_now = 0
        while queue and budget_ms > 0:
            rid, arr_t = queue[0]
            w_ms = max(1, round(work[rid] * 1000))
            if w_ms <= budget_ms:
                budget_ms -= w_ms
                queue.popleft()
                res.req_status[rid] = RequestStatus.SERVED.value
                res.req_wait[rid] = float(t - arr_t)
                served_now += 1
            else:
                # 容量不足以完成队首请求：本秒剩余容量浪费（队头阻塞）
                break
        res.served[t] = served_now

        # ---- 4) 指标：真实利用率 + 失真上报 ----
        # 利用率按“实际消耗的服务容量”计算；积压时利用率打满到 1.0，
        # 而不是按到达量（到达量可以超过容量数倍，没有监控语义）。
        consumed_ms = round(capacity * 1000) - budget_ms
        true_u = _clamp01(consumed_ms / (capacity * 1000)) if capacity > 0 else (
            1.0 if queue else 0.0)
        lagged_t = max(0, t - config.metric_lag)
        lagged_true = res.true_util[lagged_t]
        # 失真有两个来源：
        #  (1) 预热实例的代理把“预热负载探测流量”报成真实利用率，按预热进度
        #      的正弦形状注入正向偏置（中点最大），按预热实例占比加权；
        #  (2) 抓取链路的乘性观测噪声（确定性、由 rng 驱动，保证可复现）。
        # 偏置在利用率不饱和的回落窗口最有杀伤力：让系统误判仍高负载，
        # 继续扩容 / 延迟缩容，推高资源代价。
        warm_fraction = (
            sum(_warmup_bias_factor((t - ev.launch_t) / max(ev.warmup, 1e-9))
                for ev in events if ev.launch_t <= t < ev.ready_t)
            / total_inst
            if total_inst > 0 else 0.0
        )
        warm_bias = config.warmup_bias_peak * warm_fraction
        noise = 1.0 + (rng.random() - 0.5) * 0.06  # ±3% 乘性噪声
        reported = _clamp01(lagged_true * noise + warm_bias)
        if not ema_seeded:
            ema = reported
            ema_seeded = True
        else:
            ema = config.ema_alpha * reported + (1.0 - config.ema_alpha) * ema

        res.ready_count[t] = ready
        res.warming_count[t] = warming
        res.true_util[t] = true_u
        res.reported_util[t] = reported
        res.ema_util[t] = ema
        res.qlen_end[t] = len(queue)

        # ---- 5) 自动扩缩容（仅内部模式） ----
        if explicit_events is None and t % config.eval_interval == 0:
            # 按“已决策的全部实例”封顶：已启动 + 调度中 + 预热中，
            # 否则调度延迟期间每次评估都会重复决策，冲破 max_instances。
            decided = len(events)
            if (ema > config.target_util
                    and (t - last_scale_decision) >= config.eval_interval
                    and decided < config.max_instances):
                step = min(config.scale_step, config.max_instances - decided)
                delay = schedule_delay_fn(t, rng) if schedule_delay_fn else 30.0
                for _ in range(step):
                    launch_seq += 1
                    ev = InstanceEvent(
                        id=f"i{launch_seq:03d}",
                        decision_t=float(t),
                        launch_t=float(t + delay),
                        ready_t=float(t + delay + config.warmup),
                        warmup=config.warmup,
                    )
                    events.append(ev)
                last_scale_decision = t

    # ---- 后处理：服务回稳时刻 ----
    res.stabilization_t = _find_stabilization(res, config)
    return res


def _find_stabilization(res: SimulationResult, config: SimConfig) -> int | None:
    """回稳定义：最后一个故障秒之后，出现连续 stabilize_window 秒
    无故障且队列长度不超过 stabilize_qlen 的区间起点。"""
    last_fail = res.last_failure_t
    if last_fail is None:
        return 0
    T = config.duration
    w = config.stabilize_window
    run = 0
    for t in range(last_fail + 1, T):
        ok = (res.timeouts[t] == 0 and res.rejected[t] == 0
              and res.qlen_end[t] <= config.stabilize_qlen)
        if ok:
            run += 1
            if run >= w:
                return t - w + 1
        else:
            run = 0
    return None


def shift_events(
    events: list[InstanceEvent],
    delta: float,
    config: SimConfig,
    *,
    id_prefix: str = "cf",
) -> list[InstanceEvent]:
    """把扩容决策整体平移 delta 秒（正=延迟，负=提前）。

    预热时长不变——提前扩容也必须等满预热才能承载流量，这是本工具
    不把“理论容量”误当成“可用容量”的关键约束。
    """
    out = []
    for k, ev in enumerate(events):
        decision = max(0.0, ev.decision_t + delta)
        launch = max(0.0, ev.launch_t + delta)
        ready = launch + ev.warmup
        out.append(InstanceEvent(
            id=f"{id_prefix}-{ev.id}",
            decision_t=decision,
            launch_t=launch,
            ready_t=ready,
            warmup=ev.warmup,
            source="counterfactual",
        ))
    return out


def make_initial_events(config: SimConfig) -> list[InstanceEvent]:
    """初始就绪实例（在 t=0 之前已完成预热）。"""
    return [
        InstanceEvent(
            id=f"base-{k}",
            decision_t=-config.warmup - 1.0,
            launch_t=-config.warmup,
            ready_t=0.0,
            warmup=config.warmup,
            source="initial",
        )
        for k in range(config.initial_instances)
    ]
