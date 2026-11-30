"""容量不足回放工具：领域模型与常量。

时间单位统一为秒，容量单位为“实例秒/秒”：一个就绪实例每秒提供 1 个实例秒，
一个请求的 work 表示它需要占用一个实例多少秒。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

# ---- 固定系统参数（也可被 SimConfig 覆盖） ----
DEFAULT_WARMUP = 90.0          # 新实例预热时长，预热期间不承载流量
# 容量单位为实例秒：一个就绪实例每秒提供 cap_per_instance 个实例秒。
# 请求的 work 即它消耗的实例秒数，单实例有效吞吐 = cap / mean(work)。
DEFAULT_CAP_PER_INSTANCE = 1.0
DEFAULT_QMAX = 400             # 队列硬上限，满则直接拒收
DEFAULT_TIMEOUT = 8.0          # 请求在队列中等待超过该值即超时失败（SLO 收紧）
DEFAULT_EVAL_INTERVAL = 15     # 自动扩缩容评估间隔
DEFAULT_METRIC_LAG = 10        # 指标抓取/上报链路延迟（决策只能看到 10s 前的数据）
DEFAULT_TARGET_UTIL = 0.70     # 扩容触发利用率
DEFAULT_SCALE_STEP = 2         # 每次扩容新增实例数
DEFAULT_MAX_INSTANCES = 24
DEFAULT_COOLDOWN = 300         # 缩容冷却
DEFAULT_EMA_ALPHA = 0.25       # 利用率 EMA 平滑系数
DEFAULT_WARMUP_BIAS_PEAK = 0.45  # 预热实例上报利用率的最高正向偏置（失真）


class RequestStatus(str, Enum):
    SERVED = "served"
    TIMEOUT = "timeout"
    REJECTED = "rejected"      # 队列满导致的拒收
    SHED = "shed"              # 反事实中主动卸载


@dataclass(frozen=True)
class InstanceEvent:
    """实例生命周期事件（观测数据中该表完整保留）。"""
    id: str
    decision_t: float   # 自动扩缩容做出决策的时刻
    launch_t: float     # 实例实际启动时刻（决策 + 调度延迟）
    ready_t: float      # 预热结束、开始承载流量的时刻
    warmup: float
    source: str = "autoscaler"  # autoscaler | counterfactual


@dataclass
class SimConfig:
    duration: int = 1800
    cap_per_instance: float = DEFAULT_CAP_PER_INSTANCE
    warmup: float = DEFAULT_WARMUP
    qmax: int = DEFAULT_QMAX
    timeout: float = DEFAULT_TIMEOUT
    eval_interval: int = DEFAULT_EVAL_INTERVAL
    metric_lag: int = DEFAULT_METRIC_LAG
    target_util: float = DEFAULT_TARGET_UTIL
    scale_step: int = DEFAULT_SCALE_STEP
    max_instances: int = DEFAULT_MAX_INSTANCES
    cooldown: int = DEFAULT_COOLDOWN
    ema_alpha: float = DEFAULT_EMA_ALPHA
    warmup_bias_peak: float = DEFAULT_WARMUP_BIAS_PEAK
    initial_instances: int = 4
    stabilize_window: int = 60   # 连续 60s 无故障且队列低位才判定服务回稳
    stabilize_qlen: int = 10


@dataclass
class SimulationResult:
    """一次回放的完整结果。计数器 + 逐秒序列，避免保存大量对象。"""
    config: SimConfig
    # 逐秒序列，下标即秒
    arrivals: list[int] = field(default_factory=list)
    served: list[int] = field(default_factory=list)
    timeouts: list[int] = field(default_factory=list)
    rejected: list[int] = field(default_factory=list)
    shed: list[int] = field(default_factory=list)
    qlen_end: list[int] = field(default_factory=list)
    ready_count: list[int] = field(default_factory=list)
    warming_count: list[int] = field(default_factory=list)
    true_util: list[float] = field(default_factory=list)
    reported_util: list[float] = field(default_factory=list)
    ema_util: list[float] = field(default_factory=list)
    # 请求级结果：id -> (status, arrival, wait)
    req_status: list[str] = field(default_factory=list)
    req_arrival: list[int] = field(default_factory=list)
    req_wait: list[float] = field(default_factory=list)
    events: list[InstanceEvent] = field(default_factory=list)
    stabilization_t: int | None = None

    # ---- 汇总指标 ----
    @property
    def total_arrivals(self) -> int:
        return sum(self.arrivals)

    @property
    def total_served(self) -> int:
        return sum(self.served)

    @property
    def total_timeouts(self) -> int:
        return sum(self.timeouts)

    @property
    def total_rejected(self) -> int:
        return sum(self.rejected)

    @property
    def total_shed(self) -> int:
        return sum(self.shed)

    @property
    def total_failures(self) -> int:
        """非主动卸载的故障：超时 + 拒收。"""
        return self.total_timeouts + self.total_rejected

    @property
    def total_bad(self) -> int:
        """全部坏结果：故障 + 主动卸载（卸载也是用户侧损失）。"""
        return self.total_failures + self.total_shed

    @property
    def instance_seconds(self) -> float:
        """就绪实例秒（预热实例不计费承载容量，但单独统计）。"""
        return float(sum(self.ready_count))

    @property
    def warm_instance_seconds(self) -> float:
        return float(sum(self.warming_count))

    @property
    def peak_instances(self) -> int:
        return max((r + w for r, w in zip(self.ready_count, self.warming_count)),
                   default=0)

    @property
    def last_failure_t(self) -> int | None:
        for t in range(len(self.timeouts) - 1, -1, -1):
            if self.timeouts[t] > 0 or self.rejected[t] > 0:
                return t
        return None
