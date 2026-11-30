"""从有损观测重建到达流与工作量。

核心原则：采样丢失时只给区间，不给单点。
  - 请求日志黑洞：整段到达量未知，用黑洞前后观测速率界定上下界，
    再乘以由对照组校准得到的膨胀系数 m；
  - 随机丢点：按观测数 / (1-drop_rate) 还原期望，本身是无偏估计但仍有抽样误差；
  - work：黑洞期内请求的 work 分布用黑洞外同相位样本的经验分布界定。
重建结果给出 lo / mid / hi 三条到达曲线，反事实在三条曲线上各跑一次，
最终结论取配对差的并集区间。
"""

from __future__ import annotations

from dataclasses import dataclass

from .dataops import read_jsonl
from .model import SimConfig


@dataclass
class ReconstructedArrivals:
    """三条到达曲线 + 每请求 work 的上下界分布。"""
    lo: list[list[int]]
    mid: list[list[int]]
    hi: list[list[int]]
    work_lo: list[float]
    work_mid: list[float]
    work_hi: list[float]
    observed_count_by_t: list[int]
    missing_seconds: list[int]
    n_request_slots: int


def _blackout_seconds(coverage_rows: list[dict], kind: str) -> list[tuple[int, int]]:
    out = []
    for row in coverage_rows:
        if row["kind"] == kind and row["reason"] not in (None,) and "blackout" in row["reason"]:
            out.append((row["start"], row["end"]))
    if not out:
        # 队列缺口单独命名
        for row in coverage_rows:
            if row["kind"] == kind and row["reason"] == "collector_gap":
                out.append((row["start"], row["end"]))
    return out


def _drop_rate(coverage_rows: list[dict], kind: str) -> float:
    for row in coverage_rows:
        if row["kind"] == kind and "random_drop" in row["reason"]:
            return float(row["reason"].split("_")[-1])
    return 0.0


def reconstruct(
    incident_dir: str,
    config: SimConfig,
    inflate: float = 2.0,
    seed: int = 0,
) -> ReconstructedArrivals:
    """读取事故观测，重建 lo/mid/hi 三条到达曲线。

    inflate：黑洞期到达量上界相对相邻观测速率的膨胀系数（由对照组校准）。
    """
    log = read_jsonl(f"{incident_dir}/request_log.jsonl")
    coverage = read_jsonl(f"{incident_dir}/coverage.jsonl")
    T = config.duration

    blackouts = _blackout_seconds(coverage, "request_log")
    drop = _drop_rate(coverage, "request_log")

    observed = [0] * T
    work_samples_by_t: dict[int, list[float]] = {}
    for row in log:
        t = int(row["t"])
        observed[t] += 1
        work_samples_by_t.setdefault(t, []).append(float(row["work"]))

    # 随机丢点的无偏还原（期望），上下界用泊松抽样误差 ±2 sqrt 近似
    corrected = [0.0] * T
    lo_n = [0] * T
    hi_n = [0] * T
    for t in range(T):
        if observed[t] == 0:
            continue
        expect = observed[t] / (1.0 - drop)
        corrected[t] = expect
        # 观测数本身是二项抽样，给 ±2 标准误的区间
        se = (observed[t] * drop / (1.0 - drop) ** 2) ** 0.5
        lo_n[t] = max(observed[t], round(expect - 2 * se))
        hi_n[t] = round(expect + 2 * se)

    # 黑洞：用相邻非缺失秒的观测速率界定
    missing = [t for t in range(T) if any(lo <= t < hi for lo, hi in blackouts)]
    neighbor_rates = _neighbor_rates(corrected, missing)

    mid_n = [0] * T
    for t in range(T):
        if t in set(missing):
            mid_n[t] = round(neighbor_rates.get(t, 0.0))
            lo_n[t] = 0  # 黑洞下界：该秒可能零到达
            hi_n[t] = round(neighbor_rates.get(t, 0.0) * inflate)
        else:
            mid_n[t] = round(corrected[t])

    # work 分布：用全体观测 work 的分位数界定黑洞内请求
    all_work = sorted(w for ws in work_samples_by_t.values() for w in ws)
    if all_work:
        w_lo = all_work[int(len(all_work) * 0.10)]
        w_mid = all_work[int(len(all_work) * 0.50)]
        w_hi = all_work[int(len(all_work) * 0.90)]
    else:
        w_lo, w_mid, w_hi = 0.06, 0.10, 0.14

    rec_lo, rec_mid, rec_hi = [], [], []
    work_lo, work_mid, work_hi = [], [], []
    # 三条曲线各自维护独立 id 空间，保证曲线内 id 与 work 数组长度严格一致
    id_lo = id_mid = id_hi = 0
    for t in range(T):
        bucket_lo, bucket_mid, bucket_hi = [], [], []
        n_lo, n_mid, n_hi = lo_n[t], mid_n[t], hi_n[t]
        for _ in range(n_lo):
            bucket_lo.append(id_lo); work_lo.append(w_lo); id_lo += 1
        for _ in range(n_mid):
            bucket_mid.append(id_mid); work_mid.append(w_mid); id_mid += 1
        for _ in range(n_hi):
            bucket_hi.append(id_hi); work_hi.append(w_hi); id_hi += 1
        rec_lo.append(bucket_lo)
        rec_mid.append(bucket_mid)
        rec_hi.append(bucket_hi)

    return ReconstructedArrivals(
        lo=rec_lo, mid=rec_mid, hi=rec_hi,
        work_lo=work_lo, work_mid=work_mid, work_hi=work_hi,
        observed_count_by_t=observed,
        missing_seconds=missing,
        n_request_slots=max(id_lo, id_mid, id_hi),
    )


def _neighbor_rates(corrected: list[float], missing: list[int]) -> dict[int, float]:
    """对每个缺失秒，取前后最近非缺失窗口的平均观测速率。"""
    missing_set = set(missing)
    known = [t for t in range(len(corrected)) if t not in missing_set and corrected[t] > 0]
    out = {}
    for t in missing:
        before = [x for x in known if x < t]
        after = [x for x in known if x > t]
        # 取最近 30s 邻域
        b = [corrected[x] for x in before[-30:]]
        a = [corrected[x] for x in after[:30]]
        vals = b + a
        out[t] = sum(vals) / len(vals) if vals else 0.0
    return out


def load_observed_failures(incident_dir: str) -> dict:
    """从观测日志统计可见故障（黑洞内故障不可见，这是区间不确定性的来源）。"""
    log = read_jsonl(f"{incident_dir}/request_log.jsonl")
    timeouts = sum(1 for r in log if r["status"] == "timeout")
    rejected = sum(1 for r in log if r["status"] == "rejected")
    return {"observed_timeouts": timeouts,
            "observed_rejected": rejected,
            "observed_failures": timeouts + rejected,
            "observed_rows": len(log)}
