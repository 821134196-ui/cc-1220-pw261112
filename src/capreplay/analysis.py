"""分析编排：对照组校准 + 三类反事实区间 + 推断检验。

区间口径（关键）：
  对每条重建曲线 c ∈ {lo, mid, hi}，跑基线与反事实，得配对差
  d_c = failures_baseline(c) - failures_counterfactual(c)（正=反事实减少故障）。
  汇总区间 [min_c d_c, max_c d_c]。
    - 区间下界 > 0 且超过最小实际意义阈值 p：可声称该措施能减少故障；
    - 区间包含 0：采样丢失下不能确定，明确输出“不能声称一定减少”；
    - 区间上界 < 0：措施反而增加故障。
对照组用完整记录做覆盖率检验：把事故的缺失 mask 套到对照组上，
检查真值是否落在推断区间内，并据此挑选/校准膨胀系数 inflate。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from . import counterfactual as cf
from .dataops import (
    GROUND_TRUTH,
    event_from_dict,
    read_json,
    read_jsonl,
)
from .engine import make_initial_events
from .inference import reconstruct
from .model import SimConfig


# 反事实参数网格
DELAY_GRID = [15, 30, 60, 120]          # 延迟扩容 delta（秒）
EARLY_GRID = [30, 60, 120, 180]         # 提前扩容 delta（秒）
SHED_GRID = [0.20, 0.40, 0.60]          # 卸载比例
MIN_PRACTICAL_EFFECT = 0.02             # 减少量需超过基线故障的 2% 才算实际意义


@dataclass
class Interval:
    lo: float
    hi: float
    mid: float

    def contains_zero(self) -> bool:
        return self.lo <= 0.0 <= self.hi

    def verdict(self, min_effect: float) -> str:
        if self.lo >= min_effect:
            return "supported"          # 有证据支持减少故障
        if self.hi <= -min_effect:
            return "harmful"            # 反而增加故障
        return "inconclusive"           # 区间跨 0 或效应过小，不能声称


@dataclass
class ScenarioResult:
    name: str
    label: str
    kind: str
    param: float
    avoided_interval: Interval           # 避免的故障数区间（正=减少）
    avoided_share_interval: Interval     # 占基线故障比例
    bad_interval: Interval               # 总坏结果（含卸载）变化
    resource: dict
    verdict: str
    per_curve: dict = field(default_factory=dict)


def _events_from_obs(data_dir: str, config: SimConfig):
    rows = read_jsonl(f"{data_dir}/instance_events.jsonl")
    events = [event_from_dict(r) for r in rows]
    if not any(e.source == "initial" for e in events):
        events = make_initial_events(config) + events
    return events


def _curve_variant(rec, which: str):
    if which == "lo":
        return rec.lo, rec.work_lo
    if which == "hi":
        return rec.hi, rec.work_hi
    return rec.mid, rec.work_mid


def calibrate_inflate(control_dir: str, config: SimConfig,
                      incident_coverage: list[dict],
                      grid=(1.25, 1.5, 2.0, 2.5, 3.0)) -> dict:
    """用完整记录的对照组校准黑洞膨胀系数。

    做法：对照组有真值到达；人工套用事故组的黑洞 mask 后重建，
    检查不同 inflate 下 hi 曲线是否包住真值到达量，选满足覆盖的最小 inflate
    （区间最紧），同时报告覆盖率。
    """
    gt = read_json(f"{control_dir}/{GROUND_TRUTH}")
    true_arrivals = gt["per_second"]["arrivals"]
    blackout_rows = [r for r in incident_coverage if "blackout" in r["reason"]]
    blackouts = [(r["start"], r["end"]) for r in blackout_rows]
    missing = [t for lo, hi in blackouts for t in range(lo, hi)]

    best = None
    report = {}
    for inflate in grid:
        # 直接用 reconstruct 需要文件，这里内联一个轻量版区间检查
        covered = 0
        total_gap_arrivals = 0
        for lo, hi in blackouts:
            # 邻域速率
            neigh = [true_arrivals[t] for t in range(max(0, lo - 30), lo)] + \
                    [true_arrivals[t] for t in range(hi, min(len(true_arrivals), hi + 30))]
            rate = sum(neigh) / len(neigh) if neigh else 0.0
            for t in range(lo, hi):
                truth = true_arrivals[t]
                upper = rate * inflate
                total_gap_arrivals += truth
                if truth <= upper + 1:  # 容差 1 个请求
                    covered += 1
        coverage_rate = covered / len(missing) if missing else 1.0
        report[inflate] = round(coverage_rate, 3)
        if coverage_rate >= 0.95 and best is None:
            best = inflate
    chosen = best if best is not None else max(grid)
    return {"chosen_inflate": chosen, "coverage_by_inflate": report,
            "gap_seconds": len(missing),
            "true_gap_arrivals": total_gap_arrivals}


def analyze(incident_dir: str, control_dir: str, config: SimConfig,
            seed: int = 0) -> dict:
    coverage = read_jsonl(f"{incident_dir}/coverage.jsonl")
    calib = calibrate_inflate(control_dir, config, coverage)
    inflate = calib["chosen_inflate"]

    rec = reconstruct(incident_dir, config, inflate=inflate, seed=seed)
    base_events = _events_from_obs(incident_dir, config)

    # ---- 三条曲线各跑基线 ----
    baselines = {}
    curves = {}
    for which in ("lo", "mid", "hi"):
        arrivals, work = _curve_variant(rec, which)
        curves[which] = (arrivals, work)
        baselines[which] = cf.run_baseline(
            arrivals, work, config, base_events, random.Random(seed + hash(which) % 1000))

    base_fail = {w: b.total_failures for w, b in baselines.items()}
    base_bad = {w: b.total_bad for w, b in baselines.items()}
    min_effect = max(1.0, MIN_PRACTICAL_EFFECT *
                     sum(base_fail.values()) / len(base_fail))

    def pair_run(kind, param):
        avoided = {}
        bad_change = {}
        share = {}
        resource_mid = None
        for which in ("lo", "mid", "hi"):
            arrivals, work = curves[which]
            base = baselines[which]
            rng = random.Random(seed + hash((kind, param, which)) % 10000)
            if kind == "scale_delay":
                cfr = cf.run_scale_delay(arrivals, work, config,
                                         base_events, param, rng)
            elif kind == "early_scale":
                cfr = cf.run_early_scale(arrivals, work, config,
                                         base_events, param, rng)
            else:
                window = cf.failure_window(base)
                cfr = cf.run_traffic_shed(arrivals, work, config,
                                          base_events, param, window, rng)
            # 避免的故障 = 基线故障 - 反事实故障
            avoided[which] = base.total_failures - cfr.total_failures
            # 比例必须在同一条曲线内部配对，避免分子分母错配放大区间
            share[which] = (
                avoided[which] / base.total_failures
                if base.total_failures > 0 else 0.0
            )
            # 总坏结果变化（卸载算损失）
            bad_change[which] = base.total_bad - cfr.total_bad
            if which == "mid":
                resource_mid = cf.resource_delta(base, cfr)
        return avoided, share, bad_change, resource_mid

    def make_interval(vals: dict) -> Interval:
        lo = min(vals.values()); hi = max(vals.values())
        return Interval(lo=lo, hi=hi, mid=vals["mid"])

    scenarios: list[ScenarioResult] = []

    # ---- 延迟扩容 ----
    for d in DELAY_GRID:
        avoided, share_vals, bad_change, resource = pair_run("scale_delay", float(d))
        iv = make_interval(avoided)
        share = make_interval(share_vals)
        scenarios.append(ScenarioResult(
            name=f"delay_{d}s", label=f"再延迟扩容 {d}s",
            kind="scale_delay", param=float(d),
            avoided_interval=iv, avoided_share_interval=share,
            bad_interval=make_interval(bad_change),
            resource=resource, verdict=iv.verdict(min_effect),
            per_curve=avoided,
        ))

    # ---- 提前扩容 ----
    for d in EARLY_GRID:
        avoided, share_vals, bad_change, resource = pair_run("early_scale", float(d))
        iv = make_interval(avoided)
        share = make_interval(share_vals)
        scenarios.append(ScenarioResult(
            name=f"early_{d}s", label=f"提前扩容 {d}s（含{int(config.warmup)}s预热）",
            kind="early_scale", param=float(d),
            avoided_interval=iv, avoided_share_interval=share,
            bad_interval=make_interval(bad_change),
            resource=resource, verdict=iv.verdict(min_effect),
            per_curve=avoided,
        ))

    # ---- 流量卸载 ----
    for frac in SHED_GRID:
        avoided, share_vals, bad_change, resource = pair_run("traffic_shed", frac)
        iv = make_interval(avoided)
        share = make_interval(share_vals)
        scenarios.append(ScenarioResult(
            name=f"shed_{int(frac*100)}pct", label=f"故障窗口卸载 {int(frac*100)}% 流量",
            kind="traffic_shed", param=frac,
            avoided_interval=iv, avoided_share_interval=share,
            bad_interval=make_interval(bad_change),
            resource=resource, verdict=iv.verdict(min_effect),
            per_curve=avoided,
        ))

    # ---- 基线回放对观测的拟合校验 ----
    obs_fail = None
    from .inference import load_observed_failures
    obs_fail = load_observed_failures(incident_dir)

    return {
        "calibration": calib,
        "observed": obs_fail,
        "baseline_failures_by_curve": base_fail,
        "baseline_bad_by_curve": base_bad,
        "min_practical_effect": round(min_effect, 1),
        "missing_seconds": rec.missing_seconds,
        "scenarios": [_scenario_to_dict(s) for s in scenarios],
    }


def _scenario_to_dict(s: ScenarioResult) -> dict:
    return {
        "name": s.name, "label": s.label, "kind": s.kind, "param": s.param,
        "avoided": {"lo": round(s.avoided_interval.lo, 1),
                    "mid": round(s.avoided_interval.mid, 1),
                    "hi": round(s.avoided_interval.hi, 1)},
        "avoided_share": {"lo": round(s.avoided_share_interval.lo, 4),
                          "mid": round(s.avoided_share_interval.mid, 4),
                          "hi": round(s.avoided_share_interval.hi, 4)},
        "bad_change": {"lo": round(s.bad_interval.lo, 1),
                       "mid": round(s.bad_interval.mid, 1),
                       "hi": round(s.bad_interval.hi, 1)},
        "resource": s.resource,
        "verdict": s.verdict,
        "per_curve": {k: round(v, 1) for k, v in s.per_curve.items()},
    }
