"""对照组端到端检验。

对照组拥有完整记录（含真值）。检验流程模拟真实推断条件：
  1. 把事故组的缺失 mask（日志黑洞 + 随机丢点 + 队列缺口）人工套到对照组上，
     得到一份“伪有损”的对照组观测；
  2. 用与事故分析完全相同的重建 + 反事实管线跑推断，得到每个措施的
     “避免故障数区间”；
  3. 用对照组完整真值直接计算该措施的真实避免故障数，检查是否落在区间内；
  4. 汇总区间覆盖率（应接近名义水平）与误报率
     （真值未减少却判 supported 的比例，应接近 0）。

这一步把“区间是否可信”从假设变成可在本地证伪的检验。
"""

from __future__ import annotations

import copy
import os
import random
import tempfile

from . import counterfactual as cf
from .dataops import (
    GROUND_TRUTH,
    REQ_LOG,
    event_from_dict,
    read_json,
    read_jsonl,
    write_jsonl,
)
from .engine import make_initial_events
from .inference import reconstruct
from .model import SimConfig

from .analysis import (
    DELAY_GRID,
    EARLY_GRID,
    MIN_PRACTICAL_EFFECT,
    SHED_GRID,
    Interval,
)


def _mask_control_log(control_dir: str, out_dir: str,
                      coverage: list[dict], seed: int) -> None:
    """把事故 mask 套到对照组完整请求日志上，生成伪有损观测。"""
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)
    blackouts = [(r["start"], r["end"]) for r in coverage
                 if "blackout" in r["reason"]]
    drop = 0.0
    for r in coverage:
        if "random_drop" in r["reason"] and r["kind"] == "request_log":
            drop = float(r["reason"].split("_")[-1])

    rows = read_jsonl(f"{control_dir}/{REQ_LOG}")
    kept = []
    for row in rows:
        t = int(row["t"])
        if any(lo <= t < hi for lo, hi in blackouts):
            continue
        if rng.random() < drop:
            continue
        kept.append(row)
    write_jsonl(f"{out_dir}/{REQ_LOG}", iter(kept))

    # 其余观测文件直接复制（实例事件、指标、coverage）
    import shutil
    for name in ("instance_events.jsonl", "metrics.jsonl"):
        shutil.copy(f"{control_dir}/{name}", f"{out_dir}/{name}")
    write_jsonl(f"{out_dir}/coverage.jsonl", iter(copy.deepcopy(coverage)))


def _truth_cf_effect(control_dir: str, config: SimConfig, kind: str,
                     param: float) -> int:
    """用对照组完整真值直接计算某措施的真实“避免故障数”。"""
    gt = read_json(f"{control_dir}/{GROUND_TRUTH}")
    # 重建真值到达流（完整）
    per = gt["per_second"]
    arrivals = [[] for _ in range(config.duration)]
    # 真值 work 不在 ground_truth 中，从完整 request_log 读取
    log = read_jsonl(f"{control_dir}/{REQ_LOG}")
    work_map = {}
    for row in log:
        work_map[int(row["t"])] = work_map.get(int(row["t"]), [])
        work_map[int(row["t"])].append(float(row["work"]))
    work = []
    rid = 0
    for t in range(config.duration):
        for w in work_map.get(t, []):
            arrivals[t].append(rid)
            work.append(w)
            rid += 1

    events = [event_from_dict(r)
              for r in read_jsonl(f"{control_dir}/instance_events.jsonl")]
    if not any(e.source == "initial" for e in events):
        events = make_initial_events(config) + events

    base = cf.run_baseline(arrivals, work, config, events, random.Random(11))
    rng = random.Random(12)
    if kind == "scale_delay":
        cfr = cf.run_scale_delay(arrivals, work, config, events, param, rng)
    elif kind == "early_scale":
        cfr = cf.run_early_scale(arrivals, work, config, events, param, rng)
    else:
        window = cf.failure_window(base)
        cfr = cf.run_traffic_shed(arrivals, work, config, events, param,
                                  window, rng)
    return base.total_failures - cfr.total_failures


def validate(incident_dir: str, control_dir: str, config: SimConfig,
             seed: int = 777) -> dict:
    coverage = read_jsonl(f"{incident_dir}/coverage.jsonl")
    with tempfile.TemporaryDirectory() as tmp:
        masked_dir = f"{tmp}/masked_control"
        _mask_control_log(control_dir, masked_dir, coverage, seed)

        # 用事故管线同款重建（inflate 取分析默认校准值 1.25，与真实使用一致）
        rec = reconstruct(masked_dir, config, inflate=1.25, seed=seed)
        events = [event_from_dict(r)
                  for r in read_jsonl(f"{control_dir}/instance_events.jsonl")]
        if not any(e.source == "initial" for e in events):
            events = make_initial_events(config) + events

        specs = (
            [("scale_delay", float(d)) for d in DELAY_GRID]
            + [("early_scale", float(d)) for d in EARLY_GRID]
            + [("traffic_shed", f) for f in SHED_GRID]
        )

        checks = []
        covered = 0
        false_claims = 0
        for kind, param in specs:
            # 三条曲线的推断区间
            avoided = {}
            for which in ("lo", "mid", "hi"):
                arrivals, work = (rec.lo, rec.work_lo) if which == "lo" else \
                                 (rec.hi, rec.work_hi) if which == "hi" else \
                                 (rec.mid, rec.work_mid)
                base = cf.run_baseline(arrivals, work, config, events,
                                       random.Random(20))
                rng = random.Random(21)
                if kind == "scale_delay":
                    cfr = cf.run_scale_delay(arrivals, work, config, events,
                                             param, rng)
                elif kind == "early_scale":
                    cfr = cf.run_early_scale(arrivals, work, config, events,
                                             param, rng)
                else:
                    window = cf.failure_window(base)
                    cfr = cf.run_traffic_shed(arrivals, work, config, events,
                                              param, window, rng)
                avoided[which] = base.total_failures - cfr.total_failures
            iv = Interval(lo=min(avoided.values()), hi=max(avoided.values()),
                          mid=avoided["mid"])
            truth_effect = _truth_cf_effect(control_dir, config, kind, param)
            is_covered = iv.lo <= truth_effect <= iv.hi
            covered += int(is_covered)

            base_fail_mid = sum(
                cf.run_baseline(rec.mid, rec.work_mid, config, events,
                                random.Random(20)).total_failures for _ in (0,))
            min_effect = max(1.0, MIN_PRACTICAL_EFFECT * base_fail_mid)
            verdict = iv.verdict(min_effect)
            # 误报：真值没有实际减少（< min_effect）却判 supported
            false_claim = verdict == "supported" and truth_effect < min_effect
            false_claims += int(false_claim)

            checks.append({
                "kind": kind, "param": param,
                "interval": [round(iv.lo, 1), round(iv.hi, 1)],
                "truth_effect": truth_effect,
                "covered": is_covered,
                "verdict": verdict,
                "false_claim": false_claim,
            })

    n = len(checks)
    return {
        "n_scenarios": n,
        "interval_coverage": round(covered / n, 3),
        "false_claim_rate": round(false_claims / n, 3),
        "target_coverage": 0.90,
        "checks": checks,
    }
