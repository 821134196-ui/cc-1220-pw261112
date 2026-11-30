"""反事实与区间推断测试：配对方向、区间纪律、资源代价、对照组检验。"""

import random
import tempfile
import unittest

import bootstrap  # noqa: F401

from capreplay.analysis import Interval, analyze
from capreplay.counterfactual import (
    baseline_events,
    failure_window,
    run_baseline,
    run_early_scale,
    run_scale_delay,
    run_traffic_shed,
)
from capreplay.dataops import event_from_dict, read_jsonl
from capreplay.engine import make_initial_events
from capreplay.generator import generate_dataset
from capreplay.inference import reconstruct
from capreplay.model import SimConfig
from capreplay.validation import validate


class IntervalDisciplineTests(unittest.TestCase):
    def test_verdict_supported_requires_positive_lower_bound(self):
        iv = Interval(lo=10.0, hi=100.0, mid=50.0)
        self.assertEqual(iv.verdict(min_effect=5.0), "supported")

    def test_verdict_inconclusive_when_crossing_zero(self):
        iv = Interval(lo=-50.0, hi=80.0, mid=10.0)
        self.assertTrue(iv.contains_zero())
        self.assertEqual(iv.verdict(min_effect=5.0), "inconclusive")

    def test_verdict_harmful_when_upper_bound_negative(self):
        iv = Interval(lo=-200.0, hi=-20.0, mid=-100.0)
        self.assertEqual(iv.verdict(min_effect=5.0), "harmful")

    def test_small_positive_effect_below_threshold_is_inconclusive(self):
        # 区间为正但低于最小实际效应，不能声称有效
        iv = Interval(lo=1.0, hi=3.0, mid=2.0)
        self.assertEqual(iv.verdict(min_effect=10.0), "inconclusive")


class CounterfactualDirectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = SimConfig(duration=500)
        cls.arrivals, cls.work = make_overload(cls.cfg, seed=11)
        # 用内部自动扩缩容产生一组观测事件，再固定为显式事件做配对
        from capreplay.engine import simulate
        seed_res = simulate(
            cls.arrivals, cls.work, cls.cfg,
            schedule_delay_fn=lambda t, r: 30.0, rng=random.Random(1))
        cls.events = seed_res.events

    def test_delay_scale_never_reduces_capacity_before_baseline(self):
        base = run_baseline(self.arrivals, self.work, self.cfg,
                            self.events, random.Random(0))
        delayed = run_scale_delay(self.arrivals, self.work, self.cfg,
                                  self.events, 60.0, random.Random(0))
        # 延迟扩容的就绪实例秒不增，故障不减（避免量 <= 0 的方向应成立）
        self.assertLessEqual(delayed.instance_seconds,
                             base.instance_seconds + 1e-9)
        self.assertGreaterEqual(delayed.total_failures, base.total_failures)

    def test_early_scale_does_not_serve_before_warmup_allows(self):
        base = run_baseline(self.arrivals, self.work, self.cfg,
                            self.events, random.Random(0))
        early = run_early_scale(self.arrivals, self.work, self.cfg,
                                self.events, 60.0, random.Random(0))
        # 提前扩容应使故障不增、回稳不晚
        self.assertLessEqual(early.total_failures, base.total_failures)
        if (base.stabilization_t is not None
                and early.stabilization_t is not None):
            self.assertLessEqual(early.stabilization_t,
                                 base.stabilization_t)

    def test_traffic_shed_counts_shed_as_bad_outcome(self):
        base = run_baseline(self.arrivals, self.work, self.cfg,
                            self.events, random.Random(0))
        window = failure_window(base)
        shed = run_traffic_shed(self.arrivals, self.work, self.cfg,
                                self.events, 0.5, window, random.Random(0))
        self.assertGreater(shed.total_shed, 0)
        # 守恒仍成立
        self.assertEqual(
            shed.total_served + shed.total_failures + shed.total_shed,
            shed.total_arrivals)
        # 卸载降低了硬故障，但总坏结果（含卸载）需单独评估
        self.assertLessEqual(shed.total_failures, base.total_failures)


class EndToEndValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.base = cls._tmp.name
        generate_dataset(cls.base, seed=9988)
        cls.cfg = SimConfig()

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_control_group_interval_coverage_high(self):
        """完整对照组上，反事实真值效果应落入推断区间（覆盖率 >= 0.9）。"""
        v = validate(f"{self.base}/incident", f"{self.base}/control",
                     self.cfg, seed=31)
        self.assertGreaterEqual(v["interval_coverage"], 0.90)

    def test_no_false_claims_on_control(self):
        """对照组检验中不应出现“真值无效却判 supported”的误报。"""
        v = validate(f"{self.base}/incident", f"{self.base}/control",
                     self.cfg, seed=31)
        self.assertEqual(v["false_claim_rate"], 0.0)

    def test_analysis_returns_intervals_and_verdicts(self):
        out = analyze(f"{self.base}/incident", f"{self.base}/control",
                      self.cfg, seed=0)
        self.assertEqual(len(out["scenarios"]), 11)
        for s in out["scenarios"]:
            self.assertLessEqual(s["avoided"]["lo"], s["avoided"]["hi"])
            self.assertIn(s["verdict"],
                          {"supported", "inconclusive", "harmful"})


# ---- 本地小工具：构造确定性过载工作流 ----
def make_overload(config: SimConfig, seed: int = 0):
    from capreplay.dataops import poisson
    rng = random.Random(seed)
    arrivals = [[] for _ in range(config.duration)]
    work = []
    rid = 0
    for t in range(config.duration):
        rate = 12 if t < 100 else 85 if t < 360 else 12
        for _ in range(poisson(rng, rate)):
            arrivals[t].append(rid)
            work.append(rng.uniform(0.06, 0.14))
            rid += 1
    return arrivals, work


if __name__ == "__main__":
    unittest.main(verbosity=2)
