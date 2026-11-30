"""数据生成与重建测试：缺失注入、区间覆盖、三条曲线自洽。"""

import random
import tempfile
import unittest

import bootstrap  # noqa: F401

from capreplay.dataops import (
    GROUND_TRUTH,
    REQ_LOG,
    read_json,
    read_jsonl,
)
from capreplay.generator import generate_dataset
from capreplay.inference import reconstruct
from capreplay.model import SimConfig


class DatasetGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.base = cls._tmp.name
        cls.meta = generate_dataset(cls.base, seed=4242)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_incident_log_is_lossy_but_control_complete(self):
        inc = read_jsonl(f"{self.base}/incident/{REQ_LOG}")
        ctl = read_jsonl(f"{self.base}/control/{REQ_LOG}")
        gt_inc = read_json(f"{self.base}/incident/{GROUND_TRUTH}")
        gt_ctl = read_json(f"{self.base}/control/{GROUND_TRUTH}")
        # 事故观测行数严格少于真值到达数（有黑洞+随机丢点）
        self.assertLess(len(inc), gt_inc["summary"]["arrivals"])
        # 对照组完整：观测行数等于真值到达数
        self.assertEqual(len(ctl), gt_ctl["summary"]["arrivals"])

    def test_incident_has_both_failure_types(self):
        gt = read_json(f"{self.base}/incident/{GROUND_TRUTH}")
        self.assertGreater(gt["summary"]["timeouts"], 0)
        self.assertGreater(gt["summary"]["rejected"], 0)

    def test_instance_events_always_complete(self):
        """就绪事件来自独立控制面，事故组也必须完整保留。"""
        ev = read_jsonl(f"{self.base}/incident/instance_events.jsonl")
        self.assertGreater(len(ev), 0)
        for row in ev:
            self.assertIn("ready_t", row)
            self.assertGreaterEqual(row["ready_t"], row["launch_t"])

    def test_control_metrics_carry_true_util(self):
        m = read_jsonl(f"{self.base}/control/metrics.jsonl")
        self.assertTrue(all("true_util" in row for row in m))
        m_inc = read_jsonl(f"{self.base}/incident/metrics.jsonl")
        self.assertTrue(all("true_util" not in row for row in m_inc))


class ReconstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.base = cls._tmp.name
        generate_dataset(cls.base, seed=4242)
        cls.cfg = SimConfig()
        cls.rec = reconstruct(f"{cls.base}/incident", cls.cfg,
                              inflate=1.25, seed=0)
        cls.gt = read_json(f"{cls.base}/incident/{GROUND_TRUTH}")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_curve_ids_match_work_length(self):
        """每条曲线的 id 空间必须与各自 work 数组等长（防越界回归）。"""
        for arrivals, work in ((self.rec.lo, self.rec.work_lo),
                               (self.rec.mid, self.rec.work_mid),
                               (self.rec.hi, self.rec.work_hi)):
            n_ids = sum(len(b) for b in arrivals)
            self.assertEqual(n_ids, len(work))

    def test_interval_envelope_ordering(self):
        """每秒 lo <= mid <= hi。"""
        for t in range(self.cfg.duration):
            self.assertLessEqual(len(self.rec.lo[t]), len(self.rec.mid[t]))
            self.assertLessEqual(len(self.rec.mid[t]), len(self.rec.hi[t]))

    def test_blackout_seconds_marked_missing(self):
        self.assertTrue(len(self.rec.missing_seconds) > 0)
        # 黑洞下界允许为零到达
        for t in self.rec.missing_seconds:
            self.assertEqual(len(self.rec.lo[t]), 0)

    def test_reconstruction_covers_truth(self):
        """逐秒真值到达应以高概率落在 [lo, hi] 区间内。"""
        true_arr = self.gt["per_second"]["arrivals"]
        lo = [len(b) for b in self.rec.lo]
        hi = [len(b) for b in self.rec.hi]
        covered = sum(1 for t in range(self.cfg.duration)
                      if lo[t] <= true_arr[t] <= hi[t])
        coverage = covered / self.cfg.duration
        self.assertGreaterEqual(coverage, 0.90)

    def test_mid_curve_total_near_unbiased(self):
        """中值曲线总到达量应接近真值（随机丢点还原无偏）。"""
        true_total = self.gt["summary"]["arrivals"]
        mid_total = sum(len(b) for b in self.rec.mid)
        rel_err = abs(mid_total - true_total) / true_total
        self.assertLessEqual(rel_err, 0.10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
