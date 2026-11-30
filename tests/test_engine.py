"""引擎不变量测试：容量记账、预热、超时/拒收、扩容量封顶、回稳。"""

import math
import random
import unittest

import bootstrap  # noqa: F401  注入 src 到 sys.path

from capreplay.engine import (
    make_initial_events,
    shift_events,
    simulate,
)
from capreplay.model import InstanceEvent, RequestStatus, SimConfig
from capreplay.dataops import poisson


def build_poisson_workload(rate_by_t, seed=1, work_lo=0.06, work_hi=0.14):
    rng = random.Random(seed)
    T = len(rate_by_t)
    arrivals = [[] for _ in range(T)]
    work = []
    rid = 0
    for t, rate in enumerate(rate_by_t):
        for _ in range(poisson(rng, rate)):
            arrivals[t].append(rid)
            work.append(rng.uniform(work_lo, work_hi))
            rid += 1
    return arrivals, work


class ServiceAccountingTests(unittest.TestCase):
    def test_capacity_not_exceeded_by_float_budget(self):
        """整数记账：单秒服务量不得超过容量（防浮点超支回归）。"""
        cfg = SimConfig(duration=2, cap_per_instance=1.0)
        arrivals = [[] for _ in range(2)]
        work = []
        # t=0 灌入 200 个 work=0.1 的请求；4 实例容量=4.0 实例秒 -> 最多 40 个
        for rid in range(200):
            arrivals[0].append(rid)
            work.append(0.1)
        res = simulate(arrivals, work, cfg,
                       explicit_events=make_initial_events(cfg),
                       rng=random.Random(0))
        self.assertLessEqual(res.served[0], 40)
        self.assertEqual(res.qlen_end[0], 160)
        # 利用率必须打满但不超过 1
        self.assertAlmostEqual(res.true_util[0], 1.0, places=6)

    def test_request_conservation(self):
        """守恒：服务 + 超时 + 拒收 + 卸载 == 到达。"""
        cfg = SimConfig(duration=400)
        rates = [12 if t < 100 else 80 if t < 300 else 12
                 for t in range(400)]
        arrivals, work = build_poisson_workload(rates)
        res = simulate(arrivals, work, cfg,
                       schedule_delay_fn=lambda t, r: r.uniform(20, 45),
                       rng=random.Random(2))
        accounted = (res.total_served + res.total_timeouts
                     + res.total_rejected + res.total_shed)
        self.assertEqual(accounted, res.total_arrivals)
        for st in res.req_status:
            self.assertIn(st, {s.value for s in RequestStatus})


class FailureModeTests(unittest.TestCase):
    def test_both_timeout_and_rejection_under_overload(self):
        """收紧 SLO 的持续过载应同时产生超时与拒收。"""
        cfg = SimConfig(duration=400, timeout=8.0, max_instances=4)
        rates = [46] * 400
        arrivals, work = build_poisson_workload(rates)
        res = simulate(arrivals, work, cfg,
                       explicit_events=make_initial_events(cfg),
                       rng=random.Random(3))
        self.assertGreater(res.total_timeouts, 0)
        self.assertGreater(res.total_rejected, 0)

    def test_qmax_hard_cap(self):
        """队列长度任何时刻不得超过 qmax。"""
        cfg = SimConfig(duration=200, qmax=50, max_instances=4)
        rates = [90] * 200
        arrivals, work = build_poisson_workload(rates)
        res = simulate(arrivals, work, cfg,
                       explicit_events=make_initial_events(cfg),
                       rng=random.Random(4))
        self.assertLessEqual(max(res.qlen_end), 50)


class WarmupAndScalingTests(unittest.TestCase):
    def test_warming_instances_serve_no_traffic(self):
        """预热实例不计入就绪容量：预热期 ready_count 不变、warming 计数正确。"""
        cfg = SimConfig(duration=400, warmup=90.0)
        rates = [90] * 400
        arrivals, work = build_poisson_workload(rates)
        res = simulate(arrivals, work, cfg,
                       schedule_delay_fn=lambda t, r: 30.0,
                       rng=random.Random(5))
        # 找到首个扩容实例的 launch 与 ready
        scaled = sorted((e for e in res.events if e.source != "initial"),
                        key=lambda e: e.launch_t)
        self.assertTrue(scaled)
        first = scaled[0]
        lt = int(first.launch_t)
        # 预热期内该实例处于 warming，ready 数量不含它
        self.assertGreaterEqual(res.warming_count[lt + 5], 1)
        # 预热结束后 ready 数量上升
        rt = int(first.ready_t)
        self.assertGreaterEqual(res.ready_count[min(rt + 1, cfg.duration - 1)],
                                cfg.initial_instances + 1)

    def test_max_instances_never_exceeded(self):
        """调度延迟期间不得重复决策冲破实例上限。"""
        cfg = SimConfig(duration=800, max_instances=24, scale_step=2)
        rates = [95 if t < 600 else 10 for t in range(800)]
        arrivals, work = build_poisson_workload(rates)
        res = simulate(arrivals, work, cfg,
                       schedule_delay_fn=lambda t, r: r.uniform(20, 45),
                       rng=random.Random(6))
        self.assertLessEqual(res.peak_instances, 24)
        self.assertLessEqual(len(res.events), 24)

    def test_shift_preserves_warmup_duration(self):
        """平移扩容事件时预热时长必须保持不变（提前扩容也要等满预热）。"""
        cfg = SimConfig()
        events = make_initial_events(cfg) + [
            InstanceEvent(id="x1", decision_t=100.0, launch_t=130.0,
                          ready_t=220.0, warmup=90.0, source="autoscaler")
        ]
        shifted = shift_events([e for e in events if e.source != "initial"],
                               -60.0, cfg)
        self.assertAlmostEqual(
            shifted[0].ready_t - shifted[0].launch_t, 90.0)
        self.assertAlmostEqual(shifted[0].launch_t, 70.0)


class StabilizationTests(unittest.TestCase):
    def test_stabilization_after_last_failure(self):
        """回稳时刻必须晚于最后一个故障秒。"""
        cfg = SimConfig(duration=600)
        rates = [12 if t < 150 else 90 if t < 400 else 12
                 for t in range(600)]
        arrivals, work = build_poisson_workload(rates)
        res = simulate(arrivals, work, cfg,
                       schedule_delay_fn=lambda t, r: 30.0,
                       rng=random.Random(7))
        if res.last_failure_t is not None:
            self.assertIsNotNone(res.stabilization_t)
            self.assertGreater(res.stabilization_t, res.last_failure_t)


if __name__ == "__main__":
    unittest.main(verbosity=2)
