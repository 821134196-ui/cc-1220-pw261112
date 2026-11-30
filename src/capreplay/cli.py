"""命令行接口：generate / replay / validate / timeline。

统一入口（隔离模式）：
    python3 -I run.py generate --data-dir ../data
    python3 -I run.py replay   --data-dir ../data --out ../out
    python3 -I run.py validate --data-dir ../data
    python3 -I run.py timeline --data-dir ../data
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .analysis import analyze
from .dataops import (
    GROUND_TRUTH,
    SCENARIO_JSON,
    config_from_dict,
    read_json,
    write_json,
)
from .generator import generate_dataset
from .model import SimConfig
from .report import render_report
from .timeline import ascii_timeline, build_timeline
from .validation import validate


def _load_config(data_dir: str) -> SimConfig:
    scenario_path = f"{data_dir}/{SCENARIO_JSON}"
    if os.path.exists(scenario_path):
        meta = read_json(scenario_path)
        return config_from_dict(meta["config"])
    return SimConfig()


def cmd_generate(args) -> int:
    meta = generate_dataset(args.data_dir, seed=args.seed)
    print(f"[generate] 数据集已写入 {args.data_dir}")
    print(f"  事故组真值故障: {meta['incident']['truth_summary']['failures']} "
          f"(超时 {meta['incident']['truth_summary']['timeouts']} + "
          f"拒收 {meta['incident']['truth_summary']['rejected']})")
    print(f"  对照组真值故障: {meta['control']['truth_summary']['failures']}")
    print(f"  事故观测行数: {meta['incident']['observed_rows']}")
    return 0


def cmd_replay(args) -> int:
    config = _load_config(args.data_dir)
    inc_dir = f"{args.data_dir}/incident"
    ctl_dir = f"{args.data_dir}/control"

    analysis_out = analyze(inc_dir, ctl_dir, config, seed=args.seed)
    validation_out = validate(inc_dir, ctl_dir, config, seed=args.seed + 1)
    tl_inc = build_timeline(inc_dir, config)
    tl_ctl = build_timeline(ctl_dir, config)

    truth = None
    gt_path = f"{inc_dir}/{GROUND_TRUTH}"
    if os.path.exists(gt_path) and args.with_truth:
        truth = read_json(gt_path)

    os.makedirs(args.out, exist_ok=True)
    machine = {
        "analysis": analysis_out,
        "validation": validation_out,
        "timeline_incident": tl_inc,
        "timeline_control": tl_ctl,
    }
    write_json(f"{args.out}/results.json", machine)

    report = render_report(analysis_out, validation_out, tl_inc, tl_ctl, truth)
    with open(f"{args.out}/report.md", "w", encoding="utf-8") as fh:
        fh.write(report)

    print(f"[replay] 结果已写入 {args.out}/results.json 与 {args.out}/report.md")
    print(f"  对照组区间覆盖率: {validation_out['interval_coverage']:.1%}, "
          f"误报率: {validation_out['false_claim_rate']:.1%}")
    _print_verdict_summary(analysis_out)
    return 0


def cmd_validate(args) -> int:
    config = _load_config(args.data_dir)
    v = validate(f"{args.data_dir}/incident", f"{args.data_dir}/control", config)
    print(json.dumps(v, ensure_ascii=False, indent=2))
    return 0 if v["false_claim_rate"] == 0.0 else 2


def cmd_timeline(args) -> int:
    config = _load_config(args.data_dir)
    inc_dir = f"{args.data_dir}/incident"
    gt_path = f"{inc_dir}/{GROUND_TRUTH}"
    if not os.path.exists(gt_path):
        print("timeline 需要 ground_truth.json（本地完整数据）", file=sys.stderr)
        return 1
    gt = read_json(gt_path)
    print(ascii_timeline(gt["per_second"], config))
    print()
    tl = build_timeline(inc_dir, config)
    print(json.dumps(tl, ensure_ascii=False, indent=2))
    return 0


def _print_verdict_summary(analysis_out: dict) -> None:
    order = {"supported": 0, "inconclusive": 1, "harmful": 2}
    rows = sorted(analysis_out["scenarios"],
                  key=lambda s: (order[s["verdict"]], s["kind"]))
    for s in rows:
        a = s["avoided"]
        print(f"  [{s['verdict']:<12}] {s['label']:<26} "
              f"避免故障 [{a['lo']:7.0f}, {a['hi']:7.0f}]")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="capreplay",
        description="容量不足回放与反事实推断工具（区间推断，不做过度承诺）",
    )
    sub = p.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="生成事故组(有损)+对照组(完整)本地数据集")
    g.add_argument("--data-dir", required=True)
    g.add_argument("--seed", type=int, default=20261130)
    g.set_defaults(func=cmd_generate)

    r = sub.add_parser("replay", help="回放 + 三类反事实 + 对照组检验 + 报告")
    r.add_argument("--data-dir", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--with-truth", action="store_true",
                   help="报告中纳入本地真值做自检（生产分析不应开启）")
    r.set_defaults(func=cmd_replay)

    v = sub.add_parser("validate", help="仅运行对照组端到端检验")
    v.add_argument("--data-dir", required=True)
    v.set_defaults(func=cmd_validate)

    t = sub.add_parser("timeline", help="打印 ASCII 时间线与滞后链")
    t.add_argument("--data-dir", required=True)
    t.set_defaults(func=cmd_timeline)
    return p


def main(argv: list[str]) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
