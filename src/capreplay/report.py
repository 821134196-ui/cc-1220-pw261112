"""中文 Markdown 报告生成。

措辞纪律：
  - supported：区间下界超过最小实际效应，才写“可减少”；
  - inconclusive：明确写“在现有采样下不能声称一定减少故障”；
  - harmful：写“会增加故障”。
所有数字以区间 [lo, hi] 呈现，mid 仅作参考，不充当确定性结论。
"""

from __future__ import annotations

from .analysis import MIN_PRACTICAL_EFFECT

VERDICT_CN = {
    "supported": "有证据支持可减少故障",
    "inconclusive": "证据不足，不能声称一定减少故障",
    "harmful": "会增加故障（有害）",
}

KIND_CN = {
    "scale_delay": "延迟扩容",
    "early_scale": "提前扩容",
    "traffic_shed": "流量卸载",
}


def _fmt_iv(iv: dict, unit: str = "") -> str:
    return f"[{iv['lo']:.0f}, {iv['hi']:.0f}]{unit}（参考中值 {iv['mid']:.0f}）"


def render_report(analysis: dict, validation: dict, timeline_inc: dict,
                  timeline_ctl: dict, truth: dict | None) -> str:
    L = []
    L.append("# 容量不足回放与反事实推断报告\n")
    L.append("> 本报告所有故障增减数字均为**区间**而非点估计。区间由请求日志黑洞、"
             "队列采样缺口等数据缺失下的三条重建曲线（下界/中值/上界）配对回放得到。"
             "凡区间跨越 0 或效应低于实际意义阈值，一律判定为“不能声称一定减少故障”。\n")

    # ---- 1. 事件回放 ----
    L.append("## 1. 事故回放\n")
    obs = analysis["observed"]
    L.append(f"- 观测到的请求日志行数：{obs['observed_rows']}，"
             f"其中可见超时 {obs['observed_timeouts']}、拒收 {obs['observed_rejected']}，"
             f"可见故障合计 {obs['observed_failures']}（黑洞期故障不可见）。")
    bf = analysis["baseline_failures_by_curve"]
    L.append(f"- 基线回放故障数区间：**[{bf['lo']:.0f}, {bf['hi']:.0f}]**"
             f"（中值 {bf['mid']:.0f}）。下界对应乐观到达重建，上界对应黑洞期流量上修。")
    if truth is not None:
        ts = truth["summary"]
        L.append(f"- 本地真值（仅用于自检，生产分析不可得）：故障 {ts['failures']}"
                 f"（超时 {ts['timeouts']} + 拒收 {ts['rejected']}），"
                 f"服务回稳于 t={ts['stabilization_t']}s，峰值实例 {ts['peak_instances']}。")
    L.append("")

    # ---- 2. 调度延迟与失真 ----
    L.append("## 2. 调度延迟、指标失真与服务回稳\n")
    sd = timeline_inc["schedule_delay"]
    if sd["samples"]:
        L.append(f"### 调度延迟（决策 → 实例启动）\n")
        L.append(f"- 样本 {sd['samples']} 次，均值 {sd['mean']}s，"
                 f"中位 {sd['median']}s，范围 [{sd['min']}, {sd['max']}]s。")
    wu = timeline_inc["warmup_seconds"]
    L.append(f"- 预热时长（启动 → 就绪承载）：{wu['min']}–{wu['max']}s。"
             f"**新增实例必须等满预热才能承载流量，提前扩容若不早于预热残余则无效。**")
    L.append("")
    L.append("### 首个扩容决策的滞后链\n")
    L.append("| 阶段 | 时刻 t(s) | 距上一阶段滞后(s) |")
    L.append("|---|---:|---:|")
    for c in timeline_inc["decision_chain"]:
        lag = c.get("lag_from_prev", "")
        t_cell = c["t"] if c.get("observable", True) else "不可观测"
        L.append(f"| {c['stage']} | {t_cell} | {lag} |")
    note = next((c.get("note") for c in timeline_inc["decision_chain"]
                 if c.get("note")), None)
    if note:
        L.append(f"\n> {note}")
    L.append("")
    d = timeline_inc["distortion"]
    L.append("### 指标失真\n")
    if d["true_available"]:
        L.append(f"- 上报利用率相对真值：平均绝对误差 {d['mean_abs_error']}，"
                 f"P90 {d['p90_abs_error']}，最大 {d['max_abs_error']}；"
                 f"正向偏置秒数 {d['positive_bias_seconds']}，"
                 f"偏置均值 {d['mean_positive_bias']}。")
    else:
        L.append(f"- 事故组无真实利用率可对照：{d['note']}。")
        L.append(f"- 上报序列饱和（≥0.999）秒数 {d['reported_saturated_seconds']}，"
                 f"均值 {d['reported_mean']}。预热实例的偏热指标会在负载回落窗口"
                 f"掩盖真实下降，延迟缩容/触发多余扩容。")
    L.append("")

    # ---- 3. 三类反事实 ----
    L.append("## 3. 三类干预能解释的故障范围与资源代价\n")
    L.append(f"实际意义阈值：减少量需超过基线故障的 {MIN_PRACTICAL_EFFECT:.0%}"
             f"（约 {analysis['min_practical_effect']:.0f} 个故障）才判定为有效。\n")

    for kind in ("scale_delay", "early_scale", "traffic_shed"):
        L.append(f"### {KIND_CN[kind]}\n")
        L.append("| 措施 | 可解释/可避免故障区间 | 占基线比例 | 资源代价（中值曲线） | 判定 |")
        L.append("|---|---:|---:|---|---|")
        for s in analysis["scenarios"]:
            if s["kind"] != kind:
                continue
            share = s["avoided_share"]
            r = s["resource"]
            if kind == "traffic_shed":
                cost = f"主动卸载 {r['shed_requests']} 请求；实例秒变化 {r['instance_seconds_delta']:+.0f}"
            else:
                cost = (f"就绪实例秒 {r['instance_seconds_delta']:+.0f}；"
                        f"峰值实例变化 {r['peak_instances_delta']:+d}；"
                        f"回稳时刻变化 {r['stabilization_t_delta']}s")
            sign_share = f"[{share['lo']:+.1%}, {share['hi']:+.1%}]"
            L.append(f"| {s['label']} | {_fmt_iv(s['avoided'])} | {sign_share} | {cost} | "
                     f"**{VERDICT_CN[s['verdict']]}** |")
        L.append("")

    # ---- 4. 对照组检验 ----
    L.append("## 4. 完整记录对照组的推断检验\n")
    L.append(f"- 检验方法：把事故组的数据缺失 mask 套到完整记录的对照组上，"
             f"用同一套重建+反事实管线推断，再用对照组真值核对。")
    L.append(f"- 区间覆盖率：**{validation['interval_coverage']:.1%}**"
             f"（{validation['n_scenarios']} 个反事实场景中，真值落入推断区间的比例）。")
    L.append(f"- 误报率：**{validation['false_claim_rate']:.1%}**"
             f"（真值未实际减少却被判定为“可减少”的比例）。")
    L.append("")
    L.append("| 措施 | 参数 | 推断区间 | 对照组真值效果 | 覆盖 | 判定 |")
    L.append("|---|---:|---:|---:|:---:|---|")
    for c in validation["checks"]:
        iv = c["interval"]
        L.append(f"| {KIND_CN[c['kind']]} | {c['param']} | "
                 f"[{iv[0]:.0f}, {iv[1]:.0f}] | {c['truth_effect']} | "
                 f"{'✅' if c['covered'] else '❌'} | {VERDICT_CN[c['verdict']]} |")
    L.append("")

    # ---- 5. 结论纪律 ----
    L.append("## 5. 结论与可信度边界\n")
    L.append(_conclusions(analysis))
    L.append("")
    L.append("### 数据缺失对结论的影响\n")
    L.append(f"- 请求日志黑洞覆盖 {len(analysis['missing_seconds'])} 个采样秒，"
             f"黑洞内到达量只能由邻域速率 × 校准膨胀系数界定。")
    L.append(f"- 膨胀系数经对照组校准为 {analysis['calibration']['chosen_inflate']}，"
             f"对应黑洞到达量覆盖率见校准表；这是区间宽度的主要来源。")
    L.append("- 因此本报告**不提供**任何“某措施必然减少 N 个故障”的点估计承诺；"
             "凡判定为“证据不足”的措施，需补全日志管道或队列采样后才能重新评估。")
    return "\n".join(L)


def _conclusions(analysis: dict) -> str:
    out = []
    supported = [s for s in analysis["scenarios"] if s["verdict"] == "supported"]
    inconc = [s for s in analysis["scenarios"] if s["verdict"] == "inconclusive"]
    harmful = [s for s in analysis["scenarios"] if s["verdict"] == "harmful"]

    if supported:
        out.append("**有证据支持的干预（区间下界仍超过实际意义阈值）：**")
        for s in supported:
            out.append(f"- {s['label']}：可避免故障 {_fmt_iv(s['avoided'])}。")
    if inconc:
        out.append("\n**证据不足、不能声称一定减少故障的干预（区间跨越 0 或效应过小）：**")
        for s in inconc:
            out.append(f"- {s['label']}：区间 {_fmt_iv(s['avoided'])}，"
                       f"在当前采样丢失下无法确认方向。")
    if harmful:
        out.append("\n**确认有害的干预：**")
        for s in harmful:
            out.append(f"- {s['label']}：{_fmt_iv(s['avoided'])}（负值=增加故障）。")
    return "\n".join(out)
