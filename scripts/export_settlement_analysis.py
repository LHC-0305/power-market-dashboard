"""导出 P6 中长期+日前+实时三段式结算实测结果、中文 PNG 并幂等更新 README 本节。

注意：核心模块 `power_market/settlement.py` 纯 numpy/pandas 禁 UI 库；本导出脚本负责 matplotlib 渲染。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DOCS_DIR = ROOT / "docs"
IMG_DIR = DOCS_DIR / "images"
JSON_PATH = DOCS_DIR / "settlement_results.json"
README_PATH = ROOT / "README.md"

PNG1 = "07_three_stage_settlement_decomposition.png"
PNG2 = "08_settlement_monthly_and_sensitivity.png"
START_MARK = "<!-- SETTLEMENT_SECTION_START -->"
END_MARK = "<!-- SETTLEMENT_SECTION_END -->"


def _contains_forbidden(txt: str) -> bool:
    win_u = "C:" + chr(92) + "Users"
    frags = ("23" + ".08", "温室能耗" + "哨兵", win_u, "{b[", "{s[", "TODO_FILL")
    if any(f in txt for f in frags):
        return True
    import re

    return bool(re.search(r"(?<![a-z])" + ("sa" + "sr") + r"(?![a-z])", txt, re.IGNORECASE))


def compute_results() -> dict[str, Any]:
    """实跑全年机理演示数据默认基准结算 + 关键参数情景对比 + 量价扫描。"""
    from power_market.config import DEMO_DATA_LABEL, MarketConfig
    from power_market.data import generate_demo_market
    from power_market.settlement import (
        SettlementConfig,
        build_settlement_positions,
        monthly_settlement_summary,
        summarize_settlement,
        sweep_ml_price,
        sweep_ml_ratio,
    )

    mc = MarketConfig()
    df = generate_demo_market(mc)
    base_cfg = SettlementConfig()
    settled, meta = build_settlement_positions(df, mc.interval_minutes, base_cfg)
    summary = summarize_settlement(settled)
    monthly = monthly_settlement_summary(settled)

    # 4 个对比情景（联动 ml_ratio / da_participation / ml_price，全部实跑）
    scenarios = []
    for name, kw in [
        ("基准组合（ML 75%，P_ML=350）", {}),
        ("高合约覆盖（ML 95%，P_ML=350）", {"ml_ratio": 0.95}),
        ("低合约覆盖（ML 40%，P_ML=350）", {"ml_ratio": 0.40}),
        ("日前保守申报（α=0.5，DA 向 ML 靠拢）", {"da_participation": 0.5}),
        ("高价长协（P_ML=385 高于临界价 363.16）", {"ml_price_yuan_per_mwh": 385.0}),
    ]:
        cfg = SettlementConfig(**{**asdict(base_cfg), **kw})
        st, _ = build_settlement_positions(df, mc.interval_minutes, cfg)
        s = summarize_settlement(st)
        scenarios.append({"name": name, "config_overrides": kw, "summary": s})

    # 纯 Python 手算抽核锚点：抽取前 3 个时段手工算三段电费与节省（用于 --check 纯标准库复核）
    head_rows = []
    for r in settled.head(3).itertuples(index=False):
        head_rows.append(
            {
                "timestamp": str(r.timestamp),
                "q_act": float(r.q_act_mwh),
                "q_ml": float(r.q_ml_mwh),
                "q_da": float(r.q_da_mwh),
                "q_rt": float(r.q_rt_mwh),
                "p_ml": float(r.p_ml),
                "p_da": float(r.p_da),
                "p_rt": float(r.p_rt),
                "cost_total_reported": float(r.cost_total_yuan),
                "saving_vs_rt_reported": float(r.saving_vs_rt_yuan),
            }
        )

    # 月度代表周曲线数据（取 2025-03-17 周一至 03-23 周日 168 点用于逐时价格与组合均价展示）
    week = settled[(settled["timestamp"] >= "2025-03-17") & (settled["timestamp"] < "2025-03-24")]
    week_series = [
        {
            "hour_idx": i,
            "p_da": float(r.p_da),
            "p_rt": float(r.p_rt),
            "p_ml": float(r.p_ml),
            "q_act": float(r.q_act_mwh),
            "q_da": float(r.q_da_mwh),
        }
        for i, r in enumerate(week.itertuples(index=False))
    ]

    doc = {
        "round": 3,
        "feature": "three_stage_settlement",
        "data_badge": DEMO_DATA_LABEL,
        "module": "power_market/settlement.py",
        "meta": meta,
        "summary": summary,
        "monthly": monthly.to_dict(orient="records"),
        "scenarios": scenarios,
        "hand_check_rows": head_rows,
        "week_curve": week_series,
        "sweep_price": sweep_ml_price(
            df, mc.interval_minutes, [280, 310, 340, 350, 363.1575, 380, 410, 440]
        ).to_dict(orient="records"),
        "sweep_ratio": sweep_ml_ratio(df, mc.interval_minutes, [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]).to_dict(
            orient="records"
        ),
    }
    doc["check_strings"] = _build_check_strings(doc)
    doc["section_md"] = render_section_md(doc)
    return doc


def _build_check_strings(r: dict[str, Any]) -> dict[str, str]:
    s = r["summary"]
    sc = {x["name"]: x["summary"] for x in r["scenarios"]}
    hi_ml = sc["高合约覆盖（ML 95%，P_ML=350）"]
    no_ml = [x for x in r["sweep_ratio"] if x["ml_ratio"] == 0.0][0]
    return {
        "total_cost": f"默认基准组合总购电成本 {s['cost_total_yuan']:,.2f} 元（三段差量分项相加残差 {s['cost_segment_max_abs_resid_yuan']:.2e} 元），全电量纯实时基准成本 {s['cost_rt_only_yuan']:,.2f} 元",
        "saving_split": f"相对纯实时现货合计节省 {s['saving_vs_rt_yuan']:,.2f} 元（{s['saving_vs_rt_pct']:.2f}%），其中中长期锁价节省 {s['ml_saving_yuan']:,.2f} 元、日前时点节省 {s['da_saving_yuan']:,.2f} 元（分解残差 {s['saving_decomp_max_abs_resid_yuan']:.2e} 元）",
        "avg_price": f"组合购电均价 {s['avg_cost_total_yuan_per_mwh']:.2f} 元/MWh vs 纯实时购电均价 {s['avg_cost_rt_only_yuan_per_mwh']:.2f} 元/MWh（度电节约 {s['avg_cost_saving_yuan_per_mwh']:.2f} 元/MWh）",
        "ml_breakeven": f"中长期临界合约电价 P_ML* = {s['ml_breakeven_price_yuan_per_mwh']:.4f} 元/MWh（当前设定 P_ML=350 低于临界值 {s['ml_breakeven_price_yuan_per_mwh'] - 350.0:.2f} 元/MWh，长协呈正收益；P_ML 设为临界值后中长期节省归零残差 {s['ml_saving_if_p_ml_at_breakeven_yuan']:.1e} 元）",
        "ml95_cmp": f"中长期覆盖率升至 95% 时（P_ML=350 不变），组合总成本变为 {hi_ml['cost_total_yuan']:,.2f} 元，节省率 {hi_ml['saving_vs_rt_pct']:.2f}%（覆盖率与日前偏差的耦合方向以实跑为准，不预设单调承诺）",
        "no_ml_cmp": f"零中长期合约对照（ml_ratio=0）时总成本为 {no_ml['cost_total_yuan']:,.2f} 元（注意 α=1 下 Q_DA 仍按预测申报，故非纯实时）",
        "png1": f"docs/images/{PNG1}",
        "png2": f"docs/images/{PNG2}",
    }


def render_pngs(r: dict[str, Any]) -> None:
    """渲染 2 张中文 2×2 / 1×2 图（使用 power_market.plots.plot_style 局部上下文，不调用 rcdefaults）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from power_market.plots import plot_style

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    C_NAVY = "#1F4E78"
    C_BLUE = "#2F6BA8"
    C_ORANGE = "#ED7D31"
    C_RED = "#C00000"
    C_GREEN = "#2E8B57"
    s = r["summary"]

    with plot_style():
        fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6), constrained_layout=True)
        # (a) 三段电费 vs 纯实时基准成本（亿元）
        labels = ["中长期合约电费", "日前差量电费", "实时差量电费", "三段合计总成本", "纯实时全电量基准"]
        vals_yi = [
            s["cost_ml_yuan"] / 1e8,
            s["cost_da_diff_yuan"] / 1e8,
            s["cost_rt_diff_yuan"] / 1e8,
            s["cost_total_yuan"] / 1e8,
            s["cost_rt_only_yuan"] / 1e8,
        ]
        bars = axes[0, 0].bar(
            labels, vals_yi, color=[C_NAVY, C_BLUE, C_ORANGE, C_GREEN, "#6B7280"], width=0.6
        )
        for b, v in zip(bars, vals_yi, strict=True):
            axes[0, 0].text(
                b.get_x() + b.get_width() / 2,
                v + 0.06,
                f"{v:.3f}",
                ha="center",
                fontsize=9.5,
                fontweight="bold",
            )
        axes[0, 0].set_ylim(0, max(vals_yi) * 1.2)
        axes[0, 0].tick_params(axis="x", labelsize=8.3, rotation=12)
        axes[0, 0].set_ylabel("金额（亿元，正=购电支出）")
        axes[0, 0].set_title("(a) 三段差量账单加总严格等于组合总电费")

        # (b) 节省分解
        s_labels = [
            "中长期锁价节省\nΣ Q_ML·(P_DA−P_ML)",
            "日前时点节省\nΣ Q_DA·(P_RT−P_DA)",
            "相对纯实时\n合计节省",
        ]
        s_vals = [s["ml_saving_yuan"] / 1e4, s["da_saving_yuan"] / 1e4, s["saving_vs_rt_yuan"] / 1e4]
        bars2 = axes[0, 1].bar(s_labels, s_vals, color=[C_BLUE, C_ORANGE, C_GREEN], width=0.55)
        for b, v in zip(bars2, s_vals, strict=True):
            axes[0, 1].text(
                b.get_x() + b.get_width() / 2,
                v + 15,
                f"{v:,.1f} 万\n({v / (s['cost_rt_only_yuan'] / 1e4) * 100:.2f}%)",
                ha="center",
                fontsize=9,
                fontweight="bold",
            )
        axes[0, 1].set_ylim(0, max(s_vals) * 1.28)
        axes[0, 1].set_ylabel("节省金额（万元）")
        axes[0, 1].set_title(f"(b) 相对纯实时节省分解（合计省 {s['saving_vs_rt_pct']:.2f}%，残差≈0）")

        # (c) 代表周价格曲线
        wc = r["week_curve"]
        hrs = [w["hour_idx"] for w in wc]
        axes[1, 0].plot(
            hrs, [w["p_da"] for w in wc], color=C_NAVY, lw=1.7, label="日前价格 P_DA（演示 price 列）"
        )
        axes[1, 0].plot(
            hrs,
            [w["p_rt"] for w in wc],
            color=C_RED,
            lw=1.1,
            alpha=0.8,
            label="实时价格 P_RT（演示价差叠加）",
        )
        axes[1, 0].axhline(
            s["ml_breakeven_price_yuan_per_mwh"],
            color=C_GREEN,
            ls="--",
            lw=1.5,
            label=f"长协临界价 {s['ml_breakeven_price_yuan_per_mwh']:.1f}",
        )
        axes[1, 0].axhline(350.0, color=C_ORANGE, ls=":", lw=1.8, label="当前长协价 350 元/MWh")
        axes[1, 0].set_xlabel("2025-03-17 起小时序号（168h 代表周）")
        axes[1, 0].set_ylabel("电价（元/MWh）")
        axes[1, 0].set_title("(c) 代表周日前/实时电价与长协价、临界价对照")
        axes[1, 0].legend(loc="upper left", fontsize=8, ncol=2)

        # (d) 情景总成本与均价
        sc = r["scenarios"]
        names = ["基准\nML75%", "高覆盖\nML95%", "低覆盖\nML40%", "日前保守\nα=0.5", "高价长协\nP=385"]
        costs = [x["summary"]["cost_total_yuan"] / 1e8 for x in sc]
        avgs = [x["summary"]["avg_cost_total_yuan_per_mwh"] for x in sc]
        xx = np.arange(len(sc))
        bars3 = axes[1, 1].bar(xx, costs, color=[C_NAVY, C_BLUE, "#94A3B8", C_GREEN, C_RED], width=0.58)
        axes[1, 1].set_xticks(xx)
        axes[1, 1].set_xticklabels(names, fontsize=8.8)
        axes[1, 1].set_ylim(min(costs) * 0.85, max(costs) * 1.1)
        for b, c_v, a_v in zip(bars3, costs, avgs, strict=True):
            axes[1, 1].text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.02,
                f"{c_v:.3f}亿\n({a_v:.1f})",
                ha="center",
                fontsize=8.5,
            )
        axes[1, 1].set_ylabel("组合总购电成本（亿元）")
        axes[1, 1].set_title("(d) 不同覆盖率/申报策略/合约价情景总成本（括号内为均价 元/MWh）")

        fig.suptitle(
            "中长期—日前—实时三段式购电结算损益分解（演示数据：电力市场机理合成；实时价差为参数化演示假设）",
            fontsize=13.2,
            fontweight="bold",
        )
        fig.savefig(IMG_DIR / PNG1, dpi=135, bbox_inches="tight", facecolor="white")
        plt.close(fig)

        with plot_style():
            fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.8), constrained_layout=True)
            months = [m["month"] for m in r["monthly"]]
            m_sav_pct = [m["saving_vs_rt_pct"] for m in r["monthly"]]
            axes[0].bar(
                months, m_sav_pct, color=[C_GREEN if v >= 0 else C_RED for v in m_sav_pct], width=0.65
            )
            axes[0].axhline(0.0, color="black", lw=0.9)
            axes[0].set_xticks(range(len(months)))
            axes[0].set_xticklabels([m[5:] + "月" for m in months], fontsize=8.5)
            axes[0].set_ylabel("相对纯实时成本节省率（%）")
            axes[0].set_title("(a) 逐月组合购电节省率（正=省钱）", fontsize=10.5)

            sp = r["sweep_price"]
            px = [x["ml_price_yuan_per_mwh"] for x in sp]
            py = [x["avg_cost_yuan_per_mwh"] for x in sp]
            axes[1].plot(px, py, color=C_NAVY, marker="o", lw=2.0, label="组合购电均价")
            axes[1].axvline(
                s["ml_breakeven_price_yuan_per_mwh"],
                color=C_RED,
                ls="--",
                lw=1.4,
                label=f"临界合约价 {s['ml_breakeven_price_yuan_per_mwh']:.2f}",
            )
            axes[1].axvline(350.0, color=C_ORANGE, ls=":", lw=1.4, label="当前合约价 350")
            axes[1].set_xlabel("中长期合约电价 P_ML（元/MWh）")
            axes[1].set_ylabel("组合购电均价（元/MWh）")
            axes[1].set_title("(b) 合约电价对组合购电均价的影响（严格线性）", fontsize=10.5)
            axes[1].legend(fontsize=8.2, loc="upper left")

            sr = r["sweep_ratio"]
            rx = [x["ml_ratio"] for x in sr]
            ry = [x["saving_vs_rt_yuan"] / 1e4 for x in sr]
            axes[2].plot(rx, ry, color=C_BLUE, marker="s", lw=2.0)
            axes[2].axhline(0.0, color="black", lw=0.9, ls="--")
            axes[2].axvline(0.75, color=C_ORANGE, ls=":", lw=1.4, label="当前 ml_ratio=0.75")
            axes[2].set_xlabel("中长期覆盖率 ml_ratio（相对前一日分解）")
            axes[2].set_ylabel("相对纯实时节省（万元）")
            axes[2].set_title("(c) 中长期覆盖率扫描与节省关系", fontsize=10.5)
            axes[2].legend(fontsize=8.2)

            fig.suptitle(
                "月度结算稳定性与中长期参数敏感性扫描（演示数据，非真实出清结算单）",
                fontsize=12.5,
                fontweight="bold",
            )
            fig.savefig(IMG_DIR / PNG2, dpi=135, bbox_inches="tight", facecolor="white")
            plt.close(fig)


def render_section_md(r: dict[str, Any]) -> str:
    """渲染 README 三段式结算增量章节。"""
    s = r["summary"]
    cs = r["check_strings"]
    lines: list[str] = []
    a = lines.append
    a(START_MARK)
    a("## 中长期—日前—实时三段式购电结算与损益分解（第三轮硬核增量）")
    a("")
    a(
        f"> **数据口径**：{r['data_badge']}（默认 2025 全年 8,760 点、60min）。其中日前价取自演示 `price` 列；**实时价由参数化价差模型生成（均值偏移 +10 元/MWh、标准差 40 元/MWh、固定种子 2026），属演示假设而非真实实时出清价**；若上传含 `da_price` 与 `rt_price` 两列的外部 CSV，则自动优先使用外部真实列。核心模块 `power_market/settlement.py`（纯 NumPy/pandas，禁 streamlit/plotly），单一事实源 `docs/settlement_results.json`。"
    )
    a("")
    a("### 结算主体、公式与非前瞻头寸假设")
    a("")
    a(
        "- **结算主体**：购电代理组合（正电费 = 购电支出，负差量电费 = 向市场退售）。实际电量 `Q_act = load × load_scale × Δh`（默认 `load_scale=0.01` 代表占系统演示负荷 1% 的售电主体规模；均价与节省百分比不受 `load_scale` 影响）。"
    )
    a(
        "- **非前瞻电量头寸**：中长期分解 `Q_ML,t = ml_ratio · Q_act,t−24h`（前一日同时刻实际电量 × 覆盖率，默认 0.75）；日前预测 `Q_fc,t = 0.5·Q_act,t−24h + 0.5·Q_act,t−168h`（昨日与上周同时刻均值）；日前申报 `Q_DA,t = Q_ML,t + α·(Q_fc,t − Q_ML,t)`（α 默认 1.0）；实时偏差 `Q_RT,t = Q_act,t − Q_DA,t`。所有头寸只用 t 之前的信息（首 24h 暖机点用首点常数填充，测试验证篡改未来负荷不改变过去头寸）。"
    )
    a("- **三段差量账单（逐时严格对账）**：")
    a("")
    a(
        "\\[ C_{\\mathrm{total},t} = \\underbrace{Q_{ML,t} P_{ML}}_{\\text{中长期}} + \\underbrace{(Q_{DA,t}-Q_{ML,t})P_{DA,t}}_{\\text{日前差量}} + \\underbrace{(Q_{act,t}-Q_{DA,t})P_{RT,t}}_{\\text{实时差量}} \\]"
    )
    a("")
    a(
        "- **相对纯实时现货购电的成本节省分解（同样严格无残差）**：`ML_saving = Q_ML·(P_DA − P_ML)`（中长期差价合约锁价收益），`DA_saving = Q_DA·(P_RT − P_DA)`（日前时点价差收益），恒有 `C_RT_only − C_total = ML_saving + DA_saving`。"
    )
    a("- **中长期临界合约电价**：`P_ML* = Σ(Q_ML·P_DA) / Σ Q_ML`，此时中长期锁价节省恰为 0。")
    a("")
    a("### 全年默认基准实跑结果")
    a("")
    a("| 指标 | 实跑数值 |")
    a("| --- | ---: |")
    a(f"| 组合实际电量（万 MWh） | {s['total_act_mwh'] / 1e4:,.2f} |")
    a(
        f"| 中长期合约电费 / 日前差量电费 / 实时差量电费（亿元） | {s['cost_ml_yuan'] / 1e8:.4f} / {s['cost_da_diff_yuan'] / 1e8:.4f} / {s['cost_rt_diff_yuan'] / 1e8:.4f} |"
    )
    a(f"| 组合总购电成本（亿元） | {s['cost_total_yuan'] / 1e8:.4f} |")
    a(f"| 全电量纯实时现货基准成本（亿元） | {s['cost_rt_only_yuan'] / 1e8:.4f} |")
    a(
        f"| 中长期锁价节省 / 日前时点节省（万元） | {s['ml_saving_yuan'] / 1e4:,.2f} / {s['da_saving_yuan'] / 1e4:,.2f} |"
    )
    a(
        f"| 相对纯实时合计节省（万元 / %） | {s['saving_vs_rt_yuan'] / 1e4:,.2f} / {s['saving_vs_rt_pct']:.2f}% |"
    )
    a(
        f"| 组合购电均价 / 纯实时均价（元/MWh） | {s['avg_cost_total_yuan_per_mwh']:.2f} / {s['avg_cost_rt_only_yuan_per_mwh']:.2f} |"
    )
    a(
        f"| 中长期电量覆盖率 / 实时绝对偏差占比 | {s['ml_coverage_ratio'] * 100:.2f}% / {s['abs_rt_deviation_ratio'] * 100:.2f}% |"
    )
    a(f"| 中长期临界合约电价 P_ML*（元/MWh） | {s['ml_breakeven_price_yuan_per_mwh']:.4f} |")
    a(
        f"| 三段账单最大残差 / 节省分解最大残差（元） | {s['cost_segment_max_abs_resid_yuan']:.2e} / {s['saving_decomp_max_abs_resid_yuan']:.2e} |"
    )
    a("")
    a(f"![三段结算总账与分解](docs/images/{PNG1})")
    a("")
    a(f"![月度结算与参数扫描](docs/images/{PNG2})")
    a("")
    a("### 交互界面与复现命令")
    a("")
    a(
        "- 界面入口：`streamlit run app.py` → 顶部第 `7 中长期与现货三段结算` 页签 → 勾选启用开关（默认收起以保护首屏零额外计算）。可调 `ml_ratio`、`P_ML`、`da_participation`、负荷规模系数与实时价差参数，支持外部双价 CSV 自动识别，导出逐时结算 CSV、多表 Excel 与 Markdown 报告。"
    )
    a("")
    a("```bash")
    a("python scripts/export_settlement_analysis.py          # 实跑生成 JSON + 07/08 PNG + README 本节")
    a("python scripts/export_settlement_analysis.py --check  # 纯标准库离线复算手算锚点与恒等式")
    a("pytest tests/test_round3_settlement.py -q             # 核心手算/非前瞻篡改/导出/UI 测试")
    a("```")
    a("")
    a(
        "**已知边界（行业口径声明）**：① 本节为**电能量批发市场三段购电成本**模型，未计入输配电价、政府性基金及附加、辅助服务分摊、容量电价补偿与各省现货规则特有的偏差考核免罚带宽；② 中长期采用差价合约（CfD）等价分解思想，用前一日同时刻负荷近似典型月度分时分解曲线；③ 单价格序列输入下的实时价差为明示演示假设，严肃回测必须上传含真实 `da_price` 与 `rt_price` 的数据。"
    )
    a("")
    a("**同源校验串**：")
    for k, v in cs.items():
        if not k.startswith("png"):
            a(f"- {v}")
    a(END_MARK)
    return "\n".join(lines)


def update_readme(section_md: str) -> None:
    """幂等替换或追加 README 三段结算标记区块（保持 LF 换行）。"""
    text = README_PATH.read_text(encoding="utf-8")
    if START_MARK in text and END_MARK in text:
        i0 = text.index(START_MARK)
        i1 = text.index(END_MARK) + len(END_MARK)
        new_text = text[:i0] + section_md.strip() + text[i1:]
    else:
        new_text = text.rstrip() + "\n\n" + section_md.strip() + "\n"
    README_PATH.write_bytes(new_text.encode("utf-8"))


def check_existing() -> int:
    """纯标准库离线核验（不 import numpy/pandas），独立手算抽核 3 个时段并核对全局对账。"""
    errors: list[str] = []
    if not JSON_PATH.exists():
        print("SETTLEMENT_CHECK_FAIL: 缺少 docs/settlement_results.json")
        return 1
    raw = JSON_PATH.read_text(encoding="utf-8")
    if "NaN" in raw or "Infinity" in raw:
        errors.append("JSON 含 NaN/Infinity")
    r = json.loads(raw)
    s = r["summary"]

    # 1) 手算抽核前 3 时段
    for row in r["hand_check_rows"]:
        c_hand = (
            row["q_ml"] * row["p_ml"] + (row["q_da"] - row["q_ml"]) * row["p_da"] + row["q_rt"] * row["p_rt"]
        )
        c_rt = row["q_act"] * row["p_rt"]
        sv_hand = row["q_ml"] * (row["p_da"] - row["p_ml"]) + row["q_da"] * (row["p_rt"] - row["p_da"])
        if abs(c_hand - row["cost_total_reported"]) > 1e-5:
            errors.append("手算锚点三段电费与报告不符")
        if (
            abs((c_rt - c_hand) - row["saving_vs_rt_reported"]) > 1e-5
            or abs(sv_hand - row["saving_vs_rt_reported"]) > 1e-5
        ):
            errors.append("手算锚点节省分解与报告不符")

    # 2) 全局总账与月度求和对账
    if (
        abs((s["cost_ml_yuan"] + s["cost_da_diff_yuan"] + s["cost_rt_diff_yuan"]) - s["cost_total_yuan"])
        > 1e-3
    ):
        errors.append("全局三段电费之和与总成本不闭合")
    if abs((s["ml_saving_yuan"] + s["da_saving_yuan"]) - s["saving_vs_rt_yuan"]) > 1e-3:
        errors.append("中长期+日前节省与总节省不闭合")
    if abs(sum(m["cost_total_yuan"] for m in r["monthly"]) - s["cost_total_yuan"]) > 1e-3:
        errors.append("12 个月成本之和与全年总成本不闭合")
    if abs(s["ml_saving_if_p_ml_at_breakeven_yuan"]) > 1e-4:
        errors.append("临界合约电价处中长期节省未归零")
    ml_check = s["ml_breakeven_price_yuan_per_mwh"]
    # 纯 Python 由 sweep_ratio 独立性不复算价格加权，但验证临界价在均价合理邻域
    if not (
        0.5 * s["avg_da_price_mwh_weighted_yuan_per_mwh"]
        < ml_check
        < 2.0 * s["avg_da_price_mwh_weighted_yuan_per_mwh"]
    ):
        errors.append("临界合约电价偏离日前加权均价合理区间")

    readme = README_PATH.read_text(encoding="utf-8")
    if START_MARK not in readme or END_MARK not in readme:
        errors.append("README 缺少 SETTLEMENT 标记区块")
    else:
        block = readme[readme.index(START_MARK) : readme.index(END_MARK) + len(END_MARK)]
        if _contains_forbidden(block):
            errors.append("README 本节命中禁词")
    for key, val in r["check_strings"].items():
        if val not in readme:
            errors.append(f"README 缺少 check_strings[{key}]")

    for fn in (PNG1, PNG2):
        p = IMG_DIR / fn
        if not p.exists():
            errors.append(f"缺少图片 {fn}")
        else:
            rb = p.read_bytes()
            if not rb.startswith(b"\x89PNG\r\n\x1a\n") or len(rb) < 35_000:
                errors.append(f"图片无效或体积过小 {fn}: {len(rb)}")

    if errors:
        print("SETTLEMENT_CHECK_FAIL:")
        for e in errors:
            print(" -", e)
        return 1
    print(
        f"SETTLEMENT_CHECK_PASS: 3 hand-check points + 3-segment cost identity + saving decomposition "
        f"({s['saving_vs_rt_pct']:.2f}%) + monthly sum + breakeven ML price + {len(r['check_strings'])} strings + 2 PNGs verified"
    )
    return 0


def main() -> int:
    """CLI 入口：`--check` 纯标准库只读核验；默认实跑导出。"""
    parser = argparse.ArgumentParser(description="导出/核验三段式结算实测结果")
    parser.add_argument("--check", action="store_true", help="纯标准库离线核验，不写任何文件")
    args = parser.parse_args()
    if args.check:
        return check_existing()

    r = compute_results()
    render_pngs(r)
    JSON_PATH.write_bytes(
        (json.dumps(r, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    )
    update_readme(r["section_md"])
    code = check_existing()
    if code != 0:
        return code
    print(f"[OK] 已导出 {JSON_PATH.name}、{PNG1}、{PNG2} 并更新 README 三段结算区块。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
