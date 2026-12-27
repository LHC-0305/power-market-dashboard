"""中长期合约 + 日前市场 + 实时市场三段式购电结算与损益分解（纯 numpy/pandas，禁 UI 库）。

结算主体口径（购电组合，正数=购电支出成本，负数=向市场售电退回）：
1. 实际用电量 Q_act_t = load_t × load_scale × Δh（MWh）。默认 load_scale=0.01 表示取输入负荷的 1%
   作为某售电代理主体用电规模（均价、覆盖率与节省比例均与 load_scale 无关）。
2. 中长期合约电量 Q_ML,t = ml_ratio × Q_act,t−24h（前一日同时刻实际电量分解，纯历史滞后、零未来泄漏；
   前 24h 暖机点用序列首点电量填充并如实披露）。合约电价 P_ML 为设定常数（元/MWh）。
3. 日前负荷预测 Q_fc,t = 0.5×Q_act,t−24h + 0.5×Q_act,t−168h（昨日与上周同日同时刻均值，纯历史信息）；
   日前申报电量 Q_DA,t = Q_ML,t + da_participation × (Q_fc,t − Q_ML,t)，偏差电量全部进入实时市场
   Q_RT,t = Q_act,t − Q_DA,t（正为实时超购，负为实时退售）。
4. 电价口径：若输入同时含合法 da_price 与 rt_price 列，则优先使用外部导入的日前/实时价；否则默认把
   输入 price 列视为日前价格 P_DA，并用固定随机种子生成参数化演示实时价差（rt_mean_spread +
   rt_spread_std×N(0,1)）叠加得到演示实时价格 P_RT = P_DA + spread，且显式标记 rt_price_is_synthetic_spread=True。
5. 三段差量账单恒等式（逐时严格成立）：
   C_total,t = Q_ML·P_ML + (Q_DA−Q_ML)·P_DA + (Q_act−Q_DA)·P_RT。
   相对“全电量按实时价购买”的基准成本 C_RT_only = Q_act·P_RT 的节省分解同样严格无残差：
   C_RT_only − C_total = ML_saving + DA_saving，其中
   ML_saving = Q_ML·(P_DA − P_ML)（中长期差价合约相对日前价的锁价收益），
   DA_saving = Q_DA·(P_RT − P_DA)（日前采购相对实时价的时点价差收益；注意此处无交叉残差项）。
6. 中长期合约临界电价：P_ML* = Σ(Q_ML·P_DA) / ΣQ_ML，使 ML_saving 恰为 0（手算可验）。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from io import BytesIO
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SettlementConfig:
    """三段式购电结算参数（演示假设，非任何省份官方结算规则）。

    Attributes:
        ml_ratio: 中长期合约分解比例（相对前一日同时刻实际电量），范围 [0, 1.5]。
        ml_price_yuan_per_mwh: 中长期合约固定电价（元/MWh）。
        da_participation: 日前预测调整权重 α∈[0,1]：Q_DA = Q_ML + α·(Q_fc − Q_ML)。
        load_scale: 结算主体负荷占输入负荷列的比例，必须 >0（仅线性缩放电量与金额）。
        rt_mean_spread_yuan_per_mwh: 合成实时价相对日前价的平均价差（元/MWh），仅无外部双价时生效。
        rt_spread_std_yuan_per_mwh: 合成实时价差随机标准差（元/MWh），必须 >=0。
        spread_seed: 合成实时价差随机种子。
    """

    ml_ratio: float = 0.75
    ml_price_yuan_per_mwh: float = 350.0
    da_participation: float = 1.0
    load_scale: float = 0.01
    rt_mean_spread_yuan_per_mwh: float = 10.0
    rt_spread_std_yuan_per_mwh: float = 40.0
    spread_seed: int = 2026

    def __post_init__(self) -> None:
        """校验参数范围，非法输入抛出 ValueError。"""
        if not (0.0 <= float(self.ml_ratio) <= 1.5):
            raise ValueError(f"ml_ratio 须在 [0, 1.5] 内，当前为 {self.ml_ratio}")
        if not np.isfinite(self.ml_price_yuan_per_mwh):
            raise ValueError("ml_price_yuan_per_mwh 必须为有限数值")
        if not (0.0 <= float(self.da_participation) <= 1.0):
            raise ValueError(f"da_participation 须在 [0, 1] 内，当前为 {self.da_participation}")
        if not np.isfinite(self.load_scale) or self.load_scale <= 0:
            raise ValueError(f"load_scale 必须为有限正数，当前为 {self.load_scale}")
        if not np.isfinite(self.rt_mean_spread_yuan_per_mwh) or float(self.rt_spread_std_yuan_per_mwh) < 0:
            raise ValueError("实时价差均值须有限且标准差非负")


def build_settlement_positions(
    df: pd.DataFrame, interval_minutes: int, cfg: SettlementConfig | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """构建逐时段三段式电量、电价、差量电费与损益表（不修改输入 df）。

    Args:
        df: 含 timestamp、price、load 列的时序；可选含 da_price、rt_price 两列。
        interval_minutes: 时间颗粒度（分钟），须整除 1440。
        cfg: 结算参数。

    Returns:
        (settled_df, meta) 元数据含价差来源、暖机点数、颗粒度与时段小时数。
    """
    cfg = cfg or SettlementConfig()
    if int(interval_minutes) <= 0 or 1440 % int(interval_minutes) != 0:
        raise ValueError(f"interval_minutes 须为整除 1440 的正整数，当前为 {interval_minutes}")
    for col in ("timestamp", "price", "load"):
        if col not in df.columns:
            raise ValueError(f"结算输入缺少必需列：{col}")

    dt_h = float(interval_minutes) / 60.0
    ppd = int(round(24.0 / dt_h))
    work = df.copy()
    work["_ts"] = pd.to_datetime(work["timestamp"])
    work = work.sort_values("_ts").reset_index(drop=True)
    if len(work) < 2 * ppd:
        raise ValueError(f"结算数据至少需要 2 天（{2 * ppd} 个点），当前仅 {len(work)} 点")

    q_act = work["load"].to_numpy(dtype=np.float64) * float(cfg.load_scale) * dt_h
    if not np.all(np.isfinite(q_act)) or np.any(q_act < 0):
        raise ValueError("负荷列含非有限值或负值，无法作为购电实际电量")

    # 纯滞后对齐：昨日 lag24 与上周同日 lag168；暖机点只使用更早历史或首点常数
    lag24 = np.empty(len(work), dtype=np.float64)
    lag24[:ppd] = q_act[0]
    lag24[ppd:] = q_act[:-ppd]
    lag168 = lag24.copy()
    if 7 * ppd < len(work):
        lag168[7 * ppd :] = q_act[: len(work) - 7 * ppd]

    q_ml = float(cfg.ml_ratio) * lag24
    q_fc = 0.5 * lag24 + 0.5 * lag168
    alpha = float(cfg.da_participation)
    q_da = q_ml + alpha * (q_fc - q_ml)
    q_rt = q_act - q_da

    p_da_input = work["price"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(p_da_input)):
        raise ValueError("price 列含非有限值")

    has_ext_da = "da_price" in work.columns and "rt_price" in work.columns
    rt_synthetic = True
    if has_ext_da:
        p_da_ext = pd.to_numeric(work["da_price"], errors="coerce").to_numpy(dtype=np.float64)
        p_rt_ext = pd.to_numeric(work["rt_price"], errors="coerce").to_numpy(dtype=np.float64)
        if np.all(np.isfinite(p_da_ext)) and np.all(np.isfinite(p_rt_ext)):
            p_da = p_da_ext
            p_rt = p_rt_ext
            rt_synthetic = False
        else:
            p_da = p_da_input
    else:
        p_da = p_da_input

    if rt_synthetic:
        rng = np.random.default_rng(int(cfg.spread_seed))
        spread = float(cfg.rt_mean_spread_yuan_per_mwh) + float(
            cfg.rt_spread_std_yuan_per_mwh
        ) * rng.standard_normal(len(work))
        p_rt = p_da + spread
    else:
        spread = p_rt - p_da

    p_ml = np.full(len(work), float(cfg.ml_price_yuan_per_mwh), dtype=np.float64)
    cost_ml = q_ml * p_ml
    cost_da_diff = (q_da - q_ml) * p_da
    cost_rt_diff = q_rt * p_rt
    cost_total = cost_ml + cost_da_diff + cost_rt_diff
    cost_rt_only = q_act * p_rt

    ml_saving = q_ml * (p_da - p_ml)
    da_saving = q_da * (p_rt - p_da)
    saving_vs_rt = cost_rt_only - cost_total

    out = pd.DataFrame(
        {
            "timestamp": work["_ts"],
            "q_act_mwh": q_act,
            "q_ml_mwh": q_ml,
            "q_fc_mwh": q_fc,
            "q_da_mwh": q_da,
            "q_da_diff_mwh": q_da - q_ml,
            "q_rt_mwh": q_rt,
            "p_ml": p_ml,
            "p_da": p_da,
            "p_rt": p_rt,
            "spread_rt_da": spread,
            "cost_ml_yuan": cost_ml,
            "cost_da_diff_yuan": cost_da_diff,
            "cost_rt_diff_yuan": cost_rt_diff,
            "cost_total_yuan": cost_total,
            "cost_rt_only_yuan": cost_rt_only,
            "ml_saving_yuan": ml_saving,
            "da_saving_yuan": da_saving,
            "saving_vs_rt_yuan": saving_vs_rt,
        }
    )
    meta = {
        "interval_minutes": int(interval_minutes),
        "interval_hours": dt_h,
        "points": int(len(out)),
        "days_equiv": float(len(out) / ppd),
        "rt_price_is_synthetic_spread": bool(rt_synthetic),
        "price_source_note": (
            "日前价取自 price 列；实时价由参数化演示价差叠加生成（非真实实时出清价）"
            if rt_synthetic
            else "日前价与实时价均来自外部导入 da_price / rt_price 列"
        ),
        "warmup_rule": f"前 {ppd} 点 lag24 用序列首点电量填充；前 {min(7 * ppd, len(out))} 点 lag168 缺失部分回退 lag24",
        "load_scale": float(cfg.load_scale),
        "config": asdict(cfg),
    }
    return out, meta


def summarize_settlement(settled: pd.DataFrame) -> dict[str, float]:
    """汇总三段式结算总账、相对纯实时基准节省及逐项恒等式残差（全部实时复算）。"""
    q_act = settled["q_act_mwh"].to_numpy(dtype=float)
    q_ml = settled["q_ml_mwh"].to_numpy(dtype=float)
    q_da = settled["q_da_mwh"].to_numpy(dtype=float)
    q_rt = settled["q_rt_mwh"].to_numpy(dtype=float)

    cost_ml = float(np.sum(settled["cost_ml_yuan"]))
    cost_da_diff = float(np.sum(settled["cost_da_diff_yuan"]))
    cost_rt_diff = float(np.sum(settled["cost_rt_diff_yuan"]))
    cost_total = float(np.sum(settled["cost_total_yuan"]))
    cost_rt_only = float(np.sum(settled["cost_rt_only_yuan"]))

    ml_saving = float(np.sum(settled["ml_saving_yuan"]))
    da_saving = float(np.sum(settled["da_saving_yuan"]))
    saving_total = float(np.sum(settled["saving_vs_rt_yuan"]))

    sum_q_act = float(np.sum(q_act))
    sum_q_ml = float(np.sum(q_ml))
    p_da_w = np.sum(q_da * settled["p_da"]) / max(1e-12, float(np.sum(q_da)))
    ml_breakeven_price = (
        float(np.sum(q_ml * settled["p_da"]) / max(1e-12, sum_q_ml)) if sum_q_ml > 1e-9 else float("nan")
    )

    # 手算/会计恒等式残差
    cost_seg_resid = max(
        float(
            np.max(
                np.abs(
                    settled["cost_ml_yuan"]
                    + settled["cost_da_diff_yuan"]
                    + settled["cost_rt_diff_yuan"]
                    - settled["cost_total_yuan"]
                )
            )
        ),
        abs((cost_ml + cost_da_diff + cost_rt_diff) - cost_total),
    )
    saving_resid = max(
        float(
            np.max(
                np.abs(
                    settled["cost_rt_only_yuan"] - settled["cost_total_yuan"] - settled["saving_vs_rt_yuan"]
                )
            )
        ),
        abs(cost_rt_only - cost_total - saving_total),
        abs(saving_total - (ml_saving + da_saving)),
    )
    # 若把合约电价改为临界价 P_ML*，则理论 ML_saving 应归零
    ml_saving_if_at_breakeven = (
        float(np.sum(q_ml * settled["p_da"]) - ml_breakeven_price * sum_q_ml) if sum_q_ml > 1e-9 else 0.0
    )

    avg_rt = cost_rt_only / sum_q_act
    avg_total = cost_total / sum_q_act
    avg_p_da = float(np.sum(q_act * settled["p_da"]) / sum_q_act)
    avg_p_rt = float(np.sum(q_act * settled["p_rt"]) / sum_q_act)

    return {
        "total_act_mwh": sum_q_act,
        "total_ml_mwh": float(np.sum(q_ml)),
        "total_da_mwh": float(np.sum(q_da)),
        "total_rt_net_mwh": float(np.sum(q_rt)),
        "cost_ml_yuan": cost_ml,
        "cost_da_diff_yuan": cost_da_diff,
        "cost_rt_diff_yuan": cost_rt_diff,
        "cost_total_yuan": cost_total,
        "cost_rt_only_yuan": cost_rt_only,
        "ml_saving_yuan": ml_saving,
        "da_saving_yuan": da_saving,
        "saving_vs_rt_yuan": saving_total,
        "saving_vs_rt_pct": (saving_total / cost_rt_only * 100.0) if abs(cost_rt_only) > 1e-9 else 0.0,
        "avg_cost_total_yuan_per_mwh": float(avg_total),
        "avg_cost_rt_only_yuan_per_mwh": float(avg_rt),
        "avg_cost_saving_yuan_per_mwh": float(avg_rt - avg_total),
        "avg_da_price_mwh_weighted_yuan_per_mwh": float(avg_p_da),
        "avg_rt_price_mwh_weighted_yuan_per_mwh": float(avg_p_rt),
        "da_bilateral_avg_price_check_yuan_per_mwh": float(p_da_w),
        "ml_coverage_ratio": float(sum_q_ml / sum_q_act) if sum_q_act > 0 else 0.0,
        "da_forecast_mae_mwh": float(np.mean(np.abs(q_act - settled["q_fc_mwh"].to_numpy(dtype=float)))),
        "q_da_mae_mwh": float(np.mean(np.abs(q_rt))),
        "abs_rt_deviation_ratio": float(np.sum(np.abs(q_rt)) / sum_q_act) if sum_q_act > 0 else 0.0,
        "ml_breakeven_price_yuan_per_mwh": ml_breakeven_price,
        "ml_price_gap_to_breakeven_yuan_per_mwh": float(
            ml_breakeven_price - float(np.median(settled["p_ml"]))
        )
        if sum_q_ml > 1e-9
        else float("nan"),
        "ml_saving_if_p_ml_at_breakeven_yuan": ml_saving_if_at_breakeven,
        "cost_segment_max_abs_resid_yuan": float(cost_seg_resid),
        "saving_decomp_max_abs_resid_yuan": float(saving_resid),
        "negative_price_hours": int(np.sum(settled["p_rt"] < 0.0)),
        "rt_synthetic_hours_share_pct": 0.0,
    }


def monthly_settlement_summary(settled: pd.DataFrame) -> pd.DataFrame:
    """按自然月汇总三段成本与节省；各月之和与全周期总计严格对账。"""
    work = settled.copy()
    work["month"] = pd.to_datetime(work["timestamp"]).dt.strftime("%Y-%m")
    agg = (
        work.groupby("month", sort=True)
        .agg(
            act_mwh=("q_act_mwh", "sum"),
            ml_mwh=("q_ml_mwh", "sum"),
            da_mwh=("q_da_mwh", "sum"),
            cost_ml_yuan=("cost_ml_yuan", "sum"),
            cost_da_diff_yuan=("cost_da_diff_yuan", "sum"),
            cost_rt_diff_yuan=("cost_rt_diff_yuan", "sum"),
            cost_total_yuan=("cost_total_yuan", "sum"),
            cost_rt_only_yuan=("cost_rt_only_yuan", "sum"),
            ml_saving_yuan=("ml_saving_yuan", "sum"),
            da_saving_yuan=("da_saving_yuan", "sum"),
            saving_vs_rt_yuan=("saving_vs_rt_yuan", "sum"),
        )
        .reset_index()
    )
    agg["avg_cost_total_yuan_per_mwh"] = agg["cost_total_yuan"] / agg["act_mwh"]
    agg["saving_vs_rt_pct"] = agg["saving_vs_rt_yuan"] / agg["cost_rt_only_yuan"] * 100.0
    return agg


def sweep_ml_price(
    df: pd.DataFrame,
    interval_minutes: int,
    prices_yuan_per_mwh: list[float] | np.ndarray,
    base_cfg: SettlementConfig | None = None,
) -> pd.DataFrame:
    """扫描中长期合约电价对总成本与中长期锁价损益的影响（数据与预测头寸复用，极快）。"""
    base_cfg = base_cfg or SettlementConfig()
    settled, _ = build_settlement_positions(df, interval_minutes, base_cfg)
    rows: list[dict[str, float]] = []
    for p in prices_yuan_per_mwh:
        c = SettlementConfig(**{**asdict(base_cfg), "ml_price_yuan_per_mwh": float(p)})
        sub = settled
        cost_ml = float(np.sum(sub["q_ml_mwh"] * c.ml_price_yuan_per_mwh))
        cost_total = float(cost_ml + np.sum(sub["cost_da_diff_yuan"]) + np.sum(sub["cost_rt_diff_yuan"]))
        ml_saving = float(np.sum(sub["q_ml_mwh"] * (sub["p_da"] - c.ml_price_yuan_per_mwh)))
        rows.append(
            {
                "ml_price_yuan_per_mwh": float(p),
                "cost_total_yuan": cost_total,
                "ml_saving_yuan": ml_saving,
                "avg_cost_yuan_per_mwh": cost_total / float(np.sum(sub["q_act_mwh"])),
            }
        )
    return pd.DataFrame(rows)


def sweep_ml_ratio(
    df: pd.DataFrame,
    interval_minutes: int,
    ratios: list[float] | np.ndarray,
    base_cfg: SettlementConfig | None = None,
) -> pd.DataFrame:
    """扫描中长期覆盖率 ml_ratio 对总购电成本与节省的影响。"""
    base_cfg = base_cfg or SettlementConfig()
    rows: list[dict[str, float]] = []
    for r in ratios:
        c = SettlementConfig(**{**asdict(base_cfg), "ml_ratio": float(r)})
        settled, _ = build_settlement_positions(df, interval_minutes, c)
        s = summarize_settlement(settled)
        rows.append(
            {
                "ml_ratio": float(r),
                "cost_total_yuan": s["cost_total_yuan"],
                "saving_vs_rt_yuan": s["saving_vs_rt_yuan"],
                "avg_cost_yuan_per_mwh": s["avg_cost_total_yuan_per_mwh"],
            }
        )
    return pd.DataFrame(rows)


def build_settlement_excel_bytes(
    settled: pd.DataFrame,
    summary: dict[str, float],
    monthly_df: pd.DataFrame,
    meta: dict[str, Any],
    cfg: SettlementConfig,
) -> bytes:
    """在内存中生成多工作表 Excel（明细、月度汇总、指标汇总、参数与口径），不落盘。"""
    from openpyxl import Workbook
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    ws_sum = wb.active
    ws_sum.title = "指标汇总"
    ws_sum.append(["指标", "数值"])
    for k, v in summary.items():
        ws_sum.append([k, float(v) if isinstance(v, (int, np.floating)) else v])
    ws_sum.append(["价差与数据来源说明", meta["price_source_note"]])
    ws_sum.append(["口径声明", "演示/外部输入测算，非电网正式结算单；正电费=购电支出"])

    ws_m = wb.create_sheet("月度汇总")
    ws_m.append(list(monthly_df.columns))
    for row in monthly_df.itertuples(index=False):
        ws_m.append(
            [
                float(v)
                if isinstance(v, (np.floating, float))
                else (int(v) if isinstance(v, (np.integer,)) else v)
                for v in row
            ]
        )

    ws_d = wb.create_sheet("逐时结算明细")
    cols = list(settled.columns)
    ws_d.append(cols)
    for row in settled.itertuples(index=False):
        vals = []
        for v in row:
            if hasattr(v, "to_pydatetime"):
                vals.append(v.to_pydatetime())
            elif isinstance(v, (np.floating, float)):
                vals.append(float(v))
            elif isinstance(v, (np.integer, int)):
                vals.append(int(v))
            else:
                vals.append(v)
        ws_d.append(vals)

    ws_c = wb.create_sheet("参数与口径说明")
    ws_c.append(["参数/口径项", "值"])
    for k, v in asdict(cfg).items():
        ws_c.append([k, v])
    ws_c.append(["数据来源与价差性质", meta["price_source_note"]])
    ws_c.append(["暖机规则", meta["warmup_rule"]])
    ws_c.append(["结算恒等式", "C_total = Q_ML*P_ML + (Q_DA-Q_ML)*P_DA + (Q_act-Q_DA)*P_RT"])
    ws_c.append(["节省对账恒等式", "C_RT_only - C_total = sum(Q_ML*(P_DA-P_ML)) + sum(Q_DA*(P_RT-P_DA))"])

    for ws in wb.worksheets:
        for col_idx in range(1, min(ws.max_column + 1, 25)):
            ws.column_dimensions[get_column_letter(col_idx)].width = 24

    bio = BytesIO()
    wb.save(bio)
    return bio.getvalue()


def build_settlement_markdown_report(
    summary: dict[str, float],
    monthly_df: pd.DataFrame,
    meta: dict[str, Any],
    data_badge: str,
) -> str:
    """生成自包含中文 Markdown 结算分析报告（数字与 summary/monthly_df 完全同源）。"""
    lines = [
        "# 中长期—日前—实时三段式购电结算损益报告",
        "",
        f"- **数据口径**：{data_badge}",
        f"- **价格来源**：{meta['price_source_note']}",
        f"- **样本规模**：{meta['points']} 个时段（约 {meta['days_equiv']:.2f} 天），间隔 {meta['interval_minutes']} 分钟",
        f"- **暖机规则**：{meta['warmup_rule']}",
        "",
        "## 一、总账对账与损益分解",
        "",
        "| 指标 | 数值 |",
        "| --- | ---: |",
        f"| 实际结算电量（MWh） | {summary['total_act_mwh']:,.2f} |",
        f"| 中长期合约电费（元） | {summary['cost_ml_yuan']:,.2f} |",
        f"| 日前差量电费（元） | {summary['cost_da_diff_yuan']:,.2f} |",
        f"| 实时差量电费（元） | {summary['cost_rt_diff_yuan']:,.2f} |",
        f"| 组合总购电成本（元） | {summary['cost_total_yuan']:,.2f} |",
        f"| 全电量纯实时现货基准成本（元） | {summary['cost_rt_only_yuan']:,.2f} |",
        f"| 中长期合约锁价节省（元） | {summary['ml_saving_yuan']:,.2f} |",
        f"| 日前交易时点节省（元） | {summary['da_saving_yuan']:,.2f} |",
        f"| 相对纯实时合计节省（元 / %） | {summary['saving_vs_rt_yuan']:,.2f} / {summary['saving_vs_rt_pct']:.2f}% |",
        f"| 组合购电均价（元/MWh） | {summary['avg_cost_total_yuan_per_mwh']:.2f} |",
        f"| 纯实时购电均价（元/MWh） | {summary['avg_cost_rt_only_yuan_per_mwh']:.2f} |",
        f"| 中长期电量覆盖率 | {summary['ml_coverage_ratio'] * 100:.2f}% |",
        f"| 实时绝对偏差电量占比 | {summary['abs_rt_deviation_ratio'] * 100:.2f}% |",
        f"| 中长期临界合约电价 P_ML*（元/MWh） | {summary['ml_breakeven_price_yuan_per_mwh']:.4f} |",
        f"| 三段成本分项最大残差（元） | {summary['cost_segment_max_abs_resid_yuan']:.2e} |",
        f"| 节省分解最大残差（元） | {summary['saving_decomp_max_abs_resid_yuan']:.2e} |",
        "",
        "## 二、月度汇总",
        "",
        "| 月份 | 实际电量(MWh) | 总购电成本(万元) | 纯实时基准成本(万元) | 中长期节省(万元) | 日前节省(万元) | 节省比例 | 均价(元/MWh) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in monthly_df.itertuples(index=False):
        lines.append(
            f"| {r.month} | {r.act_mwh:,.1f} | {r.cost_total_yuan / 1e4:,.2f} | {r.cost_rt_only_yuan / 1e4:,.2f} | "
            f"{r.ml_saving_yuan / 1e4:,.2f} | {r.da_saving_yuan / 1e4:,.2f} | {r.saving_vs_rt_pct:.2f}% | {r.avg_cost_total_yuan_per_mwh:.2f} |"
        )
    lines += [
        "",
        "## 三、核心公式与边界声明",
        "",
        "- 三段差量电费：`C_total = Q_ML·P_ML + (Q_DA−Q_ML)·P_DA + (Q_act−Q_DA)·P_RT`；差量为负即向市场退售。",
        "- 相对纯实时节省：`ML_saving = Σ Q_ML·(P_DA−P_ML)`，`DA_saving = Σ Q_DA·(P_RT−P_DA)`，`C_RT_only − C_total = ML_saving + DA_saving`（无交叉残差）。",
        "- 中长期临界电价：`P_ML* = Σ(Q_ML·P_DA) / Σ Q_ML`，此处合约锁价损益恰为 0。",
        "- 本结果为模型口径测算，不含输配电价、政府性基金及附加、功率因数考核与各省现货规则特殊补偿；示例电价与价差均为演示参数。",
        "",
    ]
    return chr(10).join(lines)
