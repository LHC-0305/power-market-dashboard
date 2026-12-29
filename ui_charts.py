"""Plotly interactive chart builders for the Streamlit dashboard.

本模块只负责把核心包已算好的结果转成 Plotly Figure 对象，不做任何指标口径计算，
也不 import streamlit（核心指标全部由 power_market 计算，界面仅负责交互与展示）。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from power_market.anomaly import AnomalyResult
from power_market.correlation import correlation_label
from power_market.stats import (
    DEFAULT_EVENING_WINDOW,
    DEFAULT_MIDDAY_WINDOW,
    daily_price_summary,
    price_duration_curve,
    select_representative_week,
)

C_NAVY = "#1F4E78"
C_BLUE = "#2F6BA8"
C_SKY = "#5B9BD5"
C_ORANGE = "#ED7D31"
C_GREEN = "#2E8B57"
C_RED = "#C00000"
C_PURPLE = "#7030A0"
C_GRAY = "#7F7F7F"
C_LIGHT = "#D9D9D9"
FONT_FAMILY = "Microsoft YaHei, SimHei, Noto Sans CJK SC, sans-serif"

WINDOW_EVENING_COLOR = "rgba(112, 48, 160, 0.08)"
WINDOW_MIDDAY_COLOR = "rgba(237, 125, 49, 0.10)"


def _base_layout(title: str, height: int = 430, legend_orientation: str = "h") -> dict[str, Any]:
    """统一 Plotly 中文排版、网格与图例风格（图例置底，不遮挡曲线内部高点）。"""
    return {
        "title": {"text": title, "font": {"size": 15, "color": "#222222"}, "x": 0.01, "xanchor": "left"},
        "height": height,
        "margin": {"l": 62, "r": 64, "t": 62, "b": 96},
        "font": {"family": FONT_FAMILY, "size": 12, "color": "#333333"},
        "paper_bgcolor": "#FFFFFF",
        "plot_bgcolor": "#FFFFFF",
        "hovermode": "closest",
        "legend": {
            "orientation": legend_orientation,
            "yanchor": "top",
            "y": -0.16,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(255,255,255,0.85)",
        },
    }


def _style_axes(fig: go.Figure) -> None:
    """为所有坐标轴应用统一浅灰网格与零线样式。"""
    fig.update_xaxes(showgrid=True, gridcolor="#F0F0F0", zeroline=False, linecolor="#BFBFBF")
    fig.update_yaxes(showgrid=True, gridcolor="#E8E8E8", zerolinecolor="#A6A6A6", linecolor="#BFBFBF")


def add_window_bands(
    fig: go.Figure,
    day_dates: list[pd.Timestamp],
    evening_window: tuple[int, int] = DEFAULT_EVENING_WINDOW,
    midday_window: tuple[int, int] = DEFAULT_MIDDAY_WINDOW,
) -> None:
    """在指定日期列表上叠加午谷与晚峰的半透明背景时段带（底层图层不遮曲线）。"""
    added_ev, added_mid = False, False
    for d in day_dates:
        base = pd.Timestamp(d).normalize()
        if not added_mid:
            fig.add_vrect(
                x0=base + pd.Timedelta(hours=midday_window[0]),
                x1=base + pd.Timedelta(hours=midday_window[1]),
                fillcolor=WINDOW_MIDDAY_COLOR,
                line_width=0,
                layer="below",
                name=f"午谷窗口 [{midday_window[0]},{midday_window[1]})",
                showlegend=True,
            )
            added_mid = True
        else:
            fig.add_vrect(
                x0=base + pd.Timedelta(hours=midday_window[0]),
                x1=base + pd.Timedelta(hours=midday_window[1]),
                fillcolor=WINDOW_MIDDAY_COLOR,
                line_width=0,
                layer="below",
                showlegend=False,
            )
        if not added_ev:
            fig.add_vrect(
                x0=base + pd.Timedelta(hours=evening_window[0]),
                x1=base + pd.Timedelta(hours=evening_window[1]),
                fillcolor=WINDOW_EVENING_COLOR,
                line_width=0,
                layer="below",
                name=f"晚峰窗口 [{evening_window[0]},{evening_window[1]})",
                showlegend=True,
            )
            added_ev = True
        else:
            fig.add_vrect(
                x0=base + pd.Timedelta(hours=evening_window[0]),
                x1=base + pd.Timedelta(hours=evening_window[1]),
                fillcolor=WINDOW_EVENING_COLOR,
                line_width=0,
                layer="below",
                showlegend=False,
            )


def week_price_power_chart(
    df: pd.DataFrame,
    evening_window: tuple[int, int] = DEFAULT_EVENING_WINDOW,
    midday_window: tuple[int, int] = DEFAULT_MIDDAY_WINDOW,
) -> tuple[go.Figure, dict[str, Any]]:
    """代表性周电价（左轴）与负荷/新能源出力（右轴，GW）交互双轴图（含 0 基线对齐）。"""
    wk = select_representative_week(df)
    start, end = pd.Timestamp(wk["start"]), pd.Timestamp(wk["end_exclusive"])
    ts = pd.to_datetime(df["timestamp"])
    sub = df.loc[(ts >= start) & (ts < end)].sort_values("timestamp")
    st = pd.to_datetime(sub["timestamp"])

    fig = go.Figure()
    days = sorted(pd.to_datetime(sub["timestamp"]).dt.normalize().unique().tolist())
    add_window_bands(fig, [pd.Timestamp(d) for d in days], evening_window, midday_window)

    # Right-axis power series in GW
    power_cols = [("load", "系统负荷", C_GRAY, "dash")]
    if "pv" in sub.columns:
        power_cols.append(("pv", "光伏出力", C_ORANGE, "solid"))
    if "wind" in sub.columns:
        power_cols.append(("wind", "风电出力", C_BLUE, "solid"))

    # Compute aligned 0-baseline axis ranges so left 0 CNY/MWh and right 0 GW share pixel height
    p_min, p_max = float(sub["price"].min()), float(sub["price"].max())
    p_span = max(p_max - p_min, 1.0)
    left_lo = min(0.0, p_min - 0.06 * p_span)
    left_hi = p_max + 0.12 * p_span
    right_max = max(float(sub[c].max()) for c, _, _, _ in power_cols if c in sub.columns) / 1000.0
    right_max = max(right_max, 1e-6) * 1.12
    if left_lo < 0:
        frac_below = (0.0 - left_lo) / (left_hi - left_lo)
        right_lo = -right_max * frac_below / max(1.0 - frac_below, 1e-6)
    else:
        right_lo = 0.0

    # Price on left axis (drawn first so legend order follows axes cleanly)
    fig.add_trace(
        go.Scatter(
            x=st,
            y=sub["price"],
            mode="lines",
            name="现货电价 (元/MWh)",
            line={"color": C_NAVY, "width": 2.0},
            hovertemplate="%{x|%m-%d %H:%M}<br>电价 %{y:.2f} 元/MWh<extra></extra>",
        )
    )
    for col, label, color, dash in power_cols:
        fig.add_trace(
            go.Scatter(
                x=st,
                y=pd.to_numeric(sub[col], errors="coerce") / 1000.0,
                mode="lines",
                name=f"{label} (GW)",
                yaxis="y2",
                line={"color": color, "width": 1.5, "dash": dash},
                hovertemplate="%{x|%m-%d %H:%M}<br>" + label + " %{y:.3f} GW<extra></extra>",
            )
        )
    # Highlight negative-price points with red dots so negative hours are never missed
    neg = sub[sub["price"] < 0]
    if len(neg):
        fig.add_trace(
            go.Scatter(
                x=pd.to_datetime(neg["timestamp"]),
                y=neg["price"],
                mode="markers",
                name=f"负电价点（本窗 {len(neg)} 个）",
                marker={"color": C_RED, "size": 6, "symbol": "circle"},
                hovertemplate="%{x|%m-%d %H:%M}<br>负电价 %{y:.2f} 元/MWh<extra></extra>",
            )
        )

    layout = _base_layout(f"代表性周电价与负荷/新能源出力（{wk['label']}｜{wk['short_rule']}）", height=480)
    fig.update_layout(**layout)
    fig.update_layout(
        xaxis={"range": [start, end - pd.Timedelta(minutes=1)], "title": "时间（周一至周日）"},
        yaxis={"title": "现货电价 (元/MWh)", "range": [left_lo, left_hi], "side": "left"},
        yaxis2={
            "title": "负荷 / 出力 (GW)",
            "range": [right_lo, right_max],
            "overlaying": "y",
            "side": "right",
            "showgrid": False,
            "tickformat": ".1f",
        },
    )
    # Hide any negative tick labels on right axis so negative power never visually implied
    if right_lo < 0:
        step = max(0.5, right_max / 6.0)
        pos_ticks = np.arange(0.0, right_max + 1e-9, step)
        # Map right ticks via tickmode/tickvals: negative positions hidden by range tick0
        fig.update_layout(
            yaxis2={
                "tickmode": "linear",
                "tick0": 0.0,
                "dtick": max(0.5, round(right_max / 5.0, 1)),
                "rangemode": "normal",
            }
        )
        fig.layout.yaxis2.tickvals = [float(v) for v in pos_ticks]
    _style_axes(fig)
    return fig, wk


def duration_curve_chart(df: pd.DataFrame) -> go.Figure:
    """电价持续曲线（横轴超出概率 %，纵轴元/MWh）及 P10/P90/均价参考线。"""
    pdc = price_duration_curve(df)
    p10, p90, mean_p = (
        float(df["price"].quantile(0.10)),
        float(df["price"].quantile(0.90)),
        float(df["price"].mean()),
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pdc["exceedance_pct"],
            y=pdc["price"],
            mode="lines",
            name="电价持续曲线",
            line={"color": C_NAVY, "width": 2.2},
            hovertemplate="超出概率 %{x:.2f}%<br>电价 ≥ %{y:.2f} 元/MWh<extra></extra>",
        )
    )
    for y, label, color in (
        (p90, f"P90 = {p90:.2f}", C_RED),
        (mean_p, f"均价 = {mean_p:.2f}", C_GREEN),
        (p10, f"P10 = {p10:.2f}", C_BLUE),
    ):
        fig.add_hline(
            y=y, line_dash="dash", line_color=color, annotation_text=label, annotation_position="top right"
        )
    layout = _base_layout("电价持续曲线（价格从高到低排序后的超出概率分布）", height=420)
    fig.update_layout(**layout, xaxis_title="超出概率 (%)", yaxis_title="现货电价 (元/MWh)")
    _style_axes(fig)
    return fig


def daily_spread_hist_chart(
    df: pd.DataFrame, evening_window: tuple[int, int], midday_window: tuple[int, int]
) -> go.Figure:
    """日内峰谷价差分布直方图（当日有效电价 max−min）。"""
    ds = daily_price_summary(df, evening_window, midday_window)
    vals = ds.loc[ds["n_valid_price"] > 0, "daily_spread"].astype(float)
    mean_sp = float(vals.mean()) if len(vals) else 0.0
    fig = go.Figure(
        go.Histogram(
            x=vals,
            nbinsx=min(30, max(5, int(len(vals) ** 0.5))),
            marker_color=C_BLUE,
            opacity=0.85,
            name="天数",
        )
    )
    fig.add_vline(
        x=mean_sp,
        line_dash="dash",
        line_color=C_RED,
        annotation_text=f"日均 {mean_sp:.2f}",
        annotation_position="top right",
    )
    layout = _base_layout("日内峰谷价差分布（当日 max − min）", height=420)
    fig.update_layout(**layout, xaxis_title="日内峰谷价差 (元/MWh)", yaxis_title="天数 (天)")
    _style_axes(fig)
    return fig


def monthly_overview_chart(monthly_df: pd.DataFrame) -> go.Figure:
    """月度均价柱形（左轴）与负电价占比（右轴 %）组合图。"""
    mcol = "mean_price" if "mean_price" in monthly_df.columns else "price_mean"
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=monthly_df["month_label"],
            y=monthly_df[mcol],
            name="月度均价 (元/MWh)",
            marker_color=C_BLUE,
            hovertemplate="%{x}<br>均价 %{y:.2f} 元/MWh<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=monthly_df["month_label"],
            y=monthly_df["neg_price_share"] * 100.0,
            mode="lines+markers",
            name="负电价占比 (%)",
            yaxis="y2",
            line={"color": C_RED, "width": 2},
            marker={"size": 6},
            hovertemplate="%{x}<br>负电价占比 %{y:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(**_base_layout("月度均价与负电价时段占比（跨自然年同月合并）", height=420))
    fig.update_layout(
        xaxis={"title": "月份"},
        yaxis={"title": "月度均价 (元/MWh)"},
        yaxis2={
            "title": "负电价占比 (%)",
            "overlaying": "y",
            "side": "right",
            "rangemode": "tozero",
            "showgrid": False,
        },
    )
    _style_axes(fig)
    return fig


def diurnal_profile_chart(df: pd.DataFrame, group_col: str | None = None) -> go.Figure:
    """日内分时均价曲线；不分组时叠加 P10–P90 分位带，分组时按季节或工作日/周末绘制多条均价线。"""
    from power_market.stats import diurnal_profile

    fig = go.Figure()
    if group_col is None:
        prof = diurnal_profile(df)
        fig.add_trace(
            go.Scatter(
                x=prof["hour_frac"],
                y=prof["price_p90"],
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=prof["hour_frac"],
                y=prof["price_p10"],
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor="rgba(47, 107, 168, 0.16)",
                name="P10–P90 分位区间",
                hovertemplate="时刻 %{x:.2f}h<br>P10 %{y:.2f} 元/MWh<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=prof["hour_frac"],
                y=prof["price_mean"],
                mode="lines",
                name="分时均价",
                line={"color": C_NAVY, "width": 2.4},
                hovertemplate="时刻 %{x:.2f}h<br>均价 %{y:.2f} 元/MWh<extra></extra>",
            )
        )
    else:
        prof = diurnal_profile(df, group_col=group_col)
        palette = [C_BLUE, C_ORANGE, C_GREEN, C_PURPLE, C_GRAY]
        labels_map: dict[Any, str] = {
            "春季": "春季",
            "夏季": "夏季",
            "秋季": "秋季",
            "冬季": "冬季",
            True: "周末",
            False: "工作日",
        }
        groups = list(prof[group_col].drop_duplicates().tolist())
        for i, g in enumerate(groups):
            sub = prof.loc[prof[group_col] == g]
            lbl = labels_map.get(g, str(g))
            fig.add_trace(
                go.Scatter(
                    x=sub["hour_frac"],
                    y=sub["price_mean"],
                    mode="lines",
                    name=str(lbl),
                    line={"color": palette[i % len(palette)], "width": 2.0},
                    hovertemplate=f"{lbl}<br>时刻 %{{x:.2f}}h<br>均价 %{{y:.2f}} 元/MWh<extra></extra>",
                )
            )
    fig.update_layout(**_base_layout("日内分时电价节律（横轴为时刻小时 0–24）", height=440))
    fig.update_layout(
        xaxis={"title": "时刻 (小时)", "tickmode": "linear", "tick0": 0, "dtick": 2},
        yaxis_title="现货电价 (元/MWh)",
    )
    _style_axes(fig)
    return fig


def heatmap_chart(hm: pd.DataFrame) -> go.Figure:
    """日期 × 24 小时电价热力图（与 README 图 2A 同色系 RdBu_r，色阶 P2–P98 截断）。"""
    z = hm.to_numpy(dtype=float)
    finite = z[np.isfinite(z)]
    zmin = float(np.percentile(finite, 2)) if len(finite) else 0.0
    zmax = float(np.percentile(finite, 98)) if len(finite) else 1.0
    idx = pd.to_datetime(hm.index)
    labels_y = [d.strftime("%Y-%m-%d") for d in idx]
    labels_x = [f"{int(h):02d}" for h in hm.columns]
    # Limit y tick count so dates stay readable
    step = max(1, len(labels_y) // 14)
    tickvals = labels_y[::step]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=labels_x,
            y=labels_y,
            colorscale="RdBu_r",
            zmin=zmin,
            zmax=zmax,
            colorbar={"title": "电价<br>(元/MWh)", "tickformat": ".0f"},
            hovertemplate="日期 %{y}<br>小时 %{x} 时<br>均价 %{z:.2f} 元/MWh<extra></extra>",
        )
    )
    fig.update_layout(
        **_base_layout(f"日期 × 小时电价热力图（色阶截断 P2={zmin:.1f} / P98={zmax:.1f}）", height=520)
    )
    fig.update_layout(
        xaxis={"title": "小时 (0–23)", "tickmode": "linear", "tick0": 0, "dtick": 2},
        yaxis={
            "title": "日期",
            "type": "category",
            "tickmode": "array",
            "tickvals": tickvals,
            "autorange": "reversed",
        },
    )
    return fig


def capture_comparison_chart(capture_map: dict[str, dict]) -> go.Figure:
    """新能源捕获率对比条形图（%），叠加 100% 算术均价基准线。"""
    label_map = {"pv": "光伏", "wind": "风电", "load": "负荷（参考）"}
    names = [label_map.get(k, k) for k in capture_map]
    rates = [float(v["capture_rate"]) * 100.0 for v in capture_map.values()]
    prices = [float(v["capture_price"]) for v in capture_map.values()]
    fig = go.Figure(
        go.Bar(
            x=names,
            y=rates,
            marker_color=[
                C_ORANGE if k == "pv" else (C_BLUE if k == "wind" else C_GRAY) for k in capture_map
            ],
            text=[f"{r:.2f}%" for r in rates],
            textposition="outside",
            customdata=np.array(prices).reshape(-1, 1),
            hovertemplate="%{x}<br>捕获率 %{y:.2f}%<br>捕获电价 %{customdata[0]:.2f} 元/MWh<extra></extra>",
        )
    )
    fig.add_hline(
        y=100.0,
        line_dash="dash",
        line_color=C_GREEN,
        annotation_text="100% = 算术均价基准",
        annotation_position="top left",
    )
    ymax = max(max(rates, default=100.0), 100.0) * 1.22
    fig.update_layout(**_base_layout("电价捕获率对比（捕获电价 ÷ 全时段算术均价）", height=380))
    fig.update_layout(xaxis_title="电量分量", yaxis={"title": "捕获率 (%)", "range": [0, ymax]})
    _style_axes(fig)
    return fig


def output_price_scatter_chart(
    df: pd.DataFrame, source_col: str, max_points: int = 2500, seed: int = 42
) -> go.Figure:
    """出力（GW）—电价散点抽样图（固定随机种子确定性抽样，指标统计始终基于全样本）。"""
    sub = df[["price", source_col]].dropna()
    n_total = len(sub)
    if n_total > max_points:
        rng = np.random.default_rng(seed)
        sub = sub.iloc[rng.choice(n_total, size=max_points, replace=False)]
    label_map = {"pv": "光伏出力", "wind": "风电出力", "load": "系统负荷"}
    lbl = label_map.get(source_col, source_col)
    fig = go.Figure(
        go.Scattergl(
            x=sub[source_col] / 1000.0,
            y=sub["price"],
            mode="markers",
            marker={"size": 5, "color": C_BLUE, "opacity": 0.35},
            name="样本点",
            hovertemplate=f"{lbl} %{{x:.3f}} GW<br>电价 %{{y:.2f}} 元/MWh<extra></extra>",
        )
    )
    fig.update_layout(
        **_base_layout(
            f"{lbl}—电价散点关系（固定 seed 抽样 {len(sub):,} / {n_total:,} 点展示，指标按全样本算）",
            height=420,
        )
    )
    fig.update_layout(xaxis_title=f"{lbl} (GW)", yaxis_title="现货电价 (元/MWh)")
    _style_axes(fig)
    return fig


def correlation_heatmap_chart(corr: pd.DataFrame, method: str) -> go.Figure:
    """相关系数矩阵热力图（[-1, 1] 固定色阶，单元格标注数值）。"""
    labels = [correlation_label(c) for c in corr.columns]
    z = corr.to_numpy(dtype=float)
    text = [["" if not np.isfinite(v) else f"{v:.2f}" for v in row] for row in z]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            zmin=-1.0,
            zmax=1.0,
            zmid=0.0,
            colorscale="RdBu_r",
            text=text,
            texttemplate="%{text}",
            textfont={"size": 12},
            colorbar={"title": "相关系数"},
            hovertemplate="行 %{y} × 列 %{x}<br>r = %{z:.4f}<extra></extra>",
        )
    )
    title = "Pearson 线性相关系数矩阵" if method == "pearson" else "Spearman 秩相关系数矩阵"
    fig.update_layout(**_base_layout(title, height=430, legend_orientation="v"))
    fig.update_layout(margin={"l": 96, "r": 30, "t": 62, "b": 96}, yaxis={"autorange": "reversed"})
    return fig


def corr_with_price_bar_chart(corr: pd.DataFrame, method: str) -> go.Figure:
    """各变量与电价（price）的相关系数排序条形图。"""
    if "price" not in corr.columns:
        return go.Figure()
    s = corr.loc["price"].drop(index="price").dropna().sort_values()
    labels = [correlation_label(k) for k in s.index]
    vals = s.to_numpy(dtype=float)
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker_color=[C_BLUE if v >= 0 else C_ORANGE for v in vals],
            text=[f"{v:+.3f}" for v in vals],
            textposition="outside",
        )
    )
    method_cn = "Pearson" if method == "pearson" else "Spearman"
    fig.update_layout(
        **_base_layout(f"与现货电价的 {method_cn} 相关系数", height=430, legend_orientation="v")
    )
    fig.update_layout(
        margin={"l": 130, "r": 40, "t": 62, "b": 70},
        xaxis={"title": "相关系数 r", "range": [-1.05, 1.05]},
        showlegend=False,
    )
    _style_axes(fig)
    return fig


def merit_order_scatter_chart(
    df: pd.DataFrame, n_bins: int = 20, max_points: int = 1800, seed: int = 42
) -> go.Figure | None:
    """净负荷 Merit-order 分箱均价曲线 + 原始净负荷电价散点底图（无净负荷返回 None，绝不伪造）。"""
    from power_market.stats import merit_order_curve

    if "net_load" not in df.columns:
        return None
    mo, info = merit_order_curve(df, n_bins=n_bins)
    pcol = next(c for c in ("price_mean", "mean_price") if c in mo.columns)
    sub = df[["net_load", "price"]].dropna()
    if len(sub) > max_points:
        rng = np.random.default_rng(seed)
        sub = sub.iloc[rng.choice(len(sub), size=max_points, replace=False)]
    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=sub["net_load"] / 1000.0,
            y=sub["price"],
            mode="markers",
            name="原始时点（抽样展示）",
            marker={"size": 4, "color": C_LIGHT, "opacity": 0.55},
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=mo["nl_mean_gw"],
            y=mo[pcol],
            mode="lines+markers",
            name=f"分箱均价（{info['n_bins_populated']} 箱）",
            line={"color": C_NAVY, "width": 3},
            marker={"size": 8, "color": C_NAVY},
            hovertemplate="净负荷均值 %{x:.3f} GW<br>分箱均价 %{y:.2f} 元/MWh<extra></extra>",
        )
    )
    fig.update_layout(**_base_layout("Merit-order 供给曲线形态（净负荷分箱均值 vs 电价）", height=460))
    fig.update_layout(xaxis_title="净负荷 (GW) = 负荷 − 光伏 − 风电", yaxis_title="现货电价 (元/MWh)")
    _style_axes(fig)
    return fig


def standardized_beta_chart(ols_dict: dict[str, Any]) -> go.Figure:
    """OLS 标准化回归系数条形图（跨量纲比较关联强度）。"""
    sb = ols_dict.get("standardized_betas") or {}
    labels = [correlation_label(k) for k in sb]
    vals = [float(v) for v in sb.values()]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=vals,
            marker_color=[C_BLUE if v >= 0 else C_ORANGE for v in vals],
            text=[f"{v:+.4f}" for v in vals],
            textposition="outside",
            hovertemplate="%{x}<br>标准化 β = %{y:+.4f}<extra></extra>",
        )
    )
    lim = max([abs(v) for v in vals] + [0.1]) * 1.25
    fig.update_layout(
        **_base_layout(
            "OLS 标准化回归系数 β（无量纲，可横向比较相对弹性）", height=380, legend_orientation="v"
        )
    )
    fig.update_layout(
        showlegend=False,
        xaxis_title="解释变量（已 z-score 标准化）",
        yaxis={"title": "标准化系数 β", "range": [-lim, lim]},
    )
    _style_axes(fig)
    return fig


def anomaly_score_chart(anom: AnomalyResult) -> go.Figure:
    """日异常综合得分时间序列与异常阈值突破散点。"""
    t = anom.table.reset_index(drop=True)
    dates = pd.to_datetime(t["date"]) if "date" in t.columns else pd.RangeIndex(len(t))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=t["anomaly_score"],
            mode="lines",
            name="日异常综合得分",
            line={"color": C_BLUE, "width": 1.4},
            hovertemplate="%{x|%Y-%m-%d}<br>异常得分 %{y:.3f}<extra></extra>",
        )
    )
    am = t["is_anomaly"].to_numpy(dtype=bool)
    fig.add_trace(
        go.Scatter(
            x=pd.to_datetime(t.loc[am, "date"]) if "date" in t.columns else np.flatnonzero(am),
            y=t.loc[am, "anomaly_score"],
            mode="markers",
            name=f"异常交易日（{int(am.sum())} 天）",
            marker={"color": C_RED, "size": 10, "line": {"color": "#FFFFFF", "width": 1.5}},
            hovertemplate="%{x|%Y-%m-%d}<br>异常得分 %{y:.3f}<extra></extra>",
        )
    )
    fig.add_hline(
        y=anom.threshold,
        line_dash="dash",
        line_color=C_RED,
        annotation_text=f"阈值 = {anom.threshold:.2f}",
        annotation_position="top right",
    )
    fig.update_layout(**_base_layout("日异常综合得分序列（MAD 稳健 Z 多特征 RMS 合成）", height=400))
    fig.update_layout(xaxis_title="日期", yaxis_title="异常得分（无量纲）")
    _style_axes(fig)
    return fig


def replay_day_chart(replay: dict[str, Any]) -> go.Figure:
    """异常日（或选定日）电价曲线与同小时历史基线 P25–P75 分位带回放图。"""
    tbl = replay["table"]
    xcol = "hour_frac" if "hour_frac" in tbl.columns else tbl.columns[0]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=tbl[xcol],
            y=tbl["baseline_p75"],
            mode="lines",
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=tbl[xcol],
            y=tbl["baseline_p25"],
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(91, 155, 213, 0.22)",
            name="基线 P25–P75 区间",
            hovertemplate="时刻 %{x:.2f}h<br>基线 P25 %{y:.2f} 元/MWh<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=tbl[xcol],
            y=tbl["baseline_p50"],
            mode="lines",
            name="基线 P50 中位电价",
            line={"color": C_BLUE, "width": 1.8, "dash": "dash"},
            hovertemplate="时刻 %{x:.2f}h<br>基线中位 %{y:.2f} 元/MWh<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=tbl[xcol],
            y=tbl["price"],
            mode="lines",
            name=f"目标日 {replay['date']} 电价",
            line={"color": C_NAVY, "width": 2.5},
            hovertemplate="时刻 %{x:.2f}h<br>当日电价 %{y:.2f} 元/MWh<extra></extra>",
        )
    )
    fig.update_layout(
        **_base_layout(
            f"{replay['date']} 日内电价回放 vs 历史同小时基线（基线样本 {replay['baseline_n_days']} 天）",
            height=440,
        )
    )
    fig.update_layout(
        xaxis={"title": "时刻（小时 0–24）", "range": [0, 24], "tickmode": "linear", "tick0": 0, "dtick": 2},
        yaxis_title="现货电价 (元/MWh)",
    )
    _style_axes(fig)
    return fig


# ---------------------------------------------------------------------------
# econometrics interactive charts (HAC / piecewise merit-order / causal backtests)
# All numeric series passed here are computed by power_market.econometrics_netload.
# ---------------------------------------------------------------------------


def r2_hac_se_inflation_chart(hac_feature_table: pd.DataFrame) -> go.Figure:
    """绘制各回归项 Newey–West HAC 标准误相对经典 OLS 的放大倍数柱状图（含 1.0 基准线）。"""
    ft = hac_feature_table.copy()
    label_map = {
        "const": "截距",
        "load": "负荷 load",
        "pv": "光伏 pv",
        "wind": "风电 wind",
        "net_load": "净负荷",
    }
    labels = [label_map.get(str(f), str(f)) for f in ft["feature"]]
    ratios = [float(v) for v in ft["se_inflation_ratio"]]
    t_ols = [abs(float(v)) for v in ft["t_classical_ols"]]
    t_hac = [abs(float(v)) for v in ft["t_hac"]]
    fig = go.Figure()
    fig.add_bar(
        x=labels,
        y=ratios,
        marker_color=C_ORANGE,
        text=[f"{r:.2f}×" for r in ratios],
        textposition="outside",
        customdata=np.column_stack([t_ols, t_hac]),
        hovertemplate="%{x}<br>SE 放大倍数：%{y:.3f} 倍<br>经典 |t|：%{customdata[0]:.2f}<br>HAC |t|：%{customdata[1]:.2f}<extra></extra>",
        name="SE(HAC) / SE(OLS)",
    )
    fig.add_hline(y=1.0, line_dash="dash", line_color=C_NAVY, annotation_text="无放大基准 1.0×")
    fig.update_yaxes(title_text="HAC 标准误 / 经典 OLS 标准误（倍）", range=[0, max(ratios + [1.5]) * 1.25])
    fig.update_xaxes(title_text="回归项")
    fig.update_layout(**_base_layout("HAC 标准误放大倍数（光伏受异方差+自相关叠加影响最大）", height=430))
    _style_axes(fig)
    return fig


def r2_merit_order_hinge_chart(
    binned_curve: pd.DataFrame, curve: pd.DataFrame, summary: dict[str, Any]
) -> go.Figure:
    """绘制净负荷分箱均价、全局线性拟合与分段 hinge 拟合曲线（核心已算好的曲线点直接连线）。"""
    lin_te = float(summary["linear_test"]["rmse"])
    pw_te = float(summary["piecewise_test"]["rmse"])
    red_pct = float(summary["test_rmse_reduction_pct"])
    fig = go.Figure()
    fig.add_scatter(
        x=binned_curve["mean_net_load"],
        y=binned_curve["mean_price"],
        mode="markers",
        marker=dict(size=8, color=C_NAVY),
        name="分位箱观测均价（20箱）",
    )
    fig.add_scatter(
        x=curve["net_load"],
        y=curve["linear_pred"],
        mode="lines",
        line=dict(color=C_GRAY, width=2, dash="dash"),
        name=f"全局线性（测试 RMSE {lin_te:.2f}）",
    )
    fig.add_scatter(
        x=curve["net_load"],
        y=curve["piecewise_pred"],
        mode="lines",
        line=dict(color=C_RED, width=3),
        name=f"分段 hinge（测试 RMSE {pw_te:.2f}，{red_pct:+.2f}%）",
    )
    fig.update_xaxes(title_text="净负荷 NL (MW)")
    fig.update_yaxes(title_text="现货电价 (元/MWh)")
    fig.update_layout(
        **_base_layout("净负荷供给曲线：分段线性 merit-order vs 全局线性（严格时间 80/20 留出）", height=430)
    )
    _style_axes(fig)
    return fig


def r2_causal_anomaly_chart(
    anom_table: pd.DataFrame, summary: dict[str, Any], max_days_shown: int = 21
) -> go.Figure:
    """绘制因果异常点最密集时段的滚动动态包络与全局静态包络对照（只截取展示，不重新计算得分）。"""
    tb = anom_table.copy()
    step_h = (
        float((tb["timestamp"].iloc[1] - tb["timestamp"].iloc[0]).total_seconds() / 3600.0)
        if len(tb) > 1
        else 1.0
    )
    w_steps = int(summary["window_steps"])
    flags_int = tb["causal_flag"].astype(int)
    if len(tb) > w_steps:
        roll_counts = flags_int.rolling(w_steps).sum()
        best_end = int(roll_counts.idxmax())
        i_end = best_end + 1
        i_start = max(0, i_end - int(round(max_days_shown * 24.0 / max(step_h, 1e-6))))
    else:
        i_start, i_end = 0, len(tb)
    sub = tb.iloc[i_start:i_end]
    x = sub["timestamp"]
    fig = go.Figure()
    fig.add_scatter(
        x=x, y=sub["causal_upper_band"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"
    )
    fig.add_scatter(
        x=x,
        y=sub["causal_lower_band"],
        mode="lines",
        fill="tonexty",
        fillcolor="rgba(91, 155, 213, 0.20)",
        line=dict(width=0),
        name="因果滚动 ±z·σ 动态包络",
    )
    fig.add_scatter(x=x, y=sub["price"], mode="lines", line=dict(color=C_NAVY, width=1.6), name="实时电价")
    fig.add_hline(
        y=float(summary["global_upper"]),
        line=dict(color=C_RED, width=1.5, dash="dot"),
        annotation_text=f"全局静态上界 {summary['global_upper']:.1f}",
    )
    fig.add_hline(y=float(summary["global_lower"]), line=dict(color=C_RED, width=1.5, dash="dot"))
    flg = sub[sub["causal_flag"]]
    fig.add_scatter(
        x=flg["timestamp"],
        y=flg["price"],
        mode="markers",
        marker=dict(size=6, color=C_RED),
        name="因果异常检出点",
    )
    fig.update_xaxes(title_text="时间（展示因果异常最密集的代表窗口）")
    fig.update_yaxes(title_text="电价 (元/MWh)")
    fig.update_layout(
        **_base_layout("因果滚动动态包络 vs 全样本静态阈值（动态包络只用过去数据）", height=450)
    )
    _style_axes(fig)
    return fig


def r2_storage_cum_profit_chart(daily: pd.DataFrame) -> go.Figure:
    """绘制因果储能策略与当日完美前瞻 Oracle 的累计净收益曲线（直接使用核心回测累计列）。"""
    x = pd.to_datetime(daily["date"])
    fig = go.Figure()
    fig.add_scatter(
        x=x,
        y=daily["cum_oracle_net_yuan"],
        mode="lines",
        line=dict(color=C_ORANGE, width=2, dash="dash"),
        name="当日事后 Oracle 累计净收益（上界）",
    )
    fig.add_scatter(
        x=x,
        y=daily["cum_causal_net_yuan"],
        mode="lines",
        line=dict(color=C_NAVY, width=2.6),
        name="因果策略累计净收益",
    )
    fig.update_xaxes(title_text="日期（仅绘制已满足历史窗口的可交易日）")
    fig.update_yaxes(title_text="累计净收益（元）")
    fig.update_layout(
        **_base_layout("因果储能回测累计收益与完美信息缺口（效率只在放电侧乘一次）", height=430)
    )
    _style_axes(fig)
    return fig


def r2_october_negative_capture_chart(mad_summary: dict[str, Any]) -> go.Figure:
    """对比滚动 z、滚动 MAD、硬触底规则与全局静态在 10 月负电价上的识别数量。"""
    if not mad_summary.get("has_october"):
        return go.Figure().update_layout(
            **_base_layout("当前数据无 10 月样本（负电价识别对照需 10 月样本）", height=380)
        )
    tot = int(mad_summary["oct_negative_price_total"])
    labels = ["滚动均值/σ z", "滚动 MAD 稳健尺度", "MAD ∪ 触底硬规则", "全局静态均值/σ z"]
    vals = [
        int(mad_summary["oct_negative_captured_by_old_z"]),
        int(mad_summary["oct_negative_captured_by_mad"]),
        int(mad_summary["oct_negative_captured_by_combined"]),
        int(mad_summary["oct_negative_captured_by_global"]),
    ]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=vals,
            marker_color=[C_GRAY, C_NAVY, C_BLUE, C_ORANGE],
            text=[f"{v}/{tot}" for v in vals],
            textposition="outside",
        )
    )
    fig.update_yaxes(title_text="10 月负电价时段识别数量（点）", range=[0, max(tot, 1) * 1.25])
    fig.update_layout(
        **_base_layout(f"10 月负电价识别对照（共 {tot} 个负电价时段，解决滚动 σ 膨胀失明）", height=400)
    )
    _style_axes(fig)
    return fig


def s7_settlement_cost_bar_chart(summary: dict[str, Any]) -> go.Figure:
    """绘制三段差量电费与纯实时全电量基准成本对比柱状图（金额单位亿元）。"""
    labels = ["中长期合约电费", "日前差量电费", "实时差量电费", "三段合计总成本", "纯实时全电量基准"]
    vals = [
        float(summary["cost_ml_yuan"]) / 1e8,
        float(summary["cost_da_diff_yuan"]) / 1e8,
        float(summary["cost_rt_diff_yuan"]) / 1e8,
        float(summary["cost_total_yuan"]) / 1e8,
        float(summary["cost_rt_only_yuan"]) / 1e8,
    ]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=vals,
            marker_color=[C_NAVY, C_BLUE, C_ORANGE, C_GREEN, C_GRAY],
            text=[f"{v:.4f} 亿" for v in vals],
            textposition="outside",
            hovertemplate="%{x}<br>金额：%{y:.5f} 亿元<extra></extra>",
        )
    )
    fig.update_yaxes(title_text="购电成本（亿元，正=支出）", range=[0, max(vals) * 1.2])
    fig.update_xaxes(title_text="三段结算分项")
    fig.update_layout(**_base_layout("三段差量账单加总严格等于组合总电费", height=430))
    _style_axes(fig)
    return fig


def s7_settlement_saving_bar_chart(summary: dict[str, Any]) -> go.Figure:
    """绘制中长期锁价节省、日前时点节省与合计节省柱状图（金额单位万元）。"""
    labels = ["中长期锁价节省", "日前时点节省", "相对纯实时合计节省"]
    vals = [
        float(summary["ml_saving_yuan"]) / 1e4,
        float(summary["da_saving_yuan"]) / 1e4,
        float(summary["saving_vs_rt_yuan"]) / 1e4,
    ]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=vals,
            marker_color=[C_BLUE, C_ORANGE, C_GREEN],
            text=[f"{v:,.1f} 万元" for v in vals],
            textposition="outside",
            hovertemplate="%{x}<br>节省：%{y:,.2f} 万元<extra></extra>",
        )
    )
    fig.add_hline(y=0.0, line_color=C_GRAY, line_width=1.0)
    ymin = min(0.0, min(vals) * 1.25)
    ymax = max(vals + [1.0]) * 1.2
    fig.update_yaxes(title_text="节省金额（万元，正=省钱）", range=[ymin, ymax])
    fig.update_xaxes(title_text="损益来源")
    fig.update_layout(**_base_layout("相对纯实时购电的节省归因（无交叉残差）", height=430))
    _style_axes(fig)
    return fig


def s7_settlement_price_curve_chart(sub_df: pd.DataFrame, ml_price: float, ml_breakeven: float) -> go.Figure:
    """绘制截取时段的日前/实时价格序列与中长期合约价、临界合约价水平线。"""
    fig = go.Figure()
    fig.add_scatter(
        x=sub_df["timestamp"],
        y=sub_df["p_da"],
        mode="lines",
        line=dict(color=C_NAVY, width=1.8),
        name="日前价 P_DA",
    )
    fig.add_scatter(
        x=sub_df["timestamp"],
        y=sub_df["p_rt"],
        mode="lines",
        line=dict(color=C_RED, width=1.2),
        name="实时价 P_RT",
    )
    fig.add_hline(
        y=float(ml_price), line_dash="dot", line_color=C_ORANGE, annotation_text=f"合约价 {ml_price:.1f}"
    )
    fig.add_hline(
        y=float(ml_breakeven),
        line_dash="dash",
        line_color=C_GREEN,
        annotation_text=f"临界合约价 {ml_breakeven:.2f}",
    )
    fig.update_xaxes(title_text="时间（默认展示前 7 天）")
    fig.update_yaxes(title_text="电价（元/MWh）")
    fig.update_layout(**_base_layout("日前/实时价格曲线与中长期合约价、临界价对照", height=440))
    _style_axes(fig)
    return fig
