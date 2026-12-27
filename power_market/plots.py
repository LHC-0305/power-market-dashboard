"""README 与离线 HTML 报告共用的 matplotlib 静态分析图（纯 Agg 渲染，中文标签统一风格）。

本模块属于核心分析包，绝不 import streamlit 或 plotly；使用 `matplotlib.rc_context`
局部应用字体与网格样式，不污染调用方全局 rcParams，也不调用 `rcdefaults()`（避免破坏系统配置）。
"""

from __future__ import annotations

import contextlib
import io
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=False)

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from power_market.anomaly import (
    DEFAULT_ANOMALY_FEATURES,
    DEFAULT_ANOMALY_THRESHOLD,
    AnomalyResult,
    detect_anomalous_days,
    replay_day,
)
from power_market.config import SEASON_ORDER
from power_market.correlation import correlation_label, correlation_matrix, ols_price_regression
from power_market.features import ensure_time_columns
from power_market.stats import (
    DEFAULT_EVENING_WINDOW,
    DEFAULT_MERIT_ORDER_BINS,
    DEFAULT_MIDDAY_WINDOW,
    capture_metrics,
    daily_price_summary,
    diurnal_profile,
    heatmap_matrix,
    merit_order_curve,
    monthly_summary,
    overview_kpis,
    price_duration_curve,
    select_representative_week,
)

C_NAVY = "#1F4E78"
C_BLUE = "#2F6BA8"
C_LIGHT_BLUE = "#5B9BD5"
C_ORANGE = "#ED7D31"
C_GREEN = "#2E8B57"
C_RED = "#C00000"
C_PURPLE = "#7030A0"
C_GRAY = "#595959"
C_LIGHT_GRAY = "#A6A6A6"

CJK_FONT_CANDIDATES: tuple[str, ...] = (
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "Source Han Sans SC",
    "Source Han Sans CN",
    "Noto Sans SC",
    "PingFang SC",
    "WenQuanYi Micro Hei",
)

_CJK_FONT_FILE_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
)

_FONT_CACHE: dict[str, str] = {}


def resolve_cjk_font_name() -> str:
    """解析当前机器真实安装的可用中文字体族名（不修改全局 rcParams，找不到明确报错而非画方框）。

    顺序：优先查 fontManager 已索引的常见中文字体；若未索引则尝试按系统路径 `addfont` 注册系统字体；
    Windows 使用 `WINDIR` 环境变量定位 `Fonts/msyh.ttc` 与 `Fonts/simhei.ttf`，不硬编码个人路径。
    """
    if "font_name" in _FONT_CACHE:
        return _FONT_CACHE["font_name"]

    installed = {f.name for f in fontManager.ttflist}
    for name in CJK_FONT_CANDIDATES:
        if name in installed:
            _FONT_CACHE["font_name"] = name
            return name

    windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
    extra_paths: list[Path] = []
    if windir:
        extra_paths.extend([Path(windir) / "Fonts" / "msyh.ttc", Path(windir) / "Fonts" / "simhei.ttf"])
    extra_paths.extend(Path(x) for x in _CJK_FONT_FILE_CANDIDATES)
    for fp_path in extra_paths:
        if fp_path.exists():
            try:
                fontManager.addfont(str(fp_path))
            except Exception:
                continue
            fname = FontProperties(fname=str(fp_path)).get_name()
            if fname:
                _FONT_CACHE["font_name"] = fname
                return fname

    raise RuntimeError(
        "未检测到可用中文字体，无法生成中文图表。Ubuntu/Debian 请执行 `sudo apt-get install fonts-noto-cjk`；"
        "Windows 请确认系统装有微软雅黑或黑体。"
    )


def build_style_rc() -> dict:
    """构造基于当前已安装中文字体的 matplotlib rcParams 字典（不修改全局状态）。"""
    cjk = resolve_cjk_font_name()
    ordered = [cjk] + [c for c in CJK_FONT_CANDIDATES if c != cjk] + ["DejaVu Sans"]
    rc = dict(STYLE_RC_BASE)
    rc["font.family"] = "sans-serif"
    rc["font.sans-serif"] = ordered
    return rc


STYLE_RC_BASE: dict = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.28,
    "grid.linewidth": 0.7,
    "grid.color": "#CBD5E1",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.axisbelow": True,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "legend.frameon": True,
    "legend.framealpha": 0.88,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}

STYLE_RC: dict = STYLE_RC_BASE


@contextlib.contextmanager
def plot_style():
    """在上下文内局部应用中文图表样式；注意 `savefig` 也必须在上下文内调用才会使用这些字体配置。"""
    with matplotlib.rc_context(rc=build_style_rc()):
        yield


FIG_FILENAMES: dict[str, str] = {
    "overview": "01_overview_timeseries_duration.png",
    "duck_curve": "02_duck_curve_heatmap.png",
    "spread_capture": "03_spread_capture_meritorder.png",
    "anomaly": "04_anomaly_days.png",
}


def figure_to_png_bytes(fig, dpi: int = 160) -> bytes:
    """将 matplotlib Figure 渲染为 PNG 字节（白色背景、tight 裁剪，不嵌入时间戳保证可复现）。"""
    buf = io.BytesIO()
    with plot_style():
        fig.savefig(
            buf,
            format="png",
            dpi=dpi,
            bbox_inches="tight",
            facecolor="white",
            metadata={"Software": "power-market-dashboard"},
        )
    return buf.getvalue()


def _add_banner(fig, title: str, meta_label: str, footnote: str) -> None:
    """统一添加图级主标题、数据标签徽标条与底部口径脚注（支持多行脚注自动换行间距）。"""
    fig.text(0.5, 0.986, title, ha="center", va="top", fontsize=14.8, fontweight="bold", color=C_NAVY)
    fig.text(
        0.5,
        0.951,
        meta_label,
        ha="center",
        va="top",
        fontsize=9.0,
        color="#9A3412",
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#FFF7ED", "edgecolor": "#FDBA74", "linewidth": 0.8},
    )
    fig.text(
        0.012,
        0.008,
        footnote,
        ha="left",
        va="bottom",
        fontsize=7.8,
        color="#4B5563",
        linespacing=1.42,
    )


def _top_legend(
    ax: plt.Axes,
    handles: list,
    labels: list[str],
    title: str,
    ncol: int = 4,
    fontsize: float = 8.2,
) -> None:
    """把图例放在坐标区正上方的独立带中、标题置于图例上方，图例永不遮挡曲线或柱子。

    标题 ``pad`` 按图例行数精确换算（每行约 13 pt + 14 pt 缓冲），保证标题不与图例文字重叠，
    也不与上一行子图的横轴刻度标签重叠（由外层 `hspace` 提供足够行间距）。
    """
    n = max(1, len(labels))
    cols = max(1, min(int(ncol), n))
    rows = math.ceil(n / cols)
    ax.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.006),
        ncol=cols,
        frameon=False,
        fontsize=fontsize,
        borderaxespad=0.0,
        handlelength=1.4,
        handletextpad=0.45,
        columnspacing=1.05,
        labelspacing=0.32,
    )
    pad_pt = 14.0 + rows * 13.5
    ax.set_title(title, loc="left", pad=pad_pt, fontsize=10.8, fontweight="bold")


def _align_zero_twin_axes(
    ax_left: plt.Axes,
    ax_right: plt.Axes,
    left_min_data: float,
    left_max_data: float,
    right_max_data: float,
    left_below_zero_frac: float = 0.08,
    left_above_frac: float = 0.14,
) -> None:
    """对齐左右双轴的 0 基线（电价 0 元/MWh 与功率 0 MW 落在同一像素高度），杜绝双轴错觉。

    当左侧数据最小值非负时，两侧 0 均放在坐标框底边；当左侧存在负值时，右轴 0 MW 与左轴 0 价格严格对齐，
    且右轴负刻度标签自动隐藏（保留负刻度仅为让正值功率曲线绝不落到电价 0 线下方）。
    """
    l_lo_raw = float(left_min_data)
    l_hi_raw = float(left_max_data)
    span = max(l_hi_raw - min(0.0, l_lo_raw), 1.0)
    left_lo = min(0.0, l_lo_raw) - (left_below_zero_frac * span if l_lo_raw < 0 else 0.0)
    if l_lo_raw >= 0:
        left_lo = 0.0
    left_hi = l_hi_raw + left_above_frac * span
    ax_left.set_ylim(left_lo, left_hi)
    frac0 = (0.0 - left_lo) / (left_hi - left_lo)
    right_hi = max(float(right_max_data) * 1.10, 1.0)
    if frac0 >= 0.999:
        frac0 = 0.0
        left_lo = 0.0
        ax_left.set_ylim(0.0, left_hi)
    right_lo = -right_hi * frac0 / (1.0 - frac0)
    ax_right.set_ylim(right_lo, right_hi)
    ax_right.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:,.0f}" if v >= -1e-9 else ""))


def plot_overview_timeseries_duration(
    df: pd.DataFrame,
    meta_label: str,
    evening_window: tuple[int, int] = DEFAULT_EVENING_WINDOW,
    midday_window: tuple[int, int] = DEFAULT_MIDDAY_WINDOW,
) -> plt.Figure:
    """图 1：代表性完整周价格-负荷-新能源联动 + 月度均价与负电价占比 + 电价持续曲线。

    代表性周选取口径由 `select_representative_week` 给出（默认：日均光伏出力最高的完整周一至周日），
    避免“取 1 月第一个周一”只展示冬季高价而看不出午间光伏压价形态。
    """
    f = ensure_time_columns(df)
    kpis = overview_kpis(f, None, evening_window, midday_window)
    monthly = monthly_summary(f, None, evening_window, midday_window)
    duration = price_duration_curve(f)
    wk_info = select_representative_week(f)
    week_start = wk_info["start"]
    week_end = wk_info["end_exclusive"]
    wk = f.loc[(f["timestamp"] >= week_start) & (f["timestamp"] < week_end)]
    has_pv = "pv" in f.columns and f["pv"].notna().any()
    has_wind = "wind" in f.columns and f["wind"].notna().any()

    with plot_style():
        fig = plt.figure(figsize=(14.2, 10.0))
        gs = GridSpec(2, 2, figure=fig, height_ratios=[1.12, 1.0], hspace=0.66, wspace=0.28)
        fig.subplots_adjust(top=0.855, bottom=0.125, left=0.068, right=0.925)

        # --- A. 代表性完整周 ---
        ax1 = fig.add_subplot(gs[0, :])
        ax2 = ax1.twinx()
        ax2.grid(False)
        ax2.spines["top"].set_visible(False)
        handles_a: list = []
        labels_a: list[str] = []

        ax1.plot(wk["timestamp"], wk["price"], color=C_NAVY, lw=1.5, zorder=5)
        handles_a.append(Line2D([0], [0], color=C_NAVY, lw=1.7))
        labels_a.append("现货电价（左轴）")
        if (wk["price"] < 0).any():
            y0_ax = 0.0
            ax1.fill_between(
                wk["timestamp"],
                wk["price"].to_numpy(dtype=float),
                y0_ax,
                where=(wk["price"].to_numpy(dtype=float) < 0.0),
                color=C_RED,
                alpha=0.18,
                interpolate=True,
                zorder=3,
            )
            handles_a.append(Patch(facecolor=C_RED, alpha=0.22, edgecolor="none"))
            labels_a.append("负电价区间填充（左轴）")
        ax1.axhline(0.0, color=C_RED, lw=0.8, ls=":", alpha=0.8)

        ax2.plot(wk["timestamp"], wk["load"], color=C_GRAY, lw=1.2, alpha=0.9, zorder=2)
        handles_a.append(Line2D([0], [0], color=C_GRAY, lw=1.3))
        labels_a.append("系统负荷（右轴）")
        if has_pv:
            ax2.plot(wk["timestamp"], wk["pv"], color=C_ORANGE, lw=1.5, zorder=3)
            handles_a.append(Line2D([0], [0], color=C_ORANGE, lw=1.6))
            labels_a.append("光伏出力（右轴）")
        if has_wind:
            ax2.plot(wk["timestamp"], wk["wind"], color=C_GREEN, lw=1.1, ls="--", zorder=2)
            handles_a.append(Line2D([0], [0], color=C_GREEN, lw=1.2, ls="--"))
            labels_a.append("风电出力（右轴）")

        p_arr = wk["price"].to_numpy(dtype=float)
        r_max = float(
            np.nanmax(
                wk[["load"] + (["pv"] if has_pv else []) + (["wind"] if has_wind else [])].max().to_numpy()
            )
        )
        _align_zero_twin_axes(ax1, ax2, float(np.nanmin(p_arr)), float(np.nanmax(p_arr)), r_max)
        ax1.set_ylabel("现货电价 (元/MWh)", color=C_NAVY)
        ax1.tick_params(axis="y", labelcolor=C_NAVY)
        ax2.set_ylabel("功率 (MW)", color=C_GRAY)
        ax2.tick_params(axis="y", labelcolor=C_GRAY)
        ax1.set_xlim(week_start, week_end - pd.Timedelta(minutes=1))
        ax1.xaxis.set_major_locator(mdates.DayLocator())
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%a"))
        ax1.set_xlabel("自然日（周一至周日，00:00–24:00）")
        ax1.set_zorder(ax2.get_zorder() + 1)
        ax1.patch.set_visible(False)
        # Re-plot price on top axis to stay above fill shading visually
        _top_legend(
            ax1,
            handles_a,
            labels_a,
            f"A. 代表性完整周价格与负荷/新能源联动：{wk_info['label']}（{wk_info['short_rule']}）",
            ncol=min(len(labels_a), 5),
            fontsize=8.3,
        )

        # --- B. 月度均价与负电价占比 ---
        ax_m = fig.add_subplot(gs[1, 0])
        ax_m2 = ax_m.twinx()
        ax_m2.grid(False)
        ax_m2.spines["top"].set_visible(False)
        x = np.arange(len(monthly), dtype=float)
        ax_m.bar(x, monthly["mean_price"], width=0.58, color=C_LIGHT_BLUE, label="月度均价（左轴）", zorder=2)
        neg_pct = monthly["neg_price_share"].to_numpy(dtype=float) * 100.0
        ax_m2.plot(
            x,
            neg_pct,
            color=C_RED,
            marker="o",
            ms=4.8,
            lw=1.6,
            markeredgecolor="white",
            markeredgewidth=0.8,
            label="负电价占比（右轴）",
            zorder=5,
        )
        mp_max = float(monthly["mean_price"].max()) if len(monthly) else 1.0
        ax_m.set_ylim(0.0, max(mp_max * 1.16, 1.0))
        neg_max = float(np.max(neg_pct)) if len(neg_pct) else 0.0
        ax_m2.set_ylim(0.0, max(neg_max * 1.28, 1.0))
        ax_m.set_xticks(x)
        ax_m.set_xticklabels(monthly["month_label"].astype(str).tolist(), fontsize=8.4)
        ax_m.set_ylabel("月度均价 (元/MWh)", color=C_BLUE)
        ax_m.tick_params(axis="y", labelcolor=C_BLUE)
        ax_m2.set_ylabel("负电价时长占比 (%)", color=C_RED)
        ax_m2.tick_params(axis="y", labelcolor=C_RED)
        ax_m.set_xlabel("自然月（跨年数据合并到同一月份统计）")
        h_m1, l_m1 = ax_m.get_legend_handles_labels()
        h_m2, l_m2 = ax_m2.get_legend_handles_labels()
        _top_legend(ax_m, h_m1 + h_m2, l_m1 + l_m2, "B. 月度均价与负电价时长占比", ncol=2, fontsize=8.2)

        # --- C. 电价持续曲线 ---
        ax_d = fig.add_subplot(gs[1, 1])
        ax_d.plot(duration["exceedance_pct"], duration["price"], color=C_NAVY, lw=1.8)
        ax_d.axhline(0.0, color=C_RED, lw=0.9, ls=":")
        ref_handles = [Line2D([0], [0], color=C_NAVY, lw=1.8)]
        ref_labels = ["电价持续曲线"]
        refs = [
            (f"均值 {kpis['mean_price']:,.0f}", kpis["mean_price"], C_NAVY, "--"),
            (f"P90 {kpis['p90_price']:,.0f}", kpis["p90_price"], C_ORANGE, "--"),
            (f"P50 {kpis['median_price']:,.0f}", kpis["median_price"], C_GREEN, ":"),
        ]
        for name, val, col, ls in refs:
            if np.isfinite(val):
                ax_d.axhline(val, color=col, ls=ls, lw=1.05, alpha=0.9)
                ref_handles.append(Line2D([0], [0], color=col, ls=ls, lw=1.2))
                ref_labels.append(name)
        ax_d.set_xlim(0, 100)
        d_y = duration["price"].to_numpy(dtype=float)
        d_lo, d_hi = float(np.nanmin(d_y)), float(np.nanmax(d_y))
        d_span = max(d_hi - min(0.0, d_lo), 1.0)
        ax_d.set_ylim(min(0.0, d_lo) - 0.16 * d_span, d_hi + 0.06 * d_span)
        ax_d.set_xlabel("电价超越概率（该电价及以上对应的时长占比，%）")
        ax_d.set_ylabel("现货电价 (元/MWh)")
        ax_d.text(
            0.035,
            0.05,
            f"负电价占比：{kpis['neg_price_share'] * 100:.2f}%\n"
            f"最低电价：{kpis['min_price']:,.2f} 元/MWh\n"
            f"日均峰谷价差：{kpis['mean_daily_spread']:,.2f} 元/MWh",
            transform=ax_d.transAxes,
            fontsize=8.2,
            linespacing=1.4,
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "#F8FAFC",
                "edgecolor": "#CBD5E1",
                "alpha": 0.96,
            },
        )
        _top_legend(
            ax_d,
            ref_handles,
            ref_labels,
            "C. 电价持续曲线（价格降序，非负荷持续曲线）",
            ncol=2,
            fontsize=8.0,
        )

        _add_banner(
            fig,
            "电力现货价格与负荷出力统计总览",
            meta_label,
            "口径：算术均价 = Σp/n（非缺失有效电价点）；负电价占比 = 负电价有效点数 / 有效电价总点数（不对负电价截断）；\n"
            "代表性周规则：7 个自然日均有数据的周一至周日中，日均光伏出力均值最高的一周（无光伏列时按日均负荷，禁止人工挑图）。",
        )
        return fig


def plot_duck_curve_heatmap(
    df: pd.DataFrame,
    meta_label: str,
    evening_window: tuple[int, int] = DEFAULT_EVENING_WINDOW,
    midday_window: tuple[int, int] = DEFAULT_MIDDAY_WINDOW,
) -> plt.Figure:
    """图 2：日期×小时电价热力图 + 典型日鸭子曲线/出力带 + 季节（或工作日/周末）日内均价对比。"""
    f = ensure_time_columns(df)
    mat = heatmap_matrix(f, "price")
    prof = diurnal_profile(f)
    n_seasons = int(f["season"].nunique())
    season_prof = diurnal_profile(f, "season") if n_seasons >= 2 else None
    weekend_prof = diurnal_profile(f, "is_weekend") if n_seasons < 2 else None

    with plot_style():
        fig = plt.figure(figsize=(14.2, 10.2))
        gs = GridSpec(2, 2, figure=fig, height_ratios=[1.22, 1.0], hspace=0.68, wspace=0.30)
        fig.subplots_adjust(top=0.855, bottom=0.125, left=0.068, right=0.92)

        ax_hm = fig.add_subplot(gs[0, :])
        z = mat.to_numpy(dtype=float)
        z_valid = z[np.isfinite(z)]
        if len(z_valid) == 0:
            z_valid = np.array([0.0, 1.0])
        vmin, vmax = float(np.quantile(z_valid, 0.02)), float(np.quantile(z_valid, 0.98))
        if vmax <= vmin:
            vmin, vmax = float(np.min(z_valid)), float(np.max(z_valid) + 1.0)
        n_rows = mat.shape[0]
        has_below = bool(np.nanmin(z) < vmin)
        has_above = bool(np.nanmax(z) > vmax)
        extend = (
            "both"
            if (has_below and has_above)
            else ("min" if has_below else ("max" if has_above else "neither"))
        )
        im = ax_hm.imshow(
            z,
            aspect="auto",
            origin="lower",
            cmap="RdYlBu_r",
            vmin=vmin,
            vmax=vmax,
            extent=[-0.5, 23.5, -0.5, n_rows - 0.5],
            interpolation="nearest",
        )
        has_neg = bool(np.nanmin(z) < 0.0)
        if has_neg:
            ax_hm.contour(
                np.arange(24, dtype=float),
                np.arange(n_rows, dtype=float),
                z,
                levels=[0.0],
                colors=["#FDE047"],
                linewidths=1.05,
            )
        dates = pd.to_datetime(mat.index)
        tick_idx: list[int] = []
        tick_labels: list[str] = []
        if n_rows <= 31:
            step = max(1, n_rows // 7)
            tick_idx = list(range(0, n_rows, step))
            if tick_idx[-1] != n_rows - 1:
                tick_idx.append(n_rows - 1)
            tick_labels = [dates[i].strftime("%m-%d") for i in tick_idx]
        else:
            seen_m: set[str] = set()
            for i, d in enumerate(dates):
                ym = d.strftime("%Y-%m")
                if (d.day == 1 or i == 0) and ym not in seen_m:
                    tick_idx.append(i)
                    tick_labels.append(d.strftime("%Y-%m"))
                    seen_m.add(ym)
        ax_hm.set_yticks(tick_idx)
        ax_hm.set_yticklabels(tick_labels, fontsize=8.2)
        ax_hm.set_xticks([0, 3, 6, 9, 12, 15, 18, 21, 23])
        ax_hm.set_xticklabels(["00时", "03时", "06时", "09时", "12时", "15时", "18时", "21时", "23时"])
        ax_hm.set_xlabel("小时（15/30 分钟粒度数据按小时内算术平均聚合显示）")
        ax_hm.set_ylabel("自然日期（自下而上由早到晚）")
        ax_hm.grid(False)
        hm_title = (
            f"A. 日期 × 小时电价热力图（{n_rows} 天；色标 P2={vmin:,.1f} ~ P98={vmax:,.1f}，箭头端示截断）"
        )
        if has_neg:
            _top_legend(
                ax_hm,
                [Line2D([0], [0], color="#EAB308", lw=2.0)],
                ["亮黄色细线：0 元/MWh 零电价等值线（色阶见右色条）"],
                hm_title,
                ncol=1,
                fontsize=8.0,
            )
        else:
            ax_hm.set_title(hm_title, loc="left", pad=18, fontsize=10.8, fontweight="bold")
        # Colorbar tick label avoids clashing with top legend because colorbar spans axes height only
        cbar = fig.colorbar(im, ax=ax_hm, pad=0.012, fraction=0.028, extend=extend)
        cbar.set_label("现货电价 (元/MWh)")

        # --- B. 典型日鸭子曲线 ---
        ax_duck = fig.add_subplot(gs[1, 0])
        ax_duck_r = ax_duck.twinx()
        ax_duck_r.grid(False)
        ax_duck_r.spines["top"].set_visible(False)
        xf = prof["hour_frac"].to_numpy(dtype=float)
        ax_duck.fill_between(
            xf,
            prof["price_p10"].to_numpy(dtype=float),
            prof["price_p90"].to_numpy(dtype=float),
            color=C_LIGHT_BLUE,
            alpha=0.22,
            zorder=2,
        )
        ax_duck.plot(xf, prof["price_mean"], color=C_NAVY, lw=2.2, zorder=5)
        ax_duck.axhline(0.0, color=C_RED, ls=":", lw=0.8, zorder=1)
        ax_duck_r.plot(xf, prof["load_mean"], color=C_GRAY, lw=1.5, zorder=3)
        handles_b: list = [
            Line2D([0], [0], color=C_NAVY, lw=2.2),
            Patch(facecolor=C_LIGHT_BLUE, alpha=0.32, edgecolor="none"),
            Line2D([0], [0], color=C_GRAY, lw=1.5),
        ]
        labels_b: list[str] = ["电价均值", "P10–P90 带", "平均负荷"]
        if "pv_mean" in prof.columns:
            ax_duck_r.plot(xf, prof["pv_mean"], color=C_ORANGE, lw=1.7, zorder=4)
            handles_b.append(Line2D([0], [0], color=C_ORANGE, lw=1.7))
            labels_b.append("光伏出力")
        if "wind_mean" in prof.columns:
            ax_duck_r.plot(xf, prof["wind_mean"], color=C_GREEN, lw=1.4, ls="--", zorder=4)
            handles_b.append(Line2D([0], [0], color=C_GREEN, lw=1.5, ls="--"))
            labels_b.append("风电出力")

        ax_duck.axvspan(midday_window[0], midday_window[1], color=C_BLUE, alpha=0.07, zorder=0)
        ax_duck.axvspan(evening_window[0], evening_window[1], color=C_RED, alpha=0.06, zorder=0)
        p90_hi = float(prof["price_p90"].max())
        p10_lo = float(prof["price_p10"].min())
        b_lo = min(0.0, p10_lo)
        b_hi = max(p90_hi, 1.0)
        r_vals = [prof["load_mean"].to_numpy(dtype=float)]
        if "pv_mean" in prof.columns:
            r_vals.append(prof["pv_mean"].to_numpy(dtype=float))
        if "wind_mean" in prof.columns:
            r_vals.append(prof["wind_mean"].to_numpy(dtype=float))
        r_min_data = min(0.0, float(np.min(np.concatenate(r_vals))))
        _align_zero_twin_axes(
            ax_duck,
            ax_duck_r,
            min(b_lo, r_min_data),
            b_hi,
            float(np.max(np.concatenate(r_vals))),
            left_below_zero_frac=0.10,
            left_above_frac=0.26,
        )
        # Curve-aware window badges: each badge bottom sits strictly above the highest curve inside its own window
        for w_s, w_e, w_color, w_face, w_edge, w_label in (
            (
                midday_window[0],
                midday_window[1],
                C_BLUE,
                "#EFF6FF",
                "#BFDBFE",
                f"午谷 [{midday_window[0]}, {midday_window[1]})",
            ),
            (
                evening_window[0],
                evening_window[1],
                C_RED,
                "#FEF2F2",
                "#FECACA",
                f"晚峰 [{evening_window[0]}, {evening_window[1]})",
            ),
        ):
            in_win = (xf >= w_s) & (xf < w_e)
            if not in_win.any():
                in_win = (xf >= w_s) & (xf <= w_e)
            curves_in_win: list[np.ndarray] = []
            if in_win.any():
                curves_in_win.append(np.asarray(prof["price_p90"].to_numpy(dtype=float)[in_win]))
                # Convert right-axis power curves into left-axis data coordinates via display space for exact comparison
                for s_arr, src_ax in (
                    (prof["load_mean"].to_numpy(dtype=float), ax_duck_r),
                    (prof["pv_mean"].to_numpy(dtype=float) if "pv_mean" in prof.columns else None, ax_duck_r),
                    (
                        prof["wind_mean"].to_numpy(dtype=float) if "wind_mean" in prof.columns else None,
                        ax_duck_r,
                    ),
                ):
                    if s_arr is not None and in_win.any():
                        px_pts = src_ax.transData.transform(np.column_stack([xf[in_win], s_arr[in_win]]))
                        left_equiv_y = ax_duck.transData.inverted().transform(px_pts)[:, 1]
                        curves_in_win.append(left_equiv_y)
                top_y = max(float(np.nanmax(c)) for c in curves_in_win if len(c))
                # In axes fraction: top_y + margin; ylim already guarantees b_hi around 0.73 of height
                y_lo_ax, y_hi_ax = ax_duck.get_ylim()
                top_frac = (top_y - y_lo_ax) / (y_hi_ax - y_lo_ax)
                badge_y = min(0.955, max(top_frac + 0.035, 0.86))
                ax_duck.text(
                    (w_s + w_e) / 2.0,
                    badge_y,
                    w_label,
                    transform=ax_duck.get_xaxis_transform(),
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    color=w_color,
                    fontweight="bold",
                    bbox={
                        "boxstyle": "round,pad=0.2",
                        "facecolor": w_face,
                        "edgecolor": w_edge,
                        "alpha": 0.97,
                    },
                    zorder=8,
                )
        ax_duck.set_xlim(0, 24)
        ax_duck.set_xticks(range(0, 25, 3))
        ax_duck.set_xlabel("小时")
        ax_duck.set_ylabel("电价 (元/MWh)", color=C_NAVY)
        ax_duck.tick_params(axis="y", labelcolor=C_NAVY)
        ax_duck_r.set_ylabel("平均功率 (MW)", color=C_GRAY)
        ax_duck_r.tick_params(axis="y", labelcolor=C_GRAY)
        ax_duck.set_zorder(ax_duck_r.get_zorder() + 1)
        ax_duck.patch.set_visible(False)
        _top_legend(ax_duck, handles_b, labels_b, "B. 典型日电价带与负荷/新能源出力", ncol=3, fontsize=8.0)

        # --- C. 季节 / 工作日周末对比 ---
        ax_cmp = fig.add_subplot(gs[1, 1])
        if season_prof is not None:
            cmap_s = {"春季": C_GREEN, "夏季": C_RED, "秋季": C_ORANGE, "冬季": C_BLUE}
            cmp_handles, cmp_labels = [], []
            for s in SEASON_ORDER:
                sub = season_prof.loc[season_prof["season"] == s]
                if len(sub) > 0:
                    ax_cmp.plot(sub["hour_frac"], sub["price_mean"], color=cmap_s[s], lw=1.8)
                    cmp_handles.append(Line2D([0], [0], color=cmap_s[s], lw=1.8))
                    cmp_labels.append(f"{s}均价")
            cmp_title = "C. 四季典型日平均电价曲线对比"
            cmp_note = "展示样本覆盖季节的各时刻电价均值（跨季月份按气象季节划分）。"
        else:
            sub_wd = weekend_prof.loc[~weekend_prof["is_weekend"]]
            sub_we = weekend_prof.loc[weekend_prof["is_weekend"]]
            cmp_handles, cmp_labels = [], []
            if len(sub_wd) > 0:
                ax_cmp.plot(sub_wd["hour_frac"], sub_wd["price_mean"], color=C_NAVY, lw=1.9)
                cmp_handles.append(Line2D([0], [0], color=C_NAVY, lw=1.9))
                cmp_labels.append("工作日均价")
            if len(sub_we) > 0:
                ax_cmp.plot(sub_we["hour_frac"], sub_we["price_mean"], color=C_ORANGE, lw=1.9)
                cmp_handles.append(Line2D([0], [0], color=C_ORANGE, lw=1.9))
                cmp_labels.append("周末均价")
            cmp_title = "C. 工作日 vs 周末典型日均价对比"
            cmp_note = f"样本跨 {int(f['date'].nunique())} 个自然日（覆盖不足 2 个季节），自动切换为工作日/周末对比。"
        ax_cmp.axhline(0.0, color=C_RED, ls=":", lw=0.8)
        ax_cmp.set_xlim(0, 24)
        ax_cmp.set_xticks(range(0, 25, 3))
        ax_cmp.set_xlabel("小时")
        ax_cmp.set_ylabel("平均电价 (元/MWh)")
        _top_legend(ax_cmp, cmp_handles, cmp_labels, cmp_title, ncol=4, fontsize=8.0)

        _add_banner(
            fig,
            "鸭子曲线形态、日内电价热力图与季节节律",
            meta_label,
            "口径：典型日按日内分钟时刻（minute_of_day）跨日聚合，均值/P10/P90 均基于非缺失电价；热力图色标截断仅影响颜色映射，不改原值；\n"
            + cmp_note,
        )
        return fig


def plot_spread_capture_meritorder(
    df: pd.DataFrame,
    meta_label: str,
    n_bins: int = DEFAULT_MERIT_ORDER_BINS,
    method: str = "pearson",
    evening_window: tuple[int, int] = DEFAULT_EVENING_WINDOW,
    midday_window: tuple[int, int] = DEFAULT_MIDDAY_WINDOW,
) -> plt.Figure:
    """图 3：月度捕获电价对比、净负荷 Merit-order 分箱曲线、相关矩阵、OLS 标准化系数四联图。"""
    f = ensure_time_columns(df)
    monthly = monthly_summary(f, None, evening_window, midday_window)
    corr = correlation_matrix(f, method=method)
    has_pv = "pv" in f.columns and f["pv"].notna().any()
    has_wind = "wind" in f.columns and f["wind"].notna().any()
    pv_cap = capture_metrics(f, "pv") if has_pv else None
    w_cap = capture_metrics(f, "wind") if has_wind else None

    mo_df: pd.DataFrame | None = None
    mo_info: dict | None = None
    mo_error: str | None = None
    if "net_load" in f.columns:
        try:
            mo_df, mo_info = merit_order_curve(f, n_bins=n_bins)
        except ValueError as exc:
            mo_error = str(exc)
    else:
        mo_error = "未上传光伏或风电出力列，无净负荷口径（不伪造净负荷）"

    ols = None
    ols_error: str | None = None
    ols_cands = [c for c in ("load", "pv", "wind") if c in f.columns]
    try:
        ols = ols_price_regression(f, features=ols_cands)
    except ValueError as exc:
        ols_error = str(exc)

    method_cn = "Pearson" if method == "pearson" else "Spearman"
    capture_summary_txt = ""
    if pv_cap is not None or w_cap is not None:
        parts = []
        if pv_cap is not None:
            parts.append(
                f"全年光伏捕获率 {pv_cap['capture_rate'] * 100:.2f}%（捕获价 {pv_cap['capture_price']:.2f} 元/MWh，折溢价 {pv_cap['capture_discount']:+.2f}）"
            )
        if w_cap is not None:
            parts.append(
                f"全年风电捕获率 {w_cap['capture_rate'] * 100:.2f}%（捕获价 {w_cap['capture_price']:.2f} 元/MWh，折溢价 {w_cap['capture_discount']:+.2f}）"
            )
        capture_summary_txt = "；".join(parts) + "。"
    else:
        capture_summary_txt = "未上传光伏/风电出力列，不计算新能源捕获率，改展示算术均价与负荷加权均价对比。"

    with plot_style():
        fig = plt.figure(figsize=(14.4, 10.8))
        gs = GridSpec(2, 2, figure=fig, hspace=0.74, wspace=0.30)
        fig.subplots_adjust(top=0.855, bottom=0.155, left=0.078, right=0.925)

        # --- A. 月度捕获电价 ---
        ax_cap = fig.add_subplot(gs[0, 0])
        months = monthly["month"].astype(int).tolist()
        x = np.arange(len(months), dtype=float)
        cap_handles, cap_labels = [], []
        if has_pv or has_wind:
            width = 0.26 if (has_pv and has_wind) else 0.35
            slots: list[tuple[str, np.ndarray, str]] = [
                ("算术均价", monthly["mean_price"].to_numpy(dtype=float), C_GRAY)
            ]
            if has_pv:
                slots.append(("光伏捕获电价", monthly["pv_capture_price"].to_numpy(dtype=float), C_ORANGE))
            if has_wind:
                slots.append(("风电捕获电价", monthly["wind_capture_price"].to_numpy(dtype=float), C_GREEN))
            center_offset = (len(slots) - 1) / 2.0
            for pos_i, (name, vals, col) in enumerate(slots):
                ax_cap.bar(
                    x + (pos_i - center_offset) * width,
                    vals,
                    width=width * 0.92,
                    color=col,
                    alpha=0.92,
                    zorder=2,
                )
                cap_handles.append(Patch(facecolor=col, alpha=0.92))
                cap_labels.append(name)
            cap_title = "A. 月度算术均价 vs 新能源捕获电价"
        else:
            ax_cap.bar(x - 0.18, monthly["mean_price"], width=0.34, color=C_BLUE, zorder=2)
            ax_cap.bar(x + 0.18, monthly["load_weighted_price"], width=0.34, color=C_PURPLE, zorder=2)
            cap_handles = [Patch(facecolor=C_BLUE), Patch(facecolor=C_PURPLE)]
            cap_labels = ["算术均价", "负荷加权均价"]
            cap_title = "A. 月度算术均价与负荷加权均价"
        cap_vals = monthly["mean_price"].to_numpy(dtype=float)
        for c in (monthly["pv_capture_price"] if has_pv else monthly["mean_price"],):
            cap_vals = np.concatenate(
                [cap_vals, np.asarray(c, dtype=float)[np.isfinite(np.asarray(c, dtype=float))]]
            )
        if has_wind:
            wv = monthly["wind_capture_price"].to_numpy(dtype=float)
            cap_vals = np.concatenate([cap_vals, wv[np.isfinite(wv)]])
        if not has_pv and not has_wind:
            lwv = monthly["load_weighted_price"].to_numpy(dtype=float)
            cap_vals = np.concatenate([cap_vals, lwv[np.isfinite(lwv)]])
        y_hi = float(np.nanmax(cap_vals)) if len(cap_vals) else 1.0
        ax_cap.set_ylim(0.0, max(y_hi * 1.15, 1.0))
        ax_cap.set_xticks(x)
        ax_cap.set_xticklabels([f"{m}月" for m in months], fontsize=8.2)
        if len(months) > 8:
            ax_cap.tick_params(axis="x", rotation=35)
        ax_cap.set_ylabel("电价 (元/MWh)")
        ax_cap.set_xlabel("自然月（跨年合并同月）")
        _top_legend(ax_cap, cap_handles, cap_labels, cap_title, ncol=3, fontsize=8.0)

        # --- B. Merit-order ---
        ax_mo = fig.add_subplot(gs[0, 1])
        if mo_df is not None and mo_info is not None:
            x_mo = mo_df["nl_mean_gw"].to_numpy(dtype=float)
            ax_mo.fill_between(
                x_mo,
                mo_df["price_p10"].to_numpy(dtype=float),
                mo_df["price_p90"].to_numpy(dtype=float),
                color=C_BLUE,
                alpha=0.18,
                zorder=2,
            )
            ax_mo.plot(x_mo, mo_df["price_mean"], color=C_NAVY, marker="o", ms=4.5, lw=1.8, zorder=4)
            y_p10 = mo_df["price_p10"].to_numpy(dtype=float)
            y_p90 = mo_df["price_p90"].to_numpy(dtype=float)
            mo_lo = min(float(np.nanmin(y_p10)), 0.0)
            mo_hi = float(np.nanmax(y_p90))
            mo_span = max(mo_hi - mo_lo, 1.0)
            ax_mo.set_ylim(mo_lo - 0.08 * mo_span, mo_hi + 0.22 * mo_span)
            # Info badge in top-left (empty triangle of monotonically increasing curve)
            ax_mo.text(
                0.03,
                0.97,
                f"分箱数：{mo_info['n_bins_populated']}（每箱 ≥ {mo_info['min_samples_per_bin']} 点）\n"
                f"箱均价与净负荷 Spearman ρ = {mo_info['spearman_bin_mean_vs_price']:.4f}",
                transform=ax_mo.transAxes,
                va="top",
                ha="left",
                fontsize=8.2,
                linespacing=1.45,
                bbox={
                    "boxstyle": "round,pad=0.35",
                    "facecolor": "#F8FAFC",
                    "edgecolor": "#CBD5E1",
                    "alpha": 0.96,
                },
                zorder=6,
            )
            _top_legend(
                ax_mo,
                [
                    Line2D([0], [0], color=C_NAVY, marker="o", ms=4.5, lw=1.8),
                    Patch(facecolor=C_BLUE, alpha=0.22, edgecolor="none"),
                ],
                ["箱内均价", "箱内 P10–P90 带"],
                "B. 净负荷 Merit-order 经验供给曲线",
                ncol=2,
                fontsize=8.0,
            )
            ax_mo.set_xlabel("分箱净负荷均值 net_load = 负荷 − 新能源出力 (GW)")
        else:
            valid_l = f[["load", "price"]].dropna()
            q_edges = np.linspace(float(valid_l["load"].min()), float(valid_l["load"].max()), 13)
            b_idx = np.clip(np.digitize(valid_l["load"].to_numpy(), q_edges[1:-1]), 0, 11)
            tmp = pd.DataFrame(
                {"b": b_idx, "l": valid_l["load"].to_numpy(), "p": valid_l["price"].to_numpy()}
            )
            grp = tmp.groupby("b").mean()
            ax_mo.plot(grp["l"] / 1000.0, grp["p"], color=C_GRAY, marker="s", lw=1.6)
            _top_legend(
                ax_mo,
                [Line2D([0], [0], color=C_GRAY, marker="s", lw=1.6)],
                ["总负荷分箱均价（非净负荷）"],
                "B. 负荷分箱均价参考（无净负荷，不伪造）",
                ncol=1,
                fontsize=8.0,
            )
            ax_mo.text(
                0.03,
                0.95,
                f"口径说明：{mo_error or '净负荷退化'}",
                transform=ax_mo.transAxes,
                va="top",
                fontsize=8.2,
                bbox={"boxstyle": "round", "facecolor": "#FFF7ED", "edgecolor": "#FDBA74"},
            )
            ax_mo.set_xlabel("系统负荷均值 (GW)（非净负荷）")
        ax_mo.set_ylabel("电价均值 (元/MWh)")

        # --- C. 相关系数矩阵 ---
        ax_cm = fig.add_subplot(gs[1, 0])
        corr_labels = [correlation_label(c) for c in corr.columns]
        cm = ax_cm.imshow(corr.to_numpy(dtype=float), cmap="RdBu_r", vmin=-1.0, vmax=1.0)
        ax_cm.set_xticks(np.arange(len(corr_labels)))
        ax_cm.set_xticklabels(corr_labels, fontsize=8.3)
        ax_cm.set_yticks(np.arange(len(corr_labels)))
        ax_cm.set_yticklabels(corr_labels, fontsize=8.3)
        ax_cm.grid(False)
        for i in range(corr.shape[0]):
            for j in range(corr.shape[1]):
                v = corr.iat[i, j]
                ax_cm.text(
                    j,
                    i,
                    "—" if not np.isfinite(v) else f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    color="white" if (np.isfinite(v) and abs(v) > 0.55) else "#111827",
                    fontweight="bold" if (np.isfinite(v) and abs(v) > 0.8) else "normal",
                )
        ax_cm.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False, length=0)
        for sp in ax_cm.spines.values():
            sp.set_visible(False)
        # Dedicated top strip: title above matrix tick labels by placing colorbar & title with extra pad
        ax_cm.set_title(
            f"C. 驱动因素 {method_cn} 相关系数矩阵",
            loc="left",
            pad=48.0,
            fontsize=10.8,
            fontweight="bold",
        )
        cbar2 = fig.colorbar(cm, ax=ax_cm, pad=0.02, fraction=0.042)
        cbar2.set_ticks([-1, -0.5, 0, 0.5, 1])
        cbar2.ax.tick_params(labelsize=7.8)

        # --- D. OLS 标准化系数 ---
        ax_ols = fig.add_subplot(gs[1, 1])
        slope_txt = ""
        if ols is not None and len(ols.features) > 0:
            feats = list(ols.features)
            b_std = np.array([ols.standardized_betas[k] for k in feats], dtype=float)
            sub = f[[ols.target, *feats]].dropna()
            y_std = float(sub[ols.target].std(ddof=1))
            se_std = np.array(
                [
                    float(ols.std_errors.loc[k]) * float(sub[k].std(ddof=1)) / y_std if y_std > 0 else 0.0
                    for k in feats
                ],
                dtype=float,
            )
            y_pos = np.arange(len(feats), dtype=float)
            cols_bar = [C_NAVY if v >= 0 else C_ORANGE for v in b_std]
            ax_ols.barh(y_pos, b_std, height=0.50, color=cols_bar, alpha=0.9, zorder=2, linewidth=0)
            ci = 1.96 * se_std
            ax_ols.errorbar(
                b_std,
                y_pos,
                xerr=ci,
                fmt="none",
                ecolor="#1F2937",
                elinewidth=1.2,
                capsize=4.5,
                capthick=1.2,
                zorder=5,
            )
            ax_ols.axvline(0.0, color="#374151", lw=0.95, zorder=3)
            # Clean labels beyond errorbar caps, generous horizontal xlim
            ci_left = b_std - ci
            ci_right = b_std + ci
            raw_min = float(min(np.min(ci_left), 0.0))
            raw_max = float(max(np.max(ci_right), 0.0))
            raw_span = max(raw_max - raw_min, 0.1)
            label_gap = 0.035 * raw_span
            text_margin = 0.30 * raw_span
            ax_ols.set_xlim(raw_min - text_margin, raw_max + text_margin)
            for k_i, bv in enumerate(b_std):
                if bv >= 0:
                    xt, ha = bv + ci[k_i] + label_gap, "left"
                else:
                    xt, ha = bv - ci[k_i] - label_gap, "right"
                ax_ols.text(
                    xt,
                    y_pos[k_i],
                    f"{bv:+.3f}",
                    va="center",
                    ha=ha,
                    fontsize=8.8,
                    fontweight="bold",
                    color="#111827",
                    bbox={
                        "boxstyle": "round,pad=0.12",
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.85,
                    },
                    zorder=6,
                )
            ax_ols.set_yticks(y_pos)
            ax_ols.set_yticklabels([correlation_label(k) for k in feats], fontsize=9.0)
            ax_ols.set_ylim(len(feats) - 0.45, -0.65)
            ax_ols.grid(axis="y", visible=False)
            ax_ols.grid(axis="x", ls=":", alpha=0.35, zorder=0)
            ax_ols.set_xlabel("标准化偏回归系数 β_std（误差棒为 ±1.96 × 标准误，OLS 标准误未做 HAC 修正）")
            ax_ols.set_title(
                f"D. 多元 OLS 标准化系数（R² = {ols.r_squared:.4f}）",
                loc="left",
                pad=20,
                fontsize=10.8,
                fontweight="bold",
            )
            slope_txt = (
                "；".join(
                    f"{correlation_label(k)}原始斜率 {float(ols.params.loc[k]) * 1000:+.2f} 元/(MWh·GW)"
                    for k in feats
                )
                + f"（样本 n = {ols.n_obs:,}；OLS 为条件统计关联而非因果识别）。"
            )
        else:
            ax_ols.text(
                0.5,
                0.5,
                f"OLS 暂不可计算：\n{ols_error or '可用解释变量不足'}",
                ha="center",
                va="center",
                transform=ax_ols.transAxes,
                fontsize=9.0,
                color=C_RED,
                wrap=True,
            )
            ax_ols.set_title("D. 多元 OLS 暂不可计算", loc="left", pad=20, fontsize=10.8, fontweight="bold")

        _add_banner(
            fig,
            "新能源捕获电价、净负荷供给曲线与驱动因素分解",
            meta_label,
            f"口径：{capture_summary_txt} 捕获率 = Σ(p·q)/Σq ÷ 全样本算术均价；OLS 不同期放入 net_load 与 (load, pv, wind) 以避免精确共线。\n"
            + (slope_txt if slope_txt else "OLS 不可用时只展示相关矩阵，不伪造回归系数。"),
        )
        return fig


def _r_row_score(row: pd.Series) -> str:
    """格式化单行异常得分文本（缺失时返回占位短横）。"""
    sc = row["anomaly_score"]
    return f"{float(sc):.2f}" if pd.notna(sc) else "—"


def plot_anomaly_days(
    df: pd.DataFrame,
    anomaly_result: AnomalyResult,
    meta_label: str,
    target_date: str | pd.Timestamp | None = None,
) -> plt.Figure:
    """图 4：异常日时间序列标记 + 连续无缝得分柱图 + 高分日 24h 电价回放对照正常基线。

    防重叠规则：
    - A 子图绘制全部异常日红点，但仅对“按得分从高到低且与已标注日期相距 ≥38 个自然日”的前最多 4 个异常日
      添加带引线标签（确定性规则，保证相邻高分日标签不叠字）；
    - B 子图采用 VaR 突破检验式画法（日度得分连续曲线 + 超阈值异常日红点标记），避免 365 根 1.6px 窄柱
      相邻拼接产生阶梯错觉；横轴刻度严格对齐各自然月 1 日，框内不放置任何文字；
    - 0 异常天边界安全降级：回放 `anomaly_score` 最高日并在标题与信息框明确写明“未超阈值”。
    """
    f = ensure_time_columns(df)
    tbl = anomaly_result.table.copy().reset_index(drop=True)
    summary = anomaly_result.summary()
    anom_dates = list(anomaly_result.anomaly_days["date"])

    if target_date is not None:
        sel_date = pd.Timestamp(target_date).normalize()
        is_sel_anom = bool(((tbl["date"] == sel_date) & tbl["is_anomaly"]).any())
        mode_label = "用户指定异常日" if is_sel_anom else "用户指定日期"
    elif len(anomaly_result.anomaly_days) > 0:
        sel_date = pd.Timestamp(anomaly_result.anomaly_days.iloc[0]["date"]).normalize()
        is_sel_anom = True
        mode_label = "异常得分最高日"
    else:
        valid_s = tbl.dropna(subset=["anomaly_score"]).sort_values("anomaly_score", ascending=False)
        sel_date = (
            pd.Timestamp(valid_s.iloc[0]["date"]).normalize()
            if len(valid_s) > 0
            else pd.Timestamp(f["date"].min())
        )
        is_sel_anom = False
        mode_label = "最高得分日（未超阈值）"

    rep = replay_day(
        f,
        sel_date,
        evening_window=anomaly_result.evening_window,
        midday_window=anomaly_result.midday_window,
        exclude_dates=anom_dates,
    )

    with plot_style():
        fig = plt.figure(figsize=(14.2, 9.4))
        gs = GridSpec(2, 2, figure=fig, width_ratios=[1.08, 1.0], hspace=0.66, wspace=0.26)
        fig.subplots_adjust(top=0.855, bottom=0.125, left=0.068, right=0.965)

        # --- A. 日均电价与异常点 ---
        ax_ts = fig.add_subplot(gs[0, 0])
        normal = tbl.loc[~tbl["is_anomaly"]]
        anom = tbl.loc[tbl["is_anomaly"]]
        ax_ts.plot(tbl["date"], tbl["price_mean"], color=C_NAVY, lw=1.05, alpha=0.8, zorder=2)
        if len(normal) > 0:
            ax_ts.scatter(normal["date"], normal["price_mean"], color=C_BLUE, s=9, alpha=0.6, zorder=3)
        if len(anom) > 0:
            ax_ts.scatter(
                anom["date"],
                anom["price_mean"],
                color=C_RED,
                s=46,
                edgecolors="white",
                linewidths=0.7,
                zorder=6,
            )
        med_p = float(tbl["price_mean"].median())
        ax_ts.axhline(med_p, color=C_GRAY, ls="--", lw=0.95, zorder=1)
        p_vals = tbl["price_mean"].dropna().to_numpy(dtype=float)
        p_lo = float(np.min(p_vals)) if len(p_vals) else 0.0
        p_hi = float(np.max(p_vals)) if len(p_vals) else 1.0
        p_span = max(p_hi - p_lo, 1.0)
        ax_ts.set_ylim(p_lo - 0.10 * p_span, p_hi + 0.36 * p_span)
        ax_ts.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=7))
        ax_ts.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax_ts.set_ylabel("日均电价 (元/MWh)")
        ax_ts.set_xlabel("日期")

        handles_ts = [
            Line2D([0], [0], color=C_NAVY, lw=1.1),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=C_BLUE, markersize=5.5),
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=C_RED,
                markeredgecolor="white",
                markersize=8,
            ),
            Line2D([0], [0], color=C_GRAY, ls="--", lw=1.0),
        ]
        labels_ts = [
            "日均均价连线",
            "正常日",
            f"异常日（{int(summary['n_anomaly_days'])} 天）",
            f"日均值中位数 {med_p:.1f}",
        ]
        _top_legend(
            ax_ts,
            handles_ts,
            labels_ts,
            f"A. 每日平均电价与异常日标记（异常 {summary['n_anomaly_days']} / {summary['n_days_total']} 天）",
            ncol=2,
            fontsize=8.1,
        )

        # Sky-band labels: placed strictly ABOVE max daily price so boxes can NEVER touch any curve point
        labeled_dates: list[pd.Timestamp] = []
        if len(anom) > 0:
            y_label = p_hi + 0.045 * p_span
            t_start = pd.Timestamp(tbl["date"].min())
            t_end = pd.Timestamp(tbl["date"].max())
            span_days = max((t_end - t_start).days, 1)
            for _, row in anom.sort_values("anomaly_score", ascending=False).iterrows():
                d0 = pd.Timestamp(row["date"])
                if all(abs((d0 - ld).days) >= 38 for ld in labeled_dates) and len(labeled_dates) < 4:
                    rel = (d0 - t_start).days / span_days
                    ha = "left" if rel > 0.88 else ("right" if rel < 0.08 else "center")
                    ax_ts.annotate(
                        f"{d0.strftime('%m-%d')}\n{_r_row_score(row)}",
                        (d0, float(row["price_mean"])),
                        xytext=(d0, y_label),
                        textcoords="data",
                        ha=ha,
                        va="bottom",
                        fontsize=7.9,
                        fontweight="bold",
                        color=C_RED,
                        bbox={
                            "boxstyle": "round,pad=0.22",
                            "facecolor": "white",
                            "edgecolor": "#FCA5A5",
                            "alpha": 0.96,
                        },
                        arrowprops={
                            "arrowstyle": "->",
                            "color": "#9CA3AF",
                            "lw": 0.85,
                            "shrinkA": 3,
                            "shrinkB": 5,
                        },
                        zorder=8,
                    )
                    labeled_dates.append(d0)
        if summary["n_anomaly_days"] == 0:
            ax_ts.text(
                0.5,
                0.965,
                "当前阈值与特征组合下 0 个异常日（统计边界正常结果）",
                transform=ax_ts.transAxes,
                ha="center",
                va="top",
                fontsize=8.6,
                color=C_RED,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFF1F2", "edgecolor": "#FDA4AF"},
                zorder=8,
            )

        # --- B. VaR 突破检验风格日度风险得分曲线（连续曲线 + 异常日红点，无窄柱拼接错觉） ---
        ax_sc = fig.add_subplot(gs[1, 0])
        scores = tbl["anomaly_score"].to_numpy(dtype=float)
        plot_scores = np.where(np.isnan(scores), 0.0, scores)
        x_idx = np.arange(len(tbl), dtype=float)
        anom_mask = tbl["is_anomaly"].to_numpy()
        ax_sc.fill_between(x_idx, 0.0, plot_scores, color=C_LIGHT_BLUE, alpha=0.20, zorder=1)
        ax_sc.plot(x_idx, plot_scores, color=C_BLUE, lw=0.95, zorder=2)
        if anom_mask.any():
            ax_sc.scatter(
                x_idx[anom_mask],
                scores[anom_mask],
                color=C_RED,
                s=42,
                edgecolors="white",
                linewidths=0.8,
                zorder=6,
            )
        ax_sc.axhline(
            anomaly_result.threshold,
            color=C_RED,
            ls="--",
            lw=1.35,
            zorder=4,
        )
        finite_scores = scores[np.isfinite(scores)]
        max_score = float(np.max(finite_scores)) if len(finite_scores) else 1.0
        ax_sc.set_ylim(0.0, max(max_score * 1.22, anomaly_result.threshold * 1.38, 0.5))
        ax_sc.set_xlim(-0.8, max(len(tbl) - 0.2, 0.8))
        # Exact month-start ticks (each label sits at the 1st day of that month, never arbitrary mid-month dates)
        month_pos_all: list[int] = []
        for i, d in enumerate(tbl["date"]):
            d_ts = pd.Timestamp(d)
            if i == 0 or d_ts.day == 1:
                if not month_pos_all or i - month_pos_all[-1] >= 20:
                    month_pos_all.append(i)
        stride = max(1, math.ceil(len(month_pos_all) / 7))
        month_pos = month_pos_all[::stride]
        years = pd.to_datetime(tbl["date"]).dt.year
        fmt = "%m月" if years.nunique() == 1 else ("%y-%m" if len(tbl) > 90 else "%m-%d")
        tick_strs = [pd.Timestamp(tbl["date"].iloc[i]).strftime(fmt) for i in month_pos]
        ax_sc.set_xticks(np.asarray(month_pos, dtype=float))
        ax_sc.set_xticklabels(tick_strs, fontsize=8.0)
        ax_sc.set_xlabel("日期（刻度对齐各自然月 1 日）")
        ax_sc.set_ylabel("异常得分（特征稳健 Z 的 RMS）")
        method_set = (
            sorted({v["method"] for v in anomaly_result.feature_stats.values()})
            if anomaly_result.feature_stats
            else []
        )
        methods_txt = "、".join(method_set) if method_set else "无"
        handles_sc = [
            Line2D([0], [0], color=C_BLUE, lw=1.1),
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=C_RED,
                markeredgecolor="white",
                markersize=7.5,
            ),
            Line2D([0], [0], color=C_RED, ls="--", lw=1.35),
        ]
        labels_sc = [
            "正常日得分曲线",
            f"异常日得分点（{int(anom_mask.sum())} 个）",
            f"阈值 = {anomaly_result.threshold:.2f}",
        ]
        _top_legend(
            ax_sc,
            handles_sc,
            labels_sc,
            "B. 每日异常得分曲线与突破阈值标记（VaR 突破检验式）",
            ncol=2,
            fontsize=8.0,
        )

        # --- C. 24h 回放 ---
        ax_rp = fig.add_subplot(gs[:, 1])
        rt = rep["table"]
        xr = rt["hour_frac"].to_numpy(dtype=float)
        ax_rp.fill_between(
            xr,
            rt["baseline_p25"].to_numpy(dtype=float),
            rt["baseline_p75"].to_numpy(dtype=float),
            color=C_GRAY,
            alpha=0.20,
            zorder=2,
        )
        ax_rp.plot(xr, rt["baseline_p50"], color=C_GRAY, ls="--", lw=1.5, zorder=3)
        ax_rp.plot(
            xr,
            rt["price"],
            color=C_RED if is_sel_anom else C_NAVY,
            lw=2.2,
            marker="o" if len(rt) <= 24 else None,
            ms=4,
            zorder=5,
        )
        ax_rp.axhline(0.0, color=C_RED, ls=":", lw=0.85, zorder=1)
        y_vals_all = np.concatenate(
            [
                rt["price"].to_numpy(dtype=float),
                rt["baseline_p25"].to_numpy(dtype=float),
                rt["baseline_p75"].to_numpy(dtype=float),
                np.array([0.0]),
            ]
        )
        y_r_lo = float(np.nanmin(y_vals_all))
        y_r_hi = float(np.nanmax(y_vals_all))
        y_r_span = max(y_r_hi - y_r_lo, 1.0)
        # Top 32% of y-axis reserved exclusively for the info box (curve max never exceeds ~0.68 axes fraction)
        ax_rp.set_ylim(y_r_lo - 0.08 * y_r_span, y_r_hi + 0.50 * y_r_span)
        ax_rp.set_xlim(0, 24)
        ax_rp.set_xticks(range(0, 25, 2))
        ax_rp.set_xlabel("小时")
        ax_rp.set_ylabel("现货电价 (元/MWh)")

        info_row = tbl.loc[tbl["date"] == sel_date]
        drv_txt = str(info_row.iloc[0]["top_driver_label"]) if len(info_row) > 0 else "—"
        sc_txt = (
            float(info_row.iloc[0]["anomaly_score"])
            if len(info_row) > 0 and pd.notna(info_row.iloc[0]["anomaly_score"])
            else float("nan")
        )
        ax_rp.text(
            0.03,
            0.975,
            f"回放得分：{sc_txt:.3f}（{'判为异常' if is_sel_anom else '未超阈值'}）\n"
            f"首要驱动：{drv_txt}\n"
            f"当日均价：{rep['target_mean_price']:.2f} 元/MWh\n"
            f"基线均值：{rep['baseline_mean_of_means']:.2f}（偏离 {rep['mean_price_deviation']:+.2f}）\n"
            f"日内最低 / 最高：{rep['target_min_price']:.2f} / {rep['target_max_price']:.2f} 元/MWh",
            transform=ax_rp.transAxes,
            va="top",
            ha="left",
            fontsize=8.3,
            linespacing=1.42,
            color="#111827",
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "#FFFFFF", "edgecolor": "#CBD5E1", "alpha": 0.96},
            zorder=7,
        )
        _top_legend(
            ax_rp,
            [
                Patch(facecolor=C_GRAY, alpha=0.22, edgecolor="none"),
                Line2D([0], [0], color=C_GRAY, ls="--", lw=1.5),
                Line2D([0], [0], color=C_RED if is_sel_anom else C_NAVY, lw=2.2, marker="o", ms=4),
            ],
            [
                f"基线 P25–P75（{rep['baseline_n_days']} 天）",
                "基线中位数 P50",
                f"{rep['date']} 电价",
            ],
            f"C. {mode_label} 24h 回放：{rep['date']}",
            ncol=2,
            fontsize=8.2,
        )

        _add_banner(
            fig,
            "基于 MAD 稳健 Z 分数的异常交易日识别与回放",
            meta_label,
            f"口径：anomaly_score = sqrt(mean(z_j²)) >= {anomaly_result.threshold:.2f}；尺度估计方法：{methods_txt}（MAD=0 特征按规则回退 std_fallback）；\n"
            f"A 子图仅对按得分降序且彼此相隔 ≥38 天的前 4 个异常日加文字标签（全部异常日均以红点标出）；回放基线模式 = {rep['baseline_mode']}，需结合检修/天气人工复核。",
        )
        return fig


def render_report_figures(
    df: pd.DataFrame,
    meta_label: str,
    evening_window: tuple[int, int] = DEFAULT_EVENING_WINDOW,
    midday_window: tuple[int, int] = DEFAULT_MIDDAY_WINDOW,
    n_bins: int = DEFAULT_MERIT_ORDER_BINS,
    corr_method: str = "pearson",
    anomaly_threshold: float = DEFAULT_ANOMALY_THRESHOLD,
    anomaly_features: tuple[str, ...] | list[str] = DEFAULT_ANOMALY_FEATURES,
) -> dict[str, bytes]:
    """按当前分析口径渲染 4 张报告内嵌图并返回 `{中文标题: PNG 字节}`（自动关闭 Figure 释放内存）。"""

    anom = detect_anomalous_days(
        df,
        features=anomaly_features,
        threshold=anomaly_threshold,
        evening_window=evening_window,
        midday_window=midday_window,
    )
    makers = [
        (
            "电力现货价格与负荷出力统计总览",
            lambda: plot_overview_timeseries_duration(df, meta_label, evening_window, midday_window),
        ),
        (
            "鸭子曲线形态、日内电价热力图与季节节律",
            lambda: plot_duck_curve_heatmap(df, meta_label, evening_window, midday_window),
        ),
        (
            "新能源捕获电价、净负荷供给曲线与驱动因素分解",
            lambda: plot_spread_capture_meritorder(
                df, meta_label, n_bins, corr_method, evening_window, midday_window
            ),
        ),
        ("基于 MAD 稳健 Z 分数的异常交易日识别与回放", lambda: plot_anomaly_days(df, anom, meta_label)),
    ]
    out: dict[str, bytes] = {}
    for title, fn in makers:
        fig = fn()
        try:
            out[title] = figure_to_png_bytes(fig, dpi=150)
        finally:
            plt.close(fig)
    return out


def build_daily_summary_for_report(
    df: pd.DataFrame,
    evening_window: tuple[int, int] = DEFAULT_EVENING_WINDOW,
    midday_window: tuple[int, int] = DEFAULT_MIDDAY_WINDOW,
) -> pd.DataFrame:
    """返回日级汇总表（供导出工作表与额外报告附表使用）。"""
    return daily_price_summary(df, evening_window, midday_window)
