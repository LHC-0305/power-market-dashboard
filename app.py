"""电力交易数据分析看板 — Streamlit 交互界面入口（streamlit run app.py）。

界面与核心计算严格分离：
- 所有指标、回归、捕获电价、异常得分与报表数值全部由 `power_market` 核心包计算；
- 本文件仅负责参数控件、缓存编排、表格格式化与 Plotly/Matplotlib 渲染调用。
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import ui_charts
from power_market.anomaly import (
    DAILY_FEATURE_LABELS,
    DEFAULT_ANOMALY_FEATURES,
    DEFAULT_ANOMALY_THRESHOLD,
    detect_anomalous_days,
    replay_day,
)
from power_market.config import (
    DEMO_DATA_LABEL,
    PARAM_BADGE,
    SUPPORTED_INTERVALS_MIN,
    UPLOAD_DATA_LABEL,
    MarketConfig,
    windows_overlap,
)
from power_market.correlation import OLS_NOTES, correlation_label, correlation_matrix, ols_price_regression
from power_market.data import (
    clean_market_dataframe,
    generate_demo_market,
    guess_column_mapping,
    load_csv_bytes,
    sample_csv_bytes,
)
from power_market.econometrics_netload import (
    StorageBacktestConfig,
    build_econometrics_excel_bytes,
    build_econometrics_markdown_report,
    causal_mad_and_floor_diagnostic,
    causal_rolling_price_anomaly,
    causal_storage_backtest,
    fit_ols_hac,
    fit_piecewise_merit_order,
    monte_carlo_hac_size_distortion,
    net_load_negative_price_bins,
)
from power_market.features import ensure_time_columns, renewable_components_present
from power_market.plots import render_report_figures
from power_market.reporting import (
    build_html_report,
    prepare_table_for_export,
    to_csv_bytes,
    to_excel_bytes,
    to_json_bytes,
)
from power_market.settlement import (
    SettlementConfig,
    build_settlement_excel_bytes,
    build_settlement_markdown_report,
    build_settlement_positions,
    monthly_settlement_summary,
    summarize_settlement,
)
from power_market.stats import (
    DEFAULT_MERIT_ORDER_BINS,
    capture_metrics,
    daily_price_summary,
    dashboard_kpi_cards,
    diurnal_profile,
    heatmap_matrix,
    merit_order_curve,
    monthly_summary,
    overview_kpis,
    season_summary,
    top_spread_days,
)

st.set_page_config(
    page_title="电力交易数据分析看板",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

SRC_DEMO = "内置演示数据（机理合成）"
SRC_UPLOAD = "上传 CSV 数据"
NONE_OPTION = "（不使用）"

REPORT_CSV_LABEL = "导出明细 CSV"
REPORT_XLSX_LABEL = "导出多表 Excel"
REPORT_HTML_LABEL = "导出离线 HTML 报告"
REPORT_JSON_LABEL = "导出 JSON 摘要"
TEMPLATE_CSV_LABEL = "下载示例 CSV 模板（21天）"


# ---------------------------------------------------------------------------
# Cached computation helpers (deterministic functions of hashable inputs only)
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def _cached_demo_df(days: int, interval_minutes: int, seed: int) -> pd.DataFrame:
    """生成指定参数的内置机理合成演示时序。"""
    return generate_demo_market(
        MarketConfig(days=int(days), interval_minutes=int(interval_minutes), seed=int(seed))
    )


@st.cache_data(show_spinner=False)
def _cached_template_csv() -> bytes:
    """生成 21 天标准列名示例 CSV 模板字节（显著标注为演示数据用途）。"""
    return sample_csv_bytes(days=21, interval_minutes=60, seed=42, start_date="2025-04-01")


@st.cache_data(show_spinner="正在计算电价统计与新能源捕获指标…")
def _cached_core_stats(
    df: pd.DataFrame,
    evening_window: tuple[int, int],
    midday_window: tuple[int, int],
    interval_hours: float,
) -> dict[str, Any]:
    """汇总核心统计指标与捕获电价（全部来自核心包）。"""
    kpis = overview_kpis(
        df,
        interval_minutes=interval_hours * 60.0,
        evening_window=evening_window,
        midday_window=midday_window,
    )
    cap_pv = capture_metrics(df, "pv", interval_minutes=interval_hours * 60.0) if "pv" in df.columns else None
    cap_wind = (
        capture_metrics(df, "wind", interval_minutes=interval_hours * 60.0) if "wind" in df.columns else None
    )
    cap_load = capture_metrics(df, "load", interval_minutes=interval_hours * 60.0)
    monthly = monthly_summary(
        df, interval_minutes=interval_hours * 60.0, evening_window=evening_window, midday_window=midday_window
    )
    seasons = season_summary(df, evening_window=evening_window, midday_window=midday_window)
    daily = daily_price_summary(df, evening_window=evening_window, midday_window=midday_window)
    top_sp = top_spread_days(df, top_n=10, evening_window=evening_window, midday_window=midday_window)
    hm = heatmap_matrix(df, "price")
    return {
        "kpis": kpis,
        "capture_pv": cap_pv,
        "capture_wind": cap_wind,
        "capture_load": cap_load,
        "monthly": monthly,
        "seasons": seasons,
        "daily": daily,
        "top_spread": top_sp,
        "heatmap": hm,
    }


@st.cache_data(show_spinner=False)
def _cached_anomaly(
    df: pd.DataFrame,
    features: tuple[str, ...],
    threshold: float,
    evening_window: tuple[int, int],
    midday_window: tuple[int, int],
):
    """缓存异常检测结果（AnomalyResult 可 pickle）。"""
    return detect_anomalous_days(
        df, features=features, threshold=threshold, evening_window=evening_window, midday_window=midday_window
    )


@st.cache_data(show_spinner=False)
def _cached_replay(
    df: pd.DataFrame,
    target_date: str,
    evening_window: tuple[int, int],
    midday_window: tuple[int, int],
    exclude_dates: tuple[str, ...],
) -> dict[str, Any]:
    """缓存指定交易日回放结果。"""
    rep = replay_day(
        df,
        target_date,
        evening_window=evening_window,
        midday_window=midday_window,
        exclude_dates=list(exclude_dates),
    )
    return {k: v for k, v in rep.items() if k != "baseline_points"} | {"table": rep["table"]}


@st.cache_data(show_spinner="正在渲染离线报告 4 张高清静态图（首次约 10 秒，之后走缓存）…")
def _cached_report_pngs(
    df: pd.DataFrame,
    meta_label: str,
    evening_window: tuple[int, int],
    midday_window: tuple[int, int],
    n_bins: int,
    corr_method: str,
    anomaly_threshold: float,
    anomaly_features: tuple[str, ...],
) -> dict[str, bytes]:
    """渲染与 README 同源同风格的 4 张静态 PNG 供 HTML 报告内嵌。"""
    try:
        return render_report_figures(
            df,
            meta_label,
            evening_window=evening_window,
            midday_window=midday_window,
            n_bins=n_bins,
            corr_method=corr_method,
            anomaly_threshold=anomaly_threshold,
            anomaly_features=anomaly_features,
        )
    finally:
        # Defensive close in case any figure reference lingered
        if plt.get_fignums():
            plt.close("all")


@st.cache_data(show_spinner=False)
def _build_csv_export(df: pd.DataFrame) -> bytes:
    """导出清洗后标准列英文表头 CSV（可直接再次上传闭环解析）。"""
    cols = [c for c in ("timestamp", "price", "load", "pv", "wind") if c in df.columns]
    return to_csv_bytes(df[cols], chinese_headers=False)


@st.cache_data(show_spinner=False)
def _build_excel_export(
    tables_key: list[tuple[str, pd.DataFrame]],
    metadata: dict[str, Any],
    notes: list[str],
) -> bytes:
    """导出多工作表 Excel（数值单元格原生可复算，含口径说明首页）。"""
    return to_excel_bytes(tables_key, metadata=metadata, notes=notes, chinese_headers=True)


@st.cache_data(show_spinner=False)
def _build_html_export(
    kpis: dict[str, Any],
    monthly_df: pd.DataFrame,
    diurnal_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    ols_dict: dict[str, Any] | None,
    anomaly_dict: dict[str, Any],
    metadata: dict[str, Any],
    figures_png: dict[str, bytes],
    notes: list[str],
    capture_pv: dict[str, Any] | None,
    capture_wind: dict[str, Any] | None,
    extra_tables: list[tuple[str, pd.DataFrame]],
) -> bytes:
    """生成完全离线自包含 HTML 报告（内嵌 4 张 base64 PNG，无外部 CDN 依赖）。"""
    html_text = build_html_report(
        kpis=kpis,
        monthly_df=monthly_df,
        diurnal_df=diurnal_df,
        corr_df=corr_df,
        ols_dict=ols_dict,
        anomaly_dict=anomaly_dict,
        metadata=metadata,
        figures_png=figures_png,
        notes=notes,
        capture_pv=capture_pv,
        capture_wind=capture_wind,
        extra_tables=extra_tables,
    )
    return html_text.encode("utf-8")


# ---------------------------------------------------------------------------
# Formatting helpers for clean, non-mixed-type st.dataframe tables
# ---------------------------------------------------------------------------


def _df_strings(df: pd.DataFrame, digits: int = 2, max_rows: int | None = None) -> pd.DataFrame:
    """Convert table cells to clean strings to avoid Arrow mixed-type warnings."""
    sub = df.head(max_rows).copy() if max_rows else df.copy()
    for c in sub.columns:
        s = sub[c]
        if pd.api.types.is_bool_dtype(s):
            sub[c] = s.map(lambda v: "是" if v else "否")
        elif pd.api.types.is_float_dtype(s):
            sub[c] = s.map(lambda v: "—" if pd.isna(v) else f"{float(v):,.{digits}f}")
        elif pd.api.types.is_integer_dtype(s):
            sub[c] = s.map(lambda v: f"{int(v):,}")
        elif pd.api.types.is_datetime64_any_dtype(s):
            sub[c] = s.map(lambda v: pd.Timestamp(v).strftime("%Y-%m-%d %H:%M") if pd.notna(v) else "—")
    return prepare_table_for_export(sub, chinese_headers=True)


def _capture_table(cap_pv: dict | None, cap_wind: dict | None, cap_load: dict) -> pd.DataFrame:
    """构建捕获电价对比展示表（字符串化便于界面与导出对齐）。"""
    rows = []
    mapping = [
        ("光伏出力 (pv)", cap_pv),
        ("风电出力 (wind)", cap_wind),
        ("系统负荷加权参考 (load)", cap_load),
    ]
    for label, c in mapping:
        if c is None:
            continue
        rows.append(
            {
                "分量": label,
                "有效配对样本数": f"{int(c['n_valid_pairs']):,}",
                "配对电量 (MWh)": f"{float(c['weighted_energy_mwh_pairs']):,.1f}",
                "捕获电价 (元/MWh)": f"{float(c['capture_price']):,.2f}",
                "算术均价 (元/MWh)": f"{float(c['arithmetic_mean_price']):,.2f}",
                "捕获率 (%)": f"{float(c['capture_rate']) * 100:.2f}%",
                "折溢价 (元/MWh)": f"{float(c['capture_discount']):+,.2f}",
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Sidebar: data source & parameters
# ---------------------------------------------------------------------------

st.sidebar.title("电力交易数据分析看板")
st.sidebar.caption("电力交易 · 新能源消纳 · 异常复盘（纯软件数据分析）")

source_mode = st.sidebar.radio("数据来源", options=[SRC_DEMO, SRC_UPLOAD], index=0)
st.sidebar.download_button(
    label=TEMPLATE_CSV_LABEL,
    data=_cached_template_csv(),
    file_name="power_market_sample_21d.csv",
    mime="text/csv",
    help="下载 21 天（504 行，60 分钟颗粒度）标准 5 列 CSV 模板，可直接用于测试上传与列映射功能。",
)

interval_hours: float
clean_rep_dict: dict[str, Any] | None = None
clean_warnings: list[str] = []
clean_raw_rows: int | None = None

if source_mode == SRC_DEMO:
    interval_minutes = int(
        st.sidebar.selectbox(
            "模拟时间颗粒度（分钟）",
            options=list(SUPPORTED_INTERVALS_MIN),
            index=list(SUPPORTED_INTERVALS_MIN).index(60),
        )
    )
    days = int(st.sidebar.slider("模拟天数", min_value=7, max_value=365, value=365, step=1))
    seed = int(st.sidebar.number_input("随机种子 seed", min_value=0, max_value=999_999, value=42, step=1))
    raw_df = _cached_demo_df(days, interval_minutes, seed)
    df = ensure_time_columns(raw_df)
    badge = DEMO_DATA_LABEL
    meta_label = f"{DEMO_DATA_LABEL}｜{days} 天 / {interval_minutes}min / seed={seed}"
    interval_hours = interval_minutes / 60.0
else:
    uploaded = st.sidebar.file_uploader("上传 CSV 文件", type=["csv"])
    if uploaded is None:
        st.markdown("# 电力交易数据分析看板")
        st.info(
            "请在左侧上传 CSV 文件，或点击左侧「下载示例 CSV 模板」获取 21 天标准格式示例文件后再上传。\n\n"
            "**支持口径**：UTF-8 / UTF-8 BOM / GBK(GB18030) 编码；必需列为时间、电价、负荷，光伏与风电出力可选；"
            "所有上传数据统一标记为“用户上传数据（本地解析计算，真实性以原始数据源为准）”，不冒充官方出清数据。"
        )
        st.caption(PARAM_BADGE)
        st.stop()
    raw_bytes = uploaded.getvalue()
    try:
        loaded_raw = load_csv_bytes(raw_bytes)
    except ValueError as exc:
        st.error(f"CSV 解析失败：{exc}")
        st.stop()

    guess = guess_column_mapping(list(loaded_raw.columns))
    col_names = [str(c) for c in loaded_raw.columns]
    optional_opts = [NONE_OPTION] + col_names
    file_sig = f"{uploaded.name}:{len(raw_bytes)}:{hashlib.sha256(raw_bytes).hexdigest()[:12]}"

    def _col_index(val: str | None) -> int:
        """必填下拉框（无占位项）的预选索引。"""
        return col_names.index(val) if val in col_names else 0

    def _opt_index(val: str | None) -> int:
        """可选下拉框（首项为“不使用”）的预选索引，偏移 +1。"""
        return 0 if val is None or val not in col_names else col_names.index(val) + 1

    ts_col = st.sidebar.selectbox(
        "时间列映射", options=col_names, index=_col_index(guess.get("timestamp")), key=f"map_ts::{file_sig}"
    )
    p_col = st.sidebar.selectbox(
        "电价列映射", options=col_names, index=_col_index(guess.get("price")), key=f"map_p::{file_sig}"
    )
    l_col = st.sidebar.selectbox(
        "负荷列映射", options=col_names, index=_col_index(guess.get("load")), key=f"map_l::{file_sig}"
    )
    pv_col_sel = st.sidebar.selectbox(
        "光伏列映射（可选）",
        options=optional_opts,
        index=_opt_index(guess.get("pv")),
        key=f"map_pv::{file_sig}",
    )
    wd_col_sel = st.sidebar.selectbox(
        "风电列映射（可选）",
        options=optional_opts,
        index=_opt_index(guess.get("wind")),
        key=f"map_wd::{file_sig}",
    )
    max_interp = int(
        st.sidebar.slider(
            "短缺失最大连续插值点数",
            min_value=0,
            max_value=24,
            value=4,
            step=1,
            key=f"max_interp::{file_sig}",
        )
    )

    mapping = {
        "timestamp": ts_col,
        "price": p_col,
        "load": l_col,
        "pv": None if pv_col_sel == NONE_OPTION else pv_col_sel,
        "wind": None if wd_col_sel == NONE_OPTION else wd_col_sel,
    }
    try:
        clean_df, clean_rep = clean_market_dataframe(
            loaded_raw, mapping, max_interp_gap=max_interp, is_demo=False
        )
    except ValueError as exc:
        st.error(f"数据清洗失败：{exc}")
        st.stop()

    df = ensure_time_columns(clean_df)
    # Detect if uploaded file is verbatim our sample CSV pipeline output: still label as user upload (honesty first)
    badge = UPLOAD_DATA_LABEL
    meta_label = f"{UPLOAD_DATA_LABEL}｜{clean_rep.n_clean_rows:,} 行（原始 {clean_rep.n_raw_rows:,} 行）"
    interval_hours = (
        float(clean_rep.median_interval_minutes / 60.0) if clean_rep.median_interval_minutes > 0 else 1.0
    )
    clean_rep_dict = clean_rep.to_dict()
    clean_warnings = list(clean_rep.warnings)
    clean_raw_rows = int(clean_rep.n_raw_rows)

# Analysis window & model parameters (shared by both data modes)
st.sidebar.divider()
st.sidebar.markdown("**分析口径参数**")
ev_range = st.sidebar.slider(
    "晚峰窗口（小时，含首不含尾）", min_value=0, max_value=24, value=(18, 21), step=1
)
mid_range = st.sidebar.slider(
    "午谷窗口（小时，含首不含尾）", min_value=0, max_value=24, value=(10, 15), step=1
)
evening_window = (int(ev_range[0]), int(ev_range[1]))
midday_window = (int(mid_range[0]), int(mid_range[1]))

if evening_window[0] >= evening_window[1] or midday_window[0] >= midday_window[1]:
    st.error("晚峰窗口与午谷窗口均须满足 起始小时 < 结束小时（半开区间），请调整侧边栏滑块。")
    st.stop()
if windows_overlap(evening_window, midday_window):
    st.error(
        f"晚峰窗口 [{evening_window[0]},{evening_window[1]}) 与午谷窗口 [{midday_window[0]},{midday_window[1]}) 存在重叠，"
        "价差指标将失去互斥对比意义，请调整窗口使其不重叠。"
    )
    st.stop()

corr_method = st.sidebar.radio(
    "相关系数方法",
    options=["pearson", "spearman"],
    index=0,
    format_func=lambda m: "Pearson 线性相关" if m == "pearson" else "Spearman 秩相关",
)
n_bins = int(
    st.sidebar.slider(
        "Merit-order 净负荷分箱数", min_value=8, max_value=40, value=DEFAULT_MERIT_ORDER_BINS, step=1
    )
)
anomaly_threshold = float(
    st.sidebar.slider(
        "异常得分阈值", min_value=1.5, max_value=10.0, value=DEFAULT_ANOMALY_THRESHOLD, step=0.1
    )
)
anomaly_features = tuple(
    st.sidebar.multiselect(
        "异常检测特征",
        options=list(DAILY_FEATURE_LABELS.keys()),
        default=list(DEFAULT_ANOMALY_FEATURES),
        format_func=lambda k: DAILY_FEATURE_LABELS[k],
    )
)
if not anomaly_features:
    st.warning("异常检测特征为空：请在左侧「异常检测特征」中至少勾选 1 项，其余分析参数已保留。")
    st.stop()

# ---------------------------------------------------------------------------
# Main header & top 6 KPI cards
# ---------------------------------------------------------------------------

st.title("电力交易数据分析看板")
st.markdown(f"**数据来源标识**：{badge}")
coverage = f"时间跨度 {pd.to_datetime(df['timestamp']).min():%Y-%m-%d %H:%M} 至 {pd.to_datetime(df['timestamp']).max():%Y-%m-%d %H:%M}"
st.caption(
    f"{coverage} ｜ 有效行数 {len(df):,} ｜ 估算时间步长 {interval_hours * 60:.1f} 分钟 ｜ "
    f"晚峰 [{evening_window[0]},{evening_window[1]}) · 午谷 [{midday_window[0]},{midday_window[1]})"
)

stats = _cached_core_stats(df, evening_window, midday_window, interval_hours)
kpis = stats["kpis"]
cap_pv, cap_wind, cap_load = stats["capture_pv"], stats["capture_wind"], stats["capture_load"]

cards = dashboard_kpi_cards(kpis, cap_pv, cap_wind)
kpi_cols = st.columns(6)
for col_widget, card in zip(kpi_cols, cards, strict=True):
    col_widget.metric(label=card["label"], value=card["value"], help=card.get("help", ""))

with st.expander("数据清洗与口径披露（点开查看守恒对账与模型假设）", expanded=False):
    st.markdown(f"- **数据标签**：{badge}")
    st.markdown(f"- **参数声明**：{PARAM_BADGE}")
    st.markdown(
        "- **行业口径原则**：负电价与极端电价尖峰绝不截断、绝不删除；负荷/光伏/风电负值视为坏数据置 NaN；"
        "仅插值不超过设定点数的内部短缺失，长缺失与首尾端点缺失保留 NaN，统计层自动按有效配对掩码计算。"
    )
    if clean_rep_dict is not None:
        st.markdown(
            f"- **清洗统计**：原始 {clean_rep_dict['n_raw_rows']:,} 行 → 清洗后 {clean_rep_dict['n_clean_rows']:,} 行；"
            f"无效时间剔除 {clean_rep_dict['n_invalid_timestamp_rows']} 行，重复时间剔除 {clean_rep_dict['n_duplicate_timestamp_rows']} 行，"
            f"非数字单元格 {clean_rep_dict['n_non_numeric_cells']} 个，负功率坏值 {clean_rep_dict['n_negative_power_cells']} 个。"
        )
        c_rows = []
        for col_name, before in clean_rep_dict["missing_before_interp_by_col"].items():
            filled = clean_rep_dict["interpolated_by_col"][col_name]
            after = clean_rep_dict["missing_after_interp_by_col"][col_name]
            c_rows.append(
                {
                    "数值列": col_name,
                    "清洗前缺失": before,
                    "已插值": filled,
                    "剩余缺失": after,
                    "守恒残差": before - filled - after,
                }
            )
        st.dataframe(pd.DataFrame(c_rows), hide_index=True, width="stretch")
        if clean_warnings:
            for w in clean_warnings:
                st.markdown(f"- {w}")
        if float(clean_rep_dict["estimated_interval_minutes"] or 0) not in (15.0, 30.0, 60.0):
            st.caption(
                "提示：上传数据时间间隔不是标准 15/30/60 分钟或间隔不完全均匀，小时电量/时长换算采用相邻时间戳差的中位数步长估算，详见覆盖报告。"
            )

# Pre-compute shared analytical objects used across tabs and exports
anom = _cached_anomaly(df, anomaly_features, anomaly_threshold, evening_window, midday_window)
corr = correlation_matrix(df, method=corr_method)
anom_dates_ts = anom.table.loc[anom.table["is_anomaly"], "date"].tolist()
anom_dates_str = tuple(pd.Timestamp(d).strftime("%Y-%m-%d") for d in anom_dates_ts)

# Build OLS on present candidate features (excluding net_load by default to avoid collinearity with load+pv+wind)
default_ols_feats = [c for c in ("load", "pv", "wind") if c in df.columns]
if not default_ols_feats and "load" in df.columns:
    default_ols_feats = ["load"]
ols_candidates = [c for c in ("load", "pv", "wind", "net_load") if c in df.columns]


@st.cache_data(show_spinner=False)
def _cached_r2_hac(frame: pd.DataFrame, max_lag: int) -> dict:
    """缓存计量经济学深化 HAC 回归结果（只计算一次，不污染全局状态）。"""
    return fit_ols_hac(frame, max_lag=max_lag)


@st.cache_data(show_spinner=False)
def _cached_r2_mc_canonical() -> dict:
    """缓存与 README 同参数（n_rep=1000, seed=2026）的伪阳性 Monte Carlo 结果。"""
    return monte_carlo_hac_size_distortion(n_obs=2000, ar1_rho=0.80, max_lag=24, n_rep=1000, seed=2026)


@st.cache_data(show_spinner=False)
def _cached_r2_merit(frame: pd.DataFrame) -> dict:
    """缓存分段线性 merit-order 拟合结果。"""
    return fit_piecewise_merit_order(frame)


@st.cache_data(show_spinner=False)
def _cached_r2_anomaly_pair(frame: pd.DataFrame, window_days: float) -> dict:
    """缓存因果滚动 z/MAD 诊断与分箱负电价区间。"""
    return {
        "mad": causal_mad_and_floor_diagnostic(frame, window_days=window_days),
        "z": causal_rolling_price_anomaly(frame, window_days=window_days),
        "neg": net_load_negative_price_bins(frame),
    }


@st.cache_data(show_spinner=False)
def _cached_r2_storage(frame: pd.DataFrame, lookback_days: int, deg_cost: float) -> dict:
    """缓存因果储能逐日回测结果。"""
    cfg_s = StorageBacktestConfig(
        lookback_days=lookback_days,
        min_history_days=min(3, lookback_days),
        deg_cost_yuan_per_mwh_discharge=deg_cost,
    )
    return causal_storage_backtest(frame, cfg_s)


@st.cache_data(show_spinner="正在计算中长期—日前—实时三段式结算…")
def _cached_s7_settlement(
    frame: pd.DataFrame,
    interval_minutes: int,
    ml_ratio: float,
    ml_price: float,
    alpha: float,
    load_scale: float,
    rt_mean: float,
    rt_std: float,
) -> tuple[pd.DataFrame, dict, pd.DataFrame, dict]:
    """缓存三段式结算明细、汇总、月度表与元数据（核心计算在 power_market.settlement）。"""
    cfg_s = SettlementConfig(
        ml_ratio=float(ml_ratio),
        ml_price_yuan_per_mwh=float(ml_price),
        da_participation=float(alpha),
        load_scale=float(load_scale),
        rt_mean_spread_yuan_per_mwh=float(rt_mean),
        rt_spread_std_yuan_per_mwh=float(rt_std),
    )
    settled_df, meta_s = build_settlement_positions(frame, int(interval_minutes), cfg_s)
    summary_s = summarize_settlement(settled_df)
    monthly_s = monthly_settlement_summary(settled_df)
    return settled_df, summary_s, monthly_s, meta_s


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
    [
        "1 时序总览与价差",
        "2 峰谷规律与热力图",
        "3 新能源捕获与相关性",
        "4 异常日识别与回放",
        "5 报告导出与方法说明",
        "6 计量稳健与因果回测",
        "7 中长期与现货三段结算",
    ]
)

with tab1:
    fig_wk, wk_info = ui_charts.week_price_power_chart(df, evening_window, midday_window)
    st.plotly_chart(fig_wk, width="stretch")
    st.caption(
        f"代表周选取规则：{wk_info['rule']}。左轴电价（元/MWh）与右轴功率（GW）的 0 值基线已做像素级对齐，"
        "右轴刻度不显示负值，避免把负电价下方的风电曲线误读为负发电。"
    )

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(ui_charts.duration_curve_chart(df), width="stretch")
    with c2:
        st.plotly_chart(ui_charts.daily_spread_hist_chart(df, evening_window, midday_window), width="stretch")

    st.subheader("日内峰谷价差 Top 10 交易日")
    st.dataframe(_df_strings(stats["top_spread"], digits=2), hide_index=True, width="stretch")

    with st.expander("查看完整核心 KPI 明细表"):
        kpi_rows = [
            {"指标": k, "数值": (f"{v:,.4f}" if isinstance(v, float) else str(v))} for k, v in kpis.items()
        ]
        st.dataframe(pd.DataFrame(kpi_rows), hide_index=True, width="stretch")

with tab2:
    group_choice = st.selectbox(
        "日内分时曲线分组方式",
        options=["全体样本", "按季节", "按工作日/周末"],
        index=0,
    )
    group_col = {"全体样本": None, "按季节": "season", "按工作日/周末": "is_weekend"}[group_choice]
    st.plotly_chart(ui_charts.diurnal_profile_chart(df, group_col), width="stretch")

    st.plotly_chart(ui_charts.heatmap_chart(stats["heatmap"]), width="stretch")
    st.caption(
        "热力图色阶按全体有效均价的 P2–P98 分位截断以增强色阶层次（极端尖峰与深谷在悬停提示中显示原始真实均价）。"
    )

    st.plotly_chart(ui_charts.monthly_overview_chart(stats["monthly"]), width="stretch")
    st.caption(
        "月度汇总按自然月 1–12 合并同月（跨年数据合并同月份），全样本均价可由各月均价按当月有效电价样本数加权精确还原。"
    )

    c_s, c_m = st.columns([1, 2])
    with c_s:
        st.markdown("**季节汇总**")
        st.dataframe(_df_strings(stats["seasons"], digits=2), hide_index=True, width="stretch")
    with c_m:
        st.markdown("**月度汇总**")
        st.dataframe(_df_strings(stats["monthly"], digits=2), hide_index=True, width="stretch")

with tab3:
    st.subheader("新能源电价捕获（电量加权捕获电价与捕获率）")
    if cap_pv is not None or cap_wind is not None:
        st.dataframe(_capture_table(cap_pv, cap_wind, cap_load), hide_index=True, width="stretch")
        cap_map = {}
        if cap_pv is not None:
            cap_map["pv"] = cap_pv
        if cap_wind is not None:
            cap_map["wind"] = cap_wind
        st.plotly_chart(ui_charts.capture_comparison_chart(cap_map), width="stretch")
        st.caption(
            "口径：捕获电价 = Σ(出力_t × 电价_t × Δt) / Σ(出力_t × Δt)（仅在出力与电价同时非缺失的有效配对上计算）；"
            "捕获率 = 捕获电价 / 全样本算术均价；折溢价 = 捕获电价 − 算术均价（负值代表高出力时段电价偏低形成折价）。"
            "仅当上传了对应出力列才计算对应分量，绝不虚构未提供的光伏或风电出力。"
        )
        scat_col = "pv" if cap_pv is not None else "wind"
        st.plotly_chart(ui_charts.output_price_scatter_chart(df, scat_col), width="stretch")
    else:
        st.info(
            "当前数据仅包含电价与负荷（未上传光伏/风电出力列），已跳过新能源捕获电价计算（绝不伪造光伏/风电出力）。"
        )
        st.dataframe(_capture_table(None, None, cap_load), hide_index=True, width="stretch")

    st.divider()
    st.subheader(f"相关性分析（当前：{'Pearson' if corr_method == 'pearson' else 'Spearman'}）")
    cr1, cr2 = st.columns(2)
    with cr1:
        st.plotly_chart(ui_charts.correlation_heatmap_chart(corr, corr_method), width="stretch")
    with cr2:
        st.plotly_chart(ui_charts.corr_with_price_bar_chart(corr, corr_method), width="stretch")

    st.divider()
    st.subheader("多元线性 OLS 回归（电价对负荷/新能源出力偏回归）")
    sel_feats = tuple(
        st.multiselect(
            "OLS 解释变量选择",
            options=ols_candidates,
            default=default_ols_feats,
            format_func=correlation_label,
        )
    )
    ols_dict: dict[str, Any] | None = None
    if not sel_feats:
        st.warning("OLS 解释变量未选择：已跳过回归计算，其他分析不受影响。")
    else:
        try:
            ols_res = ols_price_regression(df, features=sel_feats, target="price")
            ols_dict = ols_res.to_dict()
            o_rows = []
            for feat in ols_res.features:
                b_mw = float(ols_res.params.loc[feat])
                se_mw = float(ols_res.std_errors.loc[feat])
                o_rows.append(
                    {
                        "解释变量": correlation_label(feat),
                        "斜率 (元/(MWh·MW))": f"{b_mw:+.6f}",
                        "折算斜率 (元/(MWh·GW))": f"{b_mw * 1000:+.2f}",
                        "标准误 (每 MW)": f"{se_mw:.6f}",
                        "t 统计量": f"{float(ols_res.t_stats.loc[feat]):.2f}",
                        "标准化系数 β": f"{ols_res.standardized_betas[feat]:+.4f}",
                    }
                )
            st.dataframe(pd.DataFrame(o_rows), hide_index=True, width="stretch")
            st.markdown(
                f"- **拟合优度**：截距 `{float(ols_res.params.loc['intercept']):.2f}` 元/MWh，"
                f"`R² = {ols_res.r_squared:.4f}`，`调整 R² = {ols_res.adjusted_r_squared:.4f}`，"
                f"残差标准误 `{ols_res.residual_std_error:.2f}` 元/MWh，`F = {ols_res.f_statistic:.1f}`。"
            )
            st.markdown(
                f"- **样本与病态诊断**：有效样本 `n = {ols_res.n_obs:,}`（因缺失剔除 `{ols_res.n_dropped_na_rows}` 行）；"
                f"标准化设计矩阵条件数 `{ols_res.condition_number_standardized:.2f}`；"
                f"剔除缺失列 `{list(ols_res.dropped_missing) or '无'}`、常数列 `{list(ols_res.dropped_constant) or '无'}`、"
                f"完全共线列 `{list(ols_res.dropped_collinear) or '无'}`（净负荷 = 负荷 − 光伏 − 风电 与三者同时入模时必然完全共线，已自动剔除）。"
            )
            st.plotly_chart(ui_charts.standardized_beta_chart(ols_dict), width="stretch")
            st.caption(OLS_NOTES)
        except ValueError as exc:
            st.warning(f"OLS 回归无法在当前子集上估计：{exc}")

    st.divider()
    st.subheader("Merit-order 净负荷供给曲线形态")
    mo_df: pd.DataFrame | None = None
    mo_info: dict[str, Any] | None = None
    if "net_load" in df.columns and renewable_components_present(df):
        try:
            mo_fig = ui_charts.merit_order_scatter_chart(df, n_bins=n_bins)
            if mo_fig is not None:
                st.plotly_chart(mo_fig, width="stretch")
            mo_df, mo_info = merit_order_curve(df, n_bins=n_bins)
            st.caption(
                f"净负荷 = 负荷 − 光伏 − 风电（GW），按净负荷升序等频分 {mo_info['n_bins_requested']} 箱，"
                f"实际有效分箱 {mo_info['n_bins_populated']} 个，最小箱样本 {mo_info['min_bin_count']}、最大箱样本 {mo_info['max_bin_count']}，"
                f"样本点覆盖率 {mo_info['point_coverage_share'] * 100:.2f}%。右尾上翘对应稀缺容量电价弹性，左尾下探对应午间过剩折价。"
            )
            with st.expander("查看净负荷分箱明细"):
                st.dataframe(_df_strings(mo_df, digits=3), hide_index=True, width="stretch")
        except ValueError as exc:
            st.info(f"净负荷分箱在当前样本上无法有效划分：{exc}")
    else:
        st.info(
            "当前数据无新能源出力分量（无法计算净负荷 = 负荷 − 光伏 − 风电），已跳过 Merit-order 分箱——绝不拿总负荷冒充净负荷。"
        )

with tab4:
    s_anom = anom.summary()
    st.caption(
        f"算法：稳健 Z（MAD × {1.4826}，当 MAD=0 回退标准差 std_fallback，全同值回退 z=0）+ 多特征 RMS 合成 `score = sqrt(mean(z_j²))`。"
        f"当前特征：{', '.join(DAILY_FEATURE_LABELS[k] for k in anom.features)}，阈值 {anom.threshold:.2f}。"
    )
    am_cols = st.columns(3)
    am_cols[0].metric(
        label="异常检出天数 (天)",
        value=f"{s_anom['n_anomaly_days']}",
        help=f"总自然日 {s_anom['n_days_total']} 天，有效评估 {s_anom['n_days_evaluated']} 天",
    )
    am_cols[1].metric(
        label="异常日比例 (%)",
        value=f"{s_anom['anomaly_day_share'] * 100:.2f}%",
        help="异常日数 ÷ 有效评估日数",
    )
    am_cols[2].metric(
        label="最大异常得分", value=f"{s_anom['max_score']:.3f}", help="评估样本中的最高日异常综合得分"
    )

    method_counts = {k: v["method"] for k, v in anom.feature_stats.items()}
    st.caption(
        f"各特征尺度方法如实披露：{method_counts}（neg_price_share 等多数日为 0 的稀疏特征出现 MAD=0 属正常，按预设规则回退 std）。"
    )

    if s_anom["n_anomaly_days"] == 0:
        st.warning("当前阈值下未检出异常交易日（不强行判异常）。可在侧边栏调低「异常得分阈值」观察尾部日期。")
    st.plotly_chart(ui_charts.anomaly_score_chart(anom), width="stretch")

    st.subheader("异常交易日排行（按得分降序前 20 天）")
    anom_sorted = anom.table.sort_values("anomaly_score", ascending=False)
    show_cols = [
        c
        for c in (
            "date",
            "anomaly_score",
            "top_driver_label",
            "price_mean",
            "price_min",
            "price_max",
            "daily_spread",
        )
        if c in anom_sorted.columns
    ]
    st.dataframe(_df_strings(anom_sorted[show_cols], digits=2, max_rows=20), hide_index=True, width="stretch")

    st.subheader("单日曲线回放 vs 历史同小时基线")
    all_dates = sorted(pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d").unique().tolist())
    if all_dates:
        # Pick highest-score anomaly date when anomalies exist, otherwise first calendar date
        if s_anom["n_anomaly_days"] > 0 and anom_sorted["anomaly_score"].notna().any():
            default_date = pd.Timestamp(anom_sorted.iloc[0]["date"]).strftime("%Y-%m-%d")
        else:
            default_date = all_dates[0]
        default_idx = all_dates.index(default_date) if default_date in all_dates else 0
        replay_date = st.selectbox("回放日期选择", options=all_dates, index=default_idx)
        replay = _cached_replay(df, replay_date, evening_window, midday_window, anom_dates_str)
        st.plotly_chart(ui_charts.replay_day_chart(replay), width="stretch")
        st.markdown(
            f"- **目标日 {pd.Timestamp(replay['date']).strftime('%Y-%m-%d')}**：均价 `{replay['target_mean_price']:.2f}` 元/MWh，"
            f"日内最低/最高 `{replay['target_min_price']:.2f} / {replay['target_max_price']:.2f}` 元/MWh。"
        )
        st.markdown(
            f"- **同小时基线（{replay['baseline_n_days']} 天，模式 `{replay['baseline_mode']}`，已剔除目标日及检出异常日）**："
            f"日均值基线均值 `{replay['baseline_mean_of_means']:.2f}` 元/MWh，偏离 `{replay['mean_price_deviation']:+.2f}` 元/MWh。"
        )
        st.caption(
            "基线含义：对每个时刻点，用其余正常交易日同一时刻的电价分布计算 P25 / P50 / P75；"
            "因此午间/晚峰的季节与时段结构不会被误判为异常，偏离主要体现在相对同小时常态带的偏离幅度。"
        )

with tab5:
    st.subheader("多格式结果导出（全部内存生成，不上传任何数据）")
    st.caption(
        "CSV 保留英文标准列名便于直接二次上传或 pandas 处理；Excel 含口径说明首页与多工作表原生数值；"
        "HTML 默认提供即时统计表版（零等待），点击按钮可升级为内嵌 4 张高清静态 PNG 的完整离线报告（均无外部 CDN 依赖）；"
        "JSON 为严格可序列化摘要（NaN/Inf 自动转为 null）。"
    )

    meta_export = {
        "数据口径标识": badge,
        "参数假设声明": PARAM_BADGE,
        "时间范围": f"{pd.to_datetime(df['timestamp']).min()} 至 {pd.to_datetime(df['timestamp']).max()}",
        "清洗后行数": int(len(df)),
        "晚峰窗口": f"[{evening_window[0]}, {evening_window[1]})",
        "午谷窗口": f"[{midday_window[0]}, {midday_window[1]})",
        "相关系数方法": corr_method,
        "Merit-order 分箱数": int(n_bins),
        "异常阈值": float(anomaly_threshold),
        "异常特征": [DAILY_FEATURE_LABELS[k] for k in anomaly_features],
    }
    notes_export = [
        f"数据来源标签：{badge}",
        "算术均价 = mean(P_t)（有效样本）；负荷加权均价 = Σ(L_t·P_t·Δt)/Σ(L_t·Δt)（有效配对）。",
        "捕获电价 = Σ(Q_t·P_t·Δt)/Σ(Q_t·Δt)，捕获率 = 捕获电价/算术均价，折溢价 = 捕获电价 − 算术均价。",
        "净负荷 = 负荷 − 光伏 − 风电（仅在存在新能源出力列时计算，绝不伪造）；月度均价按自然月合并并用样本量加权可精确还原全样本均价。",
        "OLS 采用 SVD 奇异值分解求解，仅刻画统计关联而非因果，标准误未做 Newey-West HAC 自相关稳健修正；原始斜率单位为 元/(MWh·MW)。",
        "异常得分 = sqrt(mean(z_j²))，z_j 采用 1.4826×MAD 稳健尺度（MAD≈0 回退 std，全同值 z=0），判异常规则 score >= 阈值。",
        "负电价绝不截断、绝不删除；仅插值 <= 设定点数的内部短缺失，长缺失与端点缺失保留 NaN。",
    ]

    csv_bytes = _build_csv_export(df)
    monthly_df = stats["monthly"]
    diurnal_df = diurnal_profile(df)
    excel_tables: list[tuple[str, pd.DataFrame]] = [
        ("月度汇总", monthly_df),
        ("季节汇总", stats["seasons"]),
        ("日内分时曲线", diurnal_df),
        ("相关系数矩阵", corr.reset_index().rename(columns={"index": "变量"})),
        ("异常交易日排行", anom.table[show_cols].head(50)),
        ("峰谷价差Top10", stats["top_spread"]),
    ]
    if cap_pv is not None or cap_wind is not None:
        cap_raw_rows = []
        for lbl, cc in (("pv", cap_pv), ("wind", cap_wind), ("load", cap_load)):
            if cc is not None:
                cap_raw_rows.append(
                    {"source": lbl, **{k: v for k, v in cc.items() if isinstance(v, (int, float, str))}}
                )
        excel_tables.append(("捕获电价明细", pd.DataFrame(cap_raw_rows)))
    if mo_df is not None:
        excel_tables.append(("净负荷分箱", mo_df))

    xlsx_bytes = _build_excel_export(excel_tables, meta_export, notes_export)

    html_extra_args = (
        kpis,
        monthly_df,
        diurnal_df,
        corr,
        ols_dict,
        anom.to_dict(top_n=20),
        meta_export,
    )
    extra_html_tables: list[tuple[str, pd.DataFrame]] = [
        ("捕获电价对比", _capture_table(cap_pv, cap_wind, cap_load)),
        ("峰谷价差 Top 10", prepare_table_for_export(stats["top_spread"], chinese_headers=True)),
        (
            "异常得分 Top 10 交易日",
            prepare_table_for_export(anom_sorted[show_cols].head(10), chinese_headers=True),
        ),
    ]

    fingerprint = json.dumps(
        {
            "n": int(len(df)),
            "start": str(pd.to_datetime(df["timestamp"]).min()),
            "end": str(pd.to_datetime(df["timestamp"]).max()),
            "p_sum": round(float(pd.to_numeric(df["price"], errors="coerce").sum()), 4),
            "badge": badge,
            "ev": list(evening_window),
            "mid": list(midday_window),
            "n_bins": n_bins,
            "corr_method": corr_method,
            "anom_threshold": float(anomaly_threshold),
            "anom_features": list(anomaly_features),
        },
        ensure_ascii=False,
        sort_keys=True,
    )

    st.markdown(
        "**离线 HTML 报告版本控制**（默认即时生成统计表版，避免每次拖动参数滑块都重绘 4 张静态大图造成卡顿）："
    )
    make_full_html = st.button(
        "生成/更新内嵌 4 张高清静态图的完整 HTML 报告",
        help="渲染 4 张与 README 同风格的静态 PNG 并内嵌到离线 HTML（约 10–20 秒；参数不变时命中缓存秒回）",
    )
    if make_full_html:
        with st.spinner("正在渲染 4 张高清静态图并组装完整离线报告…"):
            pngs = _cached_report_pngs(
                df,
                meta_label,
                evening_window,
                midday_window,
                n_bins,
                corr_method,
                anomaly_threshold,
                anomaly_features,
            )
            full_b = _build_html_export(
                *html_extra_args,
                pngs,
                notes_export,
                cap_pv,
                cap_wind,
                extra_html_tables,
            )
        st.session_state["p6_full_html_report"] = (fingerprint, full_b)

    cached_full = st.session_state.get("p6_full_html_report", (None, None))
    if isinstance(cached_full, tuple) and len(cached_full) == 2 and cached_full[0] == fingerprint:
        html_bytes = cached_full[1]
        st.success("当前【导出离线 HTML 报告】提供的是【内嵌 4 张高清静态图的完整版】（已与当前参数同步）。")
    else:
        html_bytes = _build_html_export(
            *html_extra_args,
            {},
            notes_export
            + [
                "本文件为即时统计表版离线报告（未内嵌静态大图）；如需内嵌 4 张高清静态图请点击页面按钮重新生成。"
            ],
            cap_pv,
            cap_wind,
            extra_html_tables,
        )
        st.caption(
            "当前【导出离线 HTML 报告】提供的是即时统计表版（0 等待，含全部 KPI、月度、季节、相关、OLS、异常与附加表）；"
            "点击上方按钮生成后，该下载按钮会自动升级为含 4 张高清静态图的完整版。"
        )

    json_payload = {
        "metadata": meta_export,
        "kpis": kpis,
        "capture": {"pv": cap_pv, "wind": cap_wind, "load_reference": cap_load},
        "ols": ols_dict,
        "merit_order": {"info": mo_info} if mo_info is not None else None,
        "anomaly": anom.to_dict(top_n=20),
        "clean_report": clean_rep_dict,
        "notes": notes_export,
    }
    json_bytes = to_json_bytes(json_payload)

    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.download_button(
            REPORT_CSV_LABEL, data=csv_bytes, file_name="power_market_clean_series.csv", mime="text/csv"
        )
    with d2:
        st.download_button(
            REPORT_XLSX_LABEL,
            data=xlsx_bytes,
            file_name="power_market_analysis.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    with d3:
        st.download_button(
            REPORT_HTML_LABEL, data=html_bytes, file_name="power_market_report.html", mime="text/html"
        )
    with d4:
        st.download_button(
            REPORT_JSON_LABEL, data=json_bytes, file_name="power_market_summary.json", mime="application/json"
        )

    st.subheader("方法公式与边界说明")
    st.markdown(
        r"""
1. **算术均价 vs 电量加权价**：算术均价 $\bar{P} = \frac{1}{N}\sum_{t \in \text{有效}} P_t$ 对所有时点等权；
   电量加权均价 $P^{w}_{Q} = \frac{\sum_t Q_t P_t \Delta t}{\sum_t Q_t \Delta t}$ 仅在 $Q_t, P_t$ 同时非缺失的有效配对上计算（$Q$ 可为负荷或某电源出力）。
2. **捕获电价与捕获率**：新能源捕获率 $CR = P^{\text{capture}} / \bar{P}$。光伏午间出力最大而现货价格往往最低，因此光伏捕获率通常显著低于 100%（“鸭子曲线”自我蚕食效应）；风电出力更平坦，捕获率更接近 100%。
3. **峰谷价差**：日内峰谷价差定义为当日有效电价的 $\max(P) - \min(P)$（不依赖固定时段设定），日均峰谷价差为逐日价差均值；另有晚峰窗口均价减午谷窗口均价反映设定峰谷时段价差。
4. **净负荷与 Merit-order**：净负荷 $NL = L - PV - W$，表示必须由内燃机/水电等可调机组承担的剩余负荷；按净负荷分箱后的电价均值曲线呈“左低右翘”。
5. **OLS 共线与稳健性**：净负荷是 $L, PV, W$ 的精确线性组合，与三者同时入模会产生完全共线（秩亏）；本工具用 SVD 奇异值秩判定自动剔除完全共线列并披露。OLS 结果是统计关联而非因果，且未做 Newey–West HAC 自相关/异方差修正，现货电价自相关较强，$t$ 值绝对值可能偏乐观。
6. **异常检测与回放**：日特征先做中位数/MAD 稳健 Z 标准化，多特征按 RMS 合成得分；`neg_price_share` 这类多数天为 0 的特征 MAD=0，自动回退普通标准差并如实记录 `std_fallback`。回放基线按**同一时刻**聚合历史正常交易日分位数，避免把正常峰谷形态误判为异常。
7. **时间聚合边界**：`monthly_summary` 按整数月份 1–12 合并（跨年数据同月合并），年内 12 个月仅当数据覆盖对应自然月时出现；`heatmap_matrix` 按自然日 × 小时（0–23）透视，跨多月/跨年时行数等于自然日数。
        """
    )
    st.caption(
        "开源与合规说明：内置数据全部为电力市场机理合成演示数据（非任何省份真实出清数据，不含任何第三方私有数据或个人数据）；"
        "Dockerfile 已提供但未在本机实机构建镜像验证；如需真实行情分析请通过左侧上传自有合法来源 CSV。"
    )


with tab6:
    st.subheader("计量稳健与因果回测（计量经济学深化深化）")
    st.caption(
        f"当前数据口径：{badge}｜全部指标由 `power_market.econometrics_netload` 纯函数实时计算，与核心基准分离。"
    )
    enable_r2 = st.checkbox(
        "深化页 启用计量稳健与因果回测计算",
        value=False,
        key="r2_tab6_enable",
        help="默认关闭以保持首屏零额外计算；开启后实时运行 HAC、分段 merit-order、MAD 异常诊断与因果储能回测。",
    )
    if not enable_r2:
        st.info(
            "当前为收起预览状态（避免首屏额外计算）。勾选上方复选框后展示完整计量与因果回测指标、图表及导出。"
        )
    else:
        c_p1, c_p2, c_p3, c_p4 = st.columns(4)
        with c_p1:
            r2_lag = st.selectbox("深化页 HAC 最大滞后阶数 L（小时）", options=[6, 12, 24, 48], index=2)
        with c_p2:
            r2_win = st.slider(
                "深化页 因果滚动异常窗口（天）", min_value=3.0, max_value=30.0, value=14.0, step=1.0
            )
        with c_p3:
            r2_lb = st.slider("深化页 储能因果回看交易日数", min_value=3, max_value=60, value=14, step=1)
        with c_p4:
            r2_deg = st.selectbox(
                "深化页 放电退化成本（元/MWh 放电量）", options=[0.0, 20.0, 40.0, 60.0], index=0
            )

        hac_res = _cached_r2_hac(df, int(r2_lag))
        mc_res = _cached_r2_mc_canonical()
        merit_res = _cached_r2_merit(df)
        anom_pack = _cached_r2_anomaly_pair(df, float(r2_win))
        storage_res = _cached_r2_storage(df, int(r2_lb), float(r2_deg))
        mad_res = anom_pack["mad"]
        neg_res = anom_pack["neg"]

        hs, ms, mr, ss = hac_res["summary"], merit_res["summary"], mad_res["summary"], storage_res["summary"]
        if not ms.get("is_net_load_exact", True):
            st.caption(
                "注意：上传数据缺少独立新能源出力列，净负荷项按总负荷代理（非精确净负荷 NL=L−PV−W），请勿当作真实净负荷解读。"
            )

        m_r1 = st.columns(4)
        m_r1[0].metric("深化页 HAC 残差 AR(1) 自相关系数", f"{hs['resid_ar1_corr']:.4f}")
        ft = hac_res["feature_table"]
        pv_row = ft.loc[ft["feature"] == "pv"]
        ref_row = pv_row.iloc[0] if not pv_row.empty else ft.iloc[1]
        m_r1[1].metric(
            f"深化页 HAC 参考项 SE 放大倍数（{ref_row['feature']}）", f"{ref_row['se_inflation_ratio']:.2f}×"
        )
        m_r1[2].metric("深化页 经典 OLS 伪阳性率（MC）", f"{mc_res['ols_mean_rejection_rate'] * 100:.2f}%")
        m_r1[3].metric("深化页 HAC 伪阳性率（MC）", f"{mc_res['hac_mean_rejection_rate'] * 100:.2f}%")

        m_r2 = st.columns(4)
        m_r2[0].metric("深化页 分段供给样本外 RMSE 降幅", f"{ms['test_rmse_reduction_pct']:.2f}%")
        m_r2[1].metric(
            "深化页 滚动 z 与 MAD 检出点数对比", f"{mr['n_old_causal_flag']} vs {mr['n_mad_flag']}"
        )
        m_r2[2].metric("深化页 因果储能净收益（元）", f"{ss['causal_total_net_yuan']:,.2f}")
        m_r2[3].metric("深化页 储能净收益捕获率", f"{ss['capture_ratio_net_pct']:.2f}%")

        st.caption(
            f"伪阳性 MC 固定为与 README 基准一致的 n_rep={mc_res['n_rep']}、seed=2026、AR(1) ρ={mc_res['ar1_rho']:.2f}（故默认直接复现 README 数字）；"
            f"Newey–West Bartlett 滞后 L={hs['max_lag']} 为小样本修正开关={hs['small_sample_correction']}。"
        )

        fig_r2_1, fig_r2_2 = st.columns(2)
        with fig_r2_1:
            st.plotly_chart(ui_charts.r2_hac_se_inflation_chart(ft), width="stretch")
        with fig_r2_2:
            st.plotly_chart(
                ui_charts.r2_merit_order_hinge_chart(merit_res["binned_curve"], merit_res["curve"], ms),
                width="stretch",
            )
        fig_r2_3, fig_r2_4 = st.columns(2)
        with fig_r2_3:
            st.plotly_chart(
                ui_charts.r2_causal_anomaly_chart(anom_pack["z"]["table"], anom_pack["z"]["summary"]),
                width="stretch",
            )
        with fig_r2_4:
            st.plotly_chart(ui_charts.r2_storage_cum_profit_chart(storage_res["daily"]), width="stretch")
        st.plotly_chart(ui_charts.r2_october_negative_capture_chart(mr), width="stretch")

        st.markdown("**HAC 系数与标准误明细（内存计算，不落盘）**")
        st.dataframe(ft, hide_index=True, width="stretch")

        summary_rows = pd.DataFrame(
            [
                {"指标": "残差AR1", "数值": hs["resid_ar1_corr"]},
                {"指标": "OLS伪阳性率", "数值": mc_res["ols_mean_rejection_rate"]},
                {"指标": "HAC伪阳性率", "数值": mc_res["hac_mean_rejection_rate"]},
                {"指标": "分段测试RMSE降幅pct", "数值": ms["test_rmse_reduction_pct"]},
                {"指标": "因果储能净收益元", "数值": ss["causal_total_net_yuan"]},
                {"指标": "Oracle净收益元", "数值": ss["oracle_total_net_yuan"]},
            ]
        )
        csv_b = summary_rows.to_csv(index=False).encode("utf-8-sig")
        xlsx_b = build_econometrics_excel_bytes(
            ft, merit_res["binned_curve"], neg_res["bins"], storage_res["daily"], summary_rows
        )
        md_txt = build_econometrics_markdown_report(
            hac_res, mc_res, merit_res, neg_res, storage_res, badge, mad_res=mad_res
        )
        d_r2a, d_r2b, d_r2c = st.columns(3)
        with d_r2a:
            st.download_button(
                "下载深化页汇总 CSV", data=csv_b, file_name="econometrics_summary.csv", mime="text/csv"
            )
        with d_r2b:
            st.download_button(
                "下载深化页多表 Excel",
                data=xlsx_b,
                file_name="econometrics_econometrics.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        with d_r2c:
            st.download_button(
                "下载深化页 Markdown 报告",
                data=md_txt.encode("utf-8"),
                file_name="econometrics_report.md",
                mime="text/markdown",
            )

with tab7:
    st.subheader("中长期—日前—实时三段式购电结算与损益分解")
    st.caption(
        f"当前数据口径：{badge}｜核心计算由 `power_market.settlement` 纯函数完成。"
        "若数据含 da_price 与 rt_price 两列则优先用外部日前/实时价；否则把 price 列作日前价并叠加明示参数化实时价差（演示假设）。"
    )
    enable_s7 = st.checkbox(
        "三段结算页 启用三段式结算计算",
        value=False,
        key="r3_tab7_enable",
        help="默认关闭以保持首屏零额外计算与原有指标卡数量不变；勾选后实时计算全年三段账单、月度汇总与导出。",
    )
    if not enable_s7:
        st.info(
            "当前为收起预览状态。勾选上方复选框后展示三段电费构成、损益分解、月度结算表及 CSV/Excel/Markdown 导出。"
        )
    else:
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            s7_ml_ratio = st.slider(
                "三段结算页 中长期覆盖率 ml_ratio",
                min_value=0.0,
                max_value=1.2,
                value=0.75,
                step=0.05,
                key="s7_ml_ratio",
            )
            s7_ml_price = st.slider(
                "三段结算页 中长期合约价 P_ML（元/MWh）",
                min_value=150.0,
                max_value=600.0,
                value=350.0,
                step=5.0,
                key="s7_ml_price",
            )
        with p2:
            s7_alpha = st.slider(
                "三段结算页 日前申报调整权重 α",
                min_value=0.0,
                max_value=1.0,
                value=1.0,
                step=0.1,
                key="s7_alpha",
            )
            s7_scale = st.number_input(
                "三段结算页 负荷规模折算系数",
                min_value=0.0005,
                max_value=2.0,
                value=0.01,
                step=0.005,
                format="%.4f",
                key="s7_load_scale",
            )
        with p3:
            s7_rt_mean = st.slider(
                "三段结算页 实时价差均值假设（元/MWh）",
                min_value=-50.0,
                max_value=80.0,
                value=10.0,
                step=5.0,
                key="s7_rt_mean",
            )
        with p4:
            s7_rt_std = st.slider(
                "三段结算页 实时价差波动标准差（元/MWh）",
                min_value=0.0,
                max_value=200.0,
                value=40.0,
                step=5.0,
                key="s7_rt_std",
            )

        interval_min_eff = int(round(float(interval_hours) * 60.0))
        try:
            settled_df, summary_s, monthly_s, meta_s = _cached_s7_settlement(
                df,
                interval_min_eff,
                float(s7_ml_ratio),
                float(s7_ml_price),
                float(s7_alpha),
                float(s7_scale),
                float(s7_rt_mean),
                float(s7_rt_std),
            )
        except ValueError as exc:
            st.error(f"当前输入无法完成三段结算：{exc}")
            st.stop()

        st.caption(
            f"价格来源说明：{meta_s['price_source_note']}；负荷规模系数 {meta_s['load_scale']:g}（只线性缩放总电量与总金额，不影响均价与百分比指标）。"
        )
        mr1 = st.columns(4)
        mr1[0].metric("三段结算页 组合总购电成本（万元）", f"{summary_s['cost_total_yuan'] / 1e4:,.2f}")
        mr1[1].metric("三段结算页 纯实时基准成本（万元）", f"{summary_s['cost_rt_only_yuan'] / 1e4:,.2f}")
        mr1[2].metric("三段结算页 相对纯实时节省率", f"{summary_s['saving_vs_rt_pct']:+.2f}%")
        mr1[3].metric(
            "三段结算页 中长期临界合约价（元/MWh）", f"{summary_s['ml_breakeven_price_yuan_per_mwh']:.2f}"
        )

        mr2 = st.columns(4)
        mr2[0].metric("三段结算页 组合购电均价（元/MWh）", f"{summary_s['avg_cost_total_yuan_per_mwh']:.2f}")
        mr2[1].metric("三段结算页 中长期锁价节省（万元）", f"{summary_s['ml_saving_yuan'] / 1e4:,.2f}")
        mr2[2].metric("三段结算页 日前时点节省（万元）", f"{summary_s['da_saving_yuan'] / 1e4:,.2f}")
        mr2[3].metric("三段结算页 实时绝对偏差占比", f"{summary_s['abs_rt_deviation_ratio'] * 100:.2f}%")

        fc1, fc2 = st.columns(2)
        with fc1:
            st.plotly_chart(ui_charts.s7_settlement_cost_bar_chart(summary_s), width="stretch")
        with fc2:
            st.plotly_chart(ui_charts.s7_settlement_saving_bar_chart(summary_s), width="stretch")

        st.plotly_chart(
            ui_charts.s7_settlement_price_curve_chart(
                settled_df.head(min(24 * 7, len(settled_df))),
                float(s7_ml_price),
                float(summary_s["ml_breakeven_price_yuan_per_mwh"]),
            ),
            width="stretch",
        )

        st.caption(
            f"逐时恒等式核验：三段电费分项最大残差 {summary_s['cost_segment_max_abs_resid_yuan']:.2e} 元；"
            f"节省分解最大残差 {summary_s['saving_decomp_max_abs_resid_yuan']:.2e} 元；"
            f"若合约价设为临界价，中长期节省理论残差 {summary_s['ml_saving_if_p_ml_at_breakeven_yuan']:.2e} 元。"
        )

        st.markdown("**月度三段结算汇总表**")
        st.dataframe(monthly_s, hide_index=True, width="stretch")

        csv_s7 = settled_df.to_csv(index=False).encode("utf-8-sig")
        xlsx_s7 = build_settlement_excel_bytes(
            settled_df,
            summary_s,
            monthly_s,
            meta_s,
            SettlementConfig(
                ml_ratio=float(s7_ml_ratio),
                ml_price_yuan_per_mwh=float(s7_ml_price),
                da_participation=float(s7_alpha),
                load_scale=float(s7_scale),
                rt_mean_spread_yuan_per_mwh=float(s7_rt_mean),
                rt_spread_std_yuan_per_mwh=float(s7_rt_std),
            ),
        )
        md_s7 = build_settlement_markdown_report(summary_s, monthly_s, meta_s, badge)
        d_s7a, d_s7b, d_s7c = st.columns(3)
        with d_s7a:
            st.download_button(
                "三段结算页 下载逐时结算 CSV",
                data=csv_s7,
                file_name="three_stage_settlement_hourly.csv",
                mime="text/csv",
                key="s7_dl_csv",
            )
        with d_s7b:
            st.download_button(
                "三段结算页 下载多表 Excel",
                data=xlsx_s7,
                file_name="three_stage_settlement.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="s7_dl_xlsx",
            )
        with d_s7c:
            st.download_button(
                "三段结算页 下载 Markdown 报告",
                data=md_s7.encode("utf-8"),
                file_name="three_stage_settlement_report.md",
                mime="text/markdown",
                key="s7_dl_md",
            )
