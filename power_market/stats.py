"""现货电价分布、峰谷价差、加权均价、捕获电价、鸭子曲线与 Merit-order 曲线统计。"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from power_market.config import SEASON_ORDER, windows_overlap
from power_market.correlation import spearman_corr
from power_market.features import ensure_time_columns, resolve_interval_hours

DEFAULT_EVENING_WINDOW: tuple[int, int] = (18, 21)
DEFAULT_MIDDAY_WINDOW: tuple[int, int] = (10, 15)
DEFAULT_MERIT_ORDER_BINS: int = 20
DEFAULT_MIN_BIN_SAMPLES: int = 3


def _validate_windows(evening_window: tuple[int, int], midday_window: tuple[int, int]) -> None:
    """校验早晚峰谷窗口合法且不重叠。"""
    for name, (s, e) in (("晚高峰", evening_window), ("午间低谷", midday_window)):
        if not (0 <= int(s) < int(e) <= 24):
            raise ValueError(f"{name}窗口必须满足 0 <= 起始 < 结束 <= 24，收到 ({s}, {e})")
    if windows_overlap(evening_window, midday_window):
        raise ValueError(f"晚高峰窗口 {evening_window} 与午间低谷窗口 {midday_window} 不能重叠")


def weighted_average(values: pd.Series, weights: pd.Series) -> float:
    """成对非缺失口径的加权算术平均：`sum(v_i * w_i) / sum(w_i)`。

    关键口径：分子与分母严格使用同一个“v 与 w 同时非 NaN”的样本掩码，
    避免电价缺失时把对应电量计入分母却不计入分子的对账错误。
    若有效权重和为 0 或无有效配对，返回 `float('nan')`。
    """
    v = pd.to_numeric(values, errors="coerce")
    w = pd.to_numeric(weights, errors="coerce")
    mask = v.notna() & w.notna()
    if not bool(mask.any()):
        return float("nan")
    v_m = v.loc[mask].to_numpy(dtype=float)
    w_m = w.loc[mask].to_numpy(dtype=float)
    denom = float(np.sum(w_m))
    if denom == 0.0 or not math.isfinite(denom):
        return float("nan")
    return float(np.sum(v_m * w_m) / denom)


def _window_mean(df: pd.DataFrame, start_hour: int, end_hour: int) -> float:
    """计算小时半开区间 [start_hour, end_hour) 内非缺失电价的算术均值。"""
    sub = df.loc[(df["hour"] >= start_hour) & (df["hour"] < end_hour), "price"].dropna()
    return float(sub.mean()) if len(sub) > 0 else float("nan")


def daily_price_summary(
    df: pd.DataFrame,
    evening_window: tuple[int, int] = DEFAULT_EVENING_WINDOW,
    midday_window: tuple[int, int] = DEFAULT_MIDDAY_WINDOW,
) -> pd.DataFrame:
    """按自然日聚合价格、负荷与窗口均价统计（含非缺失计数，全向量化实现）。

    返回按 `date` 升序的 DataFrame；某日价格全缺失时均值/价差为 NaN、计数为 0，
    绝不把缺失日电价当成 0。
    """
    _validate_windows(evening_window, midday_window)
    f = ensure_time_columns(df)
    if "price" not in f.columns:
        raise ValueError("输入数据必须包含 price 列")

    f["_p_notna"] = f["price"].notna().astype(int)
    f["_p_neg"] = ((f["price"] < 0) & f["price"].notna()).astype(int)

    ev_mask = (f["hour"] >= evening_window[0]) & (f["hour"] < evening_window[1])
    md_mask = (f["hour"] >= midday_window[0]) & (f["hour"] < midday_window[1])
    f["_ev_p"] = f["price"].where(ev_mask)
    f["_md_p"] = f["price"].where(md_mask)

    agg_map: dict[str, tuple[str, str]] = {
        "n_points": ("timestamp", "size"),
        "n_valid_price": ("_p_notna", "sum"),
        "price_mean": ("price", "mean"),
        "price_median": ("price", "median"),
        "price_min": ("price", "min"),
        "price_max": ("price", "max"),
        "neg_price_count": ("_p_neg", "sum"),
        "evening_price_mean": ("_ev_p", "mean"),
        "midday_price_mean": ("_md_p", "mean"),
    }
    agg_map["price_std"] = ("price", lambda s: s.std(ddof=1))
    if "load" in f.columns:
        agg_map["load_mean"] = ("load", "mean")
        agg_map["load_max"] = ("load", "max")
    if "pv" in f.columns:
        agg_map["pv_mean"] = ("pv", "mean")
    if "wind" in f.columns:
        agg_map["wind_mean"] = ("wind", "mean")

    out = f.groupby("date", sort=True).agg(**agg_map).reset_index()
    out["daily_spread"] = out["price_max"] - out["price_min"]
    out["evening_minus_midday_spread"] = out["evening_price_mean"] - out["midday_price_mean"]
    out["neg_price_share"] = np.where(
        out["n_valid_price"] > 0,
        out["neg_price_count"] / out["n_valid_price"].astype(float),
        np.nan,
    )
    cols_order = [
        "date",
        "n_points",
        "n_valid_price",
        "price_mean",
        "price_median",
        "price_min",
        "price_max",
        "price_std",
        "daily_spread",
        "evening_price_mean",
        "midday_price_mean",
        "evening_minus_midday_spread",
        "neg_price_count",
        "neg_price_share",
    ]
    extra_cols = [c for c in ("load_mean", "load_max", "pv_mean", "wind_mean") if c in out.columns]
    return out[cols_order + extra_cols]


def overview_kpis(
    df: pd.DataFrame,
    interval_minutes: float | None = None,
    evening_window: tuple[int, int] = DEFAULT_EVENING_WINDOW,
    midday_window: tuple[int, int] = DEFAULT_MIDDAY_WINDOW,
) -> dict:
    """计算看板核心 KPI 与价差/电量指标（纯 Python 标量字典）。

    核心公式（均可手算对账）：
    - 算术均价：`P_mean = sum(p_i) / n_valid`；
    - 负荷加权均价：`P_L = sum(p_i * L_i) / sum(L_i)`（i 遍历 p_i 与 L_i 同时非缺失的样本）；
    - 晚峰−午谷价差：`P_eve - P_mid`（窗口默认 [18,21) 与 [10,15)，可调且不重叠）；
    - 日均日内峰谷价差：逐日 `max(p) - min(p)` 后对所有有效日取算术平均；
    - 负电价时长占比：`count(p_i < 0) / n_valid`（分母为有效电价点数，不含 NaN）。
    """
    _validate_windows(evening_window, midday_window)
    f = ensure_time_columns(df)
    if "price" not in f.columns:
        raise ValueError("输入数据必须包含 price 列")
    dt_h = resolve_interval_hours(f, interval_minutes)

    p = f["price"].dropna().astype(float)
    n_valid = int(len(p))
    mean_price = float(p.mean()) if n_valid > 0 else float("nan")
    std_price = float(p.std(ddof=1)) if n_valid >= 2 else float("nan")
    p10 = float(p.quantile(0.10)) if n_valid > 0 else float("nan")
    p90 = float(p.quantile(0.90)) if n_valid > 0 else float("nan")
    neg_cnt = int((p < 0).sum())

    eve_mean = _window_mean(f, evening_window[0], evening_window[1])
    mid_mean = _window_mean(f, midday_window[0], midday_window[1])
    l_w_price = weighted_average(f["price"], f["load"])

    dsum = daily_price_summary(f, evening_window, midday_window)
    valid_days = dsum.loc[dsum["n_valid_price"] > 0, "daily_spread"].dropna()

    out: dict[str, float | int] = {
        "n_rows": int(len(f)),
        "n_valid_price": n_valid,
        "valid_price_share": float(n_valid / len(f)) if len(f) > 0 else 0.0,
        "mean_price": mean_price,
        "median_price": float(p.median()) if n_valid > 0 else float("nan"),
        "std_price": std_price,
        "min_price": float(p.min()) if n_valid > 0 else float("nan"),
        "max_price": float(p.max()) if n_valid > 0 else float("nan"),
        "p10_price": p10,
        "p90_price": p90,
        "p10_p90_spread": float(p90 - p10) if n_valid > 0 else float("nan"),
        "neg_price_count": neg_cnt,
        "neg_price_share": float(neg_cnt / n_valid) if n_valid > 0 else float("nan"),
        "neg_price_hours": float(neg_cnt * dt_h),
        "load_weighted_price": l_w_price,
        "load_weighted_minus_arithmetic": (
            float(l_w_price - mean_price)
            if math.isfinite(l_w_price) and math.isfinite(mean_price)
            else float("nan")
        ),
        "evening_start_hour": int(evening_window[0]),
        "evening_end_hour": int(evening_window[1]),
        "midday_start_hour": int(midday_window[0]),
        "midday_end_hour": int(midday_window[1]),
        "evening_mean_price": eve_mean,
        "midday_mean_price": mid_mean,
        "evening_minus_midday_spread": (
            float(eve_mean - mid_mean)
            if math.isfinite(eve_mean) and math.isfinite(mid_mean)
            else float("nan")
        ),
        "mean_daily_spread": float(valid_days.mean()) if len(valid_days) > 0 else float("nan"),
        "median_daily_spread": float(valid_days.median()) if len(valid_days) > 0 else float("nan"),
        "n_days_total": int(dsum.shape[0]),
        "n_days_valid_price": int(len(valid_days)),
        "total_load_energy_mwh": float(f["load"].dropna().sum() * dt_h)
        if "load" in f.columns
        else float("nan"),
        "mean_load_mw": float(f["load"].mean()) if f["load"].notna().any() else float("nan"),
        "peak_load_mw": float(f["load"].max()) if f["load"].notna().any() else float("nan"),
        "interval_hours_used": float(dt_h),
    }

    for src in ("pv", "wind", "net_load"):
        if src in f.columns:
            col = f[src].dropna().astype(float)
            out[f"{src}_mean_mw"] = float(col.mean()) if len(col) > 0 else float("nan")
            out[f"{src}_max_mw"] = float(col.max()) if len(col) > 0 else float("nan")
            out[f"{src}_min_mw"] = float(col.min()) if len(col) > 0 else float("nan")
    return out


def capture_metrics(
    df: pd.DataFrame,
    source_col: str,
    interval_minutes: float | None = None,
) -> dict:
    """计算某类电源出力（或负荷）的电量加权捕获电价与捕获率。

    输入需包含 `timestamp`、`price` 与 `source_col` 列（未上传新能源列绝不伪造调用）。

    公式：
    - 捕获电价 `P_capture = sum(p_i * q_i) / sum(q_i)`（`p_i, q_i` 同时非缺失配对，Δt 常数约去）；
    - 捕获率 `Capture Rate = P_capture / P_arithmetic`，其中分母 `P_arithmetic`
      为全样本所有有效电价的算术均价（现货行业通用口径，衡量电源出力时序自压电价程度）；
    - 电量 `E = sum(q_i 非缺失) * Δt`（MWh），Δt 取实测相邻时间戳间隔中位数（小时）。

    仅计算数据中真实存在的 `source_col` 列；列不存在时抛出 ValueError，绝不伪造。
    """
    f = ensure_time_columns(df)
    if "price" not in f.columns:
        raise ValueError("输入数据必须包含 price 列")
    if source_col not in f.columns:
        raise ValueError(f"数据中不存在列 {source_col!r}，无法计算其捕获电价（不会虚构缺失出力列）")
    dt_h = resolve_interval_hours(f, interval_minutes)
    q = f[source_col]
    p_ar = float(f["price"].mean()) if f["price"].notna().any() else float("nan")
    cp = weighted_average(f["price"], q)
    q_valid = q.dropna().astype(float)
    q_sum_pairs = float(q[f["price"].notna() & q.notna()].sum())
    return {
        "source": source_col,
        "n_rows": int(len(f)),
        "n_valid_output_points": int(len(q_valid)),
        "n_valid_pairs": int((f["price"].notna() & q.notna()).sum()),
        "total_output_energy_mwh": float(q_valid.sum() * dt_h),
        "mean_output_mw": float(q_valid.mean()) if len(q_valid) > 0 else float("nan"),
        "max_output_mw": float(q_valid.max()) if len(q_valid) > 0 else float("nan"),
        "mean_to_max_ratio": (
            float(q_valid.mean() / q_valid.max()) if len(q_valid) > 0 and q_valid.max() > 0 else float("nan")
        ),
        "weighted_energy_mwh_pairs": float(q_sum_pairs * dt_h),
        "capture_price": cp,
        "arithmetic_mean_price": p_ar,
        "capture_rate": float(cp / p_ar)
        if math.isfinite(cp) and math.isfinite(p_ar) and p_ar != 0
        else float("nan"),
        "capture_discount": (float(cp - p_ar) if math.isfinite(cp) and math.isfinite(p_ar) else float("nan")),
        "interval_hours_used": float(dt_h),
    }


def monthly_summary(
    df: pd.DataFrame,
    interval_minutes: float | None = None,
    evening_window: tuple[int, int] = DEFAULT_EVENING_WINDOW,
    midday_window: tuple[int, int] = DEFAULT_MIDDAY_WINDOW,
) -> pd.DataFrame:
    """按自然月 1–12 月聚合均价、负电价占比、峰谷价差与光伏/风电捕获率（跨年数据合并到同月）。"""
    _validate_windows(evening_window, midday_window)
    f = ensure_time_columns(df)
    if "price" not in f.columns:
        raise ValueError("输入数据必须包含 price 列")

    rows: list[dict] = []
    for month, sub in f.groupby("month", sort=True):
        k = overview_kpis(sub, interval_minutes, evening_window, midday_window)
        row = {
            "month": int(month),
            "month_label": f"{int(month)}月",
            "n_points": k["n_rows"],
            "n_valid_price": k["n_valid_price"],
            "mean_price": k["mean_price"],
            "median_price": k["median_price"],
            "neg_price_share": k["neg_price_share"],
            "load_weighted_price": k["load_weighted_price"],
            "mean_daily_spread": k["mean_daily_spread"],
            "evening_minus_midday_spread": k["evening_minus_midday_spread"],
        }
        for src in ("pv", "wind"):
            if src in sub.columns:
                cap = capture_metrics(sub, src, interval_minutes)
                row[f"{src}_capture_price"] = cap["capture_price"]
                row[f"{src}_capture_rate"] = cap["capture_rate"]
        rows.append(row)
    return pd.DataFrame(rows)


def season_summary(
    df: pd.DataFrame,
    evening_window: tuple[int, int] = DEFAULT_EVENING_WINDOW,
    midday_window: tuple[int, int] = DEFAULT_MIDDAY_WINDOW,
) -> pd.DataFrame:
    """按春/夏/秋/冬四季汇总电价均值、负电价占比、晚峰−午谷价差与日均峰谷价差。"""
    f = ensure_time_columns(df)
    rows: list[dict] = []
    for season in SEASON_ORDER:
        sub = f.loc[f["season"] == season]
        if len(sub) == 0:
            continue
        k = overview_kpis(sub, None, evening_window, midday_window)
        rows.append(
            {
                "season": season,
                "n_points": k["n_rows"],
                "mean_price": k["mean_price"],
                "median_price": k["median_price"],
                "neg_price_share": k["neg_price_share"],
                "mean_daily_spread": k["mean_daily_spread"],
                "evening_mean_price": k["evening_mean_price"],
                "midday_mean_price": k["midday_mean_price"],
                "evening_minus_midday_spread": k["evening_minus_midday_spread"],
            }
        )
    return pd.DataFrame(rows)


def diurnal_profile(df: pd.DataFrame, group_col: str | None = None) -> pd.DataFrame:
    """按日内时刻（minute_of_day，兼容 15/30/60 分钟）统计均价、P10/P90 与负荷/新能源均值曲线。

    若给定 `group_col`（如 `"season"` 或 `"is_weekend"`），返回各分组各自的典型日曲线。
    """
    f = ensure_time_columns(df)
    if "price" not in f.columns:
        raise ValueError("输入数据必须包含 price 列")
    if group_col is not None and group_col not in f.columns:
        raise ValueError(f"分组列 {group_col!r} 不存在")

    keys = [group_col, "minute_of_day"] if group_col else ["minute_of_day"]
    agg: dict[str, tuple[str, str]] = {
        "n_points": ("price", "size"),
        "price_mean": ("price", "mean"),
        "price_median": ("price", "median"),
        "price_p10": ("price", lambda s: s.quantile(0.10)),
        "price_p90": ("price", lambda s: s.quantile(0.90)),
        "load_mean": ("load", "mean"),
    }
    for c in ("pv", "wind", "net_load"):
        if c in f.columns:
            agg[f"{c}_mean"] = (c, "mean")

    prof = f.groupby(keys, sort=True, observed=True).agg(**agg).reset_index()
    prof["hour_frac"] = prof["minute_of_day"].astype(float) / 60.0
    prof["hour"] = (prof["minute_of_day"] // 60).astype(int)
    prof["time_label"] = [f"{int(m) // 60:02d}:{int(m) % 60:02d}" for m in prof["minute_of_day"].tolist()]
    front = ([group_col] if group_col else []) + [
        "minute_of_day",
        "time_label",
        "hour",
        "hour_frac",
        "n_points",
    ]
    rest = [c for c in prof.columns if c not in front]
    return prof[front + rest]


def heatmap_matrix(df: pd.DataFrame, value_col: str = "price") -> pd.DataFrame:
    """生成日期 × 小时（0–23 时）的均值矩阵，用于鸭子曲线/价格热力图。

    15/30 分钟数据先按小时取算术平均聚合到 24 个小时列；缺失小时列保留 NaN 不补零。
    """
    f = ensure_time_columns(df)
    if value_col not in f.columns:
        raise ValueError(f"热力图数值列 {value_col!r} 不存在")
    mat = f.pivot_table(index="date", columns="hour", values=value_col, aggfunc="mean")
    mat = mat.reindex(columns=list(range(24)))
    mat.index.name = "date"
    mat.columns.name = "hour"
    return mat.sort_index()


def price_duration_curve(df: pd.DataFrame) -> pd.DataFrame:
    """生成电价持续曲线（价格降序排列与超过该价格的时长占比 exceedance_pct）。

    定义：排序后第 r 个值（r 从 1 开始）对应的超越概率为 `r / n_valid * 100 (%)`，
    含义为“全年（或样本期）有多大比例的时段电价不低于该值”，与电力行业持续曲线惯例一致。
    """
    if "price" not in df.columns:
        raise ValueError("输入数据必须包含 price 列")
    p = df["price"].dropna().to_numpy(dtype=float)
    p_sorted = np.sort(p)[::-1]
    n = len(p_sorted)
    rank = np.arange(1, n + 1, dtype=float)
    return pd.DataFrame(
        {
            "rank": rank.astype(int),
            "exceedance_pct": rank / n * 100.0 if n > 0 else np.array([], dtype=float),
            "price": p_sorted,
        }
    )


def top_spread_days(
    df: pd.DataFrame,
    top_n: int = 10,
    evening_window: tuple[int, int] = DEFAULT_EVENING_WINDOW,
    midday_window: tuple[int, int] = DEFAULT_MIDDAY_WINDOW,
) -> pd.DataFrame:
    """按日内峰谷价差（当日有效电价 max − min）降序返回前 top_n 天及其发生时刻。"""
    f = ensure_time_columns(df)
    if top_n < 1:
        raise ValueError("top_n 必须为正整数")
    dsum = daily_price_summary(f, evening_window, midday_window)
    dsum = dsum.loc[dsum["n_valid_price"] > 0].copy()

    min_times: list[str] = []
    max_times: list[str] = []
    for _, row in dsum.iterrows():
        day_rows = f.loc[(f["date"] == row["date"]) & f["price"].notna()]
        r_min = day_rows.loc[day_rows["price"].idxmin()]
        r_max = day_rows.loc[day_rows["price"].idxmax()]
        min_times.append(str(r_min["time_label"]))
        max_times.append(str(r_max["time_label"]))
    dsum["min_time"] = min_times
    dsum["max_time"] = max_times
    out = dsum.sort_values(["daily_spread", "date"], ascending=[False, True], kind="mergesort").head(top_n)
    cols = [
        "date",
        "price_min",
        "min_time",
        "price_max",
        "max_time",
        "daily_spread",
        "price_mean",
        "neg_price_count",
        "evening_minus_midday_spread",
    ]
    out = out[cols].reset_index(drop=True)
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    return out


def select_representative_week(df: pd.DataFrame) -> dict:
    """按透明确定性规则选取一个代表性周一至周日自然周（7 个自然日均有数据）。

    规则（优先级从高到低）：
    1. 若含非全空 `pv` 列，在全部 7 天自然日均有记录的完整自然周（周一 00:00 起至下周一 00:00 左闭右开）
       中选取“周内日均光伏出力均值”最高的一周；并列时取日期最早者（禁止人为挑图）；
    2. 若无 `pv` 或全空，改选“周内日均负荷均值”最高的完整自然周；
    3. 若全样本不足任何完整 7 天自然周，退化为首个自然日起、最长 7 个自然日的实际覆盖区间。

    返回 dict：`start`（pd.Timestamp）、`end_exclusive`（pd.Timestamp 右开边界）、`label`（闭区间日期字符串）、
    `rule`（中文选取规则说明）、`kind`（``pv`` / ``load`` / ``fallback_first_days``）。
    """
    f = ensure_time_columns(df)
    all_dates = pd.DatetimeIndex(sorted(pd.to_datetime(f["date"]).unique()))
    date_set = set(all_dates)
    daily = f.groupby("date", observed=True).agg(
        pv_mean=("pv", "mean") if "pv" in f.columns else ("price", "size"),
        load_mean=("load", "mean") if "load" in f.columns else ("price", "size"),
    )
    has_pv = "pv" in f.columns and f["pv"].notna().any()
    metric_col = "pv_mean" if has_pv else "load_mean"
    rule = (
        "样本内日均光伏出力均值最高的完整 7 天自然周（周一至周日均有数据，并列取最早周）"
        if has_pv
        else "样本内日均负荷均值最高的完整 7 天自然周（周一至周日均有数据，并列取最早周）"
    )
    best_start: pd.Timestamp | None = None
    best_score: float = -float("inf")
    for d in all_dates:
        d = pd.Timestamp(d).normalize()
        if d.day_of_week != 0:
            continue
        week_days = [d + pd.Timedelta(days=k) for k in range(7)]
        if not all(wd in date_set for wd in week_days):
            continue
        vals = daily.loc[week_days, metric_col].dropna()
        if len(vals) == 0:
            continue
        score = float(vals.mean())
        if score > best_score + 1e-12:
            best_score = score
            best_start = d

    if best_start is not None:
        start_ts = best_start
        end_excl = best_start + pd.Timedelta(days=7)
        last_day = best_start + pd.Timedelta(days=6)
        kind = "pv" if has_pv else "load"
        short_rule = "日均光伏出力最高完整周" if has_pv else "日均负荷最高完整周"
    else:
        start_ts = pd.Timestamp(all_dates[0]).normalize()
        end_excl = min(
            start_ts + pd.Timedelta(days=7),
            pd.Timestamp(f["timestamp"].max()).normalize() + pd.Timedelta(days=1),
        )
        last_day = end_excl - pd.Timedelta(days=1)
        rule = "样本不足完整 7 天自然周，取首个自然日起最长 7 天的覆盖区间"
        kind = "fallback_first_days"
        short_rule = "首日覆盖区间"

    return {
        "start": start_ts,
        "end_exclusive": end_excl,
        "label": f"{start_ts.strftime('%Y-%m-%d')} 至 {last_day.strftime('%Y-%m-%d')}",
        "rule": rule,
        "kind": kind,
        "short_rule": short_rule,
    }


def merit_order_curve(
    df: pd.DataFrame,
    n_bins: int = DEFAULT_MERIT_ORDER_BINS,
    min_samples_per_bin: int = DEFAULT_MIN_BIN_SAMPLES,
) -> tuple[pd.DataFrame, dict]:
    """按净负荷等宽分箱拟合经验 Merit-order（供给堆栈）价格曲线。

    横轴为净负荷 `net_load`（MW 换算为 GW = MW/1000），纵轴为该净负荷区间内现货电价的
    均值及 P10–P90 区间带。只使用数据中实际计算的 `net_load`（存在至少一个新能源列时才有），
    若没有 `net_load` 则抛出 ValueError，绝不拿总负荷冒充净负荷。
    """
    f = ensure_time_columns(df)
    if "net_load" not in f.columns:
        raise ValueError(
            "数据中没有净负荷列 net_load（需要至少上传光伏或风电出力列之一），无法绘制 Merit-order 曲线"
        )
    if int(n_bins) != n_bins or n_bins < 2:
        raise ValueError("n_bins 必须为不小于 2 的整数")
    if int(min_samples_per_bin) != min_samples_per_bin or min_samples_per_bin < 1:
        raise ValueError("min_samples_per_bin 必须为正整数")
    n_bins = int(n_bins)
    min_samples_per_bin = int(min_samples_per_bin)

    valid = f[["net_load", "price"]].dropna()
    n_used = int(len(valid))
    if n_used < n_bins:
        raise ValueError(f"有效净负荷-电价配对样本数 ({n_used}) 少于分箱数 ({n_bins})，请减少分箱数")
    nl = valid["net_load"].to_numpy(dtype=float)
    p = valid["price"].to_numpy(dtype=float)
    lo, hi = float(np.min(nl)), float(np.max(nl))
    if hi - lo <= 1e-12:
        raise ValueError("净负荷全样本为常数（极差为 0），无法拟合 Merit-order 曲线")

    edges = np.linspace(lo, hi, n_bins + 1)
    bin_idx = np.digitize(nl, edges[1:-1], right=False)
    df_b = pd.DataFrame({"bin_index": bin_idx, "net_load": nl, "price": p})

    rows: list[dict] = []
    for b, sub in df_b.groupby("bin_index", sort=True):
        if len(sub) < min_samples_per_bin:
            continue
        q = sub["price"].quantile([0.10, 0.90]).to_dict()
        rows.append(
            {
                "bin_index": int(b),
                "count": int(len(sub)),
                "nl_mean_gw": float(sub["net_load"].mean() / 1000.0),
                "nl_min_gw": float(sub["net_load"].min() / 1000.0),
                "nl_max_gw": float(sub["net_load"].max() / 1000.0),
                "price_mean": float(sub["price"].mean()),
                "price_p10": float(q[0.10]),
                "price_p90": float(q[0.90]),
            }
        )
    bins_df = pd.DataFrame(rows)
    if len(bins_df) == 0:
        raise ValueError("所有分箱的样本数均低于 min_samples_per_bin，请调小最小样本数阈值")

    counts = df_b.groupby("bin_index").size()
    in_populated = df_b["bin_index"].isin(set(bins_df["bin_index"])).mean()
    spearman_val = spearman_corr(
        bins_df["nl_mean_gw"].to_numpy(dtype=float), bins_df["price_mean"].to_numpy(dtype=float)
    )
    info = {
        "n_bins_requested": n_bins,
        "n_bins_populated": int(len(bins_df)),
        "n_bins_nonempty_before_filter": int(counts.size),
        "min_samples_per_bin": min_samples_per_bin,
        "min_bin_count": int(bins_df["count"].min()),
        "max_bin_count": int(bins_df["count"].max()),
        "n_points_used": n_used,
        "point_coverage_share": float(in_populated),
        "nl_min_gw": lo / 1000.0,
        "nl_max_gw": hi / 1000.0,
        "bin_width_gw": (hi - lo) / n_bins / 1000.0,
        "spearman_bin_mean_vs_price": float(spearman_val) if pd.notna(spearman_val) else float("nan"),
    }
    return bins_df, info


def fmt_num(value: float | int | None, digits: int = 2) -> str:
    """统一数字显示格式（千分位、固定小数位；NaN/Inf/None 统一显示为 '缺失'）。

    README、界面 KPI、HTML 报告、JSON 摘要共用此函数，确保跨载体显示值逐字一致。
    """
    if value is None:
        return "缺失"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "缺失"
    if not math.isfinite(v):
        return "缺失"
    return f"{v:,.{int(digits)}f}"


def fmt_pct(value: float | int | None, digits: int = 2) -> str:
    """统一百分比显示格式：输入为 0–1 小数比例，输出形如 `'1.45%'`（NaN/None 显示 `'缺失'`）。"""
    if value is None:
        return "缺失"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "缺失"
    if not math.isfinite(v):
        return "缺失"
    return f"{v * 100.0:.{int(digits)}f}%"


def dashboard_kpi_cards(
    kpis: dict,
    capture_pv: dict | None = None,
    capture_wind: dict | None = None,
) -> list[dict]:
    """构造看板顶部固定 6 张 KPI 卡片（label / value / help 三字段纯字符串字典）。

    第 6 张卡片按数据真实可用性自适应：
    - 有光伏出力捕获结果 → 光伏电价捕获率；
    - 无光伏但有风电 → 风电电价捕获率；
    - 两者均无 → 负荷加权均价。
    所有 value 均调用 `fmt_num` / `fmt_pct` 生成，与 README 顶部 KPI 表逐字一致。
    """
    w_txt = f"晚峰 [{int(kpis['evening_start_hour'])},{int(kpis['evening_end_hour'])}) 与午谷 [{int(kpis['midday_start_hour'])},{int(kpis['midday_end_hour'])}) 窗口均价之差"
    cards = [
        {
            "key": "n_valid_price",
            "label": "有效样本点数",
            "value": f"{int(kpis['n_valid_price']):,}",
            "help": f"总记录 {int(kpis['n_rows']):,} 行，有效电价占比 {fmt_pct(kpis['valid_price_share'])}",
        },
        {
            "key": "mean_price",
            "label": "平均电价 (元/MWh)",
            "value": fmt_num(kpis["mean_price"], 2),
            "help": f"中位数 {fmt_num(kpis['median_price'])}，P10={fmt_num(kpis['p10_price'])}，P90={fmt_num(kpis['p90_price'])}",
        },
        {
            "key": "mean_daily_spread",
            "label": "日均峰谷价差 (元/MWh)",
            "value": fmt_num(kpis["mean_daily_spread"], 2),
            "help": f"逐日 max−min 均价差均值；P90−P10 稳健价差 {fmt_num(kpis['p10_p90_spread'])} 元/MWh",
        },
        {
            "key": "neg_price_share",
            "label": "负电价时长占比",
            "value": fmt_pct(kpis["neg_price_share"], 2),
            "help": f"负电价有效点数 {int(kpis['neg_price_count']):,} 个，折合约 {fmt_num(kpis['neg_price_hours'], 1)} 小时",
        },
        {
            "key": "evening_minus_midday_spread",
            "label": "晚峰−午谷价差 (元/MWh)",
            "value": fmt_num(kpis["evening_minus_midday_spread"], 2),
            "help": w_txt
            + f"；晚峰均价 {fmt_num(kpis['evening_mean_price'])}、午谷均价 {fmt_num(kpis['midday_mean_price'])}",
        },
    ]
    if capture_pv is not None and math.isfinite(float(capture_pv.get("capture_rate", float("nan")))):
        cards.append(
            {
                "key": "pv_capture_rate",
                "label": "光伏电价捕获率",
                "value": fmt_pct(capture_pv["capture_rate"], 2),
                "help": f"光伏捕获电价 {fmt_num(capture_pv['capture_price'])} 元/MWh（=Σpq/Σq），算术均价 {fmt_num(capture_pv['arithmetic_mean_price'])}",
            }
        )
    elif capture_wind is not None and math.isfinite(float(capture_wind.get("capture_rate", float("nan")))):
        cards.append(
            {
                "key": "wind_capture_rate",
                "label": "风电电价捕获率",
                "value": fmt_pct(capture_wind["capture_rate"], 2),
                "help": f"风电捕获电价 {fmt_num(capture_wind['capture_price'])} 元/MWh（=Σpq/Σq），算术均价 {fmt_num(capture_wind['arithmetic_mean_price'])}",
            }
        )
    else:
        cards.append(
            {
                "key": "load_weighted_price",
                "label": "负荷加权均价 (元/MWh)",
                "value": fmt_num(kpis["load_weighted_price"], 2),
                "help": f"较算术均价高/低 {fmt_num(kpis['load_weighted_minus_arithmetic'])} 元/MWh（正数表示高负荷时段电价偏高）",
            }
        )
    return cards
