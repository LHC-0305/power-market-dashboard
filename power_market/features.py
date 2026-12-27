"""时间特征、净负荷与步长解析等纯函数特征工程。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from power_market.config import SEASON_MAP, WEEKDAY_LABELS


def resolve_interval_hours(df: pd.DataFrame, interval_minutes: float | None = None) -> float:
    """返回单个时间步长的小时数 Δt（MW 乘 Δt = MWh）。

    若显式给定 interval_minutes 则使用之；否则用相邻时间戳差值的中位数（稳健抗个别缺测洞），
    少于 2 行时回退 1.0 小时。
    """
    if interval_minutes is not None:
        if interval_minutes <= 0:
            raise ValueError("interval_minutes 必须为正数")
        return float(interval_minutes) / 60.0
    if len(df) < 2 or "timestamp" not in df.columns:
        return 1.0
    ts = pd.to_datetime(df["timestamp"])
    diffs = ts.sort_values().diff().dropna().dt.total_seconds() / 3600.0
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        return 1.0
    return float(diffs.median())


def renewable_components_present(df: pd.DataFrame) -> list[str]:
    """返回数据中实际存在的新能源出力列（按光伏、风电顺序）。"""
    return [c for c in ("pv", "wind") if c in df.columns]


def ensure_time_columns(df: pd.DataFrame) -> pd.DataFrame:
    """确保输入 DataFrame 带有完整时间派生列与净负荷列（不修改调用方原表）。

    若调用方已执行 `add_time_features` 则直接补齐缺失项；若直接传入仅含
    `timestamp/price/load`（可选 `pv/wind`）的原始清洗表，也能安全派生。
    净负荷 `net_load` 只在存在至少一个新能源出力分量时计算：
    `load - (pv 若存在) - (wind 若存在)`；无新能源列时绝不伪造 `net_load`。
    """
    if "timestamp" not in df.columns or "load" not in df.columns:
        raise ValueError("输入数据必须包含 timestamp 与 load 列（请先经 clean_market_dataframe 清洗）")
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    out = out.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

    ts = out["timestamp"]
    out["date"] = ts.dt.normalize()
    out["year_month"] = ts.dt.strftime("%Y-%m")
    out["hour"] = ts.dt.hour.astype(int)
    out["minute_of_day"] = (ts.dt.hour * 60 + ts.dt.minute).astype(int)
    out["time_label"] = ts.dt.strftime("%H:%M")
    out["weekday"] = ts.dt.day_of_week.astype(int)
    out["is_weekend"] = out["weekday"] >= 5
    out["month"] = ts.dt.month.astype(int)
    out["season"] = out["month"].map(SEASON_MAP)
    out["weekday_label"] = pd.Categorical(
        [WEEKDAY_LABELS[i] for i in out["weekday"]],
        categories=list(WEEKDAY_LABELS),
        ordered=True,
    )
    out["hour_frac"] = out["minute_of_day"].astype(float) / 60.0

    ren_cols = renewable_components_present(out)
    if ren_cols:
        ren_sum = np.zeros(len(out), dtype=float)
        for c in ren_cols:
            ren_sum = ren_sum + out[c].to_numpy(dtype=float)
        out["renewable_output"] = ren_sum
        out["net_load"] = out["load"].to_numpy(dtype=float) - ren_sum
    return out


def add_time_features(df: pd.DataFrame, interval_minutes: float | None = None) -> pd.DataFrame:
    """在清洗后时序表基础上追加时间特征、新能源出力合计与净负荷列（不改原表）。

    `interval_minutes` 仅做参数合法性校验（步长换算由 `resolve_interval_hours` 在统计层统一处理），
    保留该形参以兼容显式传入颗粒度的调用习惯。
    """
    if interval_minutes is not None and interval_minutes <= 0:
        raise ValueError("interval_minutes 必须为正数")
    return ensure_time_columns(df)


def describe_dataset_coverage(df: pd.DataFrame) -> dict:
    """汇总数据起止时间、覆盖自然日数与实测步长中位数（分钟），用于界面与报告展示。"""
    ts = pd.to_datetime(df["timestamp"])
    days = int(ts.dt.normalize().nunique())
    med_min = resolve_interval_hours(df) * 60.0
    return {
        "start_time": ts.min().strftime("%Y-%m-%d %H:%M:%S") if len(ts) else "",
        "end_time": ts.max().strftime("%Y-%m-%d %H:%M:%S") if len(ts) else "",
        "n_rows": int(len(df)),
        "n_days": days,
        "median_interval_minutes": float(med_min),
    }
