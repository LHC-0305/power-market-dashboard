"""基于 MAD 稳健 Z 分数与 RMS 合成的日级电价/价差/负荷异常识别及回放基线。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from power_market.config import COLUMN_LABELS
from power_market.features import ensure_time_columns
from power_market.stats import (
    DEFAULT_EVENING_WINDOW,
    DEFAULT_MIDDAY_WINDOW,
    daily_price_summary,
)

MAD_CONSISTENCY_CONSTANT = 1.4826
ZERO_TOLERANCE = 1e-12

DEFAULT_ANOMALY_FEATURES: tuple[str, ...] = ("price_max", "price_std", "neg_price_share")
DEFAULT_ANOMALY_THRESHOLD: float = 3.0

DAILY_FEATURE_LABELS: dict[str, str] = {
    "price_mean": "日均电价",
    "daily_spread": "日内峰谷价差",
    "load_max": "日最大负荷",
    "price_max": "日最高电价",
    "price_min": "日最低电价",
    "evening_minus_midday_spread": "晚峰−午谷价差",
    "midday_price_mean": "午间低谷均价",
    "evening_price_mean": "晚高峰均价",
    "neg_price_share": "负电价占比",
    "price_std": "日内电价标准差",
    "load_mean": "日平均负荷",
}


def robust_zscore(series: pd.Series) -> tuple[pd.Series, dict]:
    """计算稳健 Z 分数：`z_i = (x_i - median) / (1.4826 * MAD)`，自适应处理退化分布。

    - MAD 为中位绝对偏差 `median(|x_i - median|)`，常数 1.4826 使正态分布下尺度与标准差一致；
    - 若 `MAD <= 1e-12`（例如超过半数日期负电价占比为 0 导致中位数与 MAD 同时为 0），
      回退使用普通标准差 `std(ddof=1)` 并以均值为中心，记录 `method="std_fallback"`；
    - 若标准差也为 0（序列全同值或仅 1 个有效值），所有非缺失点 `z=0.0`（无偏离），
      记录 `method="constant_zero_z"`，绝不除以 0 产生 NaN/Inf；
    - 原始缺失值对应位置保持 NaN，不被填 0。
    """
    s = pd.to_numeric(series, errors="coerce").astype(float)
    valid = s.dropna()
    n_valid = int(len(valid))
    n_missing = int(s.isna().sum())
    if n_valid == 0:
        z = pd.Series(np.nan, index=s.index, dtype=float)
        return z, {
            "method": "all_missing",
            "center": None,
            "scale": None,
            "median": None,
            "mad": None,
            "std": None,
            "n_valid": 0,
            "n_missing": n_missing,
        }

    median = float(valid.median())
    mad = float((valid - median).abs().median())
    std = float(valid.std(ddof=1)) if n_valid >= 2 else 0.0
    if mad > ZERO_TOLERANCE:
        center = median
        scale = MAD_CONSISTENCY_CONSTANT * mad
        method = "mad"
        z = (s - center) / scale
    elif std > ZERO_TOLERANCE:
        center = float(valid.mean())
        scale = std
        method = "std_fallback"
        z = (s - center) / scale
    else:
        center = median
        scale = 0.0
        method = "constant_zero_z"
        z = pd.Series(np.where(s.notna(), 0.0, np.nan), index=s.index, dtype=float)

    return z, {
        "method": method,
        "center": float(center),
        "scale": float(scale),
        "median": median,
        "mad": mad,
        "std": std,
        "n_valid": n_valid,
        "n_missing": n_missing,
    }


def daily_feature_table(
    df: pd.DataFrame,
    evening_window: tuple[int, int] = DEFAULT_EVENING_WINDOW,
    midday_window: tuple[int, int] = DEFAULT_MIDDAY_WINDOW,
) -> pd.DataFrame:
    """生成日级候选特征表（供异常检测与前端特征选择使用），包含 `date` 列。"""
    return daily_price_summary(df, evening_window, midday_window)


@dataclass(frozen=True)
class AnomalyResult:
    """异常日检测结果容器。

    `table` 保留全部自然日（含未判异常日），包含原始日特征、`z_<feature>` 稳健 Z、
    `anomaly_score`、`is_anomaly`、`top_driver`、`top_driver_label`，便于前端筛选回放。
    """

    table: pd.DataFrame
    threshold: float
    features: tuple[str, ...]
    dropped_features: tuple[str, ...]
    feature_stats: dict[str, dict]
    evening_window: tuple[int, int]
    midday_window: tuple[int, int]

    @property
    def anomaly_days(self) -> pd.DataFrame:
        """返回 `is_anomaly=True` 的异常日，按异常得分从高到低排序（同分按日期升序）。"""
        sub = self.table.loc[self.table["is_anomaly"]].copy()
        sub = sub.sort_values(["anomaly_score", "date"], ascending=[False, True], kind="mergesort")
        return sub.reset_index(drop=True)

    def summary(self) -> dict:
        """返回样本日数、判异常日数与占比、得分统计等摘要字典（纯原生数值）。"""
        scores = self.table["anomaly_score"].dropna().astype(float)
        n_eval = int(len(scores))
        n_anom = int(self.table["is_anomaly"].sum())
        return {
            "threshold": float(self.threshold),
            "features": list(self.features),
            "dropped_features": list(self.dropped_features),
            "n_days_total": int(len(self.table)),
            "n_days_evaluated": n_eval,
            "n_anomaly_days": n_anom,
            "anomaly_day_share": float(n_anom / n_eval) if n_eval > 0 else 0.0,
            "mean_score": float(scores.mean()) if n_eval > 0 else float("nan"),
            "median_score": float(scores.median()) if n_eval > 0 else float("nan"),
            "max_score": float(scores.max()) if n_eval > 0 else float("nan"),
        }

    def to_dict(self, top_n: int = 10) -> dict:
        """返回可 JSON 序列化的摘要与得分最高的前 top_n 个异常日详情。"""
        from power_market.reporting import sanitize_json

        top_rows: list[dict] = []
        for rec in self.anomaly_days.head(top_n).to_dict(orient="records"):
            clean_rec: dict = {}
            for k, v in rec.items():
                if k.startswith("z_"):
                    continue
                if isinstance(v, pd.Timestamp):
                    clean_rec[k] = v.strftime("%Y-%m-%d")
                else:
                    clean_rec[k] = v
            top_rows.append(sanitize_json(clean_rec))
        return {
            "summary": sanitize_json(self.summary()),
            "feature_stats": sanitize_json(self.feature_stats),
            "top_anomaly_days": top_rows,
        }


def detect_anomalous_days(
    df: pd.DataFrame,
    features: tuple[str, ...] | list[str] = DEFAULT_ANOMALY_FEATURES,
    threshold: float = DEFAULT_ANOMALY_THRESHOLD,
    evening_window: tuple[int, int] = DEFAULT_EVENING_WINDOW,
    midday_window: tuple[int, int] = DEFAULT_MIDDAY_WINDOW,
) -> AnomalyResult:
    """MAD 稳健 Z + 多特征 RMS 合成得分识别异常交易日。

    公式（对第 d 天）：
    - 单特征稳健 Z：`z_{d,j} = (x_{d,j} - center_j) / scale_j`（按该特征全部非缺失日计算，尺度自适应）；
    - 日异常综合得分：`anomaly_score_d = sqrt( (1 / m_d) * sum_{j in valid(d)} z_{d,j}^2 )`，
      其中 `valid(d)` 为当日 `z_{d,j}` 非缺失的特征集合，`m_d = |valid(d)|`；
      若当日所有选定特征均为 NaN，则 `anomaly_score_d = NaN` 且 `is_anomaly = False`（不强行判异常）；
    - 判异常规则：`is_anomaly = (anomaly_score_d >= threshold)`，默认阈值 `3.0`（约对应单特征 3σ 尾部准则，
      多特征 RMS 使得分对多特征同步温和偏移敏感、对单特征孤立尖刺更稳健）；
    - 首要驱动因素：当日 `|z_{d,j}|` 最大的特征对应中文标签。
    """
    if not math.isfinite(float(threshold)) or float(threshold) <= 0:
        raise ValueError(f"异常得分阈值必须为有限正数，收到 {threshold}")
    threshold = float(threshold)
    if not features or len(features) == 0:
        raise ValueError("异常检测特征列表不能为空，请至少选择一个特征")

    feat_list = [str(f) for f in features]
    if len(set(feat_list)) != len(feat_list):
        raise ValueError(f"异常检测特征列表存在重复项：{feat_list}")
    unknown = [f for f in feat_list if f not in DAILY_FEATURE_LABELS]
    if unknown:
        raise ValueError(f"不支持的异常检测特征：{unknown}，可选值为 {list(DAILY_FEATURE_LABELS.keys())}")

    daily = daily_feature_table(df, evening_window, midday_window)
    present_features = [f for f in feat_list if f in daily.columns]
    dropped = tuple(f for f in feat_list if f not in daily.columns)

    feature_stats: dict[str, dict] = {}
    z_cols: list[str] = []
    for f in present_features:
        z_ser, info = robust_zscore(daily[f])
        z_col = f"z_{f}"
        daily[z_col] = z_ser
        z_cols.append(z_col)
        feature_stats[f] = {"label": DAILY_FEATURE_LABELS[f], "z_column": z_col, **info}

    z_mat = daily[z_cols].to_numpy(dtype=float) if z_cols else np.full((len(daily), 1), np.nan)
    valid_cnt = np.sum(~np.isnan(z_mat), axis=1)
    sum_sq = np.nansum(z_mat * z_mat, axis=1)
    scores = np.where(valid_cnt > 0, np.sqrt(sum_sq / np.maximum(valid_cnt, 1)), np.nan)

    abs_z = np.abs(z_mat)
    abs_z_for_argmax = np.where(np.isnan(abs_z), -1.0, abs_z)
    best_idx = np.argmax(abs_z_for_argmax, axis=1)
    top_keys: list[str] = []
    top_labels: list[str] = []
    present_list = list(present_features)
    for row_i in range(len(daily)):
        if valid_cnt[row_i] == 0 or len(present_list) == 0:
            top_keys.append("")
            top_labels.append("无有效驱动")
        else:
            key = present_list[int(best_idx[row_i])]
            top_keys.append(key)
            top_labels.append(DAILY_FEATURE_LABELS[key])

    daily["anomaly_score"] = scores
    daily["is_anomaly"] = (daily["anomaly_score"] >= threshold) & daily["anomaly_score"].notna()
    daily["top_driver"] = top_keys
    daily["top_driver_label"] = top_labels

    return AnomalyResult(
        table=daily,
        threshold=threshold,
        features=tuple(present_features),
        dropped_features=dropped,
        feature_stats=feature_stats,
        evening_window=(int(evening_window[0]), int(evening_window[1])),
        midday_window=(int(midday_window[0]), int(midday_window[1])),
    )


def replay_day(
    df: pd.DataFrame,
    target_date: str | pd.Timestamp,
    evening_window: tuple[int, int] = DEFAULT_EVENING_WINDOW,
    midday_window: tuple[int, int] = DEFAULT_MIDDAY_WINDOW,
    exclude_dates: tuple[str | pd.Timestamp, ...] | list[str | pd.Timestamp] = (),
) -> dict:
    """提取指定交易日的电价曲线与同口径正常基线分位带（P25/P50/P75）用于异常回放。

    正常基线剔除规则：
    - 首选剔除目标日与 `exclude_dates`（调用方传入已判异常日）之外的全部自然日，
      `baseline_mode = "exclude_target_and_anomalies"`；
    - 若剔除后剩余正常天数少于 3 天，则回退为仅剔除目标日本身，避免基线样本过少导致分位带失真，
      `baseline_mode = "exclude_target_only"`。

    返回字典包含 `date`（YYYY-MM-DD）、`table`（DataFrame，列为 `minute_of_day/time_label/price/
    baseline_p25/baseline_p50/baseline_p75/baseline_mean/load`）及目标日统计摘要。
    """
    f = ensure_time_columns(df)
    target_ts = pd.Timestamp(target_date).normalize()
    t_sub = f.loc[f["date"] == target_ts].sort_values("minute_of_day", kind="mergesort")
    if len(t_sub) == 0:
        raise ValueError(f"数据中不存在日期 {target_ts.strftime('%Y-%m-%d')} 的记录")

    exclude_set = {pd.Timestamp(d).normalize() for d in exclude_dates} | {target_ts}
    all_dates = pd.DatetimeIndex(sorted(f["date"].unique()))
    pool_dates = [d for d in all_dates if d not in exclude_set]
    if len(pool_dates) >= 3:
        baseline_mode = "exclude_target_and_anomalies"
    else:
        pool_dates = [d for d in all_dates if d != target_ts]
        baseline_mode = "exclude_target_only"
        if len(pool_dates) == 0:
            pool_dates = list(all_dates)
            baseline_mode = "all_days_fallback_single_day"

    pool = f.loc[f["date"].isin(pool_dates)]
    base_prof = pool.groupby("minute_of_day")["price"].agg(
        baseline_p25=lambda s: s.quantile(0.25),
        baseline_p50="median",
        baseline_p75=lambda s: s.quantile(0.75),
        baseline_mean="mean",
    )
    target_prof = t_sub.groupby("minute_of_day").agg(
        price=("price", "mean"),
        load=("load", "mean"),
    )
    merged = target_prof.join(base_prof, how="outer").sort_index().reset_index()
    merged["hour_frac"] = merged["minute_of_day"].astype(float) / 60.0
    merged["time_label"] = [f"{int(m) // 60:02d}:{int(m) % 60:02d}" for m in merged["minute_of_day"].tolist()]
    cols = [
        "minute_of_day",
        "hour_frac",
        "time_label",
        "price",
        "baseline_p25",
        "baseline_p50",
        "baseline_p75",
        "baseline_mean",
        "load",
    ]
    merged = merged[cols]

    valid_tp = t_sub["price"].dropna()
    p_mean = float(valid_tp.mean()) if len(valid_tp) > 0 else float("nan")
    base_mean_valid = merged["baseline_mean"].dropna()
    return {
        "date": target_ts.strftime("%Y-%m-%d"),
        "table": merged,
        "baseline_mode": baseline_mode,
        "baseline_n_days": int(len(pool_dates)),
        "target_mean_price": p_mean,
        "target_min_price": float(valid_tp.min()) if len(valid_tp) > 0 else float("nan"),
        "target_max_price": float(valid_tp.max()) if len(valid_tp) > 0 else float("nan"),
        "target_daily_spread": (
            float(valid_tp.max() - valid_tp.min()) if len(valid_tp) > 0 else float("nan")
        ),
        "baseline_mean_of_means": float(base_mean_valid.mean()) if len(base_mean_valid) > 0 else float("nan"),
        "mean_price_deviation": (
            float(p_mean - base_mean_valid.mean())
            if len(valid_tp) > 0 and len(base_mean_valid) > 0
            else float("nan")
        ),
        "column_labels": {c: COLUMN_LABELS.get(c, c) for c in cols},
    }
