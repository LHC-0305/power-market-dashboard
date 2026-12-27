"""演示现货市场序列生成与上传 CSV 解析、清洗及守恒对账。"""

from __future__ import annotations

import io
from collections.abc import Mapping
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from power_market.config import SUPPORTED_INTERVALS_MIN, MarketConfig

CANONICAL_COLUMNS: tuple[str, ...] = ("timestamp", "price", "load", "pv", "wind")
REQUIRED_ROLES: tuple[str, ...] = ("timestamp", "price", "load")
OPTIONAL_POWER_ROLES: tuple[str, ...] = ("pv", "wind")
NUMERIC_ROLES: tuple[str, ...] = ("price", "load", "pv", "wind")

AUTO_COLUMN_CANDIDATES: dict[str, tuple[str, ...]] = {
    "timestamp": ("timestamp", "datetime", "time", "date", "日期时间", "时间", "时间戳", "日期"),
    "price": (
        "price",
        "spot_price",
        "lmp",
        "clearing_price",
        "电价",
        "现货电价",
        "现货价格",
        "出清电价",
        "日前电价",
    ),
    "load": ("load", "load_mw", "demand", "负荷", "系统负荷", "实际负荷", "统调负荷"),
    "pv": ("pv", "solar", "pv_mw", "光伏", "光伏出力", "光伏功率", "solar_power"),
    "wind": ("wind", "wind_mw", "风电", "风电出力", "风电功率", "wind_power"),
}


@dataclass(frozen=True)
class CleanReport:
    """上传数据清洗与守恒对账报告（所有计数均可手工核对）。

    对任意数值列 `c` 满足单元格守恒恒等式：
    原始缺失单元格总数（原始空值 + 非数字文本 + 功率负值置缺失）= 已线性插值填补数 + 残余保留 NaN 数。
    """

    n_raw_rows: int
    n_invalid_timestamp_rows: int
    n_duplicate_timestamp_rows: int
    n_timestamp_inversions_before_sort: int
    n_non_numeric_cells: int
    n_negative_power_cells: int
    n_interpolated_values: int
    n_unresolved_missing_values: int
    missing_before_interp_by_col: dict[str, int]
    interpolated_by_col: dict[str, int]
    missing_after_interp_by_col: dict[str, int]
    available_columns: tuple[str, ...]
    has_pv: bool
    has_wind: bool
    start_time: str
    end_time: str
    n_clean_rows: int
    median_interval_minutes: float
    estimated_interval_minutes: int
    warnings: tuple[str, ...]
    is_demo: bool = False

    def to_dict(self) -> dict:
        """返回纯 Python 原生类型构成的可 JSON 序列化字典。"""
        d = asdict(self)
        d["available_columns"] = list(self.available_columns)
        d["warnings"] = list(self.warnings)
        return d

    def conservation_check(self) -> dict[str, int]:
        """逐数值列核对清洗守恒残差（应全为 0），返回每列残差值。"""
        residual: dict[str, int] = {}
        for col in self.missing_before_interp_by_col:
            residual[col] = int(self.missing_before_interp_by_col[col]) - int(
                self.interpolated_by_col[col] + self.missing_after_interp_by_col[col]
            )
        return residual


def _ar1_noise(
    n: int, rho: float, sigma_innov: float, rng: np.random.Generator, x0: float = 0.0
) -> np.ndarray:
    """生成一阶自回归 AR(1) 序列：e_t = rho * e_{t-1} + eps_t，eps ~ N(0, sigma_innov^2)。"""
    out = np.empty(n, dtype=float)
    prev = x0
    for i in range(n):
        prev = rho * prev + rng.normal(0.0, sigma_innov)
        out[i] = prev
    return out


def generate_demo_market(cfg: MarketConfig | None = None) -> pd.DataFrame:
    """生成符合电力市场机理的演示现货价格、负荷、光伏、风电时序数据（非真实出清数据）。

    机理结构（全部公式与参数假设写入 README 与 methodology）：
    1. 负荷：季节谐波 + 早晚双峰日型 + 工作日/周末差异 + AR(1) 天气行为扰动，非负。
    2. 光伏：昼长随季节变化的晴空正弦钟形曲线 × 日间云量折减因子（AR(1) 经 sigmoid 映射），夜间严格为 0。
    3. 风电：AR(1) 归一化风速经三次方功率曲线转换并截断于额定容量。
    4. 现货电价：净负荷 `net_load = load - pv - wind` 的边际机组供给曲线（merit-order）加成
       + 稀缺容量凸性加价 + 供过于求折价 + AR(1) 报价扰动与尖峰冲击，截断于 `[floor_price, cap_price]`。
    """
    if cfg is None:
        cfg = MarketConfig()
    rng = np.random.default_rng(int(cfg.seed))
    n = cfg.n_points
    ts = pd.date_range(start=pd.Timestamp(cfg.start_date), periods=n, freq=f"{cfg.interval_minutes}min")

    h = (
        ts.hour.to_numpy(dtype=float)
        + ts.minute.to_numpy(dtype=float) / 60.0
        + ts.second.to_numpy(dtype=float) / 3600.0
    )
    doy = ts.day_of_year.to_numpy(dtype=float) - 1.0
    weekday = ts.day_of_week.to_numpy()
    year_len = 366.0 if pd.Timestamp(cfg.start_date).is_leap_year else 365.0
    theta = 2.0 * np.pi * (doy / year_len)

    # 1. 负荷曲线
    seasonal_load = (
        1.0
        + 0.07 * np.cos(theta - 2.0 * np.pi * 10.0 / year_len)
        + 0.05 * np.cos(2.0 * (theta - 2.0 * np.pi * 195.0 / year_len))
    )
    morning_peak = 0.11 * np.exp(-0.5 * ((h - 10.5) / 2.2) ** 2)
    evening_peak = 0.21 * np.exp(-0.5 * ((h - 19.0) / 2.3) ** 2)
    night_valley = -0.13 * np.exp(-0.5 * ((h - 4.0) / 2.8) ** 2)
    diurnal = morning_peak + evening_peak + night_valley
    weekend_factor = np.where(weekday >= 5, 0.90, 1.0)
    e_load = _ar1_noise(n, rho=0.92, sigma_innov=0.011, rng=rng, x0=0.0)

    load = cfg.peak_load_mw * (0.72 * seasonal_load + diurnal) * weekend_factor * (1.0 + e_load)
    load = np.maximum(0.15 * cfg.peak_load_mw, load)

    # 2. 光伏曲线
    day_len = 12.0 + 2.0 * np.cos(2.0 * np.pi * (doy - 172.0) / year_len)
    sunrise = 12.0 - day_len / 2.0
    sunset = 12.0 + day_len / 2.0
    daylight_pos = np.clip((h - sunrise) / day_len, 0.0, 1.0)
    bell = np.where((h > sunrise) & (h < sunset), np.sin(np.pi * daylight_pos) ** 1.5, 0.0)
    bell = np.maximum(0.0, bell)

    n_days = int(cfg.days)
    daily_cloud_raw = _ar1_noise(n_days, rho=0.82, sigma_innov=0.75, rng=rng, x0=0.0)
    day_idx = np.minimum(np.arange(n) // cfg.points_per_day, n_days - 1)
    cloud_z = daily_cloud_raw[day_idx] + rng.normal(0.0, 0.12, size=n)
    clearness = 1.0 / (1.0 + np.exp(-(cloud_z + 1.10)))
    pv = cfg.pv_capacity_mw * bell * clearness
    pv = np.where((h <= sunrise) | (h >= sunset), 0.0, pv)

    # 3. 风电曲线（三次方功率特性，额定截断）
    seasonal_wind = 1.0 + 0.22 * np.cos(theta - 2.0 * np.pi * 35.0 / year_len)
    hourly_wind = 1.0 + 0.12 * np.cos(2.0 * np.pi * (h - 2.0) / 24.0)
    w_ar = _ar1_noise(n, rho=0.95, sigma_innov=0.035, rng=rng, x0=0.0)
    wind_speed_pu = np.clip(0.62 * seasonal_wind * hourly_wind + w_ar, 0.04, 1.25)
    wind = cfg.wind_capacity_mw * np.clip(wind_speed_pu, 0.0, 1.0) ** 3

    # 4. 现货出清电价（净负荷供给曲线 + 稀缺加价 + 过剩折价 + 噪声）
    net_load = load - pv - wind
    ref_nl = 0.65 * cfg.peak_load_mw
    u = net_load / ref_nl
    merit_base = 180.0 + 220.0 * u
    scarcity = 2_500.0 * np.maximum(u - 1.20, 0.0) ** 2.0
    surplus_discount = 1_300.0 * np.maximum(0.55 - u, 0.0) ** 1.2
    p_ar = _ar1_noise(n, rho=0.78, sigma_innov=16.0, rng=rng, x0=0.0)

    spike_flag = (rng.uniform(0.0, 1.0, size=n) < 0.010) & (u > 1.12)
    spike_boost = spike_flag * rng.uniform(120.0, 360.0, size=n)

    price_raw = merit_base + scarcity - surplus_discount + p_ar + spike_boost
    price = np.clip(price_raw, cfg.floor_price, cfg.cap_price)

    df = pd.DataFrame(
        {
            "timestamp": ts,
            "price": np.round(price, 4),
            "load": np.round(np.maximum(0.0, load), 2),
            "pv": np.round(np.maximum(0.0, pv), 2),
            "wind": np.round(np.maximum(0.0, wind), 2),
        }
    )
    df["pv"] = df["pv"].clip(lower=0.0, upper=round(float(cfg.pv_capacity_mw), 2))
    df["wind"] = df["wind"].clip(lower=0.0, upper=round(float(cfg.wind_capacity_mw), 2))
    return df


def sample_csv_bytes(
    days: int = 21,
    interval_minutes: int = 60,
    seed: int = 42,
    start_date: str = "2025-04-01",
) -> bytes:
    """生成可直接用于上传测试的标准示例 CSV（UTF-8 BOM 编码）。"""
    cfg = MarketConfig(
        start_date=start_date,
        days=days,
        interval_minutes=interval_minutes,
        seed=seed,
    )
    df = generate_demo_market(cfg).copy()
    df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n")
    return buf.getvalue().encode("utf-8-sig")


def load_csv_bytes(content: bytes) -> pd.DataFrame:
    """从原始字节读取 CSV（自动兼容 UTF-8 BOM / UTF-8 / GB18030，先按字符串读入避免隐式转换）。"""
    if not content or not content.strip():
        raise ValueError("上传的 CSV 文件为空")
    last_exc: Exception | None = None
    for enc in ("utf-8-sig", "gb18030"):
        try:
            raw = pd.read_csv(io.BytesIO(content), encoding=enc, dtype=str, keep_default_na=False)
            if raw.shape[1] == 0:
                raise ValueError("CSV 不包含任何列")
            raw.columns = [str(c).lstrip("\ufeff").strip() for c in raw.columns]
            return raw
        except UnicodeDecodeError as exc:
            last_exc = exc
            continue
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"CSV 解析失败：{exc}") from exc
    raise ValueError(f"CSV 编码无法识别（请使用 UTF-8 或 GBK 编码）：{last_exc}")


def guess_column_mapping(raw_columns: list[str] | pd.Index) -> dict[str, str | None]:
    """根据常见中英文列名自动猜测字段映射（忽略大小写精确匹配优先，其次包含关系，保证源列不重用）。"""
    cols = [str(c) for c in raw_columns]
    lower_map = {c.lower(): c for c in cols}
    mapping: dict[str, str | None] = {}
    used: set[str] = set()
    for role, candidates in AUTO_COLUMN_CANDIDATES.items():
        found: str | None = None
        for cand in candidates:
            hit = lower_map.get(cand.lower())
            if hit is not None and hit not in used:
                found = hit
                break
        if found is None:
            for cand in candidates:
                cl = cand.lower()
                for c in cols:
                    if c not in used and cl in c.lower():
                        found = c
                        break
                if found is not None:
                    break
        mapping[role] = found
        if found is not None:
            used.add(found)
    return mapping


def interpolate_short_gaps(series: pd.Series, max_gap: int) -> tuple[pd.Series, int]:
    """仅对长度不超过 max_gap 且两侧均有非缺失值的内部连续 NaN 段做精确线性插值。

    长度超过 max_gap 的连续缺失段整段保留 NaN（绝不部分填充扭曲趋势），首尾边缘缺失不外推。
    返回 (插值后的 Series, 实际填补单元格数)。
    """
    if max_gap < 0:
        raise ValueError("max_gap 不能为负数")
    arr = series.to_numpy(dtype=float).copy()
    n = len(arr)
    if max_gap == 0 or n == 0:
        return series.copy(), 0
    is_nan = np.isnan(arr)
    filled_total = 0
    i = 0
    while i < n:
        if is_nan[i]:
            j = i
            while j < n and is_nan[j]:
                j += 1
            run_len = j - i
            if run_len <= max_gap and i > 0 and j < n and not is_nan[i - 1] and not is_nan[j]:
                left = arr[i - 1]
                right = arr[j]
                for k in range(run_len):
                    frac = (k + 1) / float(run_len + 1)
                    arr[i + k] = left + frac * (right - left)
                filled_total += run_len
            i = j
        else:
            i += 1
    out = pd.Series(arr, index=series.index, name=series.name, dtype=float)
    return out, filled_total


def _parse_timestamps(s: pd.Series) -> pd.Series:
    """稳健解析时间字符串（支持混合格式与带时区字符串），失败项返回 NaT，统一为无时区本地时钟。"""
    txt = s.astype(str).str.strip()
    txt = txt.where(~txt.isin(["", "None", "nan", "NaN", "NaT"]), "")
    try:
        parsed = pd.to_datetime(txt, errors="coerce", format="mixed")
    except (ValueError, TypeError):
        parsed = pd.to_datetime(txt, errors="coerce", format="mixed", utc=True)
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        parsed = parsed.dt.tz_localize(None)
    return parsed


def _parse_numeric_str(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    """解析可能含千分位逗号、空格或占位符的数字字符串，返回 (数值 Series, 非数字坏文本掩码)。"""
    txt = s.astype(str).str.strip()
    blank_mask = txt.isin(["", "--", "-", "N/A", "NA", "null", "None", "nan", "NaN"])
    cleaned = txt.where(blank_mask, txt.str.replace(",", "", regex=False))
    num = pd.to_numeric(cleaned, errors="coerce").astype(float)
    bad_text_mask = (~blank_mask) & num.isna()
    num[blank_mask] = np.nan
    return num, bad_text_mask


def clean_market_dataframe(
    raw: pd.DataFrame,
    mapping: Mapping[str, str | None],
    max_interp_gap: int = 4,
    is_demo: bool = False,
) -> tuple[pd.DataFrame, CleanReport]:
    """按列映射清洗上传数据，产出标准列时序表与守恒对账报告。

    关键行业口径原则：
    - 负电价绝不截断、绝不删除（负电价是现货市场供需过剩的真实价格信号）；
    - 电价尖峰绝不按固定上限截断（极端尖峰正是交易复盘对象）；
    - 负荷/光伏/风电出力作为非负物理功率，负值记为坏数据置 NaN 并计入守恒对账；
    - 仅插值长度 <= max_interp_gap 的内部短缺失段，长缺失与端点缺失保留 NaN；
    - 时间戳无效行剔除、重复时间戳保留首条、倒序行重排均完整计数披露。
    """
    if max_interp_gap < 0:
        raise ValueError("max_interp_gap 不能为负数")
    for role in REQUIRED_ROLES:
        src = mapping.get(role)
        if not src or src not in raw.columns:
            raise ValueError(f"列映射不完整：{role} 必须映射到上传 CSV 中存在的列（当前为 {src!r}）")

    selected_sources: list[str] = []
    active_roles: list[str] = []
    for role in ("timestamp", "price", "load", "pv", "wind"):
        src = mapping.get(role)
        if src:
            if src not in raw.columns:
                raise ValueError(f"角色 {role} 映射的列 {src!r} 不存在于上传 CSV")
            selected_sources.append(src)
            active_roles.append(role)
    if len(selected_sources) != len(set(selected_sources)):
        raise ValueError("同一个源列不能被重复映射到多个不同业务字段")

    w = pd.DataFrame({role: raw[src] for role, src in zip(active_roles, selected_sources, strict=True)})
    n_raw_rows = int(len(w))
    if n_raw_rows < 2:
        raise ValueError(f"原始数据行数不足（{n_raw_rows} 行），至少需要 2 行有效时间序列")

    ts_parsed = _parse_timestamps(w["timestamp"])
    invalid_ts_mask = ts_parsed.isna()
    n_invalid_ts = int(invalid_ts_mask.sum())

    w = w.loc[~invalid_ts_mask].copy().reset_index(drop=True)
    ts_valid = ts_parsed.loc[~invalid_ts_mask].reset_index(drop=True)
    if len(w) < 2:
        raise ValueError("剔除无效时间戳后剩余有效行不足 2 行，无法进行时序分析")

    inversions = int((ts_valid.diff().iloc[1:] < pd.Timedelta(0)).sum())
    order = np.argsort(ts_valid.to_numpy(), kind="mergesort")
    ts_sorted = ts_valid.iloc[order].reset_index(drop=True)
    w = w.iloc[order].reset_index(drop=True)

    dup_mask = ts_sorted.duplicated(keep="first")
    n_dup = int(dup_mask.sum())
    ts_clean = ts_sorted.loc[~dup_mask].reset_index(drop=True)
    w = w.loc[~dup_mask].reset_index(drop=True)
    if len(w) < 2:
        raise ValueError("去除重复时间戳后剩余有效行不足 2 行")

    warnings: list[str] = []
    if n_invalid_ts > 0:
        warnings.append(f"已剔除 {n_invalid_ts} 行无法解析的时间戳记录。")
    if inversions > 0:
        warnings.append(f"原始数据存在 {inversions} 处时间倒序，已按时间升序稳定重排。")
    if n_dup > 0:
        warnings.append(f"已剔除 {n_dup} 行重复时间戳（保留同时间戳的首条记录）。")

    present_roles = [r for r in active_roles if r != "timestamp"]
    missing_before: dict[str, int] = {}
    interp_by_col: dict[str, int] = {}
    missing_after: dict[str, int] = {}
    n_non_numeric_total = 0
    n_neg_power_total = 0

    cleaned_nums: dict[str, pd.Series] = {}
    for col in present_roles:
        num, bad_text_mask = _parse_numeric_str(w[col])
        n_bad_txt = int(bad_text_mask.sum())
        n_na_orig = int(((~bad_text_mask) & num.isna()).sum())
        n_non_numeric_total += n_bad_txt

        n_neg = 0
        if col in ("load", "pv", "wind"):
            neg_mask = num < 0
            n_neg = int(neg_mask.sum())
            num[neg_mask] = np.nan

        before_miss = n_na_orig + n_bad_txt + n_neg
        filled_series, n_filled = interpolate_short_gaps(num, max_interp_gap)
        after_miss = int(filled_series.isna().sum())
        if before_miss != n_filled + after_miss:
            raise RuntimeError(
                f"列 {col} 缺失守恒对账失败：before={before_miss}, filled={n_filled}, after={after_miss}"
            )

        missing_before[col] = before_miss
        interp_by_col[col] = n_filled
        missing_after[col] = after_miss
        n_neg_power_total += n_neg
        cleaned_nums[col] = filled_series

        if n_bad_txt > 0:
            warnings.append(
                f"列「{col}」有 {n_bad_txt} 个非空非数字单元格（如文本/乱码），已置为缺失并按规则处理。"
            )
        if n_neg > 0:
            warnings.append(f"列「{col}」有 {n_neg} 个负功率值（非负物理假设下视为坏数据），已置缺失。")

    total_missing_after = sum(missing_after.values())
    if total_missing_after > 0:
        warnings.append(
            f"仍有 {total_missing_after} 个数值单元格因连续缺失长度超过上限 {max_interp_gap} 或位于首尾边缘而保留为 NaN；"
            "统计与回归会自动跳过 NaN 并在表中给出有效样本数。"
        )
    if not mapping.get("pv"):
        warnings.append("未映射光伏出力列：新能源相关分析仅基于已上传的出力分量，不会虚构光伏数据。")
    if not mapping.get("wind"):
        warnings.append("未映射风电出力列：风电相关性、风电捕获电价与风电出力曲线不展示。")

    intervals_min = ts_clean.diff().dropna().dt.total_seconds() / 60.0
    intervals_min = intervals_min[intervals_min > 0]
    median_interval = float(intervals_min.median()) if len(intervals_min) > 0 else 0.0
    if median_interval in SUPPORTED_INTERVALS_MIN:
        est_interval = int(median_interval)
    else:
        est_interval = int(min(SUPPORTED_INTERVALS_MIN, key=lambda x: abs(x - median_interval)))
        if median_interval > 0 and min(abs(median_interval - m) for m in SUPPORTED_INTERVALS_MIN) > 1.0:
            warnings.append(
                f"检测到时间间隔中位数为 {median_interval:.2f} 分钟（非标准 15/30/60 分钟），"
                "电量换算使用实测间隔中位数作为 Δt。"
            )

    out = pd.DataFrame({"timestamp": ts_clean})
    for role in ("price", "load", "pv", "wind"):
        if role in cleaned_nums:
            out[role] = cleaned_nums[role].to_numpy(dtype=float)

    report = CleanReport(
        n_raw_rows=n_raw_rows,
        n_invalid_timestamp_rows=n_invalid_ts,
        n_duplicate_timestamp_rows=n_dup,
        n_timestamp_inversions_before_sort=inversions,
        n_non_numeric_cells=n_non_numeric_total,
        n_negative_power_cells=n_neg_power_total,
        n_interpolated_values=int(sum(interp_by_col.values())),
        n_unresolved_missing_values=total_missing_after,
        missing_before_interp_by_col=missing_before,
        interpolated_by_col=interp_by_col,
        missing_after_interp_by_col=missing_after,
        available_columns=tuple(out.columns.tolist()),
        has_pv="pv" in out.columns,
        has_wind="wind" in out.columns,
        start_time=ts_clean.iloc[0].strftime("%Y-%m-%d %H:%M:%S"),
        end_time=ts_clean.iloc[-1].strftime("%Y-%m-%d %H:%M:%S"),
        n_clean_rows=int(len(out)),
        median_interval_minutes=median_interval,
        estimated_interval_minutes=est_interval,
        warnings=tuple(warnings),
        is_demo=bool(is_demo),
    )
    return out, report
