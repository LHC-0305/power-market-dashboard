"""全局配置常量与数据模型参数定义（纯数据与校验，无任何界面依赖）。"""

from __future__ import annotations

from dataclasses import dataclass

__version__ = "1.0.0"

DEMO_DATA_LABEL = "演示数据（电力市场机理合成，非真实出清数据）"
UPLOAD_DATA_LABEL = "用户上传数据（本地解析计算，真实性以原始数据源为准）"
CSV_PIPELINE_DEMO_LABEL = "演示数据（示例 CSV 导出后重新经上传清洗管线解析，非真实出清数据）"

PARAM_BADGE = (
    "示例模型参数声明：默认负荷规模、光伏/风电装机、价格上下限（-80 ~ 1500 元/MWh）与峰谷时段均为"
    "演示用可调假设参数，用于复现电力现货市场典型机理（鸭子曲线、午间低价、晚峰尖峰），"
    "不代表任何省份官方市场规则或真实结算参数。"
)

SEASON_MAP: dict[int, str] = {
    12: "冬季",
    1: "冬季",
    2: "冬季",
    3: "春季",
    4: "春季",
    5: "春季",
    6: "夏季",
    7: "夏季",
    8: "夏季",
    9: "秋季",
    10: "秋季",
    11: "秋季",
}
SEASON_ORDER: tuple[str, ...] = ("春季", "夏季", "秋季", "冬季")
WEEKDAY_LABELS: tuple[str, ...] = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")

SUPPORTED_INTERVALS_MIN: tuple[int, ...] = (15, 30, 60)

COLUMN_LABELS: dict[str, str] = {
    "timestamp": "时间",
    "date": "日期",
    "month": "月份",
    "month_label": "月份",
    "year_month": "年月",
    "season": "季节",
    "weekday_label": "星期",
    "time_label": "时刻",
    "hour": "小时",
    "hour_frac": "小时（小数）",
    "minute_of_day": "日内分钟",
    "n_points": "样本点数",
    "count": "样本数",
    "n_valid_price": "有效电价点数",
    "valid_price_share": "电价有效率",
    "price": "现货电价 (元/MWh)",
    "load": "系统负荷 (MW)",
    "pv": "光伏出力 (MW)",
    "wind": "风电出力 (MW)",
    "renewable_output": "新能源总出力 (MW)",
    "net_load": "净负荷 (MW)",
    "price_mean": "平均电价 (元/MWh)",
    "mean_price": "算术平均电价 (元/MWh)",
    "price_median": "电价中位数 (元/MWh)",
    "median_price": "电价中位数 (元/MWh)",
    "std_price": "电价标准差 (元/MWh)",
    "price_std": "日内电价标准差 (元/MWh)",
    "price_min": "最低电价 (元/MWh)",
    "min_price": "最低电价 (元/MWh)",
    "price_max": "最高电价 (元/MWh)",
    "max_price": "最高电价 (元/MWh)",
    "p10_price": "P10 电价 (元/MWh)",
    "p90_price": "P90 电价 (元/MWh)",
    "price_p10": "电价 P10 (元/MWh)",
    "price_p90": "电价 P90 (元/MWh)",
    "p10_p90_spread": "P90−P10 稳健价差 (元/MWh)",
    "neg_price_count": "负电价点数",
    "neg_price_share": "负电价占比",
    "neg_price_hours": "负电价时长 (h)",
    "load_weighted_price": "负荷加权均价 (元/MWh)",
    "load_weighted_minus_arithmetic": "负荷加权−算术均价差 (元/MWh)",
    "daily_spread": "日内峰谷价差 (元/MWh)",
    "mean_daily_spread": "日均日内峰谷价差 (元/MWh)",
    "median_daily_spread": "日内价差中位数 (元/MWh)",
    "evening_mean_price": "晚高峰均价 (元/MWh)",
    "evening_price_mean": "晚高峰均价 (元/MWh)",
    "midday_mean_price": "午间低谷均价 (元/MWh)",
    "evening_minus_midday_spread": "晚峰−午谷价差 (元/MWh)",
    "n_days_total": "覆盖自然日数",
    "n_days_valid_price": "有效电价天数",
    "total_load_energy_mwh": "用电量合计 (MWh)",
    "load_mean": "平均负荷 (MW)",
    "load_max": "日最大负荷 (MW)",
    "mean_load_mw": "平均负荷 (MW)",
    "peak_load_mw": "最大负荷 (MW)",
    "pv_mean": "光伏平均出力 (MW)",
    "pv_max": "光伏最大出力 (MW)",
    "wind_mean": "风电平均出力 (MW)",
    "wind_max": "风电最大出力 (MW)",
    "net_load_mean": "平均净负荷 (MW)",
    "pv_capture_price": "光伏捕获电价 (元/MWh)",
    "pv_capture_rate": "光伏捕获率",
    "wind_capture_price": "风电捕获电价 (元/MWh)",
    "wind_capture_rate": "风电捕获率",
    "pv_mean_mw": "光伏平均出力 (MW)",
    "wind_mean_mw": "风电平均出力 (MW)",
    "bin_index": "分箱序号",
    "nl_mean_gw": "净负荷均值 (GW)",
    "nl_min_gw": "净负荷最小值 (GW)",
    "nl_max_gw": "净负荷最大值 (GW)",
    "anomaly_score": "异常得分",
    "is_anomaly": "是否异常日",
    "top_driver": "首要驱动字段",
    "top_driver_label": "首要驱动因素",
    "baseline_p25": "基线 P25 电价 (元/MWh)",
    "baseline_p50": "基线中位电价 (元/MWh)",
    "baseline_p75": "基线 P75 电价 (元/MWh)",
    "baseline_mean": "基线平均电价 (元/MWh)",
    "min_time": "最低价时刻",
    "max_time": "最高价时刻",
}


def windows_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    """判断两个半开区间 [s1, e1) 与 [s2, e2) 是否重叠。"""
    return max(a[0], b[0]) < min(a[1], b[1])


@dataclass(frozen=True)
class MarketConfig:
    """电力市场演示序列生成参数（示例假设，非真实出清数据）。

    Attributes:
        start_date: 模拟起始日期（YYYY-MM-DD，本地无时区时间零点）。
        days: 模拟自然日天数（1–366）。
        interval_minutes: 时间颗粒度（分钟），支持 15（96 点/天）、30（48 点/天）或 60（24 点/天）。
        seed: 随机数生成器种子，相同参数与种子保证逐值可复现。
        peak_load_mw: 负荷峰值参考规模 (MW)，用于缩放负荷曲线；实际最大负荷含随机扰动。
        pv_capacity_mw: 光伏额定装机规模 (MW)，光伏出力上界。
        wind_capacity_mw: 风电额定装机规模 (MW)，风电出力上界。
        floor_price: 电价下限 (元/MWh)，负值代表允许出现负电价。
        cap_price: 电价上限 (元/MWh)，必须严格大于 floor_price。
        evening_start_hour: 晚高峰窗口起始整点小时（含）。
        evening_end_hour: 晚高峰窗口结束整点小时（不含）。
        midday_start_hour: 午间低谷窗口起始整点小时（含）。
        midday_end_hour: 午间低谷窗口结束整点小时（不含）。
    """

    start_date: str = "2025-01-01"
    days: int = 365
    interval_minutes: int = 60
    seed: int = 42
    peak_load_mw: float = 20_000.0
    pv_capacity_mw: float = 11_000.0
    wind_capacity_mw: float = 5_000.0
    floor_price: float = -80.0
    cap_price: float = 1_500.0
    evening_start_hour: int = 18
    evening_end_hour: int = 21
    midday_start_hour: int = 10
    midday_end_hour: int = 15

    def __post_init__(self) -> None:
        """校验所有参数的范围与窗口不重叠约束。"""
        if self.interval_minutes not in SUPPORTED_INTERVALS_MIN:
            raise ValueError(
                f"interval_minutes 仅支持 {SUPPORTED_INTERVALS_MIN}，收到 {self.interval_minutes}"
            )
        if not (1 <= int(self.days) <= 366):
            raise ValueError(f"days 必须在 1–366 之间，收到 {self.days}")
        import pandas as pd

        try:
            ts = pd.Timestamp(self.start_date)
        except Exception as exc:
            raise ValueError(f"start_date 不是合法日期：{self.start_date}") from exc
        if pd.isna(ts) or ts.hour != 0 or ts.minute != 0 or ts.second != 0:
            raise ValueError(f"start_date 必须为当天零点（00:00:00）的有效日期，收到 {self.start_date}")
        if self.peak_load_mw <= 0:
            raise ValueError("peak_load_mw 必须为正数")
        if self.pv_capacity_mw < 0 or self.wind_capacity_mw < 0:
            raise ValueError("pv_capacity_mw 与 wind_capacity_mw 不能为负数")
        if self.floor_price >= self.cap_price:
            raise ValueError(f"电价下限 ({self.floor_price}) 必须严格小于电价上限 ({self.cap_price})")
        windows = (
            ("晚高峰", self.evening_start_hour, self.evening_end_hour),
            ("午间低谷", self.midday_start_hour, self.midday_end_hour),
        )
        for name, s, e in windows:
            if not (0 <= s < e <= 24):
                raise ValueError(f"{name}窗口必须满足 0 <= 起始 < 结束 <= 24，收到 ({s}, {e})")
        if windows_overlap(
            (self.evening_start_hour, self.evening_end_hour),
            (self.midday_start_hour, self.midday_end_hour),
        ):
            raise ValueError("晚高峰窗口与午间低谷窗口不能重叠")
        if self.seed < 0:
            raise ValueError("seed 不能为负数")

    @property
    def points_per_day(self) -> int:
        """每天时间序列点数（24*60 / interval_minutes）。"""
        return 1440 // self.interval_minutes

    @property
    def interval_hours(self) -> float:
        """单个时间步长对应的小时数（MW × h = MWh）。"""
        return self.interval_minutes / 60.0

    @property
    def n_points(self) -> int:
        """总时间点数。"""
        return int(self.days) * self.points_per_day

    @property
    def evening_window(self) -> tuple[int, int]:
        """晚高峰窗口元组。"""
        return (self.evening_start_hour, self.evening_end_hour)

    @property
    def midday_window(self) -> tuple[int, int]:
        """午间低谷窗口元组。"""
        return (self.midday_start_hour, self.midday_end_hour)
