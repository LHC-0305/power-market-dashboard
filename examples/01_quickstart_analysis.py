"""示例 1：内置演示数据快速分析（电价统计、捕获电价、OLS 回归、异常日、导出与内存出图）。

运行方式（任意工作目录均可，本脚本不向磁盘写入任何文件）：
    python examples/01_quickstart_analysis.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from power_market.anomaly import detect_anomalous_days
from power_market.config import DEMO_DATA_LABEL, PARAM_BADGE, MarketConfig
from power_market.correlation import correlation_matrix, ols_price_regression
from power_market.data import generate_demo_market
from power_market.features import ensure_time_columns
from power_market.plots import (
    figure_to_png_bytes,
    plot_overview_timeseries_duration,
    plot_style,
)
from power_market.reporting import to_csv_bytes, to_excel_bytes, to_json_bytes
from power_market.stats import capture_metrics, monthly_summary, overview_kpis


def main() -> None:
    """Run end-to-end demo analysis and print reproducible summary figures."""
    print("=" * 78)
    print("示例 1：电力交易数据分析看板 — 内置演示数据快速上手")
    print(f"数据口径：{DEMO_DATA_LABEL}")
    print(f"{PARAM_BADGE}")
    print("=" * 78)

    cfg = MarketConfig(days=365, interval_minutes=60, seed=42)
    raw_df = generate_demo_market(cfg)
    f = ensure_time_columns(raw_df)
    kpis = overview_kpis(f)
    cap_pv = capture_metrics(f, "pv")
    cap_wind = capture_metrics(f, "wind")

    print(
        f"\n[1] 样本规模：{kpis['n_rows']:,} 点 / {kpis['n_days_total']} 天，时间步长 {kpis['interval_hours_used']:.2f} h"
    )
    print(
        f"    算术均价 = {kpis['mean_price']:.2f} 元/MWh，中位数 = {kpis['median_price']:.2f}，P10 = {kpis['p10_price']:.2f}，P90 = {kpis['p90_price']:.2f}"
    )
    print(
        f"    日均峰谷价差 = {kpis['mean_daily_spread']:.2f} 元/MWh，负电价占比 = {kpis['neg_price_share'] * 100:.2f}%（{kpis['neg_price_count']} 点）"
    )
    print(
        f"    晚峰 [{kpis['evening_start_hour']},{kpis['evening_end_hour']}) 均价 = {kpis['evening_mean_price']:.2f}，"
        f"午谷 [{kpis['midday_start_hour']},{kpis['midday_end_hour']}) 均价 = {kpis['midday_mean_price']:.2f}，"
        f"价差 = {kpis['evening_minus_midday_spread']:.2f} 元/MWh"
    )
    print(
        f"    负荷加权均价 = {kpis['load_weighted_price']:.2f}（较算术均价 {kpis['load_weighted_minus_arithmetic']:+.2f} 元/MWh）"
    )
    print(
        f"    光伏捕获电价 = {cap_pv['capture_price']:.2f}，捕获率 = {cap_pv['capture_rate'] * 100:.2f}%，折溢价 = {cap_pv['capture_discount']:+.2f} 元/MWh"
    )
    print(
        f"    风电捕获电价 = {cap_wind['capture_price']:.2f}，捕获率 = {cap_wind['capture_rate'] * 100:.2f}%，折溢价 = {cap_wind['capture_discount']:+.2f} 元/MWh"
    )

    corr = correlation_matrix(f, method="pearson")
    ols = ols_price_regression(f, features=("load", "pv", "wind"))
    print("\n[2] 相关与多元回归（注意：统计关联非因果，未做 HAC 稳健修正）：")
    print(
        f"    Pearson(price, net_load) = {corr.loc['price', 'net_load']:.4f}，Pearson(price, pv) = {corr.loc['price', 'pv']:.4f}"
    )
    print(
        f"    OLS R² = {ols.r_squared:.4f}，调整 R² = {ols.adjusted_r_squared:.4f}，残差标准误 = {ols.residual_std_error:.2f}"
    )
    for k in ("load", "pv", "wind"):
        print(
            f"      {k:5s}: 斜率 {ols.params.loc[k] * 1000:+.2f} 元/(MWh·GW)，标准化 β = {ols.standardized_betas[k]:+.4f}"
        )

    anom = detect_anomalous_days(f)
    s = anom.summary()
    print("\n[3] 异常交易日识别（MAD 稳健 Z + RMS）：")
    print(
        f"    阈值 {s['threshold']:.2f}，检出 {s['n_anomaly_days']}/{s['n_days_evaluated']} 天（{s['anomaly_day_share'] * 100:.2f}%），最高得分 {s['max_score']:.3f}"
    )
    top5 = anom.table.sort_values("anomaly_score", ascending=False).head(5)
    for _, row in top5.iterrows():
        d_str = str(row["date"])[:10] if "date" in row else str(row.name)
        print(f"      {d_str}：得分 {row['anomaly_score']:.3f}，首要驱动 {row['top_driver_label']}")

    m = monthly_summary(f)
    print("\n[4] 前 3 个月均价与样本量对账：")
    mcol = "mean_price" if "mean_price" in m.columns else "price_mean"
    for _, r in m.head(3).iterrows():
        print(
            f"      {r['month_label']}：均价 {r[mcol]:.2f} 元/MWh，负电价占比 {r['neg_price_share'] * 100:.2f}%"
        )

    csv_b = to_csv_bytes(raw_df)
    xlsx_b = to_excel_bytes(
        [("月度汇总", m)], metadata={"数据口径": DEMO_DATA_LABEL}, notes=["演示数据，非真实出清数据"]
    )
    json_b = to_json_bytes({"kpis": kpis, "ols": ols.to_dict(), "anomaly": anom.summary()})
    print(f"\n[5] 内存导出成功：CSV {len(csv_b):,} B，Excel {len(xlsx_b):,} B，JSON {len(json_b):,} B")

    with plot_style():
        fig = plot_overview_timeseries_duration(f, DEMO_DATA_LABEL)
        png_b = figure_to_png_bytes(fig)
        plt.close(fig)
    print(f"    内存渲染图 1 PNG 成功：{len(png_b):,} B（本脚本未向当前工作目录写入任何文件）")


if __name__ == "__main__":
    main()
