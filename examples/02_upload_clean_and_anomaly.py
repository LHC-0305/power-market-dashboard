"""示例 2：模拟“示例 CSV 导出 → 上传解析 → 列映射与清洗守恒 → 异常识别与日间回放”全流程。

演示“手脏数据”（人为注入无效时间、重复时间、非数字文本、负功率坏值与短缺失），
展示守恒对账公式 `原始缺失 = 已插值 + 剩余缺失` 逐项归零，以及负电价保留不截断原则。
本脚本仅打印结果到终端，不向当前工作目录写入任何文件。
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from power_market.anomaly import detect_anomalous_days, replay_day
from power_market.config import CSV_PIPELINE_DEMO_LABEL
from power_market.data import (
    clean_market_dataframe,
    guess_column_mapping,
    load_csv_bytes,
    sample_csv_bytes,
)
from power_market.reporting import to_csv_bytes
from power_market.stats import overview_kpis


def main() -> None:
    """Run dirty-CSV cleaning conservation and replay demonstration."""
    print("=" * 78)
    print("示例 2：上传 CSV 清洗守恒与异常日回放（含人为脏数据注入演示）")
    print(f"数据口径：{CSV_PIPELINE_DEMO_LABEL}")
    print("=" * 78)

    # 1) 生成内置 60 天演示数据并导出标准英文列名 CSV
    clean_csv_bytes = sample_csv_bytes(days=60, interval_minutes=60, seed=2025, start_date="2025-03-01")
    base_df = pd.read_csv(io.BytesIO(clean_csv_bytes))
    print(f"\n[1] 标准 60 天 CSV 共 {len(base_df)} 行，列：{list(base_df.columns)}")

    # 2) 人为注入脏数据，检验清洗器透明记账能力
    dirty = base_df.astype(object).copy()
    dirty.loc[5, "price"] = "abc"  # 非数字文本（1 点短缺失）
    dirty.loc[6, "price"] = np.nan  # 原始缺失（与上一行组成 2 点短缺失，<= max_interp_gap=4 可插值）
    dirty.loc[50:55, "price"] = "ERR"  # 连续 6 行长缺失（> 4 不插值，保留 NaN）
    dirty.loc[20, "load"] = -500.0  # 负荷负值物理坏数据 -> NaN
    dirty.loc[30, "price"] = -75.0  # 人为构造负电价 -> 必须保留，绝不截断！
    dirty.loc[70, "timestamp"] = "无效时间"  # 无效时间戳行 -> 剔除
    dup_row = dirty.loc[[15]].copy()  # 复制一条重复时间戳记录（保留首条）
    dirty = pd.concat([dirty, dup_row], ignore_index=True)
    dirty = dirty.sample(frac=1.0, random_state=7).reset_index(drop=True)  # 打乱顺序制造时间倒序

    raw_loaded = load_csv_bytes(to_csv_bytes(dirty))
    mapping = guess_column_mapping(list(raw_loaded.columns))
    print(f"\n[2] 自动识别列映射：{mapping}")
    clean_df, rep = clean_market_dataframe(raw_loaded, mapping, max_interp_gap=4, is_demo=True)

    print("\n[3] 清洗对账报告：")
    print(
        f"    原始行数 {rep.n_raw_rows} → 无效时间剔除 {rep.n_invalid_timestamp_rows}，重复时间剔除 {rep.n_duplicate_timestamp_rows} → 清洗后 {rep.n_clean_rows} 行"
    )
    print(
        f"    检测到时间倒序位置数 = {rep.n_timestamp_inversions_before_sort}，非数字单元格 = {rep.n_non_numeric_cells}，负功率坏值 = {rep.n_negative_power_cells}"
    )
    print(
        f"    短缺失插值合计 = {rep.n_interpolated_values}，未解析剩余缺失 = {rep.n_unresolved_missing_values}"
    )
    for col, before in rep.missing_before_interp_by_col.items():
        filled = rep.interpolated_by_col[col]
        after = rep.missing_after_interp_by_col[col]
        print(
            f"      {col:5s}：清洗前缺失 {before:3d} = 已插值 {filled:3d} + 剩余缺失 {after:3d}（残差 {before - filled - after}）"
        )
    residuals = rep.conservation_check()
    assert all(v == 0 for v in residuals.values()), f"守恒残差非零：{residuals}"
    print("    守恒恒等式全部成立（残差全为 0）")

    min_price_after = float(clean_df["price"].min())
    print(f"    人为注入的 -75 元/MWh 负电价在清洗后保留（全样本最低价 = {min_price_after:.2f} 元/MWh）")

    # 4) 有缺失时统计函数自动按有效配对掩码处理
    kpis = overview_kpis(clean_df)
    print("\n[4] 清洗后电价 KPI（有效样本掩码统计）：")
    print(
        f"    有效电价占比 {kpis['valid_price_share'] * 100:.2f}%，算术均价 {kpis['mean_price']:.2f}，负电价占比 {kpis['neg_price_share'] * 100:.2f}%"
    )

    anom = detect_anomalous_days(clean_df, threshold=2.5)
    s = anom.summary()
    print(
        f"\n[5] 阈值 2.5 下异常日：{s['n_anomaly_days']} / {s['n_days_evaluated']} 天（得分最高的前 3 天）："
    )
    top3 = anom.table.sort_values("anomaly_score", ascending=False).head(3)
    anom_dates = anom.table.loc[anom.table["is_anomaly"], "date"].tolist()
    for _, r in top3.iterrows():
        print(
            f"      {str(r['date'])[:10]}：得分 {r['anomaly_score']:.3f}，驱动 {r['top_driver_label']}，日均电价 {r['price_mean']:.2f}"
        )

    target = str(top3.iloc[0]["date"])[:10]
    rep_day = replay_day(clean_df, target, exclude_dates=anom_dates)
    print(
        f"\n[6] 异常日 {target} 回放（基线样本 {rep_day['baseline_n_days']} 天，模式 {rep_day['baseline_mode']}）："
    )
    print(
        f"    当日均价 {rep_day['target_mean_price']:.2f} vs 基线日均值均值 {rep_day['baseline_mean_of_means']:.2f} "
        f"（偏离 {rep_day['mean_price_deviation']:+.2f} 元/MWh），日内 [{rep_day['target_min_price']:.2f}, {rep_day['target_max_price']:.2f}]"
    )
    print("\n示例 2 完成：所有清洗守恒断言通过，未写入任何本地文件。")


if __name__ == "__main__":
    main()
