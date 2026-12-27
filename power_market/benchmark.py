"""默认演示基准实跑引擎：产出 README 表格、KPI、恒等式对账与 check_strings 的唯一数据源。

所有数字均来自当前环境真实运行 `generate_demo_market` 与统计/回归/异常函数；
不硬编码任何结果数值。`benchmark_results.json` 由脚本持久化，测试与 `--check` 校验逐字一致。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from power_market.anomaly import (
    DEFAULT_ANOMALY_FEATURES,
    DEFAULT_ANOMALY_THRESHOLD,
    detect_anomalous_days,
    replay_day,
)
from power_market.config import (
    CSV_PIPELINE_DEMO_LABEL,
    DEMO_DATA_LABEL,
    PARAM_BADGE,
    UPLOAD_DATA_LABEL,
    MarketConfig,
    __version__,
)
from power_market.correlation import correlation_matrix, ols_price_regression
from power_market.data import (
    clean_market_dataframe,
    generate_demo_market,
    guess_column_mapping,
    load_csv_bytes,
    sample_csv_bytes,
)
from power_market.features import describe_dataset_coverage
from power_market.reporting import sanitize_json
from power_market.stats import (
    DEFAULT_MERIT_ORDER_BINS,
    DEFAULT_MIN_BIN_SAMPLES,
    capture_metrics,
    daily_price_summary,
    dashboard_kpi_cards,
    diurnal_profile,
    fmt_num,
    fmt_pct,
    heatmap_matrix,
    merit_order_curve,
    monthly_summary,
    overview_kpis,
    price_duration_curve,
    season_summary,
    top_spread_days,
)


def _md_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    """构造标准 Markdown 表格行列表（表头、分隔行、数据行）。"""
    sep = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return lines


def run_benchmark(
    cfg: MarketConfig | None = None,
    evening_window: tuple[int, int] | None = None,
    midday_window: tuple[int, int] | None = None,
    anomaly_threshold: float = DEFAULT_ANOMALY_THRESHOLD,
    anomaly_features: tuple[str, ...] = DEFAULT_ANOMALY_FEATURES,
    n_bins: int = DEFAULT_MERIT_ORDER_BINS,
    min_bin_samples: int = DEFAULT_MIN_BIN_SAMPLES,
    corr_method: str = "pearson",
) -> dict:
    """执行完整默认演示基准分析并返回可 JSON 序列化结果字典（含 Markdown 表格与恒等式残差）。"""
    cfg = cfg or MarketConfig()
    if evening_window is None:
        evening_window = cfg.evening_window
    if midday_window is None:
        midday_window = cfg.midday_window

    # 1. 完整走一遍“生成演示序列 → 导出标准 CSV → 重新上传解析清洗”闭环，验证清洗守恒与无损往返
    raw_demo = generate_demo_market(cfg)
    csv_bytes = sample_csv_bytes(
        days=cfg.days,
        interval_minutes=cfg.interval_minutes,
        seed=cfg.seed,
        start_date=cfg.start_date,
    )
    loaded_raw = load_csv_bytes(csv_bytes)
    mapping = guess_column_mapping(list(loaded_raw.columns))
    df, clean_rep = clean_market_dataframe(loaded_raw, mapping, max_interp_gap=4, is_demo=True)
    conserved = clean_rep.conservation_check()
    conservation_max_abs = max((abs(v) for v in conserved.values()), default=0)

    roundtrip_diff: dict[str, float] = {}
    for col in ("price", "load", "pv", "wind"):
        roundtrip_diff[col] = float(np.max(np.abs(df[col].to_numpy() - raw_demo[col].to_numpy())))

    # 2. 核心 KPI、捕获电价、月度/季节/典型日、持续曲线、Top 价差日
    kpis = overview_kpis(df, cfg.interval_minutes, evening_window, midday_window)
    capture_pv = capture_metrics(df, "pv", cfg.interval_minutes) if "pv" in df.columns else None
    capture_wind = capture_metrics(df, "wind", cfg.interval_minutes) if "wind" in df.columns else None
    capture_load = capture_metrics(df, "load", cfg.interval_minutes)
    ui_kpis = dashboard_kpi_cards(kpis, capture_pv, capture_wind)
    monthly_df = monthly_summary(df, cfg.interval_minutes, evening_window, midday_window)
    seasons_df = season_summary(df, evening_window, midday_window)
    diurnal_df = diurnal_profile(df)
    heatmap_mat = heatmap_matrix(df, "price")
    duration_df = price_duration_curve(df)
    top5_df = top_spread_days(df, top_n=5, evening_window=evening_window, midday_window=midday_window)

    # 3. 相关矩阵与 OLS（多特征 + 单特征 R²=r² 恒等式核验）
    corr_p = correlation_matrix(df, method="pearson")
    corr_s = correlation_matrix(df, method="spearman")
    corr_active = correlation_matrix(df, method=corr_method)
    ols = ols_price_regression(df, features=("load", "pv", "wind"))
    single_ols_r2: dict[str, float] = {}
    for feat in ("load", "pv", "wind", "net_load"):
        if feat in df.columns:
            single_ols_r2[feat] = ols_price_regression(df, features=(feat,)).r_squared

    # 4. 净负荷 Merit-order 分箱曲线
    mo_df, mo_info = merit_order_curve(df, n_bins=n_bins, min_samples_per_bin=min_bin_samples)

    # 5. 异常日识别与 Top-1 回放
    anom = detect_anomalous_days(
        df,
        features=anomaly_features,
        threshold=anomaly_threshold,
        evening_window=evening_window,
        midday_window=midday_window,
    )
    anom_dict = anom.to_dict(top_n=10)
    if len(anom.anomaly_days) > 0:
        replay_target = anom.anomaly_days.iloc[0]["date"]
    else:
        valid_s = anom.table.dropna(subset=["anomaly_score"]).sort_values("anomaly_score", ascending=False)
        replay_target = valid_s.iloc[0]["date"] if len(valid_s) > 0 else df["date"].min()
    replay_info = replay_day(
        df,
        replay_target,
        evening_window=evening_window,
        midday_window=midday_window,
        exclude_dates=list(anom.anomaly_days["date"]),
    )
    replay_summary = {k: v for k, v in replay_info.items() if k != "table"}

    # 6. 可复算恒等式对账（全部为实算残差）
    m_price = monthly_df["mean_price"].to_numpy(dtype=float)
    m_n = monthly_df["n_valid_price"].to_numpy(dtype=float)
    monthly_recon = float(np.sum(m_price * m_n) / np.sum(m_n))
    monthly_recon_diff = abs(monthly_recon - kpis["mean_price"]) / max(1.0, abs(kpis["mean_price"]))

    univar_max_diff = max(abs(single_ols_r2[f] - float(corr_p.loc["price", f]) ** 2) for f in single_ols_r2)
    corr_sym_diff = float(np.max(np.abs(corr_p.to_numpy() - corr_p.to_numpy().T)))
    pred_head = ols.predict(df).iloc[:200].to_numpy(dtype=float)
    manual_head = np.full(len(pred_head), float(ols.params.loc["intercept"]), dtype=float)
    head_df = df.iloc[:200]
    for f in ols.features:
        manual_head = manual_head + float(ols.params.loc[f]) * head_df[f].to_numpy(dtype=float)
    predict_diff = float(np.max(np.abs(pred_head - manual_head)))

    daily_tbl = daily_price_summary(df, evening_window, midday_window)
    daily_sp_min = float(daily_tbl["daily_spread"].min())
    dur_arr = duration_df["price"].to_numpy(dtype=float)
    duration_monotone = bool(np.all(np.diff(dur_arr) <= 1e-9))
    ols_rel_var_err = ols.variance_decomposition_residual() / max(ols.ss_total, 1.0)

    # 7.5 微型手算示例（真实调用核心函数计算 4 行负荷价格与 3 行光伏出力，与手算分数核对）
    toy_w_df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01 00:00:00", periods=4, freq="h"),
            "price": [100.0, 200.0, 300.0, -50.0],
            "load": [10.0, 20.0, 10.0, 10.0],
        }
    )
    toy_w_kpis = overview_kpis(toy_w_df, 60, (18, 21), (10, 15))
    toy_w_arith = float(np.mean([100.0, 200.0, 300.0, -50.0]))  # 550/4 = 137.5
    toy_w_lw = float((100 * 10 + 200 * 20 + 300 * 10 + (-50) * 10) / 50)  # 7500/50 = 150.0
    toy_cap_df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-06-01 11:00:00", periods=3, freq="h"),
            "price": [300.0, 100.0, 50.0],
            "load": [20.0, 20.0, 20.0],
            "pv": [0.0, 5.0, 10.0],
        }
    )
    toy_cap = capture_metrics(toy_cap_df, "pv", 60)
    toy_cap_hand = (300 * 0 + 100 * 5 + 50 * 10) / (0 + 5 + 10)  # 1000/15 = 66.666666...
    toy_rate_hand = toy_cap_hand / ((300.0 + 100.0 + 50.0) / 3.0)  # (1000/15) / 150 = 4/9 ≈ 44.4444%

    hand_check = {
        "toy_w_arith": toy_w_arith,
        "toy_w_lw": toy_w_lw,
        "toy_w_func_arith": float(toy_w_kpis["mean_price"]),
        "toy_w_func_lw": float(toy_w_kpis["load_weighted_price"]),
        "toy_w_arith_hand_diff": abs(toy_w_arith - float(toy_w_kpis["mean_price"])),
        "toy_w_lw_hand_diff": abs(toy_w_lw - float(toy_w_kpis["load_weighted_price"])),
        "toy_cap_price_hand": toy_cap_hand,
        "toy_cap_price_func": float(toy_cap["capture_price"]),
        "toy_cap_price_hand_diff": abs(toy_cap_hand - float(toy_cap["capture_price"])),
        "toy_cap_rate_hand": toy_rate_hand,
        "toy_cap_rate_func": float(toy_cap["capture_rate"]),
        "toy_cap_rate_hand_diff": abs(toy_rate_hand - float(toy_cap["capture_rate"])),
    }

    checks = {
        "clean_conservation_max_abs_residual": int(conservation_max_abs),
        "clean_expected_rows_match": int(len(df) == int(cfg.n_points)),
        "csv_roundtrip_max_abs_diff": {k: float(v) for k, v in roundtrip_diff.items()},
        "load_capture_equals_load_weighted_abs_diff": abs(
            capture_load["capture_price"] - kpis["load_weighted_price"]
        ),
        "ols_variance_decomposition_rel_residual": float(ols_rel_var_err),
        "univariate_r2_equals_pearson_r_squared_max_abs_diff": float(univar_max_diff),
        "corr_matrix_symmetry_max_abs_diff": corr_sym_diff,
        "ols_predict_vs_manual_first200_max_abs_diff": predict_diff,
        "monthly_sample_weighted_reconciliation_rel_diff": float(monthly_recon_diff),
        "daily_spread_min_value": daily_sp_min,
        "daily_spread_all_non_negative": bool(daily_sp_min >= 0.0),
        "duration_curve_monotone_non_increasing": duration_monotone,
        "heatmap_shape_rows_cols": [int(heatmap_mat.shape[0]), int(heatmap_mat.shape[1])],
        "hand_check_max_abs_diff": float(
            max(
                hand_check["toy_w_arith_hand_diff"],
                hand_check["toy_w_lw_hand_diff"],
                hand_check["toy_cap_price_hand_diff"],
                hand_check["toy_cap_rate_hand_diff"],
            )
        ),
    }

    # 7. 默认上传示例 CSV（21 天春季窗口）独立实测指标
    sample_bytes = sample_csv_bytes()
    sample_loaded = load_csv_bytes(sample_bytes)
    sample_clean, sample_rep = clean_market_dataframe(
        sample_loaded, guess_column_mapping(list(sample_loaded.columns)), max_interp_gap=4, is_demo=True
    )
    sample_kpis = overview_kpis(sample_clean, 60.0, evening_window, midday_window)
    sample_info = {
        "start_date": sample_clean["timestamp"].min().strftime("%Y-%m-%d"),
        "end_date": sample_clean["timestamp"].max().strftime("%Y-%m-%d"),
        "n_rows": int(len(sample_clean)),
        "neg_price_count": int(sample_kpis["neg_price_count"]),
        "neg_price_share": float(sample_kpis["neg_price_share"]),
        "mean_price": float(sample_kpis["mean_price"]),
        "mean_daily_spread": float(sample_kpis["mean_daily_spread"]),
        "max_price": float(sample_kpis["max_price"]),
        "csv_byte_size": int(len(sample_bytes)),
        "conservation_max_abs": int(max(abs(v) for v in sample_rep.conservation_check().values())),
    }

    # 8. README 同源 Markdown 表格（README 逐字嵌入，--check 与测试逐字断言）
    readme_tables: dict[str, list[str]] = {}
    readme_tables["kpi"] = _md_table(
        ["核心指标", "默认演示基准值", "口径与说明"],
        [[c["label"], c["value"], c["help"]] for c in ui_kpis],
    )

    extra_kpi_rows = [
        ["电价中位数 P50 (元/MWh)", fmt_num(kpis["median_price"]), "与均值差异反映分布偏度"],
        [
            "P90 电价 / P10 电价 (元/MWh)",
            f"{fmt_num(kpis['p90_price'])} / {fmt_num(kpis['p10_price'])}",
            "十分位分位数（线性插值）",
        ],
        ["P90−P10 稳健价差 (元/MWh)", fmt_num(kpis["p10_p90_spread"]), "剔除首尾各 10% 极端值后的主体价差"],
        [
            "电价最低 / 最高值 (元/MWh)",
            f"{fmt_num(kpis['min_price'])} / {fmt_num(kpis['max_price'])}",
            f"价格上下限假设 [{cfg.floor_price:.0f}, {cfg.cap_price:.0f}]",
        ],
        [
            "晚峰窗口均价 (元/MWh)",
            fmt_num(kpis["evening_mean_price"]),
            f"小时 ∈ [{kpis['evening_start_hour']}, {kpis['evening_end_hour']})",
        ],
        [
            "午谷窗口均价 (元/MWh)",
            fmt_num(kpis["midday_mean_price"]),
            f"小时 ∈ [{kpis['midday_start_hour']}, {kpis['midday_end_hour']})",
        ],
        [
            "负荷加权均价 (元/MWh)",
            fmt_num(kpis["load_weighted_price"]),
            "Σ(p·L)/ΣL（成对非缺失），比算术均价高 " + fmt_num(kpis["load_weighted_minus_arithmetic"]),
        ],
        [
            "总用电量 / 最大负荷",
            f"{fmt_num(kpis['total_load_energy_mwh'], 0)} MWh / {fmt_num(kpis['peak_load_mw'], 0)} MW",
            f"按步长 Δt={kpis['interval_hours_used']:.2f} h 折算",
        ],
        [
            "覆盖自然日数 / 有效电价天数",
            f"{kpis['n_days_total']} / {kpis['n_days_valid_price']}",
            f"时间范围 {clean_rep.start_time[:10]} 至 {clean_rep.end_time[:10]}",
        ],
    ]
    readme_tables["kpi_extra"] = _md_table(["扩展统计指标", "数值", "口径"], extra_kpi_rows)

    readme_tables["hand_check"] = _md_table(
        ["手算示例（函数实跑 vs 手算公式）", "输入序列", "手算过程与结果", "核心函数返回"],
        [
            [
                "负荷加权均价 vs 算术均价",
                "电价 `[100, 200, 300, -50]`，负荷 `[10, 20, 10, 10]`（每小时）",
                f"算术 `550/4 = {fmt_num(toy_w_arith)}`；加权 `7500/50 = {fmt_num(toy_w_lw)}`",
                f"`mean_price = {toy_w_kpis['mean_price']:.2f}`，`load_weighted_price = {toy_w_kpis['load_weighted_price']:.2f}`",
            ],
            [
                "光伏捕获电价与捕获率",
                "电价 `[300, 100, 50]`，光伏出力 `[0, 5, 10]` MW（各 1h）",
                f"捕获价 `1000/15 = {toy_cap_hand:.4f}`；算术均价 `150`；捕获率 `4/9 = {fmt_pct(toy_rate_hand)}`",
                f"`capture_price = {toy_cap['capture_price']:.4f}`，`capture_rate = {toy_cap['capture_rate']:.4f}`",
            ],
        ],
    )

    cap_rows = []
    for label, cap in (("光伏", capture_pv), ("风电", capture_wind)):
        if cap is not None:
            cap_rows.append(
                [
                    label,
                    fmt_num(cap["capture_price"]),
                    fmt_pct(cap["capture_rate"]),
                    fmt_num(cap["capture_discount"]),
                    fmt_pct(cap["mean_to_max_ratio"]),
                ]
            )
    readme_tables["capture"] = _md_table(
        [
            "电源类型",
            "捕获电价 Σ(p·q)/Σq (元/MWh)",
            "捕获率（捕获价/算术均价）",
            "相对算术均价折让 (元/MWh)",
            "出力均值/最大出力比",
        ],
        cap_rows,
    )

    corr_labels_cn = {"load": "系统负荷", "pv": "光伏出力", "wind": "风电出力", "net_load": "净负荷"}
    corr_rows = []
    for k in ("load", "pv", "wind", "net_load"):
        if k in corr_p.columns:
            corr_rows.append(
                [
                    corr_labels_cn.get(k, k),
                    f"{corr_p.loc['price', k]:+.4f}",
                    f"{corr_s.loc['price', k]:+.4f}",
                    f"{single_ols_r2.get(k, float('nan')):.4f}",
                ]
            )
    readme_tables["corr_price"] = _md_table(
        ["解释变量（与电价两两相关）", "Pearson r", "Spearman ρ", "一元 OLS R²（应等于 r²）"],
        corr_rows,
    )

    ols_rows = []
    for name in ols.params.index:
        label = "截距 (Intercept)" if name == "intercept" else f"{corr_labels_cn.get(name, name)} [{name}]"
        sb_txt = "—" if name == "intercept" else f"{ols.standardized_betas[name]:+.4f}"
        slope_txt = (
            f"{ols.params.loc[name] * 1000:+.4f}" if name != "intercept" else f"{ols.params.loc[name]:+.4f}"
        )
        ols_rows.append(
            [
                label,
                fmt_num(ols.params.loc[name], 6),
                fmt_num(ols.std_errors.loc[name], 6),
                fmt_num(ols.t_stats.loc[name], 2),
                sb_txt,
                slope_txt,
            ]
        )
    readme_tables["ols"] = _md_table(
        [
            "回归项（因变量=电价）",
            "系数 b",
            "标准误 SE",
            "t 统计量",
            "标准化系数 β_std",
            "斜率换算（每 GW 为 元/MWh）",
        ],
        ols_rows,
    )

    a_s = anom_dict["summary"]
    readme_tables["anomaly"] = _md_table(
        ["异常识别指标", "实测结果"],
        [
            ["入选异常特征", "、".join(anom.features)],
            ["异常判定阈值 threshold", f"{anom.threshold:.2f}"],
            ["参与评估自然日数 / 样本总日数", f"{a_s['n_days_evaluated']} / {a_s['n_days_total']}"],
            ["判为异常天数", str(a_s["n_anomaly_days"])],
            ["异常日占比（占参与评估天数）", fmt_pct(a_s["anomaly_day_share"])],
            [
                "异常得分均值 / 中位数 / 最大值",
                f"{fmt_num(a_s['mean_score'], 3)} / {fmt_num(a_s['median_score'], 3)} / {fmt_num(a_s['max_score'], 3)}",
            ],
        ],
    )

    a_top_rows = []
    for rec in anom_dict["top_anomaly_days"][:5]:
        a_top_rows.append(
            [
                str(rec["date"])[:10],
                fmt_num(rec["anomaly_score"], 3),
                str(rec["top_driver_label"]),
                fmt_num(rec["price_mean"]),
                fmt_num(rec["daily_spread"]),
                fmt_pct(rec["neg_price_share"]),
            ]
        )
    readme_tables["anomaly_top5"] = _md_table(
        [
            "异常日（按得分前 5）",
            "异常得分",
            "首要驱动因素",
            "当日均价 (元/MWh)",
            "日内价差 (元/MWh)",
            "负电价占比",
        ],
        a_top_rows if a_top_rows else [["（当前参数 0 异常日）", "—", "—", "—", "—", "—"]],
    )

    mo_rows = []
    for _, r in mo_df.iterrows():
        mo_rows.append(
            [
                f"{r['nl_mean_gw']:.2f}",
                str(int(r["count"])),
                fmt_num(r["price_mean"]),
                f"{fmt_num(r['price_p10'])} ~ {fmt_num(r['price_p90'])}",
            ]
        )
    readme_tables["merit"] = _md_table(
        ["净负荷分箱均值 (GW)", "箱内样本点数", "平均电价 (元/MWh)", "电价 P10–P90 (元/MWh)"],
        mo_rows,
    )
    readme_tables["merit_summary"] = _md_table(
        ["Merit-order 分箱口径指标", "实测值"],
        [
            ["请求分箱数 / 实际保留分箱数", f"{mo_info['n_bins_requested']} / {mo_info['n_bins_populated']}"],
            ["单箱最少 / 最大样本数", f"{mo_info['min_bin_count']} / {mo_info['max_bin_count']}"],
            ["保留样本覆盖率", fmt_pct(mo_info["point_coverage_share"])],
            ["净负荷范围 (GW)", f"{fmt_num(mo_info['nl_min_gw'], 2)} ~ {fmt_num(mo_info['nl_max_gw'], 2)}"],
            ["箱均值-电价 Spearman ρ", f"{mo_info['spearman_bin_mean_vs_price']:.4f}"],
        ],
    )

    season_rows = []
    for _, r in seasons_df.iterrows():
        season_rows.append(
            [
                str(r["season"]),
                str(int(r["n_points"])),
                fmt_num(r["mean_price"]),
                fmt_pct(r["neg_price_share"]),
                fmt_num(r["evening_minus_midday_spread"]),
                fmt_num(r["mean_daily_spread"]),
            ]
        )
    readme_tables["season"] = _md_table(
        [
            "季节",
            "样本点数",
            "算术均价 (元/MWh)",
            "负电价占比",
            "晚峰−午谷价差 (元/MWh)",
            "日均峰谷价差 (元/MWh)",
        ],
        season_rows,
    )

    top_sp_rows = []
    for _, r in top5_df.iterrows():
        top_sp_rows.append(
            [
                str(r["date"]),
                f"{fmt_num(r['price_min'])}（{r['min_time']}）",
                f"{fmt_num(r['price_max'])}（{r['max_time']}）",
                fmt_num(r["daily_spread"]),
                fmt_num(r["price_mean"]),
            ]
        )
    readme_tables["top_spread"] = _md_table(
        [
            "日期",
            "最低价及时刻 (元/MWh)",
            "最高价及时刻 (元/MWh)",
            "日内峰谷价差 (元/MWh)",
            "当日均价 (元/MWh)",
        ],
        top_sp_rows,
    )

    rt = checks["csv_roundtrip_max_abs_diff"]
    readme_tables["identity"] = _md_table(
        ["对账恒等式 / 守恒规则", "实算残差或校验值", "判定"],
        [
            [
                "清洗缺失单元格守恒 `原始缺失 = 插值填补 + 残余缺失`（逐列最大绝对残差）",
                str(checks["clean_conservation_max_abs_residual"]),
                "PASS" if checks["clean_conservation_max_abs_residual"] == 0 else "FAIL",
            ],
            [
                "演示序列 → CSV → 上传清洗重读 最大绝对误差（4 个数值列最大者）",
                fmt_num(max(rt.values()), 8),
                "PASS（无损位级一致）" if max(rt.values()) == 0.0 else "CHECK",
            ],
            [
                "负荷捕获电价 `Σ(p·L)/ΣL` ≡ 负荷加权均价（绝对差）",
                f"{checks['load_capture_equals_load_weighted_abs_diff']:.2e}",
                "PASS" if checks["load_capture_equals_load_weighted_abs_diff"] < 1e-10 else "FAIL",
            ],
            [
                "OLS 方差分解 `|SST − (SSR + SSE)| / SST`（相对残差）",
                f"{checks['ols_variance_decomposition_rel_residual']:.2e}",
                "PASS" if checks["ols_variance_decomposition_rel_residual"] < 1e-10 else "FAIL",
            ],
            [
                "一元含截距回归 `R² = Pearson r²` 四特征最大绝对差",
                f"{checks['univariate_r2_equals_pearson_r_squared_max_abs_diff']:.2e}",
                "PASS" if checks["univariate_r2_equals_pearson_r_squared_max_abs_diff"] < 1e-10 else "FAIL",
            ],
            [
                "相关系数矩阵对称性 `max|R − R^T|`",
                f"{checks['corr_matrix_symmetry_max_abs_diff']:.2e}",
                "PASS" if checks["corr_matrix_symmetry_max_abs_diff"] < 1e-12 else "FAIL",
            ],
            [
                "`predict()` 与逐行手算前 200 样本最大绝对差",
                f"{checks['ols_predict_vs_manual_first200_max_abs_diff']:.2e}",
                "PASS" if checks["ols_predict_vs_manual_first200_max_abs_diff"] < 1e-9 else "FAIL",
            ],
            [
                "月度均价按当月有效点数加权还原全样本均价（相对差）",
                f"{checks['monthly_sample_weighted_reconciliation_rel_diff']:.2e}",
                "PASS" if checks["monthly_sample_weighted_reconciliation_rel_diff"] < 1e-10 else "FAIL",
            ],
            [
                "日内价差非负恒成立 / 持续曲线单调非增",
                f"{'是' if checks['daily_spread_all_non_negative'] else '否'} / {'是' if checks['duration_curve_monotone_non_increasing'] else '否'}",
                "PASS"
                if (
                    checks["daily_spread_all_non_negative"]
                    and checks["duration_curve_monotone_non_increasing"]
                )
                else "FAIL",
            ],
            [
                "微型手算示例与核心函数返回值最大绝对误差（4 项手算值）",
                f"{checks['hand_check_max_abs_diff']:.2e}",
                "PASS" if checks["hand_check_max_abs_diff"] < 1e-12 else "FAIL",
            ],
        ],
    )

    readme_tables["sample_csv"] = _md_table(
        ["内置上传示例 CSV 指标（可直接下载后上传测试）", "实测值"],
        [
            ["默认生成窗口（春季光伏高出力期）", f"{sample_info['start_date']} 至 {sample_info['end_date']}"],
            ["数据行数（60 分钟颗粒度）", f"{sample_info['n_rows']:,} 行"],
            [
                "负电价小时数 / 占比",
                f"{sample_info['neg_price_count']} 小时 / {fmt_pct(sample_info['neg_price_share'])}",
            ],
            [
                "算术均价 / 最高电价 (元/MWh)",
                f"{fmt_num(sample_info['mean_price'])} / {fmt_num(sample_info['max_price'])}",
            ],
            ["日均日内峰谷价差 (元/MWh)", fmt_num(sample_info["mean_daily_spread"])],
            ["清洗缺失守恒最大残差", str(sample_info["conservation_max_abs"])],
        ],
    )

    full_corr_rows = []
    cols_c = list(corr_active.columns)
    for r_c in cols_c:
        full_corr_rows.append(
            [corr_labels_cn.get(r_c, r_c if r_c != "price" else "电价")]
            + [
                f"{corr_active.loc[r_c, c]:.4f}" if pd.notna(corr_active.loc[r_c, c]) else "缺失"
                for c in cols_c
            ]
        )
    corr_hdr_cn = {"price": "电价", **corr_labels_cn}
    readme_tables["corr_matrix"] = _md_table(
        ["变量"] + [corr_hdr_cn.get(c, c) for c in cols_c],
        full_corr_rows,
    )

    method_cn = "Pearson" if corr_method == "pearson" else "Spearman"
    extra_findings = {
        "pv_corr_price": float(corr_p.loc["price", "pv"]) if "pv" in corr_p.columns else None,
        "net_load_corr_price": float(corr_p.loc["price", "net_load"])
        if "net_load" in corr_p.columns
        else None,
        "net_load_spearman_merit": float(mo_info["spearman_bin_mean_vs_price"]),
        "replay_top_date": replay_summary["date"],
        "replay_top_mean_price": replay_summary["target_mean_price"],
        "replay_baseline_mean": replay_summary["baseline_mean_of_means"],
        "replay_deviation": replay_summary["mean_price_deviation"],
        "replay_driver_label": str(
            anom.anomaly_days.iloc[0]["top_driver_label"]
            if len(anom.anomaly_days) > 0
            else anom.table.sort_values("anomaly_score", ascending=False).iloc[0]["top_driver_label"]
        ),
        "ols_r_squared": float(ols.r_squared),
        "ols_adj_r_squared": float(ols.adjusted_r_squared),
        "ols_resid_std": float(ols.residual_std_error),
        "ols_condition_number": float(ols.condition_number),
        "ols_condition_number_standardized": float(ols.condition_number_standardized),
        "corr_method_cn": method_cn,
    }
    readme_tables["replay_highlight"] = _md_table(
        ["回放摘要项", "实测值"],
        [
            ["回放目标日期", extra_findings["replay_top_date"]],
            ["首要驱动因素", extra_findings["replay_driver_label"]],
            ["当日平均电价 (元/MWh)", fmt_num(extra_findings["replay_top_mean_price"])],
            ["正常基线均值 (元/MWh)", fmt_num(extra_findings["replay_baseline_mean"])],
            [
                "相对基线偏离 (元/MWh)",
                fmt_num(extra_findings["replay_deviation"], 2)
                if extra_findings["replay_deviation"] >= 0
                else f"-{fmt_num(abs(extra_findings['replay_deviation']), 2)}",
            ],
        ],
    )

    check_strings: dict[str, str] = {}
    for t_name, lines in readme_tables.items():
        for i, line in enumerate(lines[2:], start=1):
            check_strings[f"table::{t_name}::row{i}"] = line
    check_strings["badge::data_label"] = DEMO_DATA_LABEL
    check_strings["badge::pipeline_label"] = CSV_PIPELINE_DEMO_LABEL
    check_strings["badge::upload_label"] = UPLOAD_DATA_LABEL
    check_strings["meta::version"] = __version__
    check_strings["meta::corr_method_phrase"] = f"本基准相关系数矩阵口径为 {method_cn} 相关"
    check_strings["meta::r2_phrase"] = (
        f"多元 OLS 的 R² 为 {ols.r_squared:.4f}（调整 R² = {ols.adjusted_r_squared:.4f}）"
    )

    coverage = describe_dataset_coverage(df)
    result = {
        "version": __version__,
        "data_label": DEMO_DATA_LABEL,
        "csv_pipeline_label": CSV_PIPELINE_DEMO_LABEL,
        "param_badge": PARAM_BADGE,
        "config": {
            "start_date": cfg.start_date,
            "days": cfg.days,
            "interval_minutes": cfg.interval_minutes,
            "seed": cfg.seed,
            "peak_load_mw": cfg.peak_load_mw,
            "pv_capacity_mw": cfg.pv_capacity_mw,
            "wind_capacity_mw": cfg.wind_capacity_mw,
            "floor_price": cfg.floor_price,
            "cap_price": cfg.cap_price,
            "evening_window": list(evening_window),
            "midday_window": list(midday_window),
            "anomaly_threshold": anomaly_threshold,
            "anomaly_features": list(anomaly_features),
            "n_bins": n_bins,
            "min_bin_samples": min_bin_samples,
            "corr_method": corr_method,
        },
        "coverage": coverage,
        "clean_report": clean_rep.to_dict(),
        "kpis": kpis,
        "ui_kpis": ui_kpis,
        "capture_pv": capture_pv,
        "capture_wind": capture_wind,
        "capture_load": capture_load,
        "monthly": monthly_df.to_dict(orient="records"),
        "seasons": seasons_df.to_dict(orient="records"),
        "diurnal": diurnal_df.to_dict(orient="records"),
        "corr_pearson": corr_p.to_dict(orient="index"),
        "corr_spearman": corr_s.to_dict(orient="index"),
        "ols": ols.to_dict(),
        "single_feature_r2": single_ols_r2,
        "merit_order": {"bins": mo_df.to_dict(orient="records"), "info": mo_info},
        "anomaly": anom_dict,
        "replay_top": sanitize_json(replay_summary),
        "sample_csv_info": sample_info,
        "checks": sanitize_json(checks),
        "hand_check": hand_check,
        "extra_findings": sanitize_json(extra_findings),
        "readme_tables": readme_tables,
        "check_strings": check_strings,
    }
    return sanitize_json(result)


def build_check_strings(benchmark_result: dict) -> dict[str, str]:
    """从基准结果字典提取所有必须在 README 中逐字出现的校验字符串。"""
    return dict(benchmark_result["check_strings"])
