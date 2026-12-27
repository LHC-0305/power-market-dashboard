"""Unit tests for KPI identities, capture price pairing, merit-order, seasonality and reconciliation."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from power_market.config import SEASON_ORDER, MarketConfig
from power_market.data import generate_demo_market
from power_market.features import ensure_time_columns
from power_market.stats import (
    DEFAULT_MERIT_ORDER_BINS,
    DEFAULT_MIN_BIN_SAMPLES,
    capture_metrics,
    daily_price_summary,
    dashboard_kpi_cards,
    diurnal_profile,
    heatmap_matrix,
    merit_order_curve,
    monthly_summary,
    overview_kpis,
    price_duration_curve,
    season_summary,
    select_representative_week,
    top_spread_days,
    weighted_average,
)


def test_weighted_average_paired_mask_and_zero_weight():
    v = pd.Series([100.0, 200.0, 300.0])
    w = pd.Series([1.0, np.nan, 3.0])
    assert weighted_average(v, w) == pytest.approx(250.0)
    v2 = pd.Series([100.0, np.nan, 300.0])
    w2 = pd.Series([1.0, 50.0, 3.0])
    assert weighted_average(v2, w2) == pytest.approx(250.0)
    assert math.isnan(weighted_average(pd.Series([1.0, 2.0]), pd.Series([0.0, 0.0])))
    assert math.isnan(weighted_average(pd.Series([np.nan, np.nan]), pd.Series([1.0, 2.0])))


def test_overview_kpis_exact_hand_calculation():
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2025-01-01 10:00:00",
                    "2025-01-01 11:00:00",
                    "2025-01-01 18:00:00",
                    "2025-01-01 19:00:00",
                ]
            ),
            "price": [100.0, 200.0, 300.0, -50.0],
            "load": [10.0, 20.0, 10.0, 10.0],
        }
    )
    k = overview_kpis(df, interval_minutes=60, evening_window=(18, 21), midday_window=(10, 15))
    assert k["n_rows"] == 4 and k["n_valid_price"] == 4
    assert k["mean_price"] == pytest.approx(137.5)  # (100+200+300-50)/4
    # Weighted = (1000 + 4000 + 3000 - 500) / 50 = 7500 / 50 = 150
    assert k["load_weighted_price"] == pytest.approx(150.0)
    assert k["load_weighted_minus_arithmetic"] == pytest.approx(12.5)
    assert k["min_price"] == -50.0 and k["max_price"] == 300.0
    assert k["neg_price_count"] == 1 and k["neg_price_share"] == pytest.approx(0.25)
    assert k["neg_price_hours"] == pytest.approx(1.0)
    assert k["mean_daily_spread"] == pytest.approx(350.0)  # 300 - (-50)
    assert k["n_days_total"] == 1 and k["n_days_valid_price"] == 1
    assert k["midday_mean_price"] == pytest.approx(150.0)  # hours 10,11
    assert k["evening_mean_price"] == pytest.approx(125.0)  # hours 18,19: (300-50)/2
    assert k["evening_minus_midday_spread"] == pytest.approx(-25.0)
    assert k["interval_hours_used"] == pytest.approx(1.0)
    assert k["total_load_energy_mwh"] == pytest.approx(50.0)


def test_overview_kpis_15min_energy_scaling():
    ts = pd.date_range("2025-06-01 10:00:00", periods=4, freq="15min")
    df = pd.DataFrame({"timestamp": ts, "price": [100.0] * 4, "load": [200.0] * 4})
    k = overview_kpis(df, interval_minutes=15)
    assert k["neg_price_hours"] == 0.0
    assert k["total_load_energy_mwh"] == pytest.approx(200.0)  # 4 intervals * 0.25h * 200 MW
    assert k["interval_hours_used"] == pytest.approx(0.25)


def test_overview_kpis_default_demo_matches_locked_benchmark(benchmark):
    k = benchmark["kpis"]
    assert k["mean_price"] == pytest.approx(358.1343289954338, abs=1e-9)
    assert k["mean_daily_spread"] == pytest.approx(329.44029643835614, abs=1e-9)
    assert k["load_weighted_price"] == pytest.approx(364.31692368242744, abs=1e-9)
    assert k["evening_mean_price"] == pytest.approx(488.15617022831054, abs=1e-9)
    assert k["midday_mean_price"] == pytest.approx(246.13882575342467, abs=1e-9)
    assert k["evening_minus_midday_spread"] == pytest.approx(242.01734447488587, abs=1e-9)
    assert k["neg_price_share"] == pytest.approx(0.01449771689497717, abs=1e-12)
    assert k["load_weighted_price"] > k["mean_price"]  # peak load coincides with higher prices


def test_capture_metrics_hand_check_and_pair_mask():
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2025-01-01 10:00", "2025-01-01 11:00", "2025-01-01 12:00"]),
            "price": [300.0, 100.0, 50.0],
            "load": [20.0, 20.0, 20.0],
            "pv": [0.0, 5.0, 10.0],
        }
    )
    c = capture_metrics(df, "pv", interval_minutes=60)
    assert c["capture_price"] == pytest.approx(1000.0 / 15.0)
    assert c["arithmetic_mean_price"] == pytest.approx(150.0)
    assert c["capture_rate"] == pytest.approx(4.0 / 9.0)
    assert c["capture_discount"] == pytest.approx(1000.0 / 15.0 - 150.0)
    assert c["total_output_energy_mwh"] == pytest.approx(15.0)
    assert c["weighted_energy_mwh_pairs"] == pytest.approx(15.0)
    assert c["mean_to_max_ratio"] == pytest.approx(0.5)

    # Pairing discipline: when price is NaN at row 1, row 1's output energy excluded from weighted pair sum
    df2 = df.copy()
    df2.loc[1, "price"] = np.nan
    c2 = capture_metrics(df2, "pv", interval_minutes=60)
    assert c2["n_valid_pairs"] == 2
    assert c2["capture_price"] == pytest.approx(50.0)  # (300*0 + 50*10)/10
    assert c2["weighted_energy_mwh_pairs"] == pytest.approx(10.0)
    assert c2["total_output_energy_mwh"] == pytest.approx(15.0)  # total output still accounts row 1
    assert c2["arithmetic_mean_price"] == pytest.approx(175.0)  # mean of 300 and 50


def test_capture_metrics_never_fabricates_missing_component(demo_df):
    with pytest.raises(ValueError):
        capture_metrics(demo_df[["timestamp", "price", "load"]], "pv")
    with pytest.raises(ValueError):
        capture_metrics(demo_df, "nonexistent_col")
    lw = capture_metrics(demo_df, "load")
    k = overview_kpis(demo_df)
    assert lw["capture_price"] == pytest.approx(k["load_weighted_price"], abs=1e-10)
    # capture_rate 定义统一为 capture_price / 算术均价；对负荷自身而言即“负荷加权/算术均价”溢价率（>1 表示负荷偏峰段）
    assert lw["capture_rate"] == pytest.approx(k["load_weighted_price"] / k["mean_price"], abs=1e-12)
    assert lw["capture_rate"] > 1.0


def test_default_capture_benchmark_values(benchmark):
    pv = benchmark["capture_pv"]
    wd = benchmark["capture_wind"]
    assert pv["capture_price"] == pytest.approx(250.69081649835405, abs=1e-8)
    assert pv["capture_rate"] == pytest.approx(0.699991026276485, abs=1e-10)
    assert pv["capture_discount"] == pytest.approx(-107.44351249707975, abs=1e-8)
    assert wd["capture_rate"] > 0.98 and pv["capture_rate"] < wd["capture_rate"]


def test_overlapping_windows_rejected_by_kpi_and_daily_summary(demo_df):
    with pytest.raises(ValueError):
        overview_kpis(demo_df, evening_window=(12, 16), midday_window=(10, 15))
    with pytest.raises(ValueError):
        daily_price_summary(demo_df, evening_window=(12, 16), midday_window=(10, 15))


def test_daily_price_summary_non_negative_spread_and_identity(demo_df):
    d = daily_price_summary(demo_df)
    assert len(d) == 365
    assert (d["daily_spread"] >= 0).all()
    assert np.allclose(d["daily_spread"], d["price_max"] - d["price_min"], atol=1e-9)
    assert float(d["daily_spread"].mean()) == pytest.approx(
        overview_kpis(demo_df)["mean_daily_spread"], abs=1e-10
    )


def test_price_duration_curve_monotone_and_consistent_top_quantile(demo_df):
    pdc = price_duration_curve(demo_df)
    prices = pdc["price"].to_numpy(dtype=float)
    exc = pdc["exceedance_pct"].to_numpy(dtype=float)
    assert len(prices) == len(demo_df)
    assert (np.diff(prices) <= 1e-9).all()  # non-increasing sorted curve
    assert np.all(np.diff(exc) > 0)
    assert float(prices[0]) == pytest.approx(float(demo_df["price"].max()))
    assert float(prices[-1]) == pytest.approx(float(demo_df["price"].min()))


def test_heatmap_matrix_shape_and_origin_consistency(demo_df):
    hm = heatmap_matrix(demo_df, "price")
    assert hm.shape == (365, 24)
    assert list(hm.columns) == list(range(24))
    # First cell corresponds to first date hour 0 in enriched data
    f = ensure_time_columns(demo_df)
    d0 = f["date"].iloc[0]
    manual = float(f.loc[(f["date"] == d0) & (f["hour"] == 0), "price"].mean())
    assert float(hm.iloc[0, 0]) == pytest.approx(manual, abs=1e-12)


def test_monthly_summary_12_months_and_sample_weight_reconciliation(demo_df):
    m = monthly_summary(demo_df)
    assert len(m) == 12 and sorted(m["month"].tolist()) == list(range(1, 13))
    assert set(m["month_label"]) == {f"{i}月" for i in range(1, 13)}
    mcol = "mean_price" if "mean_price" in m.columns else "price_mean"
    wcol = "n_valid_price" if "n_valid_price" in m.columns else "count"
    weighted_mean = float(np.sum(m[mcol] * m[wcol]) / np.sum(m[wcol]))
    full_mean = float(demo_df["price"].mean())
    assert weighted_mean == pytest.approx(full_mean, abs=1e-10)
    assert float(m[mcol].iloc[0]) == pytest.approx(
        float(demo_df.loc[demo_df["timestamp"].dt.month == 1, "price"].mean()), abs=1e-10
    )


def test_season_summary_order_and_sample_coverage(demo_df):
    s = season_summary(demo_df)
    assert set(s["season"]).issubset(set(SEASON_ORDER))
    wcol = "n_valid_price" if "n_valid_price" in s.columns else ("count" if "count" in s.columns else None)
    if wcol:
        assert int(s[wcol].sum()) == len(demo_df)


def test_diurnal_profile_hourly_reconciliation(demo_df):
    prof = diurnal_profile(demo_df)
    assert len(prof) == 24 and (prof["n_points"] == 365).all()
    assert np.allclose(prof["hour_frac"], np.arange(24, dtype=float))
    assert (prof["price_p10"] <= prof["price_mean"] + 50).all()  # sanity envelope check non-strict bounds
    weighted = float(np.sum(prof["price_mean"] * prof["n_points"]) / np.sum(prof["n_points"]))
    assert weighted == pytest.approx(float(demo_df["price"].mean()), abs=1e-10)
    # Grouped profile
    g = diurnal_profile(demo_df, group_col="is_weekend")
    assert len(g) == 48 and set(g["is_weekend"].unique()) == {True, False}
    assert int(g["n_points"].sum()) == len(demo_df)


def test_top_spread_days_sorted_and_exact_min_max_times(demo_df):
    top = top_spread_days(demo_df, top_n=5)
    assert len(top) == 5
    sp = top["daily_spread"].to_numpy()
    assert (np.diff(sp) <= 1e-12).all()
    assert top.iloc[0]["min_time"] and top.iloc[0]["max_time"]
    dsum = daily_price_summary(demo_df)
    assert top.iloc[0]["daily_spread"] == pytest.approx(float(dsum["daily_spread"].max()), abs=1e-10)


def test_select_representative_week_brute_force_rule_verified(demo_df):
    info = select_representative_week(demo_df)
    assert info["kind"] == "pv"
    start = pd.Timestamp(info["start"])
    end = pd.Timestamp(info["end_exclusive"])
    assert start.day_of_week == 0 and (end - start) == pd.Timedelta(days=7)
    assert info["short_rule"] == "日均光伏出力最高完整周"
    assert info["label"] == "2025-05-12 至 2025-05-18"
    # Independent brute-force verification over every full Mon-Sun week
    f = ensure_time_columns(demo_df)
    weeks = []
    first_monday = f["timestamp"].min().normalize()
    first_monday = first_monday + pd.Timedelta(days=(7 - first_monday.day_of_week) % 7)
    last_ts = f["timestamp"].max()
    wk_start = first_monday
    while wk_start + pd.Timedelta(days=7) <= last_ts + pd.Timedelta(minutes=1):
        sub = f.loc[(f["timestamp"] >= wk_start) & (f["timestamp"] < wk_start + pd.Timedelta(days=7))]
        if len(sub) == 168:
            weeks.append((float(sub["pv"].mean()), wk_start))
        wk_start += pd.Timedelta(days=7)
    best_mean, best_start = max(weeks, key=lambda t: t[0])
    assert start == best_start
    selected_slice = f.loc[(f["timestamp"] >= start) & (f["timestamp"] < end)]
    assert len(selected_slice) == 168
    assert float(selected_slice["pv"].mean()) == pytest.approx(best_mean, abs=1e-12)
    assert start == pd.Timestamp("2025-05-12")


def test_select_representative_week_short_sample_fallback():
    df = generate_demo_market(MarketConfig(days=3, seed=1))
    info = select_representative_week(df)
    assert info["kind"] == "fallback_first_days"
    assert info["short_rule"] == "首日覆盖区间"
    assert pd.Timestamp(info["start"]) == pd.Timestamp("2025-01-01")
    assert pd.Timestamp(info["end_exclusive"]) == pd.Timestamp("2025-01-04")
    assert info["label"] == "2025-01-01 至 2025-01-03"


def test_merit_order_curve_bins_and_refuses_without_net_load(demo_df):
    mo, info = merit_order_curve(demo_df, n_bins=DEFAULT_MERIT_ORDER_BINS)
    assert info["n_bins_populated"] == 20
    assert info["min_bin_count"] >= DEFAULT_MIN_BIN_SAMPLES
    assert int(mo["count"].sum()) == len(demo_df)
    assert np.all(np.diff(mo["nl_mean_gw"].to_numpy()) >= 0)
    pcol = next(c for c in ("price_mean", "mean_price") if c in mo.columns)
    # Rank correlation without scipy: explicit pure-NumPy average-rank Spearman (pandas rank cross-check)
    from power_market.correlation import spearman_corr

    rank_corr = spearman_corr(mo["nl_mean_gw"].to_numpy(dtype=float), mo[pcol].to_numpy(dtype=float))
    manual_rank_pearson = float(
        mo["nl_mean_gw"].rank(method="average").corr(mo[pcol].rank(method="average"), method="pearson")
    )
    assert rank_corr == pytest.approx(manual_rank_pearson, abs=1e-14)
    assert float(info["spearman_bin_mean_vs_price"]) == pytest.approx(rank_corr, abs=1e-14)
    assert rank_corr > 0.99
    assert float(mo["count"].min()) == float(info["min_bin_count"])
    assert info["point_coverage_share"] == pytest.approx(1.0)

    with pytest.raises(ValueError):
        merit_order_curve(demo_df[["timestamp", "price", "load"]])


def test_merit_order_rejects_degenerate_inputs():
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=50, freq="1h"),
            "price": [1.0] * 50,
            "net_load": [5.0] * 50,
        }
    )
    with pytest.raises(ValueError):
        merit_order_curve(df, n_bins=10)
    small = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=5, freq="1h"),
            "price": [1, 2, 3, 4, 5],
            "net_load": [10, 20, 30, 40, 50],
        }
    )
    with pytest.raises(ValueError):
        merit_order_curve(small, n_bins=10, min_samples_per_bin=3)


def test_dashboard_kpi_cards_structure_and_default_values(benchmark):
    cards = dashboard_kpi_cards(benchmark["kpis"], benchmark["capture_pv"], benchmark["capture_wind"])
    assert len(cards) == 6
    assert all(set(c.keys()) >= {"key", "label", "value", "help"} for c in cards)
    labels = [c["label"] for c in cards]
    assert "平均电价 (元/MWh)" in labels and "光伏电价捕获率" in labels
    vals = {c["label"]: c["value"] for c in cards}
    assert vals["有效样本点数"] == "8,760"
    assert vals["平均电价 (元/MWh)"] == "358.13"
    assert vals["光伏电价捕获率"] == "70.00%"
