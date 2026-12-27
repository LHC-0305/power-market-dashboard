"""Unit tests for correlation matrices, SVD OLS regression, collinearity handling and anomaly detection."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from power_market.anomaly import (
    DAILY_FEATURE_LABELS,
    DEFAULT_ANOMALY_FEATURES,
    DEFAULT_ANOMALY_THRESHOLD,
    MAD_CONSISTENCY_CONSTANT,
    daily_feature_table,
    detect_anomalous_days,
    replay_day,
    robust_zscore,
)
from power_market.correlation import (
    CORR_METHODS,
    average_ranks,
    correlation_label,
    correlation_matrix,
    ols_price_regression,
    pearson_corr,
    spearman_corr,
)
from power_market.features import ensure_time_columns


def test_correlation_constants_and_labels():
    assert set(CORR_METHODS) == {"pearson", "spearman"}
    assert correlation_label("net_load") != "net_load"
    assert isinstance(correlation_label("price"), str) and len(correlation_label("price")) >= 2
    # Pure-NumPy average ranks & exact hand-calculated Spearman with ties (scipy-free):
    # x=[1,2,2,4] -> ranks [1,2.5,2.5,4], devs [-1.5,0,0,1.5], ssx=4.5
    # y=[1,2,3,3] -> ranks [1,2,3.5,3.5], devs [-1.5,-0.5,1,1], ssy=4.5, cross=3.75 -> r = 3.75/4.5 = 5/6
    assert np.allclose(average_ranks(np.array([1.0, 2.0, 2.0, 4.0])), [1.0, 2.5, 2.5, 4.0])
    assert np.allclose(average_ranks(np.array([10.0, 5.0, 10.0, 20.0])), [2.5, 1.0, 2.5, 4.0])
    assert spearman_corr([1, 2, 2, 4], [1, 2, 3, 3]) == pytest.approx(5.0 / 6.0, abs=1e-15)
    assert spearman_corr([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0, abs=1e-15)
    assert spearman_corr([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0, abs=1e-15)
    assert math.isnan(spearman_corr([2, 2, 2], [1, 2, 3]))
    assert math.isnan(spearman_corr([1, np.nan], [1, 2]))
    assert pearson_corr([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0, abs=1e-15)
    # Toy matrix with ties + NaN + constant column vs independent pandas-rank Pearson reference
    toy = pd.DataFrame(
        {
            "price": [1.0, 2.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0],
            "load": [10.0, 20.0, 20.0, 30.0, np.nan, 40.0, 50.0, 60.0, 70.0],
            "pv": [5.0] * 9,
        }
    )
    cs = correlation_matrix(toy, columns=("price", "load", "pv"), method="spearman", min_periods=3)
    sub_pl = toy[["price", "load"]].dropna()
    ref_pl = float(sub_pl["price"].rank(method="average").corr(sub_pl["load"].rank(method="average")))
    assert cs.loc["price", "load"] == pytest.approx(ref_pl, abs=1e-14)
    assert cs.loc["load", "price"] == cs.loc["price", "load"]
    assert math.isnan(cs.loc["pv", "price"]) and math.isnan(cs.loc["pv", "pv"])


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_correlation_matrix_symmetry_bounds_and_diagonal(enriched_df, method):
    c = correlation_matrix(enriched_df, method=method)
    assert "price" in c.columns and "net_load" in c.columns
    assert list(c.index) == list(c.columns)
    vals = c.to_numpy(dtype=float)
    assert np.all(np.abs(vals - vals.T) < 1e-14)
    assert np.all(np.abs(np.diag(vals) - 1.0) < 1e-14)
    off_diag = vals[~np.eye(len(vals), dtype=bool)]
    assert np.all(off_diag >= -1.0 - 1e-12) and np.all(off_diag <= 1.0 + 1e-12)
    assert float(c.loc["price", "net_load"]) > 0.8


def test_correlation_matrix_rejects_unknown_method(enriched_df):
    with pytest.raises(ValueError):
        correlation_matrix(enriched_df, method="kendall_bad")


def test_pearson_and_spearman_relationships_on_demo(benchmark):
    # Direct matrix lookup to be explicit about orientation; benchmark fixture sanity check
    assert benchmark["corr_pearson"] is not None
    from power_market.config import MarketConfig
    from power_market.data import generate_demo_market

    df = generate_demo_market(MarketConfig())
    # Raw df lacks net_load: correlation_matrix only correlates existing columns, never fabricates net_load
    c_raw = correlation_matrix(df[["timestamp", "price", "load"]], method="pearson")
    assert list(c_raw.columns) == ["price", "load"]
    c = correlation_matrix(ensure_time_columns(df), method="pearson")
    assert "net_load" in c.columns
    assert c.loc["price", "pv"] < -0.5
    assert c.loc["price", "load"] > 0.3
    assert c.loc["price", "net_load"] == pytest.approx(0.8875, abs=1e-3)


def test_ols_recovers_exact_noiseless_linear_model():
    rng = np.random.default_rng(0)
    n = 300
    x1 = rng.normal(100.0, 20.0, size=n)
    x2 = rng.uniform(0.0, 50.0, size=n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "price": 50.0 + 0.5 * x1 - 2.0 * x2})
    res = ols_price_regression(df, features=("x1", "x2"), target="price")
    assert res.params.loc["intercept"] == pytest.approx(50.0, abs=1e-8)
    assert res.params.loc["x1"] == pytest.approx(0.5, abs=1e-10)
    assert res.params.loc["x2"] == pytest.approx(-2.0, abs=1e-10)
    assert res.r_squared == pytest.approx(1.0, abs=1e-12)
    assert res.adjusted_r_squared == pytest.approx(1.0, abs=1e-12)
    assert res.residual_std_error < 1e-8
    assert res.n_obs == n and res.n_dropped_na_rows == 0
    assert set(res.standardized_betas.keys()) == {"x1", "x2"}


def test_ols_default_benchmark_parameters_and_standardized_betas(benchmark):
    o = benchmark["ols"]
    assert o["r_squared"] == pytest.approx(0.8061585, abs=1e-6)
    assert o["adjusted_r_squared"] < o["r_squared"]
    assert o["params"]["intercept"] == pytest.approx(120.7649, abs=1e-3)
    # params 原始单位为 元/(MWh·MW)；乘以 1000 换算为图 3D 标注的 元/(MWh·GW)
    assert o["params"]["load"] * 1000.0 == pytest.approx(23.10, abs=0.01)
    assert o["params"]["pv"] * 1000.0 == pytest.approx(-30.15, abs=0.01)
    assert o["params"]["wind"] * 1000.0 == pytest.approx(-25.66, abs=0.01)
    assert o["params"]["load"] == pytest.approx(0.023102730155964153, abs=1e-14)
    assert o["params"]["pv"] == pytest.approx(-0.030149913380968677, abs=1e-14)
    assert o["params"]["wind"] == pytest.approx(-0.02565501212149327, abs=1e-14)
    sb = o["standardized_betas"]
    assert "intercept" not in sb
    assert sb["load"] == pytest.approx(0.5042, abs=1e-3)
    assert sb["pv"] == pytest.approx(-0.8523, abs=1e-3)
    assert sb["wind"] == pytest.approx(-0.2727, abs=1e-3)
    assert o["condition_number_standardized"] > 1.0 and math.isfinite(o["condition_number_standardized"])
    # PV standardized effect dominates load in magnitude
    assert abs(sb["pv"]) > abs(sb["load"]) > abs(sb["wind"])


def test_ols_variance_decomposition_predict_and_to_dict(enriched_df):
    res = ols_price_regression(enriched_df, features=("load", "pv", "wind"))
    assert abs(res.variance_decomposition_residual()) < 1e-9
    assert res.ss_total == pytest.approx(res.ss_reg + res.ss_res, rel=1e-12)
    assert res.df_resid == res.n_obs - len(res.features) - 1
    d = res.to_dict()
    assert d["condition_number"] == res.condition_number
    assert d["condition_number_standardized"] == res.condition_number_standardized
    assert isinstance(d["params"], dict) and isinstance(d["std_errors"], dict)
    # Manual prediction on first 200 rows
    head = enriched_df.head(200)
    manual = np.full(len(head), float(res.params.loc["intercept"]))
    for k in res.features:
        manual = manual + float(res.params.loc[k]) * head[k].to_numpy(dtype=float)
    pred = res.predict(head).to_numpy(dtype=float)
    assert np.max(np.abs(pred - manual)) < 1e-9


def test_ols_univariate_r2_equals_squared_pearson_r(demo_df):
    for col in ("load", "pv", "wind"):
        res = ols_price_regression(demo_df, features=(col,))
        r = float(demo_df["price"].corr(demo_df[col], method="pearson"))
        assert res.r_squared == pytest.approx(r * r, abs=1e-12)


def test_ols_collinear_net_load_and_constant_and_missing_dropped(demo_df):
    f = ensure_time_columns(demo_df).copy()
    f["const_zero"] = 5.0
    res = ols_price_regression(f, features=("load", "pv", "wind", "net_load", "const_zero", "missing_col"))
    assert "net_load" in res.dropped_collinear
    assert "const_zero" in res.dropped_constant
    assert "missing_col" in res.dropped_missing
    assert res.features == ("load", "pv", "wind")
    assert np.isfinite(res.r_squared) and res.r_squared > 0.7
    assert "条件" in res.notes or "共线" in res.notes or "因果" in res.notes


def test_ols_all_features_unusable_raises_value_error(demo_df):
    with pytest.raises(ValueError):
        ols_price_regression(demo_df, features=("missing_a", "missing_b"))


def test_ols_handles_na_rows_count_honestly(demo_df):
    d = demo_df.head(500).copy()
    d.loc[10:14, "load"] = np.nan  # 5 rows NaN
    res = ols_price_regression(d, features=("load", "pv"))
    assert res.n_dropped_na_rows >= 5
    assert res.n_obs + res.n_dropped_na_rows == len(d)
    assert np.isfinite(res.r_squared)


def test_robust_zscore_mad_hand_calculation_and_nan_preserved():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 100.0, np.nan])
    z, info = robust_zscore(s)
    assert info["method"] == "mad"
    assert info["median"] == 3.0 and info["mad"] == 1.0
    assert z.iloc[0] == pytest.approx((1.0 - 3.0) / (MAD_CONSISTENCY_CONSTANT * 1.0))
    assert math.isnan(z.iloc[5])


def test_robust_zscore_three_degenerate_modes():
    # Case 1: MAD == 0 but std > 0 -> std_fallback around mean
    s1 = pd.Series([0.0, 0.0, 0.0, 0.0, 10.0])
    z1, i1 = robust_zscore(s1)
    assert i1["method"] == "std_fallback"
    assert np.all(np.isfinite(z1.to_numpy()))
    # Case 2: all identical -> constant_zero_z, all valid z = 0
    s2 = pd.Series([5.0, 5.0, 5.0])
    z2, i2 = robust_zscore(s2)
    assert i2["method"] == "constant_zero_z" and (z2 == 0.0).all()
    # Case 3: all missing -> all_missing, z all NaN (never 0)
    s3 = pd.Series([np.nan, np.nan])
    z3, i3 = robust_zscore(s3)
    assert i3["method"] == "all_missing" and z3.isna().all()


def test_daily_feature_table_columns_and_labels(demo_df):
    t = daily_feature_table(demo_df)
    assert len(t) == 365 and len(DAILY_FEATURE_LABELS) == 11
    for k in DAILY_FEATURE_LABELS:
        assert k in t.columns, f"缺少日特征列 {k}"
    assert (t["price_max"] >= t["price_mean"]).all() and (t["price_min"] <= t["price_mean"]).all()


def test_detect_anomaly_default_benchmark_and_scale_methods(default_anomaly, benchmark):
    s = default_anomaly.summary()
    assert s["n_days_total"] == 365 and s["n_days_evaluated"] == 365
    assert s["n_anomaly_days"] == 8 and s["anomaly_day_share"] == pytest.approx(8 / 365)
    assert s["max_score"] == pytest.approx(3.6108, abs=1e-3)
    assert default_anomaly.threshold == DEFAULT_ANOMALY_THRESHOLD == 3.0
    assert default_anomaly.features == DEFAULT_ANOMALY_FEATURES
    assert default_anomaly.feature_stats["price_max"]["method"] == "mad"
    assert default_anomaly.feature_stats["price_std"]["method"] == "mad"
    # Majority of days have zero negative price -> MAD=0 -> honest std_fallback disclosed
    assert default_anomaly.feature_stats["neg_price_share"]["method"] == "std_fallback"
    anom_dates = default_anomaly.table.loc[default_anomaly.table["is_anomaly"], "date"]
    assert pd.Timestamp("2025-04-20") in set(anom_dates)


def test_detect_anomaly_formula_hand_verified_against_z_columns(default_anomaly):
    t = default_anomaly.table
    zcols = [f"z_{f}" for f in default_anomaly.features]
    manual_score = np.sqrt((t[zcols] ** 2).mean(axis=1, skipna=True))
    valid = t["anomaly_score"].notna()
    assert np.allclose(t.loc[valid, "anomaly_score"], manual_score[valid], atol=1e-12)
    assert ((t["anomaly_score"] >= default_anomaly.threshold) == t["is_anomaly"]).all()
    # Top driver label matches argmax |z| on every valid row
    abs_z = t[[f"z_{f}" for f in default_anomaly.features]].abs()
    for idx in t.index[:50]:
        best_f = default_anomaly.features[int(np.argmax(abs_z.loc[idx].to_numpy()))]
        assert t.loc[idx, "top_driver_label"] == DAILY_FEATURE_LABELS[best_f]


def test_detect_anomaly_single_feature_score_equals_abs_z(demo_df):
    res = detect_anomalous_days(demo_df, features=("price_max",), threshold=2.5)
    assert np.allclose(res.table["anomaly_score"], res.table["z_price_max"].abs(), atol=1e-12)


def test_detect_anomaly_threshold_monotonicity_and_high_threshold_zero(demo_df):
    r2 = detect_anomalous_days(demo_df, threshold=2.0)
    r4 = detect_anomalous_days(demo_df, threshold=4.0)
    r99 = detect_anomalous_days(demo_df, threshold=99.0)
    assert r2.summary()["n_anomaly_days"] >= 8 >= r4.summary()["n_anomaly_days"]
    assert r99.summary()["n_anomaly_days"] == 0 and r99.summary()["anomaly_day_share"] == 0.0


def test_detect_anomaly_invalid_arguments_raise_value_error(demo_df):
    for bad_kw in (
        {"threshold": 0},
        {"threshold": -1.0},
        {"threshold": float("nan")},
        {"features": ()},
        {"features": ("price_max", "price_max")},
        {"features": ("not_a_real_feature",)},
    ):
        with pytest.raises(ValueError):
            detect_anomalous_days(demo_df, **bad_kw)


def test_replay_day_baseline_excludes_target_and_anomalies(demo_df, default_anomaly):
    target = "2025-04-20"
    anom_dates = default_anomaly.table.loc[default_anomaly.table["is_anomaly"], "date"].tolist()
    rep = replay_day(demo_df, target, exclude_dates=anom_dates)
    assert rep["baseline_n_days"] == 365 - len(anom_dates) == 357
    assert pd.Timestamp(rep["date"]).normalize() == pd.Timestamp(target)
    tbl = rep["table"]
    for col in ("hour_frac", "baseline_p25", "baseline_p50", "baseline_p75", "price"):
        assert col in tbl.columns
    sub = tbl.dropna(subset=["baseline_p25", "baseline_p50", "baseline_p75"])
    assert len(sub) > 0
    assert (sub["baseline_p25"] <= sub["baseline_p50"]).all()
    assert (sub["baseline_p50"] <= sub["baseline_p75"]).all()
    day_mean = float(
        demo_df.loc[
            pd.to_datetime(demo_df["timestamp"]).dt.normalize() == pd.Timestamp(target), "price"
        ].mean()
    )
    assert rep["target_mean_price"] == pytest.approx(day_mean, abs=1e-9)
    assert "baseline_mean_of_means" in rep and math.isfinite(rep["mean_price_deviation"])
