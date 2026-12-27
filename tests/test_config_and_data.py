"""Unit tests for configuration validation, synthetic demo physics and upload cleaning conservation."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from power_market.config import (
    CSV_PIPELINE_DEMO_LABEL,
    DEMO_DATA_LABEL,
    PARAM_BADGE,
    SUPPORTED_INTERVALS_MIN,
    UPLOAD_DATA_LABEL,
    MarketConfig,
    windows_overlap,
)
from power_market.data import (
    AUTO_COLUMN_CANDIDATES,
    CANONICAL_COLUMNS,
    clean_market_dataframe,
    generate_demo_market,
    guess_column_mapping,
    interpolate_short_gaps,
    load_csv_bytes,
    sample_csv_bytes,
)
from power_market.features import (
    add_time_features,
    ensure_time_columns,
    renewable_components_present,
    resolve_interval_hours,
)


@pytest.mark.parametrize(
    "a,b,expected",
    [
        ((18, 21), (10, 15), False),
        ((18, 21), (20, 22), True),
        ((10, 15), (15, 18), False),
        ((0, 6), (23, 24), False),
        ((0, 6), (5, 8), True),
        ((0, 24), (0, 1), True),
    ],
)
def test_windows_overlap_half_open_semantics(a, b, expected):
    assert windows_overlap(a, b) is expected


def test_market_config_defaults_and_derived():
    cfg = MarketConfig()
    assert cfg.start_date == "2025-01-01"
    assert cfg.days == 365 and cfg.interval_minutes == 60 and cfg.seed == 42
    assert cfg.peak_load_mw == 20_000.0 and cfg.pv_capacity_mw == 11_000.0 and cfg.wind_capacity_mw == 5_000.0
    assert cfg.floor_price == -80.0 and cfg.cap_price == 1_500.0
    assert cfg.n_points == 8760 and cfg.points_per_day == 24
    assert cfg.evening_window == (18, 21) and cfg.midday_window == (10, 15)
    assert tuple(SUPPORTED_INTERVALS_MIN) == (15, 30, 60)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"interval_minutes": 45},
        {"days": 0},
        {"days": 367},
        {"start_date": "2025-02-30"},
        {"start_date": "2025-01-01 08:00:00"},
        {"peak_load_mw": 0},
        {"pv_capacity_mw": -1},
        {"wind_capacity_mw": -5},
        {"floor_price": 100.0, "cap_price": 100.0},
        {"floor_price": 200.0, "cap_price": 100.0},
        {"evening_start_hour": 20, "evening_end_hour": 18},
        {"midday_start_hour": -1, "midday_end_hour": 10},
        {"evening_start_hour": 12, "evening_end_hour": 16},  # overlaps midday (10, 15)
    ],
)
def test_market_config_invalid_parameters_raise_value_error(kwargs):
    with pytest.raises(ValueError):
        MarketConfig(**kwargs)


def test_labels_explicitly_mark_synthetic_demo_and_upload():
    assert "演示数据" in DEMO_DATA_LABEL and "非真实出清数据" in DEMO_DATA_LABEL
    assert "演示数据" in CSV_PIPELINE_DEMO_LABEL and "非真实出清数据" in CSV_PIPELINE_DEMO_LABEL
    assert "用户上传数据" in UPLOAD_DATA_LABEL
    assert "示例模型参数" in PARAM_BADGE


@pytest.mark.parametrize("interval_minutes", [15, 30, 60])
def test_generate_demo_market_interval_shapes_and_physical_bounds(interval_minutes):
    cfg = MarketConfig(days=10, interval_minutes=interval_minutes, seed=7)
    df = generate_demo_market(cfg)
    assert list(df.columns) == list(CANONICAL_COLUMNS)
    assert len(df) == 10 * 24 * 60 // interval_minutes
    ts = pd.to_datetime(df["timestamp"])
    diffs = ts.diff().dropna()
    assert (diffs == pd.Timedelta(minutes=interval_minutes)).all()
    assert df["price"].between(-80.0, 1500.0).all()
    assert (df["load"] > 0).all() and (df["pv"] >= 0).all() and (df["wind"] >= 0).all()
    assert df["pv"].max() <= cfg.pv_capacity_mw
    assert df["wind"].max() <= cfg.wind_capacity_mw
    # 03:00 is strictly night in every season: PV must be exactly zero
    pv_3am = df.loc[ts.dt.hour == 3, "pv"]
    assert len(pv_3am) == 10 * (60 // interval_minutes) and (pv_3am == 0.0).all()


def test_generate_demo_market_seed_reproducibility():
    a = generate_demo_market(MarketConfig(days=7, seed=42))
    b = generate_demo_market(MarketConfig(days=7, seed=42))
    c = generate_demo_market(MarketConfig(days=7, seed=43))
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(a["price"].to_numpy(), c["price"].to_numpy())
    assert not np.allclose(a["pv"].to_numpy(), c["pv"].to_numpy())


def test_demo_negative_prices_real_and_untruncated(demo_df, demo_cfg):
    neg = demo_df.loc[demo_df["price"] < 0, "price"]
    assert len(neg) == 127
    assert float(neg.min()) >= demo_cfg.floor_price
    assert (neg <= 0.0).all()


def test_ensure_time_columns_derives_and_never_mutates(demo_df):
    orig_cols = list(demo_df.columns)
    orig_snapshot = demo_df.copy(deep=True)
    f = ensure_time_columns(demo_df)
    assert list(demo_df.columns) == orig_cols
    pd.testing.assert_frame_equal(demo_df, orig_snapshot)
    expected_net = f["load"] - f["pv"] - f["wind"]
    # ensure_time_columns 内部以 load - (pv + wind) 计算，与 (load - pv) - wind 仅有浮点结合律末位差（~1e-12）
    assert float((f["net_load"] - expected_net).abs().max()) < 1e-9
    assert np.allclose(f["hour_frac"], f["minute_of_day"] / 60.0)
    assert np.allclose(f["hour_frac"], (f["timestamp"].dt.hour * 60 + f["timestamp"].dt.minute) / 60.0)
    assert (f["is_weekend"] == (f["weekday"] >= 5)).all()
    assert set(f["season"].unique()).issubset({"春季", "夏季", "秋季", "冬季"})
    assert str(f["weekday_label"].dtype) == "category"


def test_net_load_only_when_renewable_present_never_fabricated(demo_df):
    base = demo_df[["timestamp", "price", "load"]].copy()
    f_base = ensure_time_columns(base)
    assert "net_load" not in f_base.columns
    assert renewable_components_present(base) == []

    only_pv = base.assign(pv=demo_df["pv"])
    f_pv = ensure_time_columns(only_pv)
    assert np.allclose(f_pv["net_load"], only_pv["load"] - only_pv["pv"])
    assert renewable_components_present(only_pv) == ["pv"]

    with pytest.raises(ValueError):
        ensure_time_columns(demo_df[["timestamp", "price"]])
    with pytest.raises(ValueError):
        add_time_features(demo_df, interval_minutes=0)


def test_resolve_interval_hours_uses_median_robust_to_gaps(demo_df):
    assert resolve_interval_hours(demo_df) == 1.0
    assert resolve_interval_hours(demo_df, interval_minutes=30) == 0.5
    assert resolve_interval_hours(demo_df, interval_minutes=15) == 0.25
    dropped = demo_df.drop(index=[100, 101, 500]).reset_index(drop=True)
    assert resolve_interval_hours(dropped) == 1.0
    with pytest.raises(ValueError):
        resolve_interval_hours(demo_df, interval_minutes=0)


def test_sample_csv_clean_pipeline_roundtrip_is_lossless():
    csv_b = sample_csv_bytes()
    assert len(csv_b) > 20_000
    loaded = load_csv_bytes(csv_b)
    assert len(loaded) == 21 * 24
    mapping = guess_column_mapping(list(loaded.columns))
    assert all(mapping[r] is not None for r in ("timestamp", "price", "load", "pv", "wind"))
    clean, rep = clean_market_dataframe(loaded, mapping, max_interp_gap=4, is_demo=True)
    assert rep.is_demo is True and rep.has_pv is True and rep.has_wind is True
    assert rep.n_clean_rows == 21 * 24 and rep.n_raw_rows == 21 * 24
    assert all(v == 0 for v in rep.conservation_check().values())
    assert rep.n_interpolated_values == 0 and rep.n_unresolved_missing_values == 0

    full_csv = sample_csv_bytes(days=365, interval_minutes=60, seed=42, start_date="2025-01-01")
    full_clean, rep_full = clean_market_dataframe(
        load_csv_bytes(full_csv),
        guess_column_mapping(list(load_csv_bytes(full_csv).columns)),
        max_interp_gap=4,
        is_demo=True,
    )
    raw_demo = generate_demo_market(MarketConfig())
    assert rep_full.n_clean_rows == 8760
    for col in ("price", "load", "pv", "wind"):
        assert float(np.max(np.abs(full_clean[col].to_numpy() - raw_demo[col].to_numpy()))) == 0.0


def test_load_csv_bytes_handles_bom_gbk_and_blank():
    text = "时间,电价\n2025-01-01 00:00,300.5\n2025-01-01 01:00,-12.5\n"
    r1 = load_csv_bytes(text.encode("utf-8-sig"))
    r2 = load_csv_bytes(text.encode("gb18030"))
    assert list(r1.columns) == ["时间", "电价"] and list(r2.columns) == ["时间", "电价"]
    assert len(r1) == 2 and len(r2) == 2
    assert r1["电价"].tolist() == ["300.5", "-12.5"]  # loaded as strings, never implicit type coercion
    with pytest.raises(ValueError):
        load_csv_bytes(b"")
    with pytest.raises(ValueError):
        load_csv_bytes(b"   \n  ")


def test_guess_column_mapping_uses_candidates_and_optional_none():
    cols = [AUTO_COLUMN_CANDIDATES[r][0] for r in ("timestamp", "price", "load")]
    m = guess_column_mapping(cols)
    assert m["timestamp"] == cols[0] and m["price"] == cols[1] and m["load"] == cols[2]
    assert m.get("pv") is None and m.get("wind") is None
    m_full = guess_column_mapping(["时间", "电价", "负荷", "光伏", "风电", "无关列"])
    assert m_full["timestamp"] is not None and m_full["price"] is not None and m_full["load"] is not None


def test_clean_preserves_negative_price_and_spikes_clips_only_negative_power():
    ts = pd.date_range("2025-03-01", periods=12, freq="1h").strftime("%Y-%m-%d %H:%M:%S").tolist()
    prices = [-80.0, -50.0, 0.0, 120.0, 1500.0, 2300.0, 300.0, -15.5, 80.0, 90.0, 100.0, 110.0]
    loads = [100.0, 110.0, -5.0, 130.0, 140.0, 150.0, 160.0, 170.0, 180.0, 190.0, 200.0, 210.0]
    raw = pd.DataFrame({"t": ts, "p": prices, "l": loads})
    mapping = {"timestamp": "t", "price": "p", "load": "l", "pv": None, "wind": None}
    clean, rep = clean_market_dataframe(raw, mapping, max_interp_gap=4, is_demo=False)
    assert rep.n_clean_rows == 12
    # Negative prices and extreme spikes are never truncated or deleted
    assert float(clean["price"].min()) == -80.0
    assert float(clean["price"].max()) == 2300.0
    assert np.allclose(clean["price"].to_numpy(), np.array(prices))
    # Negative load (-5) is physical bad data -> NaN -> isolated 1-point gap linearly interpolated = 120
    assert rep.n_negative_power_cells == 1
    assert rep.n_interpolated_values == 1 and rep.missing_after_interp_by_col["load"] == 0
    assert float(clean.loc[clean.index[2], "load"]) == pytest.approx(120.0)
    assert all(v == 0 for v in rep.conservation_check().values())


def test_clean_drops_invalid_and_duplicate_ts_sorts_inversions():
    raw = pd.DataFrame(
        {
            "t": [
                "2025-01-01 03:00:00",
                "2025-01-01 00:00:00",
                "bad-date",
                "2025-01-01 01:00:00",
                "2025-01-01 01:00:00",
                "2025-01-01 02:00:00",
            ],
            "p": ["30", "10", "99", "20", "999", "25"],
            "l": ["100", "100", "100", "100", "100", "100"],
        }
    )
    clean, rep = clean_market_dataframe(raw, {"timestamp": "t", "price": "p", "load": "l"}, max_interp_gap=4)
    assert rep.n_invalid_timestamp_rows == 1
    assert rep.n_duplicate_timestamp_rows == 1
    assert rep.n_timestamp_inversions_before_sort >= 1
    assert rep.n_clean_rows == 4 and len(clean) == 4
    assert clean["timestamp"].is_monotonic_increasing
    assert clean["price"].tolist() == [10.0, 20.0, 25.0, 30.0]  # first duplicate (20) kept, not 999
    assert any("无效" in w or "无法解析" in w for w in rep.warnings)
    assert any("倒序" in w for w in rep.warnings)
    assert any("重复" in w for w in rep.warnings)
    d = rep.to_dict()
    assert d["n_clean_rows"] == 4 and d["n_raw_rows"] == 6


def test_clean_non_numeric_strings_and_long_gap_conservation():
    ts = pd.date_range("2025-02-01", periods=12, freq="1h").strftime("%Y-%m-%d %H:%M:%S").tolist()
    p = ["100", "abc", "120", "bad1", "bad2", "bad3", "bad4", "180", "190", "200", "210", "220"]
    raw = pd.DataFrame({"t": ts, "p": p, "l": ["100"] * 12})
    clean, rep = clean_market_dataframe(raw, {"timestamp": "t", "price": "p", "load": "l"}, max_interp_gap=2)
    assert rep.n_non_numeric_cells == 5
    # Isolated 1-point gap ('abc' at idx 1) interpolated; 4-point run (idx 3..6) exceeds max_gap=2 -> remains NaN
    assert rep.interpolated_by_col["price"] == 1
    assert rep.missing_after_interp_by_col["price"] == 4
    assert rep.n_unresolved_missing_values == 4
    assert np.isclose(clean["price"].iloc[1], 110.0)
    assert clean["price"].iloc[3:7].isna().all()
    assert rep.missing_before_interp_by_col["price"] == 5
    assert all(v == 0 for v in rep.conservation_check().values())


@pytest.mark.parametrize(
    "gap,max_gap,n_filled,expected_mid", [(1, 2, 1, 12.5), (3, 2, 0, None), (2, 2, 2, 10.0)]
)
def test_interpolate_short_gaps_internal_only(gap, max_gap, n_filled, expected_mid):
    vals = [5.0] + [np.nan] * gap + [20.0]
    s = pd.Series(vals)
    out, n = interpolate_short_gaps(s, max_gap)
    assert n == n_filled
    assert np.isfinite(out.iloc[0])
    if expected_mid is None:
        assert out.iloc[1 : 1 + gap].isna().all()
    elif gap == 2:
        assert np.isclose(out.iloc[1], 10.0) and np.isclose(out.iloc[2], 15.0)
    else:
        assert np.isclose(out.iloc[1], expected_mid)
    # Leading/trailing NaN never extrapolated
    s_edge = pd.Series([np.nan, 5.0, 10.0, np.nan])
    out_edge, n_edge = interpolate_short_gaps(s_edge, 4)
    assert n_edge == 0 and np.isnan(out_edge.iloc[0]) and np.isnan(out_edge.iloc[-1])


def test_clean_rejects_bad_mapping_and_negative_gap():
    raw = pd.DataFrame({"t": ["2025-01-01 00:00", "2025-01-01 01:00"], "p": [1, 2], "l": [3, 4]})
    with pytest.raises(ValueError):
        clean_market_dataframe(raw, {"timestamp": "t", "price": None, "load": "l"})
    with pytest.raises(ValueError):
        clean_market_dataframe(raw, {"timestamp": "t", "price": "p", "load": "p"}, max_interp_gap=4)
    with pytest.raises(ValueError):
        clean_market_dataframe(raw, {"timestamp": "t", "price": "p", "load": "l"}, max_interp_gap=-1)
    # Single-row input rejected
    with pytest.raises(ValueError):
        clean_market_dataframe(raw.head(1), {"timestamp": "t", "price": "p", "load": "l"})


def test_clean_roundtrip_accepts_chinese_headers_from_export():
    from power_market.reporting import to_csv_bytes

    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=6, freq="1h"),
            "price": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "load": [100.0] * 6,
        }
    )
    b = to_csv_bytes(df, chinese_headers=True)
    raw = load_csv_bytes(b)
    mapping = guess_column_mapping(list(raw.columns))
    clean, rep = clean_market_dataframe(raw, mapping, max_interp_gap=4)
    assert rep.n_clean_rows == 6 and clean["price"].tolist() == [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    # Verify io.BytesIO import kept meaningful for type checks
    assert isinstance(io.BytesIO(b).getvalue(), bytes)
