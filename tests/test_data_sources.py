"""来源表核验与 Walk-Forward / 因果回测无未来函数（未来扰动不变性）测试。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from power_market.config import MarketConfig
from power_market.data import generate_demo_market
from power_market.econometrics_netload import (
    StorageBacktestConfig,
    causal_rolling_price_anomaly,
    causal_storage_backtest,
)
from power_market.features import ensure_time_columns

ROOT = Path(__file__).resolve().parents[1]


def test_verify_data_sources_offline_check() -> None:
    """来源核验脚本离线通过，README 来源表与唯一源 JSON 一致。"""
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_data_sources.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_walkforward_future_perturbation_invariance() -> None:
    """篡改未来价格后历史因果 z 分数完全不变，而含未来信息的静态对照显著改变。"""
    df = ensure_time_columns(generate_demo_market(MarketConfig()))
    price_col = "price" if "price" in df.columns else "price_yuan_mwh"
    base_df = df.copy()
    # 统一确保存在 price 列供因果函数读取
    if "price" not in base_df.columns:
        base_df["price"] = base_df[price_col]
    cut = 24 * 20
    pert_df = base_df.copy()
    pert_df.loc[cut:, "price"] = pert_df.loc[cut:, "price"] * 10.0 + 5000.0

    r_base = causal_rolling_price_anomaly(base_df, window_days=7.0, z_thresh=3.5)["table"]
    r_pert = causal_rolling_price_anomaly(pert_df, window_days=7.0, z_thresh=3.5)["table"]

    zb0 = r_base["causal_z"].to_numpy()[:cut]
    zb1 = r_pert["causal_z"].to_numpy()[:cut]
    assert np.allclose(zb0, zb1, equal_nan=True, atol=0.0)
    assert np.array_equal(r_base["causal_flag"].to_numpy()[:cut], r_pert["causal_flag"].to_numpy()[:cut])
    assert not np.allclose(
        r_base["global_z"].to_numpy()[:cut], r_pert["global_z"].to_numpy()[:cut], equal_nan=True
    )


def test_causal_warmup_no_fake_score_and_oracle_bound() -> None:
    """预热期不伪造因果得分；因果储能逐日收益不超过全知 Oracle 且交易日守恒。"""
    df = ensure_time_columns(generate_demo_market(MarketConfig()))
    if "price" not in df.columns:
        df = df.copy()
        df["price"] = df["price" if "price" in df.columns else "price_yuan_mwh"]
    r = causal_rolling_price_anomaly(df, window_days=7.0, z_thresh=3.5)["table"]
    # window=168, min_periods=84 -> 前 60 个点必在预热期
    assert r["causal_flag"].to_numpy()[:60].sum() == 0
    assert np.isnan(r["causal_z"].to_numpy()[:60]).all()

    cfg = StorageBacktestConfig(lookback_days=14, min_history_days=3, deg_cost_yuan_per_mwh_discharge=0.0)
    bt = causal_storage_backtest(df, cfg)
    sa, daily = bt["summary"], bt["daily"]
    assert sa["n_calendar_days"] == sa["n_traded_days"] + sa["n_warmup_skipped_days"]
    assert (daily["causal_net_yuan"] <= daily["oracle_net_yuan"] + 1e-6).all()
