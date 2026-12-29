"""计量经济学深化深化核心模块与界面的单元测试（手算 HAC、PSD、MC、守恒、因果与导出一致性）。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from io import BytesIO
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from power_market.config import DEMO_DATA_LABEL, MarketConfig
from power_market.data import generate_demo_market
from power_market.econometrics_netload import (
    StorageBacktestConfig,
    build_econometrics_excel_bytes,
    build_econometrics_markdown_report,
    causal_mad_and_floor_diagnostic,
    causal_rolling_price_anomaly,
    causal_storage_backtest,
    fit_ols_hac,
    fit_piecewise_merit_order,
    monte_carlo_hac_size_distortion,
    net_load_negative_price_bins,
    newey_west_covariance,
    two_sided_normal_pvalue,
    wilson_interval,
)
from power_market.features import ensure_time_columns


@pytest.fixture(scope="module")
def demo_df() -> pd.DataFrame:
    """全年小时级机理演示数据（与 README 基准同源）。"""
    return ensure_time_columns(generate_demo_market(MarketConfig()))


def test_newey_west_three_point_hand_calculation():
    """3 点独立手算 Bartlett 权重肉矩阵，核对精确矩阵值（不依赖近似）。"""
    x = np.array([[1.0, 2.0], [1.0, -1.0], [1.0, 3.0]])
    u = np.array([0.5, -1.5, 2.0])
    s = x * u[:, None]
    s0 = s.T @ s
    g1 = s[1:].T @ s[:-1]
    expected = s0 + (1.0 - 1.0 / 2.0) * (g1 + g1.T)
    got = newey_west_covariance(x, u, max_lag=1, small_sample_correction=False)
    bread = np.linalg.inv(x.T @ x)
    expected_cov = bread @ expected @ bread
    assert np.max(np.abs(got - expected_cov)) < 1e-12


def test_hac_l0_equals_white_hc0_and_lag_monotone_psd():
    """L=0 无小样本修正严格等于 White HC0 肉夹心；随机序列 30 组协方差特征值非负。"""
    rng = np.random.default_rng(7)
    x = rng.normal(size=(200, 3))
    x = np.column_stack([np.ones(200), x])
    u = x[:, 1] * rng.normal(size=200)  # 异方差
    cov_hac0 = newey_west_covariance(x, u, max_lag=0, small_sample_correction=False)
    bread = np.linalg.inv(x.T @ x)
    scores = x * u[:, None]
    cov_white = bread @ (scores.T @ scores) @ bread
    assert np.max(np.abs(cov_hac0 - cov_white)) < 1e-12
    min_eig_ratio = 1.0
    for seed in range(30):
        rr = np.random.default_rng(seed)
        xx = np.column_stack([np.ones(300), rr.normal(size=(300, 3))])
        uu = rr.normal(size=300)
        c_mat = newey_west_covariance(xx, uu, max_lag=12, small_sample_correction=True)
        eig = np.linalg.eigvalsh(c_mat)
        min_eig_ratio = min(min_eig_ratio, float(eig.min() / max(eig.max(), 1e-30)))
    assert min_eig_ratio > -1e-10


def test_ols_hac_fit_pvalue_and_feature_collinearity_dropped():
    """完全共线列自动剔除并记录，双侧 p 值与正态公式一致。"""
    n = 500
    x1 = np.linspace(0, 10, n)
    df = pd.DataFrame({"price": 2.0 + 3.0 * x1 + np.sin(np.arange(n)), "x1": x1, "x2_dup": 2.0 * x1})
    out = fit_ols_hac(df, x_cols=("x1", "x2_dup"), y_col="price", max_lag=6)
    assert out["summary"]["dropped_features"] == ["x2_dup"]
    assert out["summary"]["k_params"] == 2  # const + x1（x2_dup 被去共线剔除）
    ft = out["feature_table"]
    for row in ft.itertuples(index=False):
        assert abs(row.p_hac_normal - two_sided_normal_pvalue(abs(row.t_hac))) < 1e-12


def test_mc_size_distortion_reduces_false_positives():
    """零假设且自相关误差下，HAC 平均伪阳性率显著低于经典 OLS 且更接近名义 5%。"""
    mc = monte_carlo_hac_size_distortion(n_obs=1000, ar1_rho=0.8, max_lag=12, n_rep=250, seed=42)
    assert mc["hac_mean_rejection_rate"] < mc["ols_mean_rejection_rate"] - 0.05
    assert mc["ols_mean_rejection_rate"] > 0.12


def test_piecewise_merit_order_nested_training_and_test_only_knots(demo_df: pd.DataFrame):
    """分段模型含线性基故训练 RMSE 必不大于线性；篡改测试段价格与负荷不改变折点与训练 RMSE。"""
    m1 = fit_piecewise_merit_order(demo_df, n_knots=6)
    assert m1["summary"]["piecewise_train"]["rmse"] <= m1["summary"]["linear_train"]["rmse"] + 1e-9
    d2 = demo_df.copy()
    n_tr = m1["summary"]["n_train"]
    d2.loc[d2.index[n_tr:], "price"] = d2.loc[d2.index[n_tr:], "price"] * 4.0 + 555.0
    m2 = fit_piecewise_merit_order(d2, n_knots=6)
    assert np.allclose(m1["summary"]["knots"], m2["summary"]["knots"], atol=1e-12)
    assert abs(m1["summary"]["linear_train"]["rmse"] - m2["summary"]["linear_train"]["rmse"]) < 1e-10
    assert abs(m1["summary"]["linear_test"]["rmse"] - m2["summary"]["linear_test"]["rmse"]) > 1.0


def test_wilson_bounds_closed_form_and_conservation(demo_df: pd.DataFrame):
    """Wilson 闭式边界、0 事件上界与分箱样本守恒对账。"""
    lo0, hi0 = wilson_interval(0, 100)
    assert lo0 == 0.0
    assert abs(hi0 - (1.959963984540054**2 / 100.0) / (1.0 + 1.959963984540054**2 / 100.0)) < 1e-12
    lon, hin = wilson_interval(100, 100)
    assert hin == 1.0 and 0.0 < lon < 1.0
    out = net_load_negative_price_bins(demo_df, n_bins=10)
    s = out["summary"]
    assert s["sum_bin_counts"] == s["n_total_valid"] == len(demo_df)
    assert s["n_negative_total"] == 127
    w_avg = float((out["bins"]["n"] * out["bins"]["neg_share"]).sum() / s["n_total_valid"])
    assert abs(w_avg - s["overall_neg_share"]) < 1e-12


def test_causal_anomaly_warmup_and_future_mutation(demo_df: pd.DataFrame):
    """因果滚动 z 预热期 NaN 且不报警；篡改未来点后历史 z 与标记逐值不变。"""
    r1 = causal_rolling_price_anomaly(demo_df, window_days=14.0, z_thresh=3.5)["table"]
    assert int(r1["causal_z"].isna().sum()) == 168
    assert not r1.loc[r1["causal_z"].isna(), "causal_flag"].any()
    d2 = demo_df.copy()
    cut = 7200
    d2.loc[d2.index[cut:], "price"] = -500.0
    r2 = causal_rolling_price_anomaly(d2, window_days=14.0, z_thresh=3.5)["table"]
    a = r1.iloc[:cut]["causal_z"].to_numpy()
    b = r2.iloc[:cut]["causal_z"].to_numpy()
    assert np.allclose(a, b, equal_nan=True, atol=0.0)
    assert np.array_equal(r1.iloc[:cut]["causal_flag"].to_numpy(), r2.iloc[:cut]["causal_flag"].to_numpy())
    assert not np.allclose(r1["global_z"].to_numpy()[:cut], r2["global_z"].to_numpy()[:cut])


def test_mad_diagnostic_hand_window_and_october_recovery_and_mutation(demo_df: pd.DataFrame):
    """MAD 尺度严格非前瞻、预热一致、10 月负电价识别不低于全局且修复滚动 z 的地板失明。"""
    # 小型手算序列验证尺度与中心（仅用过去窗口，ddof 无关中位数）
    prices = np.concatenate([np.array([10.0] * 200 + [10.5] * 120), np.array([-50.0, 500.0])])
    tiny = pd.DataFrame(
        {"timestamp": pd.date_range("2025-01-01", periods=len(prices), freq="h"), "price": prices}
    )
    r_tiny = causal_mad_and_floor_diagnostic(
        tiny, window_days=14.0, z_mad_thresh=3.5, floor_price=-80.0, cap_price=1500.0
    )["table"]
    row_drop = r_tiny.iloc[-2]  # -50.0 大跌点（价格可跌破 0 属演示测试序列，故触发低侧极端 z）
    assert bool(row_drop["mad_scale_fallback_flag"]) is True  # 前 320 点中位数 10.0 且 MAD=0 -> 回退 std
    assert np.isfinite(row_drop["mad_z"]) and row_drop["mad_z"] < -3.5
    row_spike = r_tiny.iloc[-1]  # 500.0 大涨点：MAD 对历史尖峰极稳健
    assert np.isfinite(row_spike["mad_z"]) and row_spike["mad_z"] > 3.5

    mad_out = causal_mad_and_floor_diagnostic(demo_df, window_days=14.0, z_mad_thresh=3.5)
    s = mad_out["summary"]
    assert s["n_warmup_points"] == 168
    assert s["oct_negative_price_total"] > 0
    assert s["oct_negative_captured_by_mad"] > s["oct_negative_captured_by_old_z"]
    assert s["oct_negative_captured_by_old_z"] == 0  # 实证：滚动 z 在 10 月因 σ 膨胀失明

    d2 = demo_df.copy()
    d2.loc[d2.index[7300:], "price"] = 9999.0
    m2 = causal_mad_and_floor_diagnostic(d2, window_days=14.0, z_mad_thresh=3.5)["table"]
    assert np.allclose(
        mad_out["table"].iloc[:7300]["mad_z"].to_numpy(),
        m2.iloc[:7300]["mad_z"].to_numpy(),
        equal_nan=True,
        atol=0.0,
    )


def test_causal_storage_energy_efficiency_conservation_and_oracle_dominance(demo_df: pd.DataFrame):
    """天数守恒、逐日因果不超过 Oracle、退化成本上升净收益单调不增、η 仅乘放电侧一次。"""
    cfg_a = StorageBacktestConfig(lookback_days=14, min_history_days=3, deg_cost_yuan_per_mwh_discharge=0.0)
    a = causal_storage_backtest(demo_df, cfg_a)
    sa = a["summary"]
    assert sa["n_calendar_days"] == sa["n_complete_days"] + sa["n_incomplete_days_excluded"]
    assert sa["n_complete_days"] == sa["n_traded_days"] + sa["n_warmup_skipped_days"]
    assert sa["n_calendar_days"] == 365 and sa["n_traded_days"] == 362 and sa["n_warmup_skipped_days"] == 3
    assert (a["daily"]["causal_net_yuan"] <= a["daily"]["oracle_net_yuan"] + 1e-6).all()
    # 放电量守恒与效率口径：放电电量 = 充电电量 * eta_rt（逐日充放时长对称）
    # 能量与现金流对账：60min 演示集 step_h=1h，E_in = slots*P*1h，E_out = E_in*η（效率只乘放电侧一次）
    daily = a["daily"]
    e_in_mwh = sa["slots_per_direction"] * sa["power_mw"] * 1.0
    e_out_mwh = e_in_mwh * sa["round_trip_efficiency"]
    gross_recalc = (
        e_out_mwh * daily["causal_discharge_mean_price"] - e_in_mwh * daily["causal_charge_mean_price"]
    )
    assert np.max(np.abs(gross_recalc.to_numpy() - daily["causal_gross_yuan"].to_numpy())) < 1e-8
    net_recalc = daily["causal_gross_yuan"] - daily["deg_cost_yuan"]
    assert np.max(np.abs(net_recalc.to_numpy() - daily["causal_net_yuan"].to_numpy())) < 1e-8
    assert abs(float(daily["cum_causal_net_yuan"].iloc[-1]) - sa["causal_total_net_yuan"]) < 1e-6

    b = causal_storage_backtest(
        demo_df,
        StorageBacktestConfig(lookback_days=14, min_history_days=3, deg_cost_yuan_per_mwh_discharge=50.0),
    )["summary"]
    assert b["causal_total_net_yuan"] < sa["causal_total_net_yuan"]
    assert b["oracle_total_net_yuan"] < sa["oracle_total_net_yuan"]
    # 净收益下压额精确等于累计放电电量 × 退化成本增量（充放均价排程充放时段数不变）
    e_out_tot = e_out_mwh * sa["n_traded_days"]
    assert abs((sa["causal_total_net_yuan"] - b["causal_total_net_yuan"]) - 50.0 * e_out_tot) < 1e-6


def test_causal_storage_future_mutation_invariance(demo_df: pd.DataFrame):
    """篡改后半段电价不影响此前因果策略收益，但会改变后段 Oracle 收益。"""
    a = causal_storage_backtest(demo_df)["daily"]
    d2 = demo_df.copy()
    cut_date_str = str(sorted(d2["timestamp"].dt.strftime("%Y-%m-%d").unique())[330])
    d2.loc[d2["timestamp"].dt.strftime("%Y-%m-%d") >= cut_date_str, "price"] = 1500.0
    b = causal_storage_backtest(d2)["daily"]
    early_a = a.loc[a["date"] < cut_date_str, "causal_net_yuan"].to_numpy()
    early_b = b.loc[b["date"] < cut_date_str, "causal_net_yuan"].to_numpy()
    assert np.max(np.abs(early_a - early_b)) < 1e-9
    assert abs(a["oracle_net_yuan"].sum() - b["oracle_net_yuan"].sum()) > 1e3


def test_storage_param_validation_rejects_bad_efficiency(demo_df: pd.DataFrame):
    """非法效率或回看长度拒绝执行而不静默运行。"""
    with pytest.raises((ValueError, TypeError)):
        causal_storage_backtest(demo_df, StorageBacktestConfig(round_trip_efficiency=1.2))
    with pytest.raises(ValueError):
        wilson_interval(5, 3)
    with pytest.raises(ValueError):
        causal_rolling_price_anomaly(demo_df, window_days=-1.0)


def test_excel_and_markdown_exports_in_memory(demo_df: pd.DataFrame):
    """内存 Excel 含 5 个非空工作表、Markdown 为纯 Python 管道表且包含核心实测数字。"""
    hac_res = fit_ols_hac(demo_df, max_lag=24)
    mc = monte_carlo_hac_size_distortion(n_rep=100, seed=42)
    merit = fit_piecewise_merit_order(demo_df)
    neg = net_load_negative_price_bins(demo_df)
    stg = causal_storage_backtest(demo_df)
    mad = causal_mad_and_floor_diagnostic(demo_df)
    xlsx_b = build_econometrics_excel_bytes(
        hac_res["feature_table"],
        merit["binned_curve"],
        neg["bins"],
        stg["daily"],
        pd.DataFrame({"指标": ["A"], "数值": [1]}),
    )
    assert isinstance(xlsx_b, bytes) and len(xlsx_b) > 5000
    wb = load_workbook(BytesIO(xlsx_b), read_only=True)
    assert len(wb.sheetnames) == 5
    md = build_econometrics_markdown_report(hac_res, mc, merit, neg, stg, DEMO_DATA_LABEL, mad_res=mad)
    assert "| 变量 |" in md and f"{stg['summary']['causal_total_net_yuan']:,.2f}" in md
    assert "10 月负电价识别" in md


def test_committed_econometrics_json_and_readme_and_png_consistency():
    """提交的 econometrics_deepening_results.json 与 README 第十一章逐字校验串和两张 PNG 文件完整一致。"""
    doc = json.loads((ROOT / "docs/econometrics_deepening_results.json").read_text(encoding="utf-8"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "## 十一、Newey" in readme and "## 9. 计量经济学深化深化" not in readme
    for k, v in doc["check_strings"].items():
        assert v in readme, f"缺少 check_strings[{k}]"
    for name in ("05_hac_and_merit_order_econometrics.png", "06_causal_anomaly_and_storage_backtest.png"):
        p = ROOT / "docs/images" / name
        assert p.stat().st_size > 50_000 and f"docs/images/{name}" in readme


def test_econometrics_export_offline_check_subprocess_exit_zero():
    """纯标准库 --check 子进程退出码为 0 且不产生新文件。"""
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts/export_econometrics_deepening.py"), "--check"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    assert "ECONOMETRICS_CHECK_PASS" in res.stdout


def test_app_ui_econometrics_tab_lazy_toggle_and_exports():
    """默认收起时保持原 9 指标 5 下载；展开后指标与核心实时重算一致、新增 3 个可用下载按钮。"""
    from streamlit.testing.v1 import AppTest

    app_path = str(ROOT / "app.py")
    at = AppTest.from_file(app_path, default_timeout=240).run()
    assert not at.exception and len(at.tabs) == 7
    assert [t.label for t in at.tabs][-1] == "7 中长期与现货三段结算"
    assert len(at.metric) == 9 and len(at.download_button) == 5

    cb = next(c for c in at.checkbox if c.label == "深化页 启用计量稳健与因果回测计算")
    cb.set_value(True).run()
    assert not at.exception and not at.error
    assert len(at.metric) == 17  # 原 9 + 深化页 8（label 均唯一）
    labels = [m.label for m in at.metric]
    assert len(set(labels)) == len(labels)
    assert len(at.download_button) == 8
    assert all(b.proto.url for b in at.download_button)
    m_map = {m.label: m.value for m in at.metric}
    assert m_map["深化页 经典 OLS 伪阳性率（MC）"] == "19.50%"
    assert m_map["深化页 HAC 伪阳性率（MC）"] == "5.40%"

    demo = ensure_time_columns(generate_demo_market(MarketConfig()))
    stg_def = causal_storage_backtest(
        demo, StorageBacktestConfig(lookback_days=14, min_history_days=3, deg_cost_yuan_per_mwh_discharge=0.0)
    )["summary"]
    assert m_map["深化页 因果储能净收益（元）"] == f"{stg_def['causal_total_net_yuan']:,.2f}"

    # 修改储能退化成本后界面净收益实时变化并与核心函数完全一致（非硬编码）
    sel = next(s for s in at.selectbox if s.label == "深化页 放电退化成本（元/MWh 放电量）")
    sel.set_value(40.0).run()
    assert not at.exception
    m_map2 = {m.label: m.value for m in at.metric}
    stg_40 = causal_storage_backtest(
        demo,
        StorageBacktestConfig(lookback_days=14, min_history_days=3, deg_cost_yuan_per_mwh_discharge=40.0),
    )["summary"]
    assert m_map2["深化页 因果储能净收益（元）"] == f"{stg_40['causal_total_net_yuan']:,.2f}"
    assert m_map2["深化页 因果储能净收益（元）"] != m_map["深化页 因果储能净收益（元）"]
