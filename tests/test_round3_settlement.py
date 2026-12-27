"""中长期—日前—实时三段式结算的手算对账、非前瞻因果与界面懒加载集成测试。"""

from __future__ import annotations

import subprocess
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook
from streamlit.testing.v1 import AppTest

from power_market.data import generate_demo_market
from power_market.settlement import (
    SettlementConfig,
    build_settlement_excel_bytes,
    build_settlement_markdown_report,
    build_settlement_positions,
    monthly_settlement_summary,
    summarize_settlement,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def demo_df() -> pd.DataFrame:
    """60 分钟演示市场数据（合成数据，非真实出清）。"""
    from power_market.config import MarketConfig

    return generate_demo_market(MarketConfig(days=60, interval_minutes=60, seed=2026))


def test_hand_calculated_three_stage_settlement_on_toy_series() -> None:
    """52 小时序列：用纯 Python 逐行独立公式循环复算电量头寸、三段电费与节省（覆盖 lag24 暖机与生效段）。"""
    ts = pd.date_range("2025-01-01", periods=52, freq="h")
    loads = [1000.0 + 150.0 * ((i * 7) % 13) for i in range(52)]
    p_da = [350.0 + 20.0 * ((i * 3) % 5) for i in range(52)]
    p_rt = [400.0 - 15.0 * ((i * 11) % 7) for i in range(52)]
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "price": p_da,
            "da_price": p_da,
            "rt_price": p_rt,
            "load": loads,
        }
    )
    ml_ratio, p_ml, alpha, scale = 0.5, 345.0, 0.5, 0.01
    cfg = SettlementConfig(
        ml_ratio=ml_ratio,
        ml_price_yuan_per_mwh=p_ml,
        da_participation=alpha,
        load_scale=scale,
        rt_spread_std_yuan_per_mwh=0.0,
    )
    out, meta = build_settlement_positions(df, 60, cfg)
    assert meta["rt_price_is_synthetic_spread"] is False

    q_act_ref = [x * scale * 1.0 for x in loads]
    for i in range(52):
        lag24 = q_act_ref[0] if i < 24 else q_act_ref[i - 24]
        lag168 = lag24  # 52 < 168，全部回退 lag24
        q_ml = ml_ratio * lag24
        q_fc = 0.5 * lag24 + 0.5 * lag168
        q_da = q_ml + alpha * (q_fc - q_ml)
        c_ml = q_ml * p_ml
        c_da = (q_da - q_ml) * p_da[i]
        c_rt = (q_act_ref[i] - q_da) * p_rt[i]
        c_tot = c_ml + c_da + c_rt
        s_ml = q_ml * (p_da[i] - p_ml)
        s_da = q_da * (p_rt[i] - p_da[i])
        assert abs(out.loc[i, "q_ml_mwh"] - q_ml) < 1e-10
        assert abs(out.loc[i, "q_da_mwh"] - q_da) < 1e-10
        assert abs(out.loc[i, "cost_ml_yuan"] - c_ml) < 1e-9
        assert abs(out.loc[i, "cost_da_diff_yuan"] - c_da) < 1e-9
        assert abs(out.loc[i, "cost_rt_diff_yuan"] - c_rt) < 1e-9
        assert abs(out.loc[i, "cost_total_yuan"] - c_tot) < 1e-9
        assert abs(out.loc[i, "cost_rt_only_yuan"] - q_act_ref[i] * p_rt[i]) < 1e-9
        assert abs(out.loc[i, "ml_saving_yuan"] - s_ml) < 1e-9
        assert abs(out.loc[i, "da_saving_yuan"] - s_da) < 1e-9
        assert abs(out.loc[i, "saving_vs_rt_yuan"] - (s_ml + s_da)) < 1e-9


def test_full_settlement_identities_and_monthly_reconciliation(demo_df: pd.DataFrame) -> None:
    """全年尺度逐时恒等式、节省分解与 12 个月月度求和全部对账一致。"""
    out, _ = build_settlement_positions(demo_df, 60, SettlementConfig())
    seg_sum = out["cost_ml_yuan"] + out["cost_da_diff_yuan"] + out["cost_rt_diff_yuan"]
    assert np.max(np.abs(out["cost_total_yuan"] - seg_sum)) < 1e-6
    assert np.max(np.abs(out["saving_vs_rt_yuan"] - (out["ml_saving_yuan"] + out["da_saving_yuan"]))) < 1e-4
    s = summarize_settlement(out)
    assert s["cost_segment_max_abs_resid_yuan"] < 1e-5
    assert s["saving_decomp_max_abs_resid_yuan"] < 1e-3
    m = monthly_settlement_summary(out)
    assert abs(float(m["cost_total_yuan"].sum()) - s["cost_total_yuan"]) < 1e-3
    assert abs(float(m["saving_vs_rt_yuan"].sum()) - s["saving_vs_rt_yuan"]) < 1e-3


def test_break_even_contract_price_zeroes_ml_saving(demo_df: pd.DataFrame) -> None:
    """把长协价设为临界价后，中长期锁价节省归零且相对纯实时总节省恰等于日前时点节省。"""
    out0, _ = build_settlement_positions(demo_df, 60, SettlementConfig())
    s0 = summarize_settlement(out0)
    p_be = s0["ml_breakeven_price_yuan_per_mwh"]
    out1, _ = build_settlement_positions(demo_df, 60, SettlementConfig(ml_price_yuan_per_mwh=p_be))
    s1 = summarize_settlement(out1)
    assert abs(s1["ml_saving_yuan"]) < 1e-5
    assert abs(s1["saving_vs_rt_yuan"] - s1["da_saving_yuan"]) < 1e-5
    assert abs(s0["ml_saving_if_p_ml_at_breakeven_yuan"]) < 1e-5


def test_non_anticipation_future_load_and_price_mutation_no_effect_on_past(demo_df: pd.DataFrame) -> None:
    """非前瞻硬测试：篡改第 1000 小时之后的负荷与电价，前 1000 小时的 Q_ML/Q_DA 和电费分文不动。"""
    cfg = SettlementConfig()
    base_out, _ = build_settlement_positions(demo_df, 60, cfg)
    mut = demo_df.copy()
    c = 1000
    mut.loc[mut.index[c:], "load"] = mut.loc[mut.index[c:], "load"] * 4.0 + 8888.0
    mut.loc[mut.index[c:], "price"] = mut.loc[mut.index[c:], "price"] * 2.5 + 777.0
    mut_out, _ = build_settlement_positions(mut, 60, cfg)
    for col in (
        "q_ml_mwh",
        "q_fc_mwh",
        "q_da_mwh",
        "p_rt",
        "cost_total_yuan",
        "ml_saving_yuan",
        "da_saving_yuan",
    ):
        np.testing.assert_array_equal(
            base_out[col].to_numpy()[:c],
            mut_out[col].to_numpy()[:c],
            err_msg=f"未来数据泄露到了历史时点：{col}",
        )


def test_load_scale_invariance_and_alpha_zero_day_ahead_deviation(demo_df: pd.DataFrame) -> None:
    """负荷规模系数只线性放大金额不改变均价/覆盖率；α=0 时日前差量为零。"""
    s1 = summarize_settlement(build_settlement_positions(demo_df, 60, SettlementConfig(load_scale=0.01))[0])
    s2 = summarize_settlement(build_settlement_positions(demo_df, 60, SettlementConfig(load_scale=0.02))[0])
    assert abs(s2["cost_total_yuan"] - 2.0 * s1["cost_total_yuan"]) < 1e-5
    assert abs(s2["avg_cost_total_yuan_per_mwh"] - s1["avg_cost_total_yuan_per_mwh"]) < 1e-10
    assert abs(s2["ml_coverage_ratio"] - s1["ml_coverage_ratio"]) < 1e-12

    out_a0, _ = build_settlement_positions(demo_df, 60, SettlementConfig(da_participation=0.0))
    assert float(np.max(np.abs(out_a0["cost_da_diff_yuan"]))) < 1e-10
    assert float(np.max(np.abs(out_a0["q_da_mwh"] - out_a0["q_ml_mwh"]))) < 1e-12


def test_invalid_config_and_interval_minutes_raise_value_error(demo_df: pd.DataFrame) -> None:
    """非法覆盖率、申报权重、零负荷规模、负波动标准差与非整除间隔分钟数均抛 ValueError。"""
    with pytest.raises(ValueError):
        SettlementConfig(ml_ratio=-0.1)
    with pytest.raises(ValueError):
        SettlementConfig(da_participation=1.5)
    with pytest.raises(ValueError):
        SettlementConfig(load_scale=0.0)
    with pytest.raises(ValueError):
        SettlementConfig(rt_spread_std_yuan_per_mwh=-1.0)
    with pytest.raises(ValueError):
        build_settlement_positions(demo_df, 50, SettlementConfig())


def test_external_price_columns_take_precedence_over_synthetic_spread(demo_df: pd.DataFrame) -> None:
    """外部同时提供 da_price 和 rt_price 时不叠加合成价差并如实标记来源。"""
    d = demo_df.copy()
    d["da_price"] = 320.0
    d["rt_price"] = 410.0
    out, meta = build_settlement_positions(d, 60, SettlementConfig(rt_mean_spread_yuan_per_mwh=99.0))
    assert meta["rt_price_is_synthetic_spread"] is False
    assert float(np.max(np.abs(out["p_rt"] - 410.0))) < 1e-12


def test_sweep_like_price_sensitivity_slope_matches_coverage(demo_df: pd.DataFrame) -> None:
    """组合均价对合约价 P_ML 的解析斜率恰等于中长期覆盖率（差分斜率核对）。"""
    cfg_a = SettlementConfig(ml_price_yuan_per_mwh=350.0)
    cfg_b = SettlementConfig(ml_price_yuan_per_mwh=360.0)
    sa = summarize_settlement(build_settlement_positions(demo_df, 60, cfg_a)[0])
    sb = summarize_settlement(build_settlement_positions(demo_df, 60, cfg_b)[0])
    numeric_slope = (sb["avg_cost_total_yuan_per_mwh"] - sa["avg_cost_total_yuan_per_mwh"]) / 10.0
    assert abs(numeric_slope - sa["ml_coverage_ratio"]) < 1e-10


def test_excel_and_markdown_report_consistent(demo_df: pd.DataFrame) -> None:
    """Excel 多表可正常打开且 sheet 齐全，Markdown 报告数值与摘要一致、无模板碎片。"""
    cfg = SettlementConfig()
    out, meta = build_settlement_positions(demo_df, 60, cfg)
    s = summarize_settlement(out)
    m = monthly_settlement_summary(out)
    xlsx = build_settlement_excel_bytes(out, s, m, meta, cfg)
    wb = load_workbook(BytesIO(xlsx), read_only=True)
    assert len(wb.sheetnames) == 4
    wb.close()

    md = build_settlement_markdown_report(s, m, meta, "合成演示数据 · 非真实出清数据")
    assert f"{s['cost_total_yuan']:,.2f}" in md
    assert "非真实出清" in md
    assert "__PLACEHOLDER__" not in md and "{b[" not in md


def test_export_settlement_script_check_mode_passes() -> None:
    """三段结算导出脚本 --check 全部校验通过。"""
    proc = subprocess.run(
        [sys.executable, "scripts/export_settlement_analysis.py", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "SETTLEMENT_CHECK_PASS" in proc.stdout


def test_tab7_lazy_render_default_counts_and_expanded_exports() -> None:
    """Tab 7 默认懒加载保持首屏 9 指标卡/5 下载按钮不变；开启后出现 3 个新下载按钮与核心指标。"""
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run(timeout=120)
    assert not at.exception
    assert len(at.tabs) == 7
    assert len(at.metric) == 9
    assert len(at.download_button) == 5
    assert not at.warning

    cb = next(c for c in at.checkbox if c.key == "r3_tab7_enable")
    cb.set_value(True)
    at.run(timeout=120)
    assert not at.exception
    assert not at.warning
    assert len(at.download_button) == 8
    labels = [m.label for m in at.metric]
    assert "三段结算页 组合总购电成本（万元）" in labels
    # 默认全年 8760 点总成本 4.5717 亿元 = 45,716.57 万元（在 ±50 万元内与展示舍入一致）
    cost_card = next(m.value for m in at.metric if m.label == "三段结算页 组合总购电成本（万元）")
    assert abs(float(cost_card.replace(",", "")) - 45716.57) < 1.0
