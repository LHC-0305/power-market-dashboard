"""第四批偏差考核 L1 参数与规则模型测试（审核附录 C §5 口径）。"""

from __future__ import annotations

import pytest

from power_market.deviation_rules import (
    GANSU_L1_PARAMS,
    GUANGDONG_L1_PARAMS,
    RULE_VERSION_FRAMEWORK,
    SHANDONG_L1_PARAMS,
    SHANXI_L1_PARAMS,
    SHANXI_RECOVERY_SPLIT_VERIFIED,
    gansu_auxiliary_mw,
    gansu_max_declared_purchase_mwh,
    guangdong_out_of_curve_settlement,
    shandong_excess_return_to_users,
    shandong_recovery_price,
    shandong_return_by_monthly_consumption,
    shandong_runtime_assessment_return_pool,
    shandong_unverified_band_coefficients,
    shanxi_curve_excess_assessment,
    shanxi_low_output_assessable_mwh,
    shanxi_renew_excess_allowed_mwh,
    shanxi_user_declare_bounds,
    shanxi_vpp_load_excess_mwh,
)


def test_shanxi_vpp_30_20_bands():
    assert SHANXI_L1_PARAMS["vpp_load_neg_band"] == 0.30
    assert SHANXI_L1_PARAMS["vpp_load_pos_band"] == 0.20
    out = shanxi_vpp_load_excess_mwh(actual_mwh=60.0, declared_mwh=100.0)
    assert out["neg_excess_mwh"] == pytest.approx(10.0)  # 40% drop, 30% band -> 10
    assert out["pos_excess_mwh"] == 0.0


def test_shanxi_normal_user_curve_params_and_negative_spread():
    p = SHANXI_L1_PARAMS
    assert p["normal_user_curve_neg_band"] == 0.20 and p["normal_user_curve_pos_band"] == 0.15
    assert p["normal_user_neg_diff_multiplier"] == 1.1 and p["normal_user_pos_diff_multiplier"] == 0.9
    # 30% shortfall (declared 100, actual 70) -> 10 MWh excess; mid 400 spot 300 -> spread 100 * 1.1 * 10 = 1100
    res = shanxi_curve_excess_assessment(
        actual_mwh=70.0, declared_mwh=100.0, spot_price=300.0, mid_term_price=400.0
    )
    assert res["neg_excess_mwh"] == pytest.approx(10.0)
    assert res["neg_recovery_yuan"] == pytest.approx(1100.0)
    # negative spread direction (spot > mid on negative deviation) -> zero recovery
    res_neg = shanxi_curve_excess_assessment(
        actual_mwh=70.0, declared_mwh=100.0, spot_price=500.0, mid_term_price=300.0
    )
    assert res_neg["total_recovery_yuan"] == 0.0


def test_shanxi_renewable_and_low_output_and_declare():
    p = SHANXI_L1_PARAMS
    assert p["renew_month_excess_ratio"] == 1.50 and p["renew_day_excess_ratio"] == 3.00
    assert p["renew_excess_diff_multiplier"] == 0.85
    assert p["low_output_capacity_ratio"] == 0.04 and p["low_output_excess_start_ratio"] == 0.12
    assert p["user_shortfall_min_ratio"] == 0.90 and p["user_shortfall_multiplier"] == 1.5
    assert p["user_over_declare_alpha"] == 1.2 and p["user_over_declare_multiplier"] == 1.2
    assert shanxi_renew_excess_allowed_mwh(100.0, "month") == pytest.approx(150.0)
    assert shanxi_renew_excess_allowed_mwh(100.0, "day") == pytest.approx(300.0)
    assert shanxi_low_output_assessable_mwh(0.03 * 100.0, 100.0) == pytest.approx(
        0.0
    )  # <=4% -> only above 12%
    # If output exceeds 4% threshold, normal base applies; check boundary 4% branch
    assert shanxi_low_output_assessable_mwh(0.04 * 100.0, 100.0) == pytest.approx(0.0)
    assert shanxi_user_declare_bounds(100.0)["min_effective_mwh"] == pytest.approx(90.0)
    # unverified Shanxi recovery equal split must stay None (never assumed)
    assert SHANXI_RECOVERY_SPLIT_VERIFIED is None


def test_shandong_subjects_f_and_price_floor():
    assert SHANDONG_L1_PARAMS["deviation_subjects"] == [
        "供热考核",
        "发电侧运行考核返还",
        "市场超额收益回收",
        "用户侧中长期偏差收益回收",
        "发电侧中长期偏差收益回收",
    ]
    assert SHANDONG_L1_PARAMS["runtime_assessment_return_f"] == 0.50
    assert shandong_runtime_assessment_return_pool(200.0) == 100.0
    assert shandong_recovery_price(-25.0) == 0.0
    alloc = shandong_return_by_monthly_consumption(300.0, {"a": 10.0, "b": 20.0})
    assert alloc == {"a": 100.0, "b": 200.0}
    ex = shandong_excess_return_to_users(150.0, {"a": 5.0, "b": 10.0})
    assert ex == {"a": 50.0, "b": 100.0}
    with pytest.raises(ValueError, match="无 L1"):
        shandong_unverified_band_coefficients()


def test_guangdong_mechanism_and_gansu_89():
    assert GUANGDONG_L1_PARAMS["out_of_curve_settlement"] == "spot_clearing_price"
    assert guangdong_out_of_curve_settlement(12.0, 350.0) == 4200.0
    # 100 MW * 1 h - net contract 30 MWh - aux 5 MWh = 65 MWh
    assert gansu_max_declared_purchase_mwh(100.0, 1.0, 30.0, auxiliary_mw=5.0) == pytest.approx(65.0)
    assert gansu_auxiliary_mw(87600.0) == pytest.approx(10.0)
    assert GANSU_L1_PARAMS["auxiliary_full_load_hours"] == 8760.0


def test_national_and_regional_framework_dates():
    assert RULE_VERSION_FRAMEWORK["national_basic_operation_rule"]["effective"] == "2024-07-01"
    assert RULE_VERSION_FRAMEWORK["national_metering_settlement_rule"]["effective"] == "2025-10-01"
    assert RULE_VERSION_FRAMEWORK["national_mid_long_term_rule"]["effective"] == "2026-03-01"
    assert RULE_VERSION_FRAMEWORK["jiangsu_mid_long_term_rule"]["order"] == "苏监能市场〔2026〕14 号"
    assert RULE_VERSION_FRAMEWORK["liaoning_version_4_0"]["effective"] == "2026-01-01"
