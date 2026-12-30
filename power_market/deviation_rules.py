"""各省电力交易偏差考核 L1 已核参数与规则模型（附来源文号与日期）。

边界约束：
- 仅附录 C §5 已核 L1 参数进入本模块数值模型（山西数值、山东机制/f 暂取值、广东机制、甘肃第 89 条及国家框架）。
- 浙江、江苏、上海、辽宁整省偏差数值及山东 R1/R2/W1/W2/h 均未经 L1 核实，严禁给默认值或跨省套用。
- 本模块供显式偏差测算调用，为独立测算模块，未接入仓内默认 8760 主基准价格序列与主基准收益指标；
- 各函数的超带电量与考核金额公式为依据规则机制自拟的测算实现（非规则原文给出的法定结算算式）；
- 仓内默认 8760 主基准仍为合成演示序列，头条回测指标不因本模块改变。
"""

from __future__ import annotations

# 山西：晋监能市场规〔2026〕1 号（2026-05-26 公开）及附件官方条款（含审核补核后四组附件条款）
SHANXI_L1_PARAMS = {
    "vpp_load_neg_band": 0.30,  # 负荷类虚拟电厂负偏差免考阈值（SX3，第七十二条）
    "vpp_load_pos_band": 0.20,  # 负荷类虚拟电厂正偏差免考阈值（SX3）
    "normal_user_curve_neg_band": 0.20,  # 普通用户曲线负偏差免考 20%（附件补核）
    "normal_user_curve_pos_band": 0.15,  # 普通用户曲线正偏差免考 15%（附件补核）
    "normal_user_neg_diff_multiplier": 1.1,  # 负偏差超带 1.1 倍差价（附件补核）
    "normal_user_pos_diff_multiplier": 0.9,  # 正偏差超带 0.9 倍差价（附件补核）
    "negative_spread_no_recovery": True,  # 差价方向不构成收益（差价为负）时不回收（1 号文多条确认）
    "renew_month_excess_ratio": 1.50,  # 新能源月超额上限 150%（附件补核）
    "renew_day_excess_ratio": 3.00,  # 新能源日超额上限 300%（附件补核）
    "renew_excess_diff_multiplier": 0.85,  # 新能源超额 0.85 倍差价（附件补核）
    "low_output_capacity_ratio": 0.04,  # 低出力判定阈值 ≤4% 额定装机（附件补核）
    "low_output_excess_start_ratio": 0.12,  # 低出力时仅考核超出 12% 额定容量部分（附件补核）
    "user_shortfall_min_ratio": 0.90,  # 用户合同/申报完成下限 90%（附件补核）
    "user_shortfall_multiplier": 1.5,  # 用户缺额回收 1.5 倍（附件补核）
    "user_over_declare_alpha": 1.2,  # 用户超额申报系数 α=1.2（附件补核）
    "user_over_declare_multiplier": 1.2,  # 用户超额申报 1.2 倍（附件补核）
}

# SX4 中「回收费用发用均分」未在 1 号文核到：严禁默认均分
SHANXI_RECOVERY_SPLIT_VERIFIED = None

# 山东：鲁监能市场规〔2026〕27 号（2026-04-30 印发施行）
SHANDONG_L1_PARAMS = {
    "deviation_subjects": [
        "供热考核",
        "发电侧运行考核返还",
        "市场超额收益回收",
        "用户侧中长期偏差收益回收",
        "发电侧中长期偏差收益回收",
    ],
    "runtime_assessment_return_f": 0.50,  # 发电侧运行考核返还 f% 暂取 50%（审核 §5 L1 给定暂取值）
    "return_basis": "monthly_consumption_share_to_all_industrial_commercial",  # 按当月用电量占比返还全体工商业
    "excess_return_basis": "same_day_settled_energy_share_to_user_side",  # 按当日结算电量比例返还用户侧
    "negative_recovery_price_zero": True,  # 回收价为负取 0
}

# 广东：运行规则 2025-02-17 发布施行，有效期 5 年（文号未核到）
GUANGDONG_L1_PARAMS = {
    "out_of_curve_settlement": "spot_clearing_price",  # 中长期差价合约曲线外偏差按现货出清价结算（机制）
    "rule_effective_date": "2025-02-17",
    "valid_years": 5,
}

# 甘肃：2026-10-19 监管办通知第 89 条（厂用电按近 1 年月最大量/8760h 折算）
GANSU_L1_PARAMS = {
    "auxiliary_full_load_hours": 8760.0,
    "rule_date": "2026-10-19",
}

# 国家/江苏/辽宁等版本框架常量
RULE_VERSION_FRAMEWORK = {
    "national_basic_operation_rule": {
        "order": "国家发改委 2024 年第 20 号令",
        "effective": "2024-07-01",
    },  # N2
    "national_metering_settlement_rule": {
        "order": "发改能源规〔2025〕976 号",
        "effective": "2025-10-01",
        "valid_years": 5,
    },  # N3
    "national_mid_long_term_rule": {
        "order": "发改能源规〔2025〕1656 号",
        "effective": "2026-03-01",
        "valid_years": 5,
    },  # N4
    "shanxi_mid_long_term_rule": {"order": "晋监能市场规〔2026〕1 号", "published": "2026-05-26"},  # SX2
    "jiangsu_mid_long_term_rule": {"order": "苏监能市场〔2026〕14 号", "effective": "2026-03-01"},  # JS1
    "shandong_main_rule": {"order": "鲁监能市场规〔2026〕27 号", "effective": "2026-04-30"},
    "liaoning_version_4_0": {"version": "4.0 版", "effective": "2026-01-01", "repeals": "3.1 版"},  # LN2
}

SHANXI_RENEWABLE_SPOT_DATE = "2026-06-01"  # SX6：风光 2026-06-01 起报量报价参与现货（主体范围）


def _check_non_negative(**vals: float) -> None:
    for name, v in vals.items():
        if v < 0:
            raise ValueError(f"{name} 必须非负，实际 {v}")


def shanxi_curve_excess_assessment(
    actual_mwh: float,
    declared_mwh: float,
    spot_price: float,
    mid_term_price: float,
) -> dict:
    """普通用户曲线偏差超带考核回收测算（山西 1 号附件 L1：负 20%/正 15%，1.1/0.9 倍差价）。

    差价按收益方向取正：负偏差取 max(0, 中长期价 − 现货价)，正偏差取 max(0, 现货价 − 中长期价)；
    差价为负（不具价差收益方向）时回收额为 0。返还分摊比例未经 L1 核实，本函数仅返回总回收测算额。
    """
    _check_non_negative(actual_mwh=actual_mwh, declared_mwh=declared_mwh)
    if declared_mwh == 0:
        raise ValueError("declared_mwh 不能为 0（免考比例以申报/曲线电量为分母）")
    p = SHANXI_L1_PARAMS
    dev_ratio = (declared_mwh - actual_mwh) / declared_mwh  # 正为少用（负偏差方向）
    neg_excess_mwh = max(0.0, dev_ratio - p["normal_user_curve_neg_band"]) * declared_mwh
    pos_excess_mwh = max(0.0, (-dev_ratio) - p["normal_user_curve_pos_band"]) * declared_mwh
    neg_spread = (
        max(0.0, mid_term_price - spot_price)
        if p["negative_spread_no_recovery"]
        else (mid_term_price - spot_price)
    )
    pos_spread = (
        max(0.0, spot_price - mid_term_price)
        if p["negative_spread_no_recovery"]
        else (spot_price - mid_term_price)
    )
    neg_rec = neg_excess_mwh * neg_spread * p["normal_user_neg_diff_multiplier"]
    pos_rec = pos_excess_mwh * pos_spread * p["normal_user_pos_diff_multiplier"]
    return {
        "neg_excess_mwh": neg_excess_mwh,
        "pos_excess_mwh": pos_excess_mwh,
        "neg_recovery_yuan": neg_rec,
        "pos_recovery_yuan": pos_rec,
        "total_recovery_yuan": neg_rec + pos_rec,
    }


def shanxi_vpp_load_excess_mwh(actual_mwh: float, declared_mwh: float) -> dict:
    """负荷类虚拟电厂偏差免考带外电量（负 30% / 正 20%）。"""
    _check_non_negative(actual_mwh=actual_mwh, declared_mwh=declared_mwh)
    if declared_mwh == 0:
        raise ValueError("declared_mwh 不能为 0")
    p = SHANXI_L1_PARAMS
    neg_excess = max(0.0, (declared_mwh - actual_mwh) / declared_mwh - p["vpp_load_neg_band"]) * declared_mwh
    pos_excess = max(0.0, (actual_mwh - declared_mwh) / declared_mwh - p["vpp_load_pos_band"]) * declared_mwh
    return {"neg_excess_mwh": neg_excess, "pos_excess_mwh": pos_excess}


def shanxi_renew_excess_assessment(
    actual_mwh: float, plan_mwh: float, spot_price: float, mid_term_price: float
) -> float:
    """新能源超额发电考核回收测算（月/日免考带外的超额电量按 0.85 倍正差价回收）。"""
    _check_non_negative(actual_mwh=actual_mwh, plan_mwh=plan_mwh)
    if plan_mwh == 0:
        return 0.0
    p = SHANXI_L1_PARAMS
    # 月/日通用以计划允许上限比例计算超发量；调用方按月度(150%)或日度(300%)传入对应基准
    return (
        max(0.0, actual_mwh - plan_mwh)
        * max(0.0, spot_price - mid_term_price)
        * p["renew_excess_diff_multiplier"]
    )


def shanxi_renew_excess_allowed_mwh(plan_mwh: float, horizon: str = "month") -> float:
    """新能源超额电量允许上限（月 150% / 日 300%）。"""
    _check_non_negative(plan_mwh=plan_mwh)
    p = SHANXI_L1_PARAMS
    ratio = p["renew_month_excess_ratio"] if horizon == "month" else p["renew_day_excess_ratio"]
    return plan_mwh * ratio


def shanxi_low_output_assessable_mwh(actual_output_mw: float, rated_capacity_mw: float) -> float:
    """新能源低出力时段考核出力基数：出力 ≤4% 装机时仅考超 12% 额定容量部分（低于 12% 部分为 0）。"""
    _check_non_negative(actual_output_mw=actual_output_mw, rated_capacity_mw=rated_capacity_mw)
    p = SHANXI_L1_PARAMS
    threshold = p["low_output_capacity_ratio"] * rated_capacity_mw
    start_ratio = p["low_output_excess_start_ratio"] if actual_output_mw <= threshold + 1e-12 else 0.0
    return max(0.0, actual_output_mw - start_ratio * rated_capacity_mw)


def shanxi_user_declare_bounds(contract_mwh: float) -> dict:
    """用户申报考核上下界参考参数：缺额考核下限 90%（1.5 倍），超额申报 α=1.2（1.2 倍）。"""
    _check_non_negative(contract_mwh=contract_mwh)
    p = SHANXI_L1_PARAMS
    return {
        "min_effective_mwh": contract_mwh * p["user_shortfall_min_ratio"],
        "shortfall_multiplier": p["user_shortfall_multiplier"],
        "over_declare_alpha": p["user_over_declare_alpha"],
        "over_declare_multiplier": p["user_over_declare_multiplier"],
    }


def shandong_recovery_price(price: float) -> float:
    """山东回收价为负取 0（鲁监能市场规〔2026〕27 号机制）。"""
    return max(0.0, float(price)) if SHANDONG_L1_PARAMS["negative_recovery_price_zero"] else float(price)


def shandong_runtime_assessment_return_pool(gross_assessment_yuan: float, f: float | None = None) -> float:
    """山东发电侧运行考核返还池（f 默认取 L1 暂取值 0.50）。"""
    ratio = SHANDONG_L1_PARAMS["runtime_assessment_return_f"] if f is None else float(f)
    _check_non_negative(gross_assessment_yuan=gross_assessment_yuan, f=ratio)
    if ratio > 1:
        raise ValueError("返还比例 f 不能超过 1")
    return gross_assessment_yuan * ratio


def shandong_return_by_monthly_consumption(
    total_recovery_yuan: float, user_consumption_mwh: dict[str, float]
) -> dict[str, float]:
    """按当月用电量占比向全体工商业用户返还回收费用。"""
    _check_non_negative(total_recovery_yuan=total_recovery_yuan)
    total_mwh = sum(user_consumption_mwh.values())
    if total_mwh <= 0:
        return {k: 0.0 for k in user_consumption_mwh}
    return {k: total_recovery_yuan * max(0.0, v) / total_mwh for k, v in user_consumption_mwh.items()}


def shandong_excess_return_to_users(
    excess_recovery_yuan: float, user_settled_mwh_today: dict[str, float]
) -> dict[str, float]:
    """市场超额收益回收按当日结算电量比例返还用户侧。"""
    _check_non_negative(excess_recovery_yuan=excess_recovery_yuan)
    total_mwh = sum(user_settled_mwh_today.values())
    if total_mwh <= 0:
        return {k: 0.0 for k in user_settled_mwh_today}
    return {k: excess_recovery_yuan * max(0.0, v) / total_mwh for k, v in user_settled_mwh_today.items()}


def shandong_unverified_band_coefficients() -> dict:
    """山东 R1/R2/W1/W2/h 无 L1 已核数值：显式抛错拒绝作为数值默认值调用。"""
    raise ValueError("山东 R1/R2/W1/W2/h 无 L1 已核数值（SD5 待核验），严禁以默认值进入模型")


def guangdong_out_of_curve_settlement(deviation_mwh: float, spot_clearing_price: float) -> float:
    """广东差价合约曲线外偏差按现货出清价结算（仅机制无数值免考带）。"""
    return float(deviation_mwh) * float(spot_clearing_price)


def gansu_max_declared_purchase_mwh(
    capacity_mw: float, hours: float, net_contract_mwh: float, auxiliary_mw: float = 0.0
) -> float:
    """甘肃第 89 条申报购入上限：运行容量×小时数 − 净合同（含厂用电折算扣减，非负截断）。"""
    _check_non_negative(capacity_mw=capacity_mw, hours=hours, auxiliary_mw=auxiliary_mw)
    return max(0.0, (capacity_mw - auxiliary_mw) * hours - net_contract_mwh)


def gansu_auxiliary_mw(last_1y_max_monthly_mwh: float) -> float:
    """甘肃厂用电折算：近 1 年月最大用电量 ÷ 8760 小时。"""
    _check_non_negative(last_1y_max_monthly_mwh=last_1y_max_monthly_mwh)
    return last_1y_max_monthly_mwh / GANSU_L1_PARAMS["auxiliary_full_load_hours"]
