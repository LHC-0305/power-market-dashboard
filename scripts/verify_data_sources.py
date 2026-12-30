"""数据来源表离线核验与 README 同源渲染脚本。

本文件完全自包含，仅依赖 Python 标准库，CI 离线环境可直接运行：
    python3 scripts/verify_data_sources.py --check            # 离线校验 schema、常量对账与 README 一致性
    python3 scripts/verify_data_sources.py --update-readme     # 幂等回写 README 来源表标记块
    python3 scripts/verify_data_sources.py --online           # 可选人工联网探测来源页 HTTP 状态（不写文件）
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from datetime import date as _date
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "docs" / "data_sources.json"
README_PATH = ROOT / "README.md"
BEGIN = "<!-- BEGIN:DATA_SOURCE_TABLE -->"
END = "<!-- END:DATA_SOURCE_TABLE -->"

REQUIRED_FIELDS = (
    "id",
    "name",
    "metric_or_scope",
    "value",
    "unit",
    "source_org",
    "url",
    "version_or_date",
    "license",
    "download_method",
    "verification_status",
    "used_in_model",
    "is_point_in_time",
    "evidence_note",
)
VALID_STATUS = {"已复核", "演示参数", "待核验"}
DATE_RE = re.compile(r"20\d{2}-\d{2}-\d{2}")


def load_data() -> dict:
    """读取本仓唯一来源表 JSON 文件。"""
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def _escape_cell(text: object) -> str:
    """转义 Markdown 表格单元格中的竖线与换行，避免破列。"""
    s = str(text)
    return s.replace("|", "\\|").replace("\n", " ")


def _link_label(item: dict) -> str:
    """Return honest link label: original page only for verified direct pages, else reference/clue."""
    txt = f"{item.get('metric_or_scope', '')} {item.get('boundary', '')}"
    url = str(item.get("url", ""))
    if ("参考页" in txt and "非" in txt and "原页" in txt) or url.endswith("/gfxwj/"):
        return "参考页"
    if item.get("verification_status") != "已复核":
        return "参考页/待核线索"
    return "原页"


def render_full_block(data: dict) -> str:
    """根据来源 JSON 渲染 README 自动来源表标记块（保证表格数字与 JSON 唯一源一致）。"""
    lines = [
        BEGIN,
        "<!-- 本表由 scripts/verify_data_sources.py 根据 docs/data_sources.json 自动生成，请勿手改。 -->",
        f"> **数据口径与演示占比说明**：{data['demo_data_notice']}",
        (
            "> **核验状态说明**：`已复核` 表示于 "
            f"{data['verified_on']} 在线打开官方来源页核对过原文文号、数值或许可条款；"
            "`演示参数` 表示模型人为设定的演示假设（非外部实测事实）；"
            "`待核验` 表示外部线索尚未核到官方原页原文，强制不进入基准模型。"
        ),
        "",
        "| 名称 | 指标 / 口径与数值 | 版本 / 时点 | 许可与使用限制 | 核验状态 | 进基准模型 | 来源链接 | 下载方式 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in data["sources"]:
        if item["value"] is not None and str(item["value"]).strip():
            scope = f"{item['metric_or_scope']}｜{str(item['value']).strip()}"
        else:
            scope = item["metric_or_scope"]
        used = "是" if item["used_in_model"] else "否"
        link = f"[{_link_label(item)}]({item['url']})"
        row = [
            item["name"],
            scope,
            item["version_or_date"],
            item["license"],
            item["verification_status"],
            used,
            link,
            item["download_method"],
        ]
        lines.append("| " + " | ".join(_escape_cell(c) for c in row) + " |")
    return "\n".join(lines) + "\n" + END


def validate_data(data: dict) -> tuple[int, int, int]:
    assert isinstance(data.get("slug"), str) and data["slug"].strip(), "slug 缺失"
    vo = str(data.get("verified_on", ""))
    assert DATE_RE.fullmatch(vo), f"verified_on 须为 YYYY-MM-DD 日期格式，实际为 {vo!r}"
    vo_date = _date.fromisoformat(vo)
    assert vo_date <= _date.today(), f"verified_on 不得晚于当前日期: {vo}"
    assert isinstance(data.get("sources"), list) and data["sources"], "sources 必须非空"
    ids = set()
    n_ver = n_demo = n_pend = 0
    for item in data["sources"]:
        assert isinstance(item, dict)
        for field in REQUIRED_FIELDS:
            assert field in item, f"来源 {item.get('id', '?')} 缺少字段 {field}"
        sid = item["id"]
        assert sid not in ids, f"重复的来源 id: {sid}"
        ids.add(sid)
        st = item["verification_status"]
        assert st in VALID_STATUS, f"非法核验状态 {st}"
        assert isinstance(item["used_in_model"], bool), f"{sid} used_in_model 必须是布尔值"
        assert isinstance(item["is_point_in_time"], bool), f"{sid} is_point_in_time 必须是布尔值"
        if st == "待核验":
            n_pend += 1
            assert item["used_in_model"] is False, f"待核验来源 {sid} 严禁进入基准模型"
        elif st == "演示参数":
            n_demo += 1
            blob = str(item["license"]) + str(item["evidence_note"])
            assert "演示" in blob, f"演示参数来源 {sid} 须明确标注演示字样"
        else:
            n_ver += 1
        if item["is_point_in_time"]:
            assert DATE_RE.search(str(item["version_or_date"])), (
                f"时点型指标 {sid} 必须在版本/时点字段精确标注 YYYY-MM-DD 日期"
            )
        url = str(item["url"])
        assert url.startswith(("https://", "http://")) and " " not in url, f"URL 格式非法: {url}"
        assert urlparse(url).path not in ("", "/"), f"{sid} url 不得为裸域名首页，须指向具体页面/文件"
        gh_root = f"https://github.com/LHC-0305/{data['slug']}"
        assert url.rstrip("/") != gh_root, f"{sid} 内部链接不得只指仓库根目录，须指向具体文件"
        if url.startswith(gh_root + "/blob/main/"):
            rel_target = url[len(gh_root + "/blob/main/") :].split("#")[0]
            assert rel_target and (ROOT / rel_target).is_file(), f"{sid} 内部链接目标文件不存在: {rel_target}"
        for field in ("name", "metric_or_scope", "license", "evidence_note", "version_or_date"):
            assert str(item[field]).strip(), f"{sid} 的 {field} 不能为空"
        # 防外部报告提取残留的标记与分段编号（拼接写法避免脚本自匹配）
        blob = json.dumps(item, ensure_ascii=False)
        leak_tokens = ["<report" + " id=", "[span" + "_", "snip" + "pet=", "Mod" + "e 1 思考"]
        for tok in leak_tokens:
            assert tok not in blob, f"{sid} 含外部提取残留标记: {tok}"
    return n_ver, n_demo, n_pend


def repo_extra_checks(data: dict) -> None:
    """本仓专属：代码内常量、缓存元数据与来源表数值对账。"""
    check_b4_power_items(data)
    by_id = {s["id"]: s for s in data["sources"]}
    assert by_id["in_repo_8760_synthetic_main"]["used_in_model"] is True
    assert "100%" in by_id["in_repo_8760_synthetic_main"]["metric_or_scope"]
    for sid in ("opsd_time_series_official", "entsoe_transparency_source", "gridstatus_code_vs_data_license"):
        assert by_id[sid]["used_in_model"] is False

    # BEGIN extra handcheck hook
    import sys as _sys

    if str(ROOT) not in _sys.path:
        _sys.path.insert(0, str(ROOT))
    from power_market.config import MarketConfig as _MC
    from power_market.data import generate_demo_market as _gdm
    from power_market.econometrics_netload import StorageBacktestConfig as _SBC
    from power_market.econometrics_netload import causal_storage_backtest as _csb
    from power_market.features import ensure_time_columns as _etc

    _bt = _csb(
        _etc(_gdm(_MC())), _SBC(lookback_days=14, min_history_days=3, deg_cost_yuan_per_mwh_discharge=0.0)
    )
    _s = _bt["summary"]
    _mv = {s["id"]: s for s in data["sources"]}["causal_vopi_information_value_hand_check"]["model_values"]
    assert abs(_s["causal_total_net_yuan"] - _mv["causal_net_yuan"]) < 1e-5
    assert abs(_s["oracle_total_net_yuan"] - _mv["oracle_net_yuan"]) < 1e-5
    assert abs((_mv["oracle_net_yuan"] - _mv["causal_net_yuan"]) - _mv["vopi_yuan"]) < 1e-6
    assert abs(_s["vopi_backtest_yuan"] - _mv["vopi_yuan"]) < 1e-5

    # 交易日守恒断言（含 n_incomplete_days_excluded 项，含人为制造不完整日非零扰动验证）
    _mc_c = _mv["baseline_day_counts"]
    for _k, _v in _mc_c.items():
        assert int(_s[_k]) == _v, f"基线守恒计数 {_k} 不一致: {_s[_k]} != {_v}"
    assert (
        _s["n_traded_days"] + _s["n_warmup_skipped_days"] + _s["n_incomplete_days_excluded"]
        == _s["n_calendar_days"]
    )
    assert _s["n_complete_days"] + _s["n_incomplete_days_excluded"] == _s["n_calendar_days"]
    # 人为删除第 30 天的前 5 个小时制造真实不完整交易日，验证非零 incomplete 仍严格守恒
    _df0 = _etc(_gdm(_MC()))
    _day30 = sorted(_df0["date"].unique())[30]
    _drop_idx = _df0[_df0["date"] == _day30].index[:5]
    _bt_pert = _csb(
        _df0.drop(index=_drop_idx).reset_index(drop=True),
        _SBC(lookback_days=14, min_history_days=3, deg_cost_yuan_per_mwh_discharge=0.0),
    )
    _sp = _bt_pert["summary"]
    for _k, _v in _mv["perturbed_drop5h_day30_counts"].items():
        assert int(_sp[_k]) == _v, f"扰动守恒计数 {_k} 不一致: {_sp[_k]} != {_v}"
    assert _sp["n_incomplete_days_excluded"] >= 1
    assert (
        _sp["n_traded_days"] + _sp["n_warmup_skipped_days"] + _sp["n_incomplete_days_excluded"]
        == _sp["n_calendar_days"]
    )
    assert _sp["n_complete_days"] + _sp["n_incomplete_days_excluded"] == _sp["n_calendar_days"]

    # END extra handcheck hook


# L1 deviation & 8760 license bindings
_B4P_EXPECTED_VALUE = {
    "b4d_n2_basic_rule_20": "2024-07-01",
    "b4d_n3_settlement_976": "2025-10-01",
    "b4d_n4_mlt_1656": "2026-03-01",
    "b4d_gd1_curve_out_spot": "spot_clearing_price",
    "b4d_sd1_rule_27_framework": "2026-04-30",
    "b4d_sd2_five_subjects_27": 5,
    "b4d_sd3_return_monthly_consumption": 0.5,
    "b4d_sd8_excess_return_day_settled": 0.0,
    "b4d_sx2_rule_1_2026": "2026-05-26",
    "b4d_sx3_vpp_30_20": 0.3,
    "b4d_sx_attach_normal_user": 0.2,
    "b4d_sx_attach_renew_excess": 1.5,
    "b4d_sx_attach_user_declare": 0.9,
    "b4d_sx6_spot_participation": "2026-06-01",
    "b4d_gs7_declare_cap_89": 8760.0,
    "b4d_js1_rule_14_framework": "2026-03-01",
    "b4d_ln2_version_4_0_date": "2026-01-01",
    "b4d_pend_gd2": None,
    "b4d_pend_gd3": None,
    "b4d_pend_gd4": None,
    "b4d_pend_gd5": None,
    "b4d_pend_gd6": None,
    "b4d_pend_gd7": None,
    "b4d_pend_sd5": 0.0,
    "b4d_pend_sd6": None,
    "b4d_pend_sd7": None,
    "b4d_pend_sx1": None,
    "b4d_pend_sx4": None,
    "b4d_pend_gs1": None,
    "b4d_pend_gs2": None,
    "b4d_pend_gs3": None,
    "b4d_pend_gs4": None,
    "b4d_pend_gs5": None,
    "b4d_pend_gs6": None,
    "b4d_pend_zj1": None,
    "b4d_pend_zj3": 0.3,
    "b4d_pend_zj4": 1.05,
    "b4d_pend_js2": None,
    "b4d_pend_js4": None,
    "b4d_pend_js5": None,
    "b4d_pend_sh1": None,
    "b4d_pend_sh2": None,
    "b4d_pend_sh3": 0.05,
    "b4d_pend_sh4": None,
    "b4d_pend_sh6": None,
    "b4d_pend_ln1": None,
    "b4d_pend_ln3": None,
    "b4d_pend_ln6": None,
    "b4d_pend_ln7": None,
    "b48760_entsoe": "entsoe_terms_2023_10_18.pdf",
    "b48760_opsd": "仅链接/本地",
    "b48760_ember": "仅链接",
    "b48760_nordpool": "不入仓（须另购再分发许可）",
    "b48760_gridstatus_lib": "代码可引用，数据不入仓",
    "b48760_gridstatus_io": "仅本地",
    "b48760_eia930": "可再分发入仓（未下载入仓）",
    "b48760_us_isos": "仅本地/不入仓",
    "b48760_elexon_bmrs": "许可允许（剔除第三方后；未下载入仓）",
    "b48760_aemo_nemweb": "许可允许（准确署名 AEMO；未下载入仓）",
    "b48760_jepx": "仅链接/本地",
    "b48760_liaoning_daily_pdf": "仅链接/本地校核",
    "b48760_cn_exchanges_agg": "公众聚合仅链接；明细仅本地",
    "b48760_dianchacha": "不入",
    "b48760_ai6dog": "不入（仅公告索引参考）",
    "b48760_lambda": "不入（按合同）",
    "b48760_lxeai": "不入",
}

_B4P_EXPECTED_MV = {
    "b4d_n2_basic_rule_20": {"effective": "2024-07-01"},
    "b4d_n3_settlement_976": {"effective": "2025-10-01", "valid_years": 5},
    "b4d_n4_mlt_1656": {"effective": "2026-03-01", "valid_years": 5},
    "b4d_gd1_curve_out_spot": {"out_of_curve_settlement": "spot_clearing_price", "valid_years": 5},
    "b4d_sd1_rule_27_framework": {"effective": "2026-04-30"},
    "b4d_sd2_five_subjects_27": {
        "subjects": [
            "供热考核",
            "发电侧运行考核返还",
            "市场超额收益回收",
            "用户侧中长期偏差收益回收",
            "发电侧中长期偏差收益回收",
        ],
        "negative_recovery_price_zero": True,
    },
    "b4d_sd3_return_monthly_consumption": {
        "runtime_assessment_return_f": 0.5,
        "return_basis": "monthly_consumption_share_to_all_industrial_commercial",
    },
    "b4d_sd8_excess_return_day_settled": {"negative_recovery_floor": 0.0},
    "b4d_sx2_rule_1_2026": {"published": "2026-05-26"},
    "b4d_sx3_vpp_30_20": {"vpp_load_neg_band": 0.3, "vpp_load_pos_band": 0.2},
    "b4d_sx_attach_normal_user": {
        "normal_user_curve_neg_band": 0.2,
        "normal_user_curve_pos_band": 0.15,
        "normal_user_neg_diff_multiplier": 1.1,
        "normal_user_pos_diff_multiplier": 0.9,
        "negative_spread_no_recovery": True,
    },
    "b4d_sx_attach_renew_excess": {
        "renew_month_excess_ratio": 1.5,
        "renew_day_excess_ratio": 3.0,
        "renew_excess_diff_multiplier": 0.85,
        "low_output_capacity_ratio": 0.04,
        "low_output_excess_start_ratio": 0.12,
    },
    "b4d_sx_attach_user_declare": {
        "user_shortfall_min_ratio": 0.9,
        "user_shortfall_multiplier": 1.5,
        "user_over_declare_alpha": 1.2,
        "user_over_declare_multiplier": 1.2,
    },
    "b4d_sx6_spot_participation": {"effective": "2026-06-01"},
    "b4d_gs7_declare_cap_89": {"auxiliary_full_load_hours": 8760.0, "rule_date": "2026-10-19"},
    "b4d_js1_rule_14_framework": {"effective": "2026-03-01", "order": "苏监能市场〔2026〕14 号"},
    "b4d_ln2_version_4_0_date": {"effective": "2026-01-01", "repeals": "3.1 版"},
    "b4d_pend_gd2": {},
    "b4d_pend_gd3": {},
    "b4d_pend_gd4": {},
    "b4d_pend_gd5": {},
    "b4d_pend_gd6": {},
    "b4d_pend_gd7": {},
    "b4d_pend_sd5": {},
    "b4d_pend_sd6": {},
    "b4d_pend_sd7": {},
    "b4d_pend_sx1": {},
    "b4d_pend_sx4": {},
    "b4d_pend_gs1": {},
    "b4d_pend_gs2": {},
    "b4d_pend_gs3": {},
    "b4d_pend_gs4": {},
    "b4d_pend_gs5": {},
    "b4d_pend_gs6": {},
    "b4d_pend_zj1": {},
    "b4d_pend_zj3": {},
    "b4d_pend_zj4": {},
    "b4d_pend_js2": {},
    "b4d_pend_js4": {},
    "b4d_pend_js5": {},
    "b4d_pend_sh1": {},
    "b4d_pend_sh2": {},
    "b4d_pend_sh3": {},
    "b4d_pend_sh4": {},
    "b4d_pend_sh6": {},
    "b4d_pend_ln1": {},
    "b4d_pend_ln3": {},
    "b4d_pend_ln6": {},
    "b4d_pend_ln7": {},
    "b48760_entsoe": {},
    "b48760_opsd": {},
    "b48760_ember": {},
    "b48760_nordpool": {},
    "b48760_gridstatus_lib": {},
    "b48760_gridstatus_io": {},
    "b48760_eia930": {},
    "b48760_us_isos": {},
    "b48760_elexon_bmrs": {},
    "b48760_aemo_nemweb": {},
    "b48760_jepx": {},
    "b48760_liaoning_daily_pdf": {},
    "b48760_cn_exchanges_agg": {},
    "b48760_dianchacha": {},
    "b48760_ai6dog": {},
    "b48760_lambda": {},
    "b48760_lxeai": {},
}

DEV_BEGIN = "<!-- BEGIN:DEVIATION_L1_SECTION -->"
DEV_END = "<!-- END:DEVIATION_L1_SECTION -->"
LIC_BEGIN = "<!-- BEGIN:8760_LICENSE_TABLE -->"
LIC_END = "<!-- END:8760_LICENSE_TABLE -->"


def render_dev_block(data: dict) -> str:
    """Render verified L1 deviation summary & province trace boundary block (generated from JSON)."""
    dev_items = [s for s in data["sources"] if s.get("audit_pack") == "deviation_assessment"]
    l1 = [s for s in dev_items if s["used_in_model"] is True]
    pend = [s for s in dev_items if s["audit_grade"] == "待核验"]
    lines = [
        DEV_BEGIN,
        "<!-- 本区块由 scripts/verify_data_sources.py 根据 docs/data_sources.json 自动生成，请勿手改。 -->",
        "### 4.1 偏差考核入模型范围（仅审核附录 C §5 L1 已核项）",
        "",
        f"入模型 L1 条目共 **{len(l1)}** 条（原始可用编号 14 条 + 山西 1 号附件补核 L1 子项 3 条）；`deviation_rules.py` 实现参数与模型函数：",
        "",
        "| 来源条目 | L1 口径/机制 | 版本或日期 | 链接 |",
        "| --- | --- | --- | --- |",
    ]
    for s in l1:
        lines.append(
            f"| {s['name']} | {s['metric_or_scope']} | {s['version_or_date']} | [{_link_label(s)}]({s['url']}) |"
        )
    lines += [
        "",
        "**严禁入模型的范围**：",
        "",
        "- 山西「回收费用发用均分」（SX4）未在 1 号文核到，`SHANXI_RECOVERY_SPLIT_VERIFIED=None` 不内置均分假设。",
        "- 山东 `R1/R2/W1/W2/h` 无 L1 数值（`shandong_unverified_band_coefficients()` 直接抛错拒绝默认系数）；广东免考带 D1、储能/新能源豁免比例无数值。",
        "- 广东「批零价差基准与超额分成」（GD9）系外省参数串用，已弃用拦截；国家 1217 号现货基本规则已于 2026-10-15 有效期届满，不作现行依据（仅历史留痕说明）。",
        "- 浙江（含 30% 比例、1.05 倍数仅待核留痕，90–105 与 2027 条款不作现行）、江苏、上海（±5% 属 2027 且禁回溯 2026）、辽宁整省偏差数值均无 L1，仅作 `used_in_model:false` 留痕，绝不跨省套用。",
        "",
        f"**偏差包待核验留痕条目（`used_in_model:false`）共 {len(pend)} 条**（含原审核 32 个待核验编号，全部核验状态=`待核验`），与来源表逐条对应。",
        DEV_END,
    ]
    return "\n".join(lines)


def render_license_block(data: dict) -> str:
    """Render the 17-source spot 8760 redistribution license boundary table from JSON."""
    lic = sorted(
        [s for s in data["sources"] if s.get("audit_pack") == "spot_8760_license"],
        key=lambda x: int(x["audit_ref"].lstrip("#")),
    )
    lines = [
        LIC_BEGIN,
        "<!-- 本区块由 scripts/verify_data_sources.py 根据 docs/data_sources.json 自动生成，请勿手改。 -->",
        "### 5.1 十七个电力现货/负荷公开源许可边界总表（17 源逐条分级）",
        "",
        "**境外真实数据不随仓分发边界**：经许可核验后，本仓不收录境外真实 8760/现货明细文件；下表「许可允许再分发」仅表示该源许可边界允许在合规署名与筛选条件下再分发，不代表本仓已收录其数据。OPSD、Ember、JEPX 及商业聚合源一律不整包入仓。",
        "",
        "| 审核编号 | 数据源 | 核验分级 | 许可边界与禁区说明 | 再分发分级（可再分发 / 仅链接 / 仅本地 / 不入） | 进基准模型 | 来源页 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in lic:
        lines.append(
            f"| {s['audit_ref']} | {s['name']} | {s['verification_status']} | {s['boundary']} | {s['redistribution_category']} | {'是' if s['used_in_model'] else '否'} | [{_link_label(s)}]({s['url']}) |"
        )
    lines.append(LIC_END)
    return "\n".join(lines)


def _replace_marker_block(text: str, block: str) -> str:
    import re

    b0, b1 = block.splitlines()[0], block.splitlines()[-1]
    pattern = re.escape(b0) + r".*?" + re.escape(b1)
    if re.search(pattern, text, flags=re.S):
        return re.sub(pattern, lambda _: block, text, count=1, flags=re.S)
    anchor = END  # place right after main data source table block
    if anchor in text:
        return text.replace(anchor, anchor + "\n\n" + block, 1)
    return text.rstrip() + "\n\n" + block + "\n"


def check_b4_power_items(data: dict) -> None:
    """Anti-drift checks for power L1 deviation model & 8760 license table."""
    root_path = Path(__file__).resolve().parents[1]
    for s in data["sources"]:
        assert isinstance(s.get("boundary"), str) and len(s["boundary"].strip()) >= 6, (
            f"{s['id']} 缺少非空 boundary"
        )
        if str(s.get("audit_grade", "")).startswith("待核验") or s.get("verification_status") == "待核验":
            assert s["used_in_model"] is False, f"待核验条目 {s['id']} 严禁进模型"
    b4 = [s for s in data["sources"] if s.get("audit_pack") in ("deviation_assessment", "spot_8760_license")]
    assert len(b4) == len(_B4P_EXPECTED_VALUE), f"power 偏差与许可条目数异常: {len(b4)}"
    by_id = {s["id"]: s for s in b4}
    for s in b4:
        assert s["value"] == _B4P_EXPECTED_VALUE[s["id"]], f"{s['id']} value 被改动"
        assert s["model_values"] == _B4P_EXPECTED_MV[s["id"]], f"{s['id']} model_values 被改动"
    dev = [s for s in b4 if s["audit_pack"] == "deviation_assessment"]
    raw_usable = [s for s in dev if s["audit_grade"] == "可用"]
    assert len(raw_usable) == 14 and all(s["used_in_model"] for s in raw_usable)
    assert len([s for s in dev if s["audit_grade"] == "待核验"]) == 32
    assert len([s for s in b4 if s["audit_pack"] == "spot_8760_license" and s["audit_grade"] == "可用"]) == 7
    assert (
        len([s for s in b4 if s["audit_pack"] == "spot_8760_license" and s["audit_grade"] == "待核验"]) == 10
    )

    # code module bindings: deviation_rules constants must equal manifest model_values
    if str(root_path) not in sys.path:
        sys.path.insert(0, str(root_path))
    from power_market import deviation_rules as dr

    assert (
        by_id["b4d_sx3_vpp_30_20"]["model_values"]["vpp_load_neg_band"]
        == dr.SHANXI_L1_PARAMS["vpp_load_neg_band"]
    )
    assert (
        by_id["b4d_sx3_vpp_30_20"]["model_values"]["vpp_load_pos_band"]
        == dr.SHANXI_L1_PARAMS["vpp_load_pos_band"]
    )
    for suffix, params in [
        (
            "normal_user",
            (
                "normal_user_curve_neg_band",
                "normal_user_curve_pos_band",
                "normal_user_neg_diff_multiplier",
                "normal_user_pos_diff_multiplier",
            ),
        ),
        (
            "renew_excess",
            (
                "renew_month_excess_ratio",
                "renew_day_excess_ratio",
                "renew_excess_diff_multiplier",
                "low_output_capacity_ratio",
                "low_output_excess_start_ratio",
            ),
        ),
        (
            "user_declare",
            (
                "user_shortfall_min_ratio",
                "user_shortfall_multiplier",
                "user_over_declare_alpha",
                "user_over_declare_multiplier",
            ),
        ),
    ]:
        mv = by_id[f"b4d_sx_attach_{suffix}"]["model_values"]
        for k in params:
            assert mv[k] == dr.SHANXI_L1_PARAMS[k], (
                f"山西 L1 参数代码与 manifest 不一致: {k}={dr.SHANXI_L1_PARAMS[k]} vs {mv[k]}"
            )
    assert (
        by_id["b4d_sx_attach_normal_user"]["model_values"]["negative_spread_no_recovery"]
        == dr.SHANXI_L1_PARAMS["negative_spread_no_recovery"]
    )
    sd_mv = by_id["b4d_sd2_five_subjects_27"]["model_values"]
    assert sd_mv["subjects"] == dr.SHANDONG_L1_PARAMS["deviation_subjects"]
    assert (
        by_id["b4d_sd3_return_monthly_consumption"]["model_values"]["runtime_assessment_return_f"]
        == dr.SHANDONG_L1_PARAMS["runtime_assessment_return_f"]
    )
    assert (
        by_id["b4d_gs7_declare_cap_89"]["model_values"]["auxiliary_full_load_hours"]
        == dr.GANSU_L1_PARAMS["auxiliary_full_load_hours"]
    )
    assert (
        dr.RULE_VERSION_FRAMEWORK["national_metering_settlement_rule"]["effective"]
        == by_id["b4d_n3_settlement_976"]["model_values"]["effective"]
    )
    assert (
        dr.RULE_VERSION_FRAMEWORK["national_mid_long_term_rule"]["effective"]
        == by_id["b4d_n4_mlt_1656"]["model_values"]["effective"]
    )
    assert (
        dr.RULE_VERSION_FRAMEWORK["jiangsu_mid_long_term_rule"]["effective"]
        == by_id["b4d_js1_rule_14_framework"]["model_values"]["effective"]
    )
    assert (
        dr.RULE_VERSION_FRAMEWORK["liaoning_version_4_0"]["effective"]
        == by_id["b4d_ln2_version_4_0_date"]["model_values"]["effective"]
    )
    assert dr.SHANDONG_L1_PARAMS["deviation_subjects"][1] == "发电侧运行考核返还"
    # Guangdong settlement mode and Shandong negative price floor bindings (code <-> manifest <-> verify)
    assert dr.GUANGDONG_L1_PARAMS == {
        "out_of_curve_settlement": "spot_clearing_price",
        "rule_effective_date": "2025-02-17",
        "valid_years": 5,
    }, f"广东 L1 机制常量被改动: {dr.GUANGDONG_L1_PARAMS}"
    assert (
        dr.GUANGDONG_L1_PARAMS["out_of_curve_settlement"]
        == by_id["b4d_gd1_curve_out_spot"]["model_values"]["out_of_curve_settlement"]
    )
    assert dr.SHANDONG_L1_PARAMS["negative_recovery_price_zero"] is True
    assert by_id["b4d_sd2_five_subjects_27"]["model_values"]["negative_recovery_price_zero"] is True

    # Deprecated cross-province spread-share parameter guard (real non-tautological assertions)
    banned_phrase = "7 " + "元/MWh 5:5"
    banned_compact = "7元/" + "MWh 5:5"
    mf_blob = (root_path / "docs" / "data_sources.json").read_text(encoding="utf-8")
    readme_now = (root_path / "README.md").read_text(encoding="utf-8")
    code_now = (root_path / "power_market" / "deviation_rules.py").read_text(encoding="utf-8")
    for label, blob in (("manifest", mf_blob), ("README", readme_now), ("deviation_rules.py", code_now)):
        assert banned_phrase not in blob and banned_compact not in blob, f"{label} 含已弃用外省串用参数组合"
    assert "out_of_curve_settlement" in dr.GUANGDONG_L1_PARAMS and len(dr.GUANGDONG_L1_PARAMS) == 3

    # Foreign / license-boundary trace entries must never flip into baseline model
    full_by_id = {s["id"]: s for s in data["sources"]}
    for s in data["sources"]:
        if s.get("audit_pack") == "spot_8760_license":
            assert s["used_in_model"] is False, f"境外/许可边界登记源 {s['id']} 严禁 used_in_model=true"
    for fid in ("opsd_time_series_official", "entsoe_transparency_source", "gridstatus_code_vs_data_license"):
        assert full_by_id[fid]["used_in_model"] is False

    # Legacy 3 platform entries status must match 17-source license table
    assert (
        full_by_id["opsd_time_series_official"]["verification_status"]
        == full_by_id["b48760_opsd"]["verification_status"]
    )
    assert (
        full_by_id["entsoe_transparency_source"]["verification_status"]
        == full_by_id["b48760_entsoe"]["verification_status"]
    )
    assert (
        full_by_id["gridstatus_code_vs_data_license"]["verification_status"]
        == full_by_id["b48760_gridstatus_lib"]["verification_status"]
    )

    # National order 20 URL distinct from order 976 page
    n2_url = full_by_id["b4d_n2_basic_rule_20"]["url"]
    n3_url = full_by_id["b4d_n3_settlement_976"]["url"]
    assert n2_url == "https://zfxxgk.ndrc.gov.cn/web/iteminfo.jsp?id=20379" and n2_url != n3_url
    assert "id=20533" in n3_url

    # Manifest-derived source disposition table must match actual counts (no cross-repo carbon table)
    mf_actual = json.loads(mf_blob)
    all_src = mf_actual["sources"]
    pack_dev = [s for s in all_src if s.get("audit_pack") == "deviation_assessment"]
    pack_lic = [s for s in all_src if s.get("audit_pack") == "spot_8760_license"]
    pack_local = [s for s in all_src if not s.get("audit_pack")]
    assert len(all_src) == 72 and len(pack_dev) == 49 and len(pack_lic) == 17 and len(pack_local) == 6
    assert sum(1 for s in all_src if s["used_in_model"]) == 19
    assert "本仓来源表条目去向对账（manifest 实际收录口径）" in readme_now
    assert f"收录条目合计 **{len(all_src)}** 条" in readme_now

    # README auto-rendered blocks & test-count lock (tampering 175 -> 176 etc. fails here)
    rt = (root_path / "README.md").read_text(encoding="utf-8")
    assert DEV_BEGIN in rt and DEV_END in rt, "README 缺少偏差 L1 自动区块标记"
    assert render_dev_block(data) in rt, "README 偏差 L1 区块与 manifest 渲染结果不一致"
    assert LIC_BEGIN in rt and LIC_END in rt, "README 缺少 8760 许可边界自动区块标记"
    assert render_license_block(data) in rt, "README 8760 许可边界表与 manifest 渲染结果不一致"
    assert "python3 scripts/verify_data_sources.py --check" in rt, "README 复现命令缺少 verify --check"
    assert "fgw.ln.gov.cn/eportal/attachDir/fgw/2025/03/2025030410110234850.pdf" in rt, (
        "README 真实数据校验节缺少辽宁逐日表链接"
    )
    assert "国能发监管〔2024〕9" in rt, "README 缺少国能发监管 2024 9 号披露框架"
    import re

    m_tot = re.search(r"\|\s*\*\*合计\*\*\s*\|\s*\*\*(\d+)\*\*", rt)
    assert m_tot and int(m_tot.group(1)) == 175, (
        f"README 测试分布表合计须为 175（实际 {m_tot.group(1) if m_tot else None}）"
    )
    assert "175 项" in rt, "README 未声明 175 项测试"
    t_cons = (root_path / "tests" / "test_readme_and_consistency.py").read_text(encoding="utf-8")
    assert "EXPECTED_TEST_COUNT = 175" in t_cons, "测试锁 EXPECTED_TEST_COUNT 须与 175 同步"


def _replace_or_insert_block(readme_text: str, full_block: str, anchor_h2: str) -> str:
    """若 README 已有标记块则原地替换；否则插入指定 H2 小节末尾（幂等）。"""
    if BEGIN in readme_text and END in readme_text:
        i = readme_text.index(BEGIN)
        j = readme_text.index(END, i) + len(END)
        return readme_text[:i] + full_block + readme_text[j:]
    assert anchor_h2 in readme_text, f"README 找不到插入锚点标题: {anchor_h2}"
    h = readme_text.index(anchor_h2)
    nxt = readme_text.find("\n## ", h + len(anchor_h2))
    if nxt == -1:
        return readme_text.rstrip() + "\n\n" + full_block + "\n"
    return readme_text[:nxt].rstrip() + "\n\n" + full_block + "\n" + readme_text[nxt:]


def check_all() -> str:
    """执行离线全量校验，返回标准通过摘要字符串。"""
    data = load_data()
    n_ver, n_demo, n_pend = validate_data(data)
    repo_extra_checks(data)
    readme = README_PATH.read_text(encoding="utf-8")
    expected_block = render_full_block(data)
    assert BEGIN in readme and END in readme, "README 缺少 DATA_SOURCE_TABLE 标记块"
    i = readme.index(BEGIN)
    j = readme.index(END, i) + len(END)
    assert readme[i:j] == expected_block, (
        "README 来源表与 docs/data_sources.json 不一致，请运行 --update-readme"
    )
    # 禁止本机绝对路径泄露
    assert ("/" + "home/user/") not in json.dumps(data, ensure_ascii=False), "来源表含本机绝对路径"
    slug = data.get("slug", "repo")
    return (
        f"DATA_SOURCE_CHECK_PASS repo={slug} "
        f"sources={len(data['sources'])} verified={n_ver} demo={n_demo} pending={n_pend}"
    )


def online_probe() -> None:
    """人工可选联网探测：仅打印官方来源 URL 的 HTTP 可达状态，不修改仓库文件。"""
    data = load_data()
    for item in data["sources"]:
        if item["verification_status"] != "已复核":
            continue
        url = item["url"]
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (data-source-check)"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                print(f"[{resp.status}] {item['id']} {url}")
        except Exception as exc:  # noqa: BLE001 - 人工诊断脚本打印原因即可
            print(f"[UNREACHABLE] {item['id']} {url} -> {type(exc).__name__}: {exc}")


def main() -> None:
    """命令行入口：互斥选择离线检查、README 更新或在线探测。"""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="离线校验 schema、常量与 README 同源")
    group.add_argument("--update-readme", action="store_true", help="根据 JSON 幂等回写 README 标记块")
    group.add_argument("--online", action="store_true", help="联网探测已复核官方链接可达性（不写文件）")
    parser.add_argument("--anchor-h2", default="", help="首次插入 README 来源表时的目标 H2 标题原文")
    args = parser.parse_args()
    if args.update_readme:
        assert args.anchor_h2, "--update-readme 首次插入需指定 --anchor-h2"
        text = README_PATH.read_text(encoding="utf-8")
        new_text = _replace_or_insert_block(text, render_full_block(load_data()), args.anchor_h2)
        README_PATH.write_text(new_text, encoding="utf-8")
        print(check_all())
    elif args.online:
        online_probe()
    else:
        print(check_all())


if __name__ == "__main__":
    main()
