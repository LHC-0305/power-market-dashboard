"""Streamlit 界面端到端测试（AppTest 驱动真实脚本执行，核心指标与计算包交叉对账）。

覆盖范围：
- 默认演示页 6 个 Tab、顶部 6 卡与异常 3 卡、5 个真实可用下载按钮；
- 修改颗粒度、窗口、阈值、共线特征、相关系数方法后界面 KPI 与核心实时重算结果逐字一致（杜绝硬编码假指标）；
- 窗口重叠、空异常特征、无文件上传、无新能源上传、GB18030 乱序中文脏数据、损坏 CSV 等边界；
- 列映射 off-by-one 回归锁死、手动列映射覆盖、离线 HTML 报告按需生成与参数变更防陈旧机制。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest

from power_market import (
    DEFAULT_ANOMALY_FEATURES,
    DEMO_DATA_LABEL,
    UPLOAD_DATA_LABEL,
    MarketConfig,
    capture_metrics,
    clean_market_dataframe,
    dashboard_kpi_cards,
    ensure_time_columns,
    generate_demo_market,
    guess_column_mapping,
    load_csv_bytes,
    overview_kpis,
    sample_csv_bytes,
)

APP_PATH = str(ROOT / "app.py")
EV_LABEL = "晚峰窗口（小时，含首不含尾）"
TH_LABEL = "异常得分阈值"
FEAT_LABEL = "异常检测特征"
SRC_LABEL = "数据来源"
UPLOAD_SOURCE = "上传 CSV 数据"
NONE_OPT = "（不使用）"


def _at() -> AppTest:
    """启动一个全新 AppTest 实例并执行默认参数首跑。"""
    at = AppTest.from_file(APP_PATH, default_timeout=240).run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def _find(items, label: str):
    for item in items:
        if item.label == label:
            return item
    raise AssertionError(
        f"未找到 label={label!r} 的控件；现有 labels={[getattr(i, 'label', None) for i in items]}"
    )


def _radio(at: AppTest, label: str):
    return _find(at.radio, label)


def _slider(at: AppTest, label: str):
    return _find(at.slider, label)


def _select(at: AppTest, label: str):
    return _find(at.selectbox, label)


def _ms(at: AppTest, label: str):
    return _find(at.multiselect, label)


def _metrics(at: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


def _top6_metrics(at: AppTest) -> dict[str, str]:
    """顶部 6 卡与 Tab 4 的 3 个异常指标 label 不重叠，前 6 个即顶部 KPI 卡。"""
    assert len(at.metric) == 9
    labels = list(_metrics(at).keys())
    assert len(set(labels)) == 9, f"指标卡 label 必须唯一，实际 {labels}"
    return dict(list(_metrics(at).items())[:6])


def test_default_dashboard_matches_core_kpis_and_exports() -> None:
    at = _at()
    assert len(at.exception) == 0 and len(at.error) == 0
    assert len(at.tabs) == 7
    assert [t.label for t in at.tabs] == [
        "1 时序总览与价差",
        "2 峰谷规律与热力图",
        "3 新能源捕获与相关性",
        "4 异常日识别与回放",
        "5 报告导出与方法说明",
        "6 计量稳健与因果回测",
        "7 中长期与现货三段结算",
    ]

    cfg = MarketConfig()
    demo = ensure_time_columns(generate_demo_market(cfg))
    k = overview_kpis(demo, interval_minutes=60.0, evening_window=(18, 21), midday_window=(10, 15))
    cap_pv = capture_metrics(demo, "pv", interval_minutes=60.0)
    expected_cards = {c["label"]: c["value"] for c in dashboard_kpi_cards(k, cap_pv, None)}
    top6 = _top6_metrics(at)
    assert top6 == expected_cards
    # 独立字面量钉住（防止格式化函数与卡片映射同时出错仍自洽）
    assert top6 == {
        "有效样本点数": "8,760",
        "平均电价 (元/MWh)": "358.13",
        "日均峰谷价差 (元/MWh)": "329.44",
        "负电价时长占比": "1.45%",
        "晚峰−午谷价差 (元/MWh)": "242.02",
        "光伏电价捕获率": "70.00%",
    }
    m_all = _metrics(at)
    assert m_all["异常检出天数 (天)"] == "8"
    assert m_all["异常日比例 (%)"] == "2.19%"
    assert m_all["最大异常得分"] == "3.611"

    assert _ms(at, FEAT_LABEL).value == list(DEFAULT_ANOMALY_FEATURES)

    dl_btns = {b.label: b for b in at.download_button}
    expected_dl = {
        "导出明细 CSV",
        "导出多表 Excel",
        "导出离线 HTML 报告",
        "导出 JSON 摘要",
        "下载示例 CSV 模板（21天）",
    }
    assert set(dl_btns) == expected_dl
    for label, b in dl_btns.items():
        assert not b.proto.disabled, f"{label} 不应被禁用"
        assert b.proto.url and len(b.proto.url) > 0, f"{label} 缺少实际下载内容 URL"

    page_md = " ".join(m.value for m in at.markdown)
    assert DEMO_DATA_LABEL in page_md
    assert not at.warning


def test_demo_granularity_change_recomputes_kpis_not_hardcoded() -> None:
    at = _at()
    _select(at, "模拟时间颗粒度（分钟）").set_value(15).run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert not at.error

    cfg15 = MarketConfig(interval_minutes=15)
    demo15 = ensure_time_columns(generate_demo_market(cfg15))
    k15 = overview_kpis(demo15, interval_minutes=15.0, evening_window=(18, 21), midday_window=(10, 15))
    cap15 = capture_metrics(demo15, "pv", interval_minutes=15.0)
    expected = {c["label"]: c["value"] for c in dashboard_kpi_cards(k15, cap15, None)}
    top6 = _top6_metrics(at)
    assert top6 == expected
    assert top6["有效样本点数"] == "35,040"


def test_window_overlap_guard_and_evening_window_kpi_recompute() -> None:
    at = _at()
    _slider(at, EV_LABEL).set_value((12, 19)).run()
    assert not at.exception
    assert any("重叠" in e.value for e in at.error)
    assert len(at.metric) == 0  # st.stop() 后不展示误导性 KPI

    _slider(at, EV_LABEL).set_value((19, 23)).run()
    assert not at.exception and not at.error
    cfg = MarketConfig()
    demo = ensure_time_columns(generate_demo_market(cfg))
    k = overview_kpis(demo, interval_minutes=60.0, evening_window=(19, 23), midday_window=(10, 15))
    assert _metrics(at)["晚峰−午谷价差 (元/MWh)"] == f"{k['evening_minus_midday_spread']:.2f}"
    assert _metrics(at)["晚峰−午谷价差 (元/MWh)"] != "242.02"


def test_anomaly_threshold_zero_days_and_empty_features_guard() -> None:
    at = _at()
    _slider(at, TH_LABEL).set_value(10.0).run()
    assert not at.exception
    m = _metrics(at)
    assert m["异常检出天数 (天)"] == "0"
    assert m["异常日比例 (%)"] == "0.00%"
    assert any("未检出异常" in w.value for w in at.warning)

    _slider(at, TH_LABEL).set_value(3.0).run()
    _ms(at, FEAT_LABEL).set_value([]).run()
    assert not at.exception
    assert any("至少勾选 1 项" in w.value for w in at.warning)


def test_collinear_ols_variables_auto_dropped_and_spearman_and_bins() -> None:
    at = _at()
    _ms(at, "OLS 解释变量选择").set_value(["load", "pv", "wind", "net_load"])
    _radio(at, "相关系数方法").set_value("spearman")
    _slider(at, "Merit-order 净负荷分箱数").set_value(8).run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert not at.error
    text_all = " ".join(x.value for group in (at.markdown, at.caption, at.subheader, at.info) for x in group)
    assert "完全共线列" in text_all
    assert "spearman" in text_all.lower()


def test_upload_without_file_shows_template_and_zero_fake_kpis() -> None:
    at = _at()
    _radio(at, SRC_LABEL).set_value(UPLOAD_SOURCE).run()
    assert not at.exception and not at.error
    assert len(at.metric) == 0, "未上传文件时绝不能展示伪造 KPI"
    btns = [b.label for b in at.download_button]
    assert btns == ["下载示例 CSV 模板（21天）"]
    assert any("CSV" in i.value for i in at.info)


def test_upload_sample_csv_defaults_and_kpis_match_clean_pipeline() -> None:
    at = _at()
    _radio(at, SRC_LABEL).set_value(UPLOAD_SOURCE).run()
    b_clean = sample_csv_bytes()
    at.file_uploader[0].upload("sample.csv", b_clean, "text/csv").run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert not at.error, [e.value for e in at.error]

    # 回归锁死：智能预选必须精确落在时间/电价/负荷/光伏/风电列，不允许右移一格
    assert _select(at, "时间列映射").value == "timestamp"
    assert _select(at, "电价列映射").value == "price"
    assert _select(at, "负荷列映射").value == "load"
    assert _select(at, "光伏列映射（可选）").value == "pv"
    assert _select(at, "风电列映射（可选）").value == "wind"

    raw = load_csv_bytes(b_clean)
    mp = guess_column_mapping(list(raw.columns))
    cdf, rep = clean_market_dataframe(raw, mp, max_interp_gap=4)
    assert all(v == 0 for v in rep.conservation_check().values())
    k = overview_kpis(
        cdf,
        interval_minutes=rep.median_interval_minutes,
        evening_window=(18, 21),
        midday_window=(10, 15),
    )
    cap_pv = capture_metrics(cdf, "pv", interval_minutes=rep.median_interval_minutes) if rep.has_pv else None
    expected_cards = {c["label"]: c["value"] for c in dashboard_kpi_cards(k, cap_pv, None)}
    assert _top6_metrics(at) == expected_cards
    assert UPLOAD_DATA_LABEL in " ".join(m.value for m in at.markdown)


def test_upload_without_renewables_never_fakes_pv_capture_or_net_load() -> None:
    at = _at()
    _radio(at, SRC_LABEL).set_value(UPLOAD_SOURCE).run()
    ts = pd.date_range("2025-06-01", periods=14 * 24, freq="1h")
    rng = np.random.default_rng(7)
    only_l = pd.DataFrame(
        {
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "price": 300.0 + 60.0 * np.sin(np.arange(len(ts)) / 4.0) + rng.normal(0, 3, len(ts)),
            "load": 1500.0 + 30.0 * np.cos(np.arange(len(ts)) / 7.0),
        }
    )
    raw_b = only_l.to_csv(index=False).encode("utf-8-sig")
    at.file_uploader[0].upload("load_only.csv", raw_b, "text/csv").run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert not at.error, [e.value for e in at.error]

    top6 = _top6_metrics(at)
    assert list(top6.keys())[5] == "负荷加权均价 (元/MWh)"
    assert "光伏电价捕获率" not in top6
    assert "风电电价捕获率" not in top6

    loaded = load_csv_bytes(raw_b)
    cdf, rep = clean_market_dataframe(loaded, guess_column_mapping(list(loaded.columns)), max_interp_gap=4)
    k = overview_kpis(
        cdf, interval_minutes=rep.median_interval_minutes, evening_window=(18, 21), midday_window=(10, 15)
    )
    assert top6["平均电价 (元/MWh)"] == f"{k['mean_price']:.2f}"
    assert top6["负荷加权均价 (元/MWh)"] == f"{k['load_weighted_price']:.2f}"

    assert "绝不拿总负荷冒充净负荷" in " ".join(i.value for i in at.info)
    dl_labels = {b.label for b in at.download_button}
    assert {"导出明细 CSV", "导出多表 Excel", "导出离线 HTML 报告", "导出 JSON 摘要"}.issubset(dl_labels)


def test_upload_gb18030_chinese_manual_mapping_override_and_dirty_conservation() -> None:
    at = _at()
    _radio(at, SRC_LABEL).set_value(UPLOAD_SOURCE).run()

    n = 240  # 30min × 240 = 5 天
    ts = pd.date_range("2025-08-01", periods=n, freq="30min")
    rng = np.random.default_rng(123)
    col_guess_p = (300 + 40 * np.sin(np.arange(n) / 5.0)).round(4)
    col_manual_p = (500 + 20 * np.cos(np.arange(n) / 7.0)).round(4)
    df_in = pd.DataFrame(
        {
            "随机字段A": rng.integers(1, 5, size=n),
            "谷段电价": col_guess_p,
            "备用报价": col_manual_p,
            "实测负荷": (1000 + 50 * np.cos(np.arange(n) / 9.0)).round(3),
            "时间戳列": ts.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    # 在手动选择的列上注入脏值：负电价（必须保留）、文本坏值（计入插值）、负负荷（置缺失后插值）
    df_in["备用报价"] = df_in["备用报价"].astype(object)
    df_in.loc[6, "备用报价"] = -25.0
    df_in.loc[10, "备用报价"] = "坏文本"
    df_in.loc[20, "实测负荷"] = -99.0
    raw_gb = df_in.to_csv(index=False).encode("gb18030")

    at.file_uploader[0].upload("cn_dirty.csv", raw_gb, "text/csv").run()
    assert not at.exception, [str(e.value) for e in at.exception]

    _select(at, "时间列映射").set_value("时间戳列")
    _select(at, "电价列映射").set_value("备用报价")
    _select(at, "负荷列映射").set_value("实测负荷")
    _select(at, "光伏列映射（可选）").set_value(NONE_OPT)
    _select(at, "风电列映射（可选）").set_value(NONE_OPT).run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert not at.error, [e.value for e in at.error]

    loaded = load_csv_bytes(raw_gb)
    mp = {"timestamp": "时间戳列", "price": "备用报价", "load": "实测负荷", "pv": None, "wind": None}
    cdf, rep = clean_market_dataframe(loaded, mp, max_interp_gap=4)
    assert rep.n_non_numeric_cells == 1, rep.to_dict()
    assert rep.n_negative_power_cells == 1, rep.to_dict()
    assert all(v == 0 for v in rep.conservation_check().values())
    assert (cdf["price"] == -25.0).any(), "清洗管线不得截断负电价"

    top6 = _top6_metrics(at)
    k = overview_kpis(cdf, interval_minutes=30.0, evening_window=(18, 21), midday_window=(10, 15))
    assert top6["平均电价 (元/MWh)"] == f"{k['mean_price']:.2f}"
    # 证明确实用了手动选的“备用报价”（均值约 500）而不是猜测的“谷段电价”（均值约 300）
    assert 490 < float(top6["平均电价 (元/MWh)"].replace(",", "")) < 510


def test_upload_invalid_csv_fails_gracefully_with_error_not_exception() -> None:
    at = _at()
    _radio(at, SRC_LABEL).set_value(UPLOAD_SOURCE).run()
    at.file_uploader[0].upload("broken.csv", b"", "text/csv").run()
    assert not at.exception, "空文件或损坏 CSV 必须优雅提示错误，不能抛未捕获异常"
    assert len(at.error) >= 1
    assert len(at.metric) == 0


def test_lazy_full_html_report_and_stale_guard_on_param_change() -> None:
    at = _at()
    assert not any("已与当前参数同步" in s.value for s in at.success)
    btn_full = next(b for b in at.button if "完整 HTML 报告" in b.label)

    btn_full.click().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert any("已与当前参数同步" in s.value for s in at.success)
    assert len(at.download_button) == 5
    assert all(b.proto.url for b in at.download_button)

    _slider(at, TH_LABEL).set_value(2.85).run()
    assert not at.exception
    assert not any("已与当前参数同步" in s.value for s in at.success)
    assert len(at.download_button) == 5
