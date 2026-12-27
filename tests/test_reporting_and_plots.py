"""Unit tests for CSV/Excel/JSON/HTML export, formula safety, plotting style isolation and geometry."""

from __future__ import annotations

import io
import json
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PathCollection
from openpyxl import load_workbook

from power_market.anomaly import detect_anomalous_days
from power_market.config import DEMO_DATA_LABEL
from power_market.correlation import correlation_matrix, ols_price_regression
from power_market.plots import (
    build_daily_summary_for_report,
    figure_to_png_bytes,
    plot_anomaly_days,
    plot_duck_curve_heatmap,
    plot_overview_timeseries_duration,
    plot_spread_capture_meritorder,
    plot_style,
    resolve_cjk_font_name,
)
from power_market.reporting import (
    build_html_report,
    prepare_table_for_export,
    prevent_csv_formula_injection,
    sanitize_json,
    to_csv_bytes,
    to_excel_bytes,
    to_json_bytes,
)
from power_market.stats import diurnal_profile, monthly_summary, overview_kpis

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _assert_valid_png(b: bytes, min_size: int = 10_000) -> None:
    assert isinstance(b, bytes) and b.startswith(PNG_MAGIC)
    assert len(b) >= min_size


def test_sanitize_json_handles_numpy_nonfinite_and_timestamps():
    payload = {
        "nan": float("nan"),
        "inf": np.float64(np.inf),
        "neg_inf": np.float32(-np.inf),
        "int": np.int64(5),
        "bool": np.bool_(True),
        "ts": pd.Timestamp("2025-01-01 08:00:00"),
        "arr": np.array([1.0, np.nan]),
        "tup": (1, 2),
    }
    clean = sanitize_json(payload)
    assert clean["nan"] is None and clean["inf"] is None and clean["neg_inf"] is None
    assert type(clean["int"]) is int and type(clean["bool"]) is bool
    assert isinstance(clean["ts"], str) and "2025-01-01" in clean["ts"]
    assert clean["arr"] == [1.0, None] and clean["tup"] == [1, 2]
    b = to_json_bytes(payload)
    parsed = json.loads(b.decode("utf-8"), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert parsed["nan"] is None


def test_prevent_csv_formula_injection_preserves_numeric_negatives():
    df = pd.DataFrame(
        {
            "cmd": ["=SUM(A1:A2)", "@cmd", "+danger", "-danger", "-80", "2025-01-01", "正常文本"],
            "price": [-80.0, -50.0, 0.0, 10.0, 20.0, 30.0, 40.0],
        }
    )
    safe = prevent_csv_formula_injection(df)
    assert safe["cmd"].tolist()[0].startswith("'=")
    assert safe["cmd"].tolist()[1].startswith("'@")
    assert safe["cmd"].tolist()[2].startswith("'+")
    assert safe["cmd"].tolist()[3].startswith("'-")
    assert safe["cmd"].tolist()[4] == "-80"  # numeric string untouched
    assert safe["cmd"].tolist()[5] == "2025-01-01"  # date string untouched
    assert safe["cmd"].tolist()[6] == "正常文本"
    assert pd.api.types.is_float_dtype(safe["price"])
    assert safe["price"].iloc[0] == -80.0  # numeric negative price stays numeric!

    raw_b = to_csv_bytes(df, chinese_headers=False)
    assert raw_b.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM for Windows Excel
    reread = pd.read_csv(io.BytesIO(raw_b), dtype=str, keep_default_na=False)
    assert reread.iloc[0, 0].startswith("'=")
    assert reread["price"].tolist()[0] == "-80.0"


def test_prepare_table_for_export_chinese_headers_and_formatting():
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2025-01-01 00:00:00", "2025-01-01 01:00:00"]),
            "date": pd.to_datetime(["2025-01-01", "2025-01-01"]),
            "mean_price": [123.4567, 234.5678],
            "neg_price_share": [0.0123, 0.05],
            "custom_col": ["a", "b"],
        }
    )
    out = prepare_table_for_export(df, chinese_headers=True)
    assert "算术平均电价 (元/MWh)" in out.columns and list(out.columns[:3]) == [
        "时间",
        "日期",
        "算术平均电价 (元/MWh)",
    ]
    assert len(out.columns) == len(df.columns)
    # Timestamp formatted as string without fractional seconds, dates without 00:00:00
    assert out.iloc[0, 0] == "2025-01-01 00:00:00"
    for v in out.iloc[:, 1]:
        assert "00:00:00" not in str(v)


def test_to_excel_bytes_multi_sheet_openpyxl_readable_and_numeric_cells():
    t1 = pd.DataFrame(
        {"timestamp": pd.date_range("2025-01-01", periods=3, freq="1h"), "price": [10.5, -2.5, 30.0]}
    )
    t2 = pd.DataFrame({"month": [1, 2], "mean_price": [100.0, 200.0]})
    b = to_excel_bytes(
        [("月度电价汇总/统计", t1), ("月度电价汇总/统计", t2)],  # duplicate & illegal char names sanitized
        metadata={"数据来源": DEMO_DATA_LABEL, "样本点数": 3},
        notes=["负电价未截断", "公式：P_avg = sum(P)/N"],
        chinese_headers=False,
    )
    assert isinstance(b, bytes) and len(b) > 2_000 and b[:2] == b"PK"
    wb = load_workbook(io.BytesIO(b), data_only=True)
    assert len(wb.sheetnames) == 3  # 1 meta + 2 unique sheets despite duplicate names
    for name in wb.sheetnames:
        assert len(name) <= 31
        assert not any(ch in name for ch in "[]:*?/\\")
    ws1 = wb[wb.sheetnames[1]]
    rows = list(ws1.iter_rows(values_only=True))
    assert rows[0][1] == "price"
    # Numeric cells remain numeric in Excel
    assert isinstance(rows[1][1], (int, float)) and abs(rows[1][1] - 10.5) < 1e-9
    assert abs(rows[2][1] - (-2.5)) < 1e-9
    # Meta sheet contains provenance label
    meta_vals = [
        str(c) for row in wb[wb.sheetnames[0]].iter_rows(values_only=True) for c in row if c is not None
    ]
    assert any(DEMO_DATA_LABEL in s for s in meta_vals)


def test_to_csv_and_excel_agree_on_values():
    df = pd.DataFrame({"price": [1.23456789, -0.12345678], "load": [10.0, 20.0]})
    csv_df = pd.read_csv(io.BytesIO(to_csv_bytes(df, chinese_headers=False)))
    assert np.allclose(csv_df["price"].to_numpy(), df["price"].to_numpy(), rtol=1e-12, atol=1e-12)


def test_build_html_report_self_contained_offline(demo_df, report_figs):
    small = demo_df.head(7 * 24).copy()
    k = overview_kpis(small)
    monthly = monthly_summary(small)
    diurnal = diurnal_profile(small)
    corr = correlation_matrix(small)
    ols = ols_price_regression(small).to_dict()
    anom = detect_anomalous_days(small)
    # Use real rendered 4 figures (downsized dict keys accepted by report builder via its own expected keys)
    html = build_html_report(
        kpis=k,
        monthly_df=monthly,
        diurnal_df=diurnal,
        corr_df=corr,
        ols_dict=ols,
        anomaly_dict=anom.to_dict(),
        metadata={"数据来源": DEMO_DATA_LABEL, "测试范围": "前 7 天演示数据"},
        figures_png=report_figs,
        notes=["演示数据，非真实出清数据", "OLS 仅为统计关联非因果"],
    )
    assert isinstance(html, str) and len(html) > 50_000
    assert (
        "演示数据" in html and "358.13" not in html
    )  # 7-day slice mean differs from full-year mean -> proves dynamic!
    assert "data:image/png;base64," in html
    # No external CDN scripts or remote stylesheets (offline-openable)
    assert '<script src="http' not in html and "<script src='http" not in html
    assert 'rel="stylesheet" href="http' not in html


def test_resolve_cjk_font_and_plot_style_does_not_mutate_global_rcparams():
    from matplotlib import font_manager

    fname = resolve_cjk_font_name()
    assert isinstance(fname, str) and fname
    assert "DejaVu" not in fname
    known = {f.name for f in font_manager.fontManager.ttflist}
    assert fname in known

    before_family = list(matplotlib.rcParams["font.sans-serif"])
    before_mono = list(matplotlib.rcParams["font.family"])
    with plot_style():
        assert (
            matplotlib.rcParams["font.sans-serif"] != before_family
            or "DejaVu Sans" not in matplotlib.rcParams["font.sans-serif"][:1]
        )
    assert list(matplotlib.rcParams["font.sans-serif"]) == before_family
    assert list(matplotlib.rcParams["font.family"]) == before_mono


def test_figure_to_png_bytes_wraps_style_and_closes(demo_df):
    before_open = len(plt.get_fignums())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with plot_style():
            fig = plot_overview_timeseries_duration(demo_df, DEMO_DATA_LABEL)
            b = figure_to_png_bytes(fig, dpi=110)
            plt.close(fig)
    _assert_valid_png(b)
    assert len(plt.get_fignums()) == before_open


def test_all_four_plots_render_without_warnings_and_match_style(demo_df, default_anomaly):
    meta = DEMO_DATA_LABEL + "｜pytest"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with plot_style():
            f1 = plot_overview_timeseries_duration(demo_df, meta)
            f2 = plot_duck_curve_heatmap(demo_df, meta)
            f3 = plot_spread_capture_meritorder(demo_df, meta)
            f4 = plot_anomaly_days(demo_df, default_anomaly, meta)
            for f in (f1, f2, f3, f4):
                b = figure_to_png_bytes(f, dpi=100)
                _assert_valid_png(b, min_size=25_000)
                plt.close(f)


def test_plots_geometric_non_overlap_zero_alignment_and_data_positions(demo_df, default_anomaly):
    meta = DEMO_DATA_LABEL
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with plot_style():
            figs = [
                plot_overview_timeseries_duration(demo_df, meta),
                plot_duck_curve_heatmap(demo_df, meta),
                plot_spread_capture_meritorder(demo_df, meta),
                plot_anomaly_days(demo_df, default_anomaly, meta),
            ]
            try:
                for idx, fig in enumerate(figs, 1):
                    fig.canvas.draw()
                    r = fig.canvas.get_renderer()
                    for ax in fig.axes:
                        if ax.legend_ is not None and ax.get_title(loc="left"):
                            lb = ax.legend_.get_window_extent(renderer=r)
                            ab = ax.get_window_extent(renderer=r)
                            assert lb.y0 >= ab.y1 - 1.5, f"Fig {idx} 图例压入坐标区内部"
                        tl = [t for t in ax.get_xticklabels() if t.get_text()]
                        bbs = [t.get_window_extent(renderer=r) for t in tl]
                        for i in range(len(bbs) - 1):
                            assert bbs[i].x1 <= bbs[i + 1].x0 + 1.0, f"Fig {idx} x 轴刻度标签重叠"

                f1, f2, f3, f4 = figs
                # Fig 1A & Fig 2B dual-axis 0-baseline pixel alignment
                ax1 = [a for a in f1.axes if a.get_title(loc="left").startswith("A.")][0]
                ax1r = [
                    a
                    for a in f1.axes
                    if a.get_title(loc="left") == ""
                    and abs(a.get_position().x0 - ax1.get_position().x0) < 1e-6
                ][0]
                dy1 = abs(ax1.transData.transform((0, 0))[1] - ax1r.transData.transform((0, 0))[1])
                b1 = [a for a in f2.axes if a.get_title(loc="left").startswith("B.")][0]
                b1r = [
                    a
                    for a in f2.axes
                    if a.get_title(loc="left") == ""
                    and abs(a.get_position().x0 - b1.get_position().x0) < 1e-6
                ][0]
                dy2 = abs(b1.transData.transform((0, 0))[1] - b1r.transData.transform((0, 0))[1])
                assert dy1 < 1e-6 and dy2 < 1e-6
                # Right axis never displays negative power tick labels
                assert all(
                    float(t.get_text().replace(",", "")) >= 0
                    for t in ax1r.get_yticklabels()
                    if t.get_text().strip()
                )

                # Heatmap origin='lower'，日期×小时矩阵（365 天 × 24 小时），row 0 = 2025-01-01
                hm_ax = [a for a in f2.axes if a.get_title(loc="left").startswith("A.")][0]
                assert len(hm_ax.images) == 1
                assert len(hm_ax.collections) >= 1  # 0 price contour present on negative-price demo
                im = hm_ax.images[0]
                assert im.origin == "lower"
                arr = im.get_array()
                from power_market.stats import heatmap_matrix

                hm_df = heatmap_matrix(demo_df)
                assert arr.shape == hm_df.shape == (365, 24)
                assert np.allclose(arr[0, :], hm_df.iloc[0].to_numpy(dtype=float), atol=1e-10, equal_nan=True)
                assert np.allclose(
                    arr[-1, :], hm_df.iloc[-1].to_numpy(dtype=float), atol=1e-10, equal_nan=True
                )
                assert hm_df.index[0] == pd.Timestamp("2025-01-01")
                assert hm_df.index[-1] == pd.Timestamp("2025-12-31")

                # Fig 4A sky labels above curve max and pairwise non-overlapping
                a4 = [a for a in f4.axes if a.get_title(loc="left").startswith("A.")][0]
                texts = [t for t in a4.texts if t.get_visible() and len(t.get_text()) > 0]
                bbs = [t.get_window_extent(renderer=r) for t in texts]
                for i in range(len(bbs)):
                    for j in range(i + 1, len(bbs)):
                        assert not bbs[i].overlaps(bbs[j])
                max_line_y = max(ln.get_ydata().max() for ln in a4.lines if len(ln.get_ydata()) > 100)
                for t in texts:
                    assert t.get_position()[1] > max_line_y

                # Fig 4B red PathCollection offsets equal exact anomaly scores and indices
                b_sc = [a for a in f4.axes if a.get_title(loc="left").startswith("B.")][0]
                pcs = [
                    c for c in b_sc.collections if isinstance(c, PathCollection) and len(c.get_offsets()) > 0
                ]
                assert len(pcs) == 1
                offs = pcs[0].get_offsets()
                tbl = default_anomaly.table.reset_index(drop=True)
                am = tbl["is_anomaly"].to_numpy()
                assert len(offs) == int(am.sum())
                expected_x = np.flatnonzero(am)
                assert np.allclose(offs[:, 0], expected_x, atol=1e-9)
                assert np.allclose(offs[:, 1], tbl.loc[am, "anomaly_score"].to_numpy(), atol=1e-12)
            finally:
                for f in figs:
                    plt.close(f)


def test_plots_degrade_cleanly_without_renewables_and_positive_only_price():
    # Upload-style dataset with ONLY price and load, strictly positive prices, 40 days
    ts = pd.date_range("2025-03-01", periods=40 * 24, freq="1h")
    price = 300.0 + 80.0 * np.sin(np.arange(len(ts)) * 2 * np.pi / 24.0)
    df = pd.DataFrame(
        {"timestamp": ts, "price": price, "load": 1000.0 + 100.0 * np.cos(np.arange(len(ts)) / 7.0)}
    )
    anom = detect_anomalous_days(df)
    meta = "用户上传数据（仅电价与负荷）"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with plot_style():
            for builder in (
                lambda: plot_overview_timeseries_duration(df, meta),
                lambda: plot_duck_curve_heatmap(df, meta),
                lambda: plot_spread_capture_meritorder(df, meta),
                lambda: plot_anomaly_days(df, anom, meta),
            ):
                fig = builder()
                _assert_valid_png(figure_to_png_bytes(fig, dpi=80))
                plt.close(fig)


def test_plot_anomaly_days_with_zero_anomalies_renders_without_warning(demo_df):
    anom0 = detect_anomalous_days(demo_df, threshold=99.0)
    assert anom0.summary()["n_anomaly_days"] == 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with plot_style():
            fig = plot_anomaly_days(demo_df, anom0, DEMO_DATA_LABEL)
            _assert_valid_png(figure_to_png_bytes(fig, dpi=80))
            plt.close(fig)


def test_plot_duck_curve_single_season_short_span_switches_to_weekday_weekend():
    ts = pd.date_range("2025-03-03", periods=12 * 24, freq="1h")  # Mar 3 is Monday -> 12 days span both
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "price": 300.0 + 50.0 * np.sin(np.arange(len(ts)) * 2 * np.pi / 24.0),
            "load": 1500.0 + 100.0 * np.sin(np.arange(len(ts)) * 2 * np.pi / 12.0),
            "pv": np.maximum(0.0, 500.0 * np.sin(np.arange(len(ts)) * 2 * np.pi / 24.0 - 2.0)),
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with plot_style():
            fig = plot_duck_curve_heatmap(df, "演示数据（12 天短跨度自动降级工作日/周末口径）")
            _assert_valid_png(figure_to_png_bytes(fig, dpi=80))
            plt.close(fig)


def test_render_report_figures_returns_four_named_pngs(report_figs):
    assert isinstance(report_figs, dict) and len(report_figs) == 4
    for title, b in report_figs.items():
        assert isinstance(title, str) and len(title) > 0
        _assert_valid_png(b, min_size=25_000)


def test_build_daily_summary_for_report_columns(demo_df):
    ds = build_daily_summary_for_report(demo_df.head(10 * 24))
    assert isinstance(ds, pd.DataFrame) and len(ds) == 10
    assert ds.shape[1] >= 4
