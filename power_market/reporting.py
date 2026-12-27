"""分析结果的 CSV / Excel / JSON / 离线 HTML 报告导出（全部内存生成，不写工作目录）。"""

from __future__ import annotations

import html
import io
import json
import math
import re
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

from power_market.config import COLUMN_LABELS
from power_market.stats import fmt_num, fmt_pct

INVALID_SHEET_CHARS = re.compile(r"[\[\]:*?/\\]")


def sanitize_json(obj: Any) -> Any:
    """递归清洗对象为严格可 JSON 序列化的原生结构（NaN/Inf → None，Timestamp → ISO 字符串）。"""
    if obj is None:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [sanitize_json(v) for v in sorted(obj, key=str)]
    if isinstance(obj, np.ndarray):
        return [sanitize_json(v) for v in obj.tolist()]
    if isinstance(obj, str):
        return obj
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    return str(obj)


def to_json_bytes(payload: dict, indent: int = 2) -> bytes:
    """将字典序列化为 UTF-8 JSON 字节（allow_nan=False，保证不含非法 NaN/Infinity 字面量）。"""
    clean = sanitize_json(payload)
    text = json.dumps(clean, ensure_ascii=False, allow_nan=False, indent=indent)
    return text.encode("utf-8")


def _is_safe_numeric_string(s: str) -> bool:
    """判断字符串本身是否为纯数值（用于区分负数价格文本与 CSV 公式注入）。"""
    try:
        float(s.replace(",", ""))
        return True
    except ValueError:
        return False


def prevent_csv_formula_injection(df: pd.DataFrame) -> pd.DataFrame:
    """防止字符串单元格触发电子表格公式执行（以 `=`/`@` 开头或 `+`/`-` 后接非数值文本时前缀 `'`）。

    数值型列保持原生数值不变（负电价数值 `-80.0` 仍以数字写入，绝不变成文本）；
    形如 `"-80"`、`"2025-01-01"` 的普通数字/日期字符串不受影响。
    """
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object or pd.api.types.is_string_dtype(out[col]):

            def _clean_cell(val: Any) -> Any:
                if not isinstance(val, str) or not val:
                    return val
                first = val[0]
                if first in ("=", "@"):
                    return "'" + val
                if first in ("+", "-") and not _is_safe_numeric_string(val):
                    return "'" + val
                return val

            out[col] = out[col].map(_clean_cell)
    return out


def prepare_table_for_export(df: pd.DataFrame, chinese_headers: bool = True) -> pd.DataFrame:
    """把内部 DataFrame 转为适合导出/展示的标准表（时间格式化字符串、分类转字符串、可选中文表头）。

    数值列始终保持数值 dtype（Excel 内可直接求和/作图），布尔列保持布尔 dtype。
    """
    out = df.copy()
    for col in out.columns:
        s = out[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            out[col] = s.astype(str)
        elif pd.api.types.is_datetime64_any_dtype(s):
            fmt = "%Y-%m-%d" if col == "date" else "%Y-%m-%d %H:%M:%S"
            out[col] = pd.to_datetime(s).dt.strftime(fmt).where(s.notna(), "")
        elif s.dtype == object:
            date_fmt = "%Y-%m-%d" if str(col) == "date" else "%Y-%m-%d %H:%M:%S"

            def _fmt_ts(v, _fmt: str = date_fmt):
                if isinstance(v, pd.Timestamp) or isinstance(v, datetime):
                    return v.strftime(_fmt)
                return v

            out[col] = s.map(_fmt_ts)

    if chinese_headers:
        renamed: list[str] = []
        seen: dict[str, int] = {}
        for c in out.columns:
            base = COLUMN_LABELS.get(str(c), str(c))
            if base in seen:
                seen[base] += 1
                base = f"{base} ({c})"
            else:
                seen[base] = 1
            renamed.append(base)
        out.columns = renamed
    return out


def to_csv_bytes(df: pd.DataFrame, chinese_headers: bool = False) -> bytes:
    """导出 UTF-8 BOM 编码 CSV 字节（Windows Excel 直接双击打开不乱码；纯表格结构可直接再上传解析）。

    默认保留英文列名（`chinese_headers=False`），便于导出结果再次上传或经 pandas 程序化处理；
    需要中文列名展示时可传 `chinese_headers=True`（再上传时本工具 `guess_column_mapping` 同样能识别）。
    """
    out = prepare_table_for_export(df, chinese_headers=chinese_headers)
    out = prevent_csv_formula_injection(out)
    text = out.to_csv(index=False, lineterminator="\n")
    return text.encode("utf-8-sig")


def _safe_sheet_name(raw: str, used: set[str]) -> str:
    """清洗 Excel 工作表名（剔除非法字符、截断至 31 字符、保证不重复）。"""
    cleaned = INVALID_SHEET_CHARS.sub("_", str(raw)).strip() or "数据表"
    base = cleaned[:31]
    candidate = base
    idx = 2
    while candidate in used:
        suffix = f"_{idx}"
        candidate = base[: 31 - len(suffix)] + suffix
        idx += 1
    used.add(candidate)
    return candidate


def to_excel_bytes(
    tables: list[tuple[str, pd.DataFrame]],
    metadata: dict[str, Any] | None = None,
    notes: list[str] | None = None,
    chinese_headers: bool = True,
) -> bytes:
    """导出带样式与说明首页的多工作表 Excel 字节（openpyxl 引擎，全程内存 BytesIO）。

    - 首个工作表固定为「概览与口径说明」，包含 `metadata` 键值对与 `notes` 口径/公式/数据标签说明；
    - 每个业务表一个独立工作表（表名合法且唯一 ≤31 字符），冻结首行、表头加粗蓝底白字、列宽自适应；
    - 数值列保持数值单元格（绝不写成文本），可在 Excel 内直接复算求和与均值。
    """
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    buf = io.BytesIO()
    used_names: set[str] = set()
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF")

    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        meta_rows: list[dict[str, Any]] = []
        for k, v in (metadata or {}).items():
            meta_rows.append({"项目": str(k), "内容": sanitize_json(v)})
        if notes:
            for i, note in enumerate(notes, start=1):
                meta_rows.append({"项目": f"口径与说明 {i}", "内容": str(note)})
        meta_df = pd.DataFrame(
            meta_rows if meta_rows else [{"项目": "说明", "内容": "电力交易数据分析结果导出"}]
        )
        sname = _safe_sheet_name("概览与口径说明", used_names)
        meta_df.to_excel(writer, index=False, sheet_name=sname)

        for raw_name, df in tables:
            sname = _safe_sheet_name(raw_name, used_names)
            prep = prepare_table_for_export(df, chinese_headers=chinese_headers)
            prep.to_excel(writer, index=False, sheet_name=sname)

        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = header_font
            for col_idx in range(1, ws.max_column + 1):
                letter = get_column_letter(col_idx)
                max_w = 10
                max_scan_row = min(ws.max_row, 300)
                for row_idx in range(1, max_scan_row + 1):
                    val = ws.cell(row=row_idx, column=col_idx).value
                    if val is None:
                        continue
                    txt = str(val)
                    if len(txt) > 80:
                        txt = txt[:80]
                    w = sum(2 if ord(ch) > 127 else 1 for ch in txt)
                    if w > max_w:
                        max_w = w
                ws.column_dimensions[letter].width = float(min(max(max_w + 2, 10), 60))

        # 在退出 with（writer.close）前显式把工作簿 zip 完整写入 BytesIO，否则取到未封口的不完整 zip
        writer.book.save(buf)
        out_bytes = buf.getvalue()
    return out_bytes


def _build_kpi_table_html(kpis: dict, capture_pv: dict | None, capture_wind: dict | None) -> str:
    from power_market.stats import dashboard_kpi_cards

    cards = dashboard_kpi_cards(kpis, capture_pv, capture_wind)
    rows = "".join(
        f"<tr><th>{html.escape(c['label'], quote=True)}</th>"
        f"<td class='num'>{html.escape(c['value'], quote=True)}</td>"
        f"<td class='help'>{html.escape(c['help'], quote=True)}</td></tr>"
        for c in cards
    )
    return f"<table><thead><tr><th>核心指标</th><th>数值</th><th>口径说明</th></tr></thead><tbody>{rows}</tbody></table>"


def _df_to_html_table(
    df: pd.DataFrame, max_rows: int = 40, chinese_headers: bool = True, digits: int = 2
) -> str:
    """把 DataFrame 渲染为静态 HTML 表格（所有文本 html.escape 防 XSS，数字右对齐格式化）。"""
    sub = prepare_table_for_export(df.head(max_rows), chinese_headers=chinese_headers)
    cols = [html.escape(str(c), quote=True) for c in sub.columns]
    thead = "<thead><tr>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr></thead>"
    body_rows: list[str] = []
    for _, row in sub.iterrows():
        tds: list[str] = []
        for val in row.tolist():
            if val is None or (isinstance(val, (float, np.floating)) and not math.isfinite(float(val))):
                txt = "缺失"
            elif isinstance(val, (bool, np.bool_)):
                txt = "是" if bool(val) else "否"
            elif isinstance(val, (int, np.integer)):
                txt = f"{int(val):,}"
            elif isinstance(val, (float, np.floating)):
                txt = fmt_num(float(val), digits)
            else:
                txt = str(val)
            tds.append(f"<td class='num'>{html.escape(txt, quote=True)}</td>")
        body_rows.append("<tr>" + "".join(tds) + "</tr>")
    return f"<table>{thead}<tbody>{''.join(body_rows)}</tbody></table>"


def build_html_report(
    kpis: dict,
    monthly_df: pd.DataFrame,
    diurnal_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    ols_dict: dict | None,
    anomaly_dict: dict,
    metadata: dict[str, Any],
    figures_png: dict[str, bytes],
    notes: list[str],
    capture_pv: dict | None = None,
    capture_wind: dict | None = None,
    extra_tables: list[tuple[str, pd.DataFrame]] | None = None,
) -> str:
    """生成完全离线、单文件、可直接双击打开的 HTML 分析报告字符串（UTF-8，无外部 CDN 依赖）。

    - 内嵌 PNG 图表以 base64 编码写入 `<img src="data:image/png;base64,...">`，断网也能查看；
    - 不写入生成时间戳（生成时刻），保证相同输入数据与参数下输出 HTML 字节完全一致、可复现；
    - 所有文本字段经过 `html.escape(quote=True)` 防 XSS，公式/方法/边界说明完整内嵌。
    """
    import base64

    meta_items = "".join(
        f"<tr><th>{html.escape(str(k), quote=True)}</th><td>{html.escape(str(sanitize_json(v)), quote=True)}</td></tr>"
        for k, v in metadata.items()
    )
    figs_html: list[str] = []
    for title, png in figures_png.items():
        b64 = base64.b64encode(png).decode("ascii")
        figs_html.append(
            f"<figure><img alt='{html.escape(title, quote=True)}' "
            f"src='data:image/png;base64,{b64}'/><figcaption>{html.escape(title, quote=True)}</figcaption></figure>"
        )

    ols_section = "<p>当前数据特征不足，未执行多元 OLS 回归。</p>"
    if ols_dict is not None:
        p_rows = []
        params = ols_dict.get("params") or {}
        ses = ols_dict.get("std_errors") or {}
        ts = ols_dict.get("t_stats") or {}
        sbs = ols_dict.get("standardized_betas") or {}
        for k in params:
            se_v = ses.get(k)
            t_v = ts.get(k)
            sb_v = sbs.get(k)
            label = "截距 (Intercept)" if k == "intercept" else f"{COLUMN_LABELS.get(k, k)} [{k}]"
            p_rows.append(
                "<tr>"
                f"<td>{html.escape(label, quote=True)}</td>"
                f"<td class='num'>{html.escape(fmt_num(params[k], 6), quote=True)}</td>"
                f"<td class='num'>{html.escape(fmt_num(se_v, 6) if se_v is not None else '缺失', quote=True)}</td>"
                f"<td class='num'>{html.escape(fmt_num(t_v, 3) if t_v is not None else '缺失', quote=True)}</td>"
                f"<td class='num'>{html.escape(fmt_num(sb_v, 4) if sb_v is not None else '—', quote=True)}</td>"
                "</tr>"
            )
        ols_meta = (
            f"<p>样本量 n = {html.escape(str(ols_dict.get('n_obs')), quote=True)}，"
            f"R² = {html.escape(fmt_num(ols_dict.get('r_squared'), 4), quote=True)}，"
            f"调整 R² = {html.escape(fmt_num(ols_dict.get('adjusted_r_squared'), 4), quote=True)}，"
            f"残差标准误 = {html.escape(fmt_num(ols_dict.get('residual_std_error'), 4), quote=True)}</p>"
        )
        ols_table = (
            "<table><thead><tr><th>项</th><th>系数</th><th>标准误</th><th>t 值</th><th>标准化系数</th></tr></thead>"
            f"<tbody>{''.join(p_rows)}</tbody></table>"
        )
        notes_ols = html.escape(str(ols_dict.get("notes", "")), quote=True)
        ols_section = ols_meta + ols_table + f"<p class='warn'>{notes_ols}</p>"

    a_sum = anomaly_dict.get("summary", {})
    a_text = (
        f"<p>异常判定阈值 = {html.escape(fmt_num(a_sum.get('threshold'), 2), quote=True)}，"
        f"参与评估天数 = {html.escape(str(a_sum.get('n_days_evaluated', 0)), quote=True)} 天，"
        f"判为异常天数 = {html.escape(str(a_sum.get('n_anomaly_days', 0)), quote=True)} 天"
        f"（占比 {html.escape(fmt_pct(a_sum.get('anomaly_day_share'), 2), quote=True)}）。"
        "得分口径为各选定特征稳健 Z 分数的均方根 RMS。</p>"
    )
    top_days = anomaly_dict.get("top_anomaly_days") or []
    if top_days:
        top_df = pd.DataFrame(top_days)
        keep_cols = [
            c
            for c in (
                "date",
                "anomaly_score",
                "top_driver_label",
                "price_mean",
                "daily_spread",
                "neg_price_share",
            )
            if c in top_df.columns
        ]
        a_table = _df_to_html_table(top_df[keep_cols], max_rows=10, chinese_headers=True, digits=3)
    else:
        a_table = "<p>当前阈值与特征组合下无判异常日。</p>"

    corr_prepared = corr_df.copy()
    corr_prepared.insert(0, "变量", [COLUMN_LABELS.get(str(i), str(i)) for i in corr_prepared.index])
    corr_html = _df_to_html_table(corr_prepared, max_rows=20, chinese_headers=False, digits=4)

    notes_html = "".join(f"<li>{html.escape(str(n), quote=True)}</li>" for n in notes)

    extra_html_parts: list[str] = []
    for title, tdf in extra_tables or []:
        extra_html_parts.append(
            f"<h3>{html.escape(title, quote=True)}</h3>"
            + _df_to_html_table(tdf, max_rows=60, chinese_headers=True, digits=4)
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>电力交易数据分析报告（离线可复现版）</title>
<style>
body {{ font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif; max-width: 1180px; margin: 24px auto; padding: 0 20px; color: #1f2933; line-height: 1.65; }}
h1 {{ color: #1F4E78; border-bottom: 3px solid #1F4E78; padding-bottom: 8px; }}
h2 {{ color: #1F4E78; margin-top: 32px; border-left: 5px solid #1F4E78; padding-left: 10px; }}
h3 {{ color: #2c5282; }}
table {{ border-collapse: collapse; width: 100%; margin: 12px 0 20px 0; font-size: 13px; background: #fff; }}
th, td {{ border: 1px solid #d8dee6; padding: 6px 9px; text-align: left; vertical-align: top; }}
th {{ background: #eaf1f8; color: #1F4E78; font-weight: 700; }}
td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
td.help {{ color: #52606d; font-size: 12px; }}
figure {{ margin: 18px 0; text-align: center; }}
figure img {{ max-width: 100%; height: auto; border: 1px solid #e4e7eb; border-radius: 6px; }}
figcaption {{ color: #52606d; font-size: 13px; margin-top: 6px; }}
.badge {{ display: inline-block; background: #fff3e0; color: #9a3412; border: 1px solid #fdba74; border-radius: 4px; padding: 4px 10px; font-weight: 600; margin: 8px 0; }}
.warn {{ color: #9a3412; background: #fff8f1; border-left: 4px solid #ea580c; padding: 8px 12px; font-size: 13px; }}
footer {{ margin-top: 40px; color: #7b8794; font-size: 12px; border-top: 1px solid #e4e7eb; padding-top: 12px; }}
</style>
</head>
<body>
<h1>电力交易数据分析报告</h1>
<div class="badge">{html.escape(str(metadata.get("数据标签", metadata.get("data_label", "数据分析结果"))), quote=True)}</div>
<h2>一、数据与运行口径说明</h2>
<table><tbody>{meta_items}</tbody></table>
<h2>二、核心 KPI 总览</h2>
{_build_kpi_table_html(kpis, capture_pv, capture_wind)}
<h2>三、可视化分析图件（内嵌离线渲染）</h2>
{"".join(figs_html)}
<h2>四、月度统计汇总</h2>
{_df_to_html_table(monthly_df, max_rows=24, chinese_headers=True, digits=3)}
<h2>五、典型日分时刻统计</h2>
{_df_to_html_table(diurnal_df, max_rows=96, chinese_headers=True, digits=3)}
<h2>六、相关系数矩阵</h2>
{corr_html}
<h2>七、多元线性回归 OLS 分解</h2>
{ols_section}
<h2>八、异常日识别结果</h2>
{a_text}{a_table}
{"".join(extra_html_parts)}
<h2>九、方法公式、假设与边界声明</h2>
<ul>{notes_html}</ul>
<footer>power-market-dashboard 生成的离线单文件报告；不含任何外部网络资源引用，所有数值均来自当前输入数据的真实计算。</footer>
</body>
</html>
"""
