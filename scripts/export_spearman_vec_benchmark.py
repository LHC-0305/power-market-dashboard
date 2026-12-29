"""spearman_vec P6 Spearman 相关矩阵向量化基准（旧版源码内嵌自包含，离线 --check）。"""

from __future__ import annotations  # noqa: E402

import argparse
import json
import math
import os
import platform
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

JSON_PATH = ROOT / "docs" / "spearman_vec_benchmark_results.json"
PNG_PATH = ROOT / "docs" / "images" / "spearman_vec_performance.png"
README_PATH = ROOT / "README.md"
START_MARK = "<!-- SPEARMAN_VEC_BENCHMARK_SECTION_START -->"
END_MARK = "<!-- SPEARMAN_VEC_BENCHMARK_SECTION_END -->"


def _clean(obj: Any) -> Any:
    """递归转换 numpy/pandas 标量与数组为原生 JSON 类型。"""
    import numpy as np
    import pandas as pd

    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, pd.DataFrame):
        return _clean(obj.to_dict(orient="records"))
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    return obj


def _pick_cjk_font() -> str:
    """选择可用中文字体名用于 matplotlib 局部 rc_context。"""
    from matplotlib import font_manager

    candidates = [
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Noto Sans CJK TC",
        "Source Han Sans SC",
        "WenQuanYi Micro Hei",
        "SimHei",
        "PingFang SC",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return name
    return "DejaVu Sans"


def _env_info() -> dict[str, Any]:
    """采集基准实测环境信息（核数、版本、线程设置与时间点），保证数字可审计。"""
    import numpy as np

    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "numpy": np.__version__,
        "measured_at": __import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
        "thread_env": {
            k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")
        },
    }
    try:
        import numba

        info["numba"] = numba.__version__
    except ImportError:
        info["numba"] = None
    return info


def _time_repeats(fn, repeats: int = 3) -> list[float]:
    """重复计时 repeats 次返回每次墙钟秒数列表（调用方先 warmup）。"""
    import time

    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return out


def _median(xs: list[float]) -> float:
    """返回列表中位数。"""
    return float(statistics.median(xs))


def _upsert_readme(text: str, block: str) -> str:
    """幂等替换或追加 README 中的 spearman_vec 基准区块（保持 LF 换行）。"""
    text = text.replace("\r\n", "\n")
    if START_MARK in text and END_MARK in text:
        i = text.index(START_MARK)
        j = text.index(END_MARK) + len(END_MARK)
        return text[:i] + block + text[j:]
    return text.rstrip() + "\n\n" + block + "\n"


def _write_json_png_readme(res: dict[str, Any], render_png_fn, render_section_fn) -> None:
    """写出 JSON、中文 PNG 与 README 对应区块（统一 LF）。"""
    import matplotlib

    matplotlib.use("Agg")
    res = _clean(res)
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(
        json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    render_png_fn(res)
    README_PATH.write_text(
        _upsert_readme(README_PATH.read_text(encoding="utf-8"), render_section_fn(res)),
        encoding="utf-8",
        newline="\n",
    )


def _check_common(render_section_fn) -> list[str]:
    """纯标准库离线核验公共部分：文件齐全、JSON 有限性、README 区块与重渲染一致、PNG 非空。"""
    errs: list[str] = []
    for p in (JSON_PATH, README_PATH, PNG_PATH):
        if not p.exists():
            errs.append(f"缺少文件：{p.relative_to(ROOT)}")
    if errs:
        return errs
    res = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    rm = README_PATH.read_text(encoding="utf-8")
    if START_MARK not in rm or END_MARK not in rm:
        errs.append("README 缺少 SPEARMAN_VEC_BENCHMARK 区块标记")
    else:
        i = rm.index(START_MARK)
        j = rm.index(END_MARK) + len(END_MARK)
        if rm[i:j] != render_section_fn(res):
            errs.append("README spearman_vec 基准区块与 JSON 重渲染结果不一致")
    if PNG_PATH.stat().st_size < 10_000:
        errs.append(f"PNG 文件过小（{PNG_PATH.stat().st_size} 字节）")
    return errs


_LEGACY_CORR_SRC = 'def correlation_matrix(\n    df: pd.DataFrame,\n    columns: tuple[str, ...] | list[str] | None = None,\n    method: str = "pearson",\n    min_periods: int | None = None,\n) -> pd.DataFrame:\n    """计算数值列两两 Pearson 或 Spearman 相关系数矩阵（成对非缺失口径）。\n\n    - 只纳入输入数据中真实存在且显式请求的数值列；未上传光伏/风电时不会伪造 `pv/wind` 列；\n    - `min_periods` 默认 `max(5, ceil(0.2 * 行数))`：任意两列有效重叠样本数低于该阈值时返回 NaN；\n    - 常数列（方差为 0）的相关系数按数学定义为 NaN，不做伪值替换。\n    """\n    if method not in CORR_METHODS:\n        raise ValueError(f"method 仅支持 {CORR_METHODS}，收到 {method!r}")\n    candidates = list(DEFAULT_CORR_CANDIDATES) if columns is None else list(dict.fromkeys(columns))\n    cols = [c for c in candidates if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]\n    if len(cols) == 0:\n        raise ValueError("没有可用于相关性分析的数值列")\n    if min_periods is None:\n        min_periods = max(5, int(math.ceil(0.2 * len(df)))) if len(df) > 0 else 5\n    if min_periods < 2:\n        raise ValueError("min_periods 必须不小于 2")\n    sub = df[cols].apply(pd.to_numeric, errors="coerce")\n    mp = int(min_periods)\n    if method == "pearson":\n        # pandas Pearson 内部走纯 NumPy `_pearson_corr`（nanops.get_corr_func 实证不导入 scipy）\n        return sub.corr(method="pearson", min_periods=mp)\n    # Spearman：显式“平均秩 + 纯 NumPy Pearson”，成对非缺失口径与 min_periods 完全对齐；\n    # 绝不调用 pandas `corr(method="spearman")`（该路径在 pandas 内部硬编码 from scipy.stats import spearmanr）。\n    k = len(cols)\n    mat = np.full((k, k), np.nan, dtype=float)\n    for i in range(k):\n        for j in range(i, k):\n            pair = sub[[cols[i], cols[j]]].dropna(how="any")\n            if len(pair) < mp:\n                r = float("nan")\n            else:\n                r = spearman_corr(\n                    pair.iloc[:, 0].to_numpy(dtype=float), pair.iloc[:, 1].to_numpy(dtype=float)\n                )\n            mat[i, j] = r\n            mat[j, i] = r\n    return pd.DataFrame(mat, index=cols, columns=cols)'

from power_market.correlation import correlation_matrix, spearman_corr  # noqa: E402


def _make_legacy_corr():
    """在独立命名空间加载旧版 correlation_matrix（不修改当前模块全局）。"""

    import numpy as np
    import pandas as pd

    from power_market.correlation import CORR_METHODS, DEFAULT_CORR_CANDIDATES

    ns = {
        "np": np,
        "pd": pd,
        "math": math,
        "CORR_METHODS": CORR_METHODS,
        "DEFAULT_CORR_CANDIDATES": DEFAULT_CORR_CANDIDATES,
        "spearman_corr": spearman_corr,
    }
    exec(_LEGACY_CORR_SRC, ns)
    return ns["correlation_matrix"]


def _build_case(kind: str):
    """构造 40×8760 并列无缺失与 20×8760 15%缺失两组演示电价序列（合成演示数据）。"""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(202604 if kind == "ties" else 202605)
    if kind == "ties":
        n, k = 8760, 40
        base = np.round(rng.normal(320.0, 90.0, size=(n, 4)), 1)
        cols = [np.round(base[:, i % 4] + rng.normal(0, 12, size=n), 1) for i in range(k)]
        df = pd.DataFrame(np.column_stack(cols), columns=[f"price_node_{i:02d}" for i in range(k)])
        return df, 0.0
    n, k = 8760, 20
    arr = rng.normal(300.0, 100.0, size=(n, k))
    mask = rng.random((n, k)) < 0.15
    arr[mask] = np.nan
    return pd.DataFrame(arr, columns=[f"col_{i:02d}" for i in range(k)]), float(np.isnan(arr).mean())


def _run_bench() -> dict[str, Any]:
    """实测两组 Spearman 相关矩阵新旧耗时、最大绝对差与重复性。"""
    import numpy as np

    legacy = _make_legacy_corr()
    # Warmup imports/cache
    df0, _ = _build_case("ties")
    correlation_matrix(df0.iloc[:500, :10], columns=list(df0.columns[:10]), method="spearman")

    cases = []
    for kind, label in (
        ("ties", "40 列 × 8760 行含并列值（无缺失）"),
        ("missing", "20 列 × 8760 行含 15% 随机缺失"),
    ):
        df, nan_frac = _build_case(kind)
        old_s = _time_repeats(lambda d=df: legacy(d, columns=list(d.columns), method="spearman"), 3)
        new_s = _time_repeats(
            lambda d=df: correlation_matrix(d, columns=list(d.columns), method="spearman"), 3
        )
        m_old = legacy(df, columns=list(df.columns), method="spearman").to_numpy()
        m_new = correlation_matrix(df, columns=list(df.columns), method="spearman").to_numpy()
        both = np.isfinite(m_old) & np.isfinite(m_new)
        max_diff = float(np.max(np.abs(m_old[both] - m_new[both]))) if np.any(both) else 0.0
        nan_same = bool(np.array_equal(np.isnan(m_old), np.isnan(m_new)))
        om, nm = _median(old_s), _median(new_s)
        cases.append(
            {
                "key": kind,
                "label": label,
                "nan_frac": nan_frac,
                "legacy_runs_s": old_s,
                "legacy_median_s": om,
                "new_runs_s": new_s,
                "new_median_s": nm,
                "speedup": om / nm,
                "max_abs_diff": max_diff,
                "nan_mask_identical": nan_same,
            }
        )
    return {
        "data_label": "相关系数输入为随机合成电价序列（演示数据），非真实市场报价；计算结果来自真实运行",
        "env": _env_info(),
        "cases": cases,
    }


def _render_section(res: dict[str, Any]) -> str:
    """渲染 P6 README spearman_vec 区块。"""
    lines = [
        START_MARK,
        "## spearman_vec 性能实证：Spearman 相关矩阵平均秩向量化",
        "",
        f"> **口径声明**：{res['data_label']}。环境：{res['env']['logical_cpus']} 逻辑核、Python {res['env']['python']}、NumPy {res['env']['numpy']}，3 次重复取中位数（原始秒数存 `docs/spearman_vec_benchmark_results.json`）。",
        "",
        "| 测试矩阵 | 旧逐对 dropna 循环 (s) | 新向量化 (s) | 实测提速 | 最大绝对差 | NaN 掩码一致 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for c in res["cases"]:
        lines.append(
            f"| {c['label']} | {c['legacy_median_s']:.4f} | {c['new_median_s']:.4f} | **{c['speedup']:.2f}×** | {c['max_abs_diff']:.2e} | {'是' if c['nan_mask_identical'] else '否'} |"
        )
    lines += [
        "",
        "- **方法不变**：严格保留成对非缺失（pairwise complete）口径、`min_periods` 阈值、平均秩处理并列值（ties）与常数列返回 NaN 规则；"
        "仍用纯 NumPy Pearson 计算秩相关，不引入 `scipy.stats.spearmanr` 依赖。",
        "- **优化本质**：消除 `k(k+1)/2` 次重复 DataFrame 双列切片、`dropna` 与重复 `average_ranks` 排序，改为预取数组/布尔掩码并仅对无缺失路径预计算一次秩向量。",
        "",
        "![Spearman 向量化性能基准](docs/images/spearman_vec_performance.png)",
        "",
        "```bash",
        "python scripts/export_spearman_vec_benchmark.py",
        "python scripts/export_spearman_vec_benchmark.py --check",
        "```",
        END_MARK,
    ]
    return "\n".join(lines)


def _render_png(res: dict[str, Any]) -> None:
    """绘制中文双面板图：左为耗时对比，右为加速比与最大绝对差。"""
    import matplotlib
    import matplotlib.pyplot as plt
    import numpy as np

    font = _pick_cjk_font()
    cs = res["cases"]
    with matplotlib.rc_context(
        {
            "font.sans-serif": [font, "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 130,
        }
    ):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0))
        x = np.arange(len(cs))
        w = 0.32
        b1 = ax1.bar(x - w / 2, [c["legacy_median_s"] for c in cs], w, color="#94A3B8", label="旧版逐对循环")
        b2 = ax1.bar(x + w / 2, [c["new_median_s"] for c in cs], w, color="#2563EB", label="新版向量化")
        for bars in (b1, b2):
            for bar in bars:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    f"{bar.get_height():.3f}s",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )
        ax1.set_xticks(x, [c["label"] for c in cs], fontsize=9)
        ax1.set_ylabel("耗时中位数（秒）")
        ax1.set_title("左：Spearman 相关矩阵实测耗时", fontsize=11)
        ax1.grid(axis="y", alpha=0.25)
        ax1.legend(fontsize=9)

        sp = [c["speedup"] for c in cs]
        bars = ax2.bar([c["label"] for c in cs], sp, color="#16A34A", width=0.45)
        for bar, s, c in zip(bars, sp, cs, strict=True):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                s + max(sp) * 0.03,
                f"{s:.2f}×\n最大差 {c['max_abs_diff']:.0e}",
                ha="center",
                va="bottom",
                fontsize=9.5,
            )
        ax2.set_ylim(0, max(sp) * 1.35)
        ax2.set_ylabel("实测加速比（倍）")
        ax2.set_title("右：加速比与逐位一致性", fontsize=11)
        ax2.grid(axis="y", alpha=0.25)
        fig.suptitle("P6 Spearman 相关矩阵向量化基准（合成演示序列，实测输出）", fontsize=12)
        fig.tight_layout()
        PNG_PATH.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(PNG_PATH, dpi=130, bbox_inches="tight")
        plt.close(fig)


def check_only() -> list[str]:
    """纯标准库离线一致性检查。"""
    errs = _check_common(_render_section)
    if errs:
        return errs
    res = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    for c in res["cases"]:
        if abs(c["legacy_median_s"] / c["new_median_s"] - c["speedup"]) > 1e-9:
            errs.append(f"{c['key']} 加速比不自洽")
        if c["max_abs_diff"] > 1e-12 or not c["nan_mask_identical"]:
            errs.append(f"{c['key']} 数值一致性超出阈值")
    return errs


def main() -> int:
    """CLI 入口。"""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        errs = check_only()
        for e in errs:
            print("[FAIL]", e)
        if not errs:
            print("[OK] Spearman 向量化基准 JSON / README / PNG 离线一致性通过。")
        return 1 if errs else 0
    res = _clean(_run_bench())
    _write_json_png_readme(res, _render_png, _render_section)
    errs = check_only()
    for e in errs:
        print("[FAIL]", e)
    if not errs:
        print("[OK] Spearman 向量化基准已写出：加速比", [round(c["speedup"], 2) for c in res["cases"]])
    return 1 if errs else 0


if __name__ == "__main__":
    raise SystemExit(main())
