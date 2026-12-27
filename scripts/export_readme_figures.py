"""生成 README 基准 JSON、4 张结果图与 --check 离线一致性校验入口。

用法：
    python scripts/export_readme_figures.py          # 重新生成 JSON 与 PNG（不自动改 README 文本）
    python scripts/export_readme_figures.py --check  # 只读校验：JSON 与实跑一致、README 逐字包含全部基准表格与数值、PNG 有效
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from power_market.anomaly import detect_anomalous_days  # noqa: E402
from power_market.benchmark import build_check_strings, run_benchmark  # noqa: E402
from power_market.config import DEMO_DATA_LABEL, MarketConfig  # noqa: E402
from power_market.data import generate_demo_market  # noqa: E402
from power_market.plots import (  # noqa: E402
    FIG_FILENAMES,
    plot_anomaly_days,
    plot_duck_curve_heatmap,
    plot_overview_timeseries_duration,
    plot_spread_capture_meritorder,
    plot_style,
)

DOCS_DIR = REPO_ROOT / "docs"
IMAGES_DIR = DOCS_DIR / "images"
JSON_PATH = DOCS_DIR / "benchmark_results.json"


def _deep_close(a, b, rel_tol: float = 1e-10, abs_tol: float = 1e-6, path: str = "") -> list[str]:
    """递归比对 JSON 结构：浮点数允许跨平台 BLAS 微小舍入容差，其余类型严格相等。"""
    diffs: list[str] = []
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            missing = set(a.keys()) ^ set(b.keys())
            diffs.append(f"{path}: 键集合不一致，差异键={sorted(str(x) for x in missing)[:5]}")
            return diffs
        for k in a:
            diffs.extend(_deep_close(a[k], b[k], rel_tol, abs_tol, f"{path}.{k}" if path else str(k)))
        return diffs
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f"{path}: 列表长度不一致 {len(a)} != {len(b)}")
            return diffs
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            diffs.extend(_deep_close(x, y, rel_tol, abs_tol, f"{path}[{i}]"))
        return diffs
    if (
        isinstance(a, (int, float))
        and isinstance(b, (int, float))
        and not isinstance(a, bool)
        and not isinstance(b, bool)
    ):
        if a is None or b is None:
            if a is not b:
                diffs.append(f"{path}: None 不一致 {a} vs {b}")
            return diffs
        if not math.isclose(float(a), float(b), rel_tol=rel_tol, abs_tol=abs_tol):
            diffs.append(f"{path}: 数值不一致 {a} != {b}")
        return diffs
    if a != b:
        diffs.append(f"{path}: 值不一致 {a!r} != {b!r}")
    return diffs


def render_all_pngs(out_dir: Path | None = None, dpi: int = 160) -> dict[str, Path]:
    """用核心 `plots.py` 函数从默认演示数据渲染 4 张 README 结果图（与基准同参数同口径）。"""
    target = out_dir or IMAGES_DIR
    target.mkdir(parents=True, exist_ok=True)
    cfg = MarketConfig()
    df = generate_demo_market(cfg)
    meta_label = DEMO_DATA_LABEL + "｜默认参数（60min，8760 点，seed=42）"
    anom = detect_anomalous_days(df)
    figures = {
        "overview": plot_overview_timeseries_duration(df, meta_label),
        "duck_curve": plot_duck_curve_heatmap(df, meta_label),
        "spread_capture": plot_spread_capture_meritorder(df, meta_label),
        "anomaly": plot_anomaly_days(df, anom, meta_label),
    }
    saved: dict[str, Path] = {}
    try:
        for key, fig in figures.items():
            p = target / FIG_FILENAMES[key]
            with plot_style():
                fig.savefig(
                    p,
                    format="png",
                    dpi=dpi,
                    bbox_inches="tight",
                    facecolor="white",
                    metadata={"Software": "power-market-dashboard"},
                )
            saved[key] = p
    finally:
        for fig in figures.values():
            plt.close(fig)
    return saved


def generate() -> dict:
    """实跑基准并写出 `docs/benchmark_results.json` 与 4 张 PNG，返回基准字典。"""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    result = run_benchmark()
    JSON_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    render_all_pngs(IMAGES_DIR)
    return result


def check(fresh: dict | None = None) -> tuple[bool, list[str]]:
    """只读校验 JSON、README 逐字表格/字符串与 4 张 PNG 完整性，返回 (是否通过, 问题列表)。"""
    problems: list[str] = []
    readme_path = REPO_ROOT / "README.md"
    if not readme_path.exists():
        return False, ["README.md 不存在"]
    readme_text = readme_path.read_text(encoding="utf-8")

    fresh = fresh if fresh is not None else run_benchmark()
    if not JSON_PATH.exists():
        problems.append(
            "docs/benchmark_results.json 不存在，请先运行 python scripts/export_readme_figures.py"
        )
    else:
        saved = json.loads(JSON_PATH.read_text(encoding="utf-8"))
        diffs = _deep_close(saved, fresh)
        if diffs:
            problems.extend([f"JSON 与当前实跑结果不一致: {d}" for d in diffs[:20]])

    for key, val in build_check_strings(fresh).items():
        if not val:
            problems.append(f"check_strings[{key}] 为空字符串")
        elif val not in readme_text:
            problems.append(f"README 缺少逐字校验内容 [{key}]: {val}")

    # 同时校验每张 README 表格整块连续出现（防止各行被拆开拼凑蒙混过关）
    for t_name, lines in fresh["readme_tables"].items():
        block = "\n".join(lines)
        if block not in readme_text:
            problems.append(f"README 中表格 [{t_name}] 未作为连续完整块逐字出现")

    for _key, fname in FIG_FILENAMES.items():
        png_path = IMAGES_DIR / fname
        rel = f"docs/images/{fname}"
        if rel not in readme_text:
            problems.append(f"README 未引用图片相对路径 {rel}")
        if not png_path.exists():
            problems.append(f"图片不存在：{rel}")
        else:
            raw = png_path.read_bytes()
            if not raw.startswith(b"\x89PNG\r\n\x1a\n") or len(raw) < 25_000:
                problems.append(f"图片无效或过小：{rel}（{len(raw)} 字节）")
    return (len(problems) == 0), problems


def main() -> int:
    parser = argparse.ArgumentParser(description="生成/校验 README 基准结果图与同源数据")
    parser.add_argument("--check", action="store_true", help="只读一致性校验（不修改任何文件）")
    args = parser.parse_args()
    if args.check:
        fresh_res = run_benchmark()
        ok, problems = check(fresh_res)
        if not ok:
            for p in problems:
                print(f"[FAIL] {p}")
            return 1
        n_strings = len(build_check_strings(fresh_res))
        print(
            f"README_CONSISTENCY_CHECK_PASS: {n_strings} check_strings + {len(fresh_res['readme_tables'])} contiguous tables + {len(FIG_FILENAMES)} PNG verified"
        )
        return 0
    res = generate()
    print(f"Generated {JSON_PATH.name} and 4 README PNGs; check_strings={len(res['check_strings'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
