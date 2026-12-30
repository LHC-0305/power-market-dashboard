"""Benchmark identity checks, AST separation rules, docstring coverage and repository hygiene."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = ROOT / "power_market"


def _deep_close(a, b, rel_tol: float = 1e-10, abs_tol: float = 1e-6) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        import math

        return math.isclose(float(a), float(b), rel_tol=rel_tol, abs_tol=abs_tol)
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return set(a) == set(b) and all(_deep_close(a[k], b[k], rel_tol, abs_tol) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(
            _deep_close(x, y, rel_tol, abs_tol) for x, y in zip(a, b, strict=True)
        )
    return a == b


def test_run_benchmark_all_numeric_identities_pass(benchmark):
    c = benchmark["checks"]
    assert c["clean_conservation_max_abs_residual"] == 0
    assert c["clean_expected_rows_match"] == 1
    assert all(v == 0.0 for v in c["csv_roundtrip_max_abs_diff"].values())
    assert c["load_capture_equals_load_weighted_abs_diff"] == 0.0
    assert c["ols_variance_decomposition_rel_residual"] == pytest.approx(0.0, abs=1e-12)
    assert c["univariate_r2_equals_pearson_r_squared_max_abs_diff"] < 1e-12
    assert c["corr_matrix_symmetry_max_abs_diff"] < 1e-12
    assert c["ols_predict_vs_manual_first200_max_abs_diff"] == pytest.approx(0.0, abs=1e-9)
    assert c["monthly_sample_weighted_reconciliation_rel_diff"] == pytest.approx(0.0, abs=1e-12)
    assert c["daily_spread_all_non_negative"] is True
    assert c["duration_curve_monotone_non_increasing"] is True
    assert c["heatmap_shape_rows_cols"] == [365, 24]
    assert c["hand_check_max_abs_diff"] < 1e-12


def test_hand_check_block_exact_values(benchmark):
    h = benchmark["hand_check"]
    assert h["toy_w_arith"] == 137.5 and h["toy_w_lw"] == 150.0
    assert h["toy_w_func_arith"] == 137.5 and h["toy_w_func_lw"] == 150.0
    assert h["toy_cap_price_hand"] == pytest.approx(1000.0 / 15.0, abs=1e-14)
    assert h["toy_cap_price_func"] == pytest.approx(1000.0 / 15.0, abs=1e-14)
    assert h["toy_cap_rate_hand"] == pytest.approx(4.0 / 9.0, abs=1e-15)
    assert h["toy_w_arith_hand_diff"] == 0.0 and h["toy_w_lw_hand_diff"] == 0.0
    assert h["toy_cap_price_hand_diff"] == 0.0 and h["toy_cap_rate_hand_diff"] == 0.0
    assert benchmark["checks"]["hand_check_max_abs_diff"] < 1e-12


def test_committed_benchmark_json_matches_live_run(benchmark):
    doc = json.loads((ROOT / "docs" / "benchmark_results.json").read_text(encoding="utf-8"))
    assert _deep_close(doc, benchmark), "docs/benchmark_results.json 与实跑不一致，请重跑导出脚本"


def test_run_benchmark_json_strictly_serializable_without_nan(benchmark):
    text = json.dumps(benchmark, allow_nan=False, ensure_ascii=False)
    assert len(text) > 10_000 and "NaN" not in text and "Infinity" not in text


def test_core_package_never_imports_streamlit_or_plotly_and_never_calls_rcdefaults():
    files = sorted(CORE_DIR.glob("*.py"))
    assert (
        len(files) == 13
    )  # __init__, config, data, features, stats, correlation, anomaly, reporting, plots, benchmark, econometrics_netload, settlement, deviation_rules
    for p in files:
        src = p.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(p))
        for call_node in ast.walk(tree):
            if isinstance(call_node, ast.Call):
                fn = call_node.func
                fn_name = (
                    fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
                )
                assert fn_name != "rcdefaults", f"{p.name} 调用了全局 rcdefaults()"
                # 禁止 pandas .corr(method="spearman"/"kendall") 隐式 import scipy；只允许 pearson 或纯 NumPy 自实现
                if fn_name == "corr":
                    for kw in call_node.keywords:
                        if kw.arg == "method":
                            assert isinstance(kw.value, ast.Constant) and kw.value.value == "pearson", (
                                f"{p.name} 调用了 pandas .corr(method=... 非 pearson)，可能隐式依赖 scipy；"
                                "请使用 power_market.correlation.spearman_corr"
                            )
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods = [node.module.split(".")[0]]
            for m in mods:
                assert m not in {"streamlit", "plotly"}, f"{p.name} 违规导入了 UI 库 {m}"


def test_all_core_modules_and_public_api_have_docstrings():
    missing: list[str] = []
    for p in sorted(CORE_DIR.glob("*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        if not ast.get_docstring(tree):
            missing.append(f"{p.name}:<module>")
        for node in tree.body:
            if isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ) and not node.name.startswith("_"):
                if not ast.get_docstring(node):
                    missing.append(f"{p.name}:{node.name}")
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if (
                        isinstance(item, ast.FunctionDef)
                        and not item.name.startswith("_")
                        and item.name != "__init__"
                    ):
                        if not ast.get_docstring(item):
                            missing.append(f"{p.name}:{node.name}.{item.name}")
    assert not missing, f"缺少 docstring 的公开对象：{missing}"


def test_no_hardcoded_personal_paths_or_secrets_in_repository():
    win_user = re.compile(r"[A-Za-z]:" + chr(92) * 2 + r"Users" + chr(92) * 2)
    posix_user = re.compile(r"/" + "Users" + r"/[A-Za-z0-9_]+/")
    skip = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".idea"}
    exts = {
        ".py",
        ".md",
        ".toml",
        ".txt",
        ".yml",
        ".yaml",
        ".json",
        ".cfg",
        ".ini",
        ".sh",
        ".bat",
        ".ps1",
        ".gitignore",
    }
    for p in ROOT.rglob("*"):
        if set(p.relative_to(ROOT).parts) & skip or not p.is_file():
            continue
        assert p.name not in {".env", "secrets.toml"} and p.suffix.lower() not in {".pem", ".key", ".pfx"}
        if p.suffix.lower() in exts or p.name in {".gitignore", "Dockerfile", "LICENSE"}:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            assert not win_user.search(txt), f"{p} 含本机 Windows 用户路径"
            assert not posix_user.search(txt), f"{p} 含本机 POSIX 用户路径"


@pytest.mark.parametrize("py_file", sorted(CORE_DIR.glob("*.py")), ids=lambda p: p.name)
def test_core_source_parses_on_python310_grammar(py_file: Path):
    src = py_file.read_text(encoding="utf-8")
    # Python 3.10 grammar parse (feature_version=(3, 10)) guards accidental 3.11+/3.12-only syntax
    ast.parse(src, filename=str(py_file), feature_version=(3, 10))
