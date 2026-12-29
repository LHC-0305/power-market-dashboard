"""工程与 README 一致性硬规则测试：核心/界面解耦、依赖诚实、docstring、README 数字同源锁与隐私卫生。



计数锁设计：全量运行（`pytest` 或 `pytest tests`）时强制实际收集数与 README 声明的 `EXPECTED_TEST_COUNT` 相等；

开发者单独运行某个测试文件调试时（`collected < EXPECTED_TEST_COUNT` 且 CLI 指定了具体子文件）不误报。

"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_TEST_COUNT = 168


CORE_THIRD_PARTY_ALLOWED = {"numpy", "pandas", "matplotlib", "openpyxl"}

UI_FORBIDDEN_IN_CORE = {"streamlit", "plotly"}


class _MiniToml:
    """仅解析本项目 pyproject.toml 所需 [project] 字段的最小 TOML 读取器（供 Python 3.10 回退使用）。"""

    @staticmethod
    def loads(text: str) -> dict:

        m = re.search(r"(?ms)^dependencies\s*=\s*\[(.*?)\]", text)

        deps = re.findall(r'"([^"]+)"', m.group(1)) if m else []

        v = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)

        rp = re.search(r'^requires-python\s*=\s*"([^"]+)"', text, re.M)

        return {
            "project": {
                "dependencies": deps,
                "version": v.group(1) if v else "",
                "requires-python": rp.group(1) if rp else "",
            }
        }


try:
    import tomllib

except ModuleNotFoundError:  # Python 3.10 纯标准库回退
    tomllib = _MiniToml()  # type: ignore[assignment]


def _deep_close(a, b, rel_tol: float = 1e-10, abs_tol: float = 1e-6) -> bool:

    if isinstance(a, bool) or isinstance(b, bool):
        return a is b

    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=rel_tol, abs_tol=abs_tol)

    if type(a) is not type(b):
        return False

    if isinstance(a, dict):
        return set(a.keys()) == set(b.keys()) and all(_deep_close(a[k], b[k], rel_tol, abs_tol) for k in a)

    if isinstance(a, list):
        return len(a) == len(b) and all(
            _deep_close(x, y, rel_tol, abs_tol) for x, y in zip(a, b, strict=True)
        )

    return a == b


def _norm_dep(s: str) -> str:

    return re.split(r"[><=~!\[]", s, maxsplit=1)[0].strip().lower().replace("-", "_")


def _is_full_suite_invocation(config) -> bool:

    args = [str(a).replace("\\", "/").rstrip("/") for a in getattr(config, "args", [])]

    if not args:
        return True

    return all(a.endswith("/tests") or a == "tests" for a in args)


def test_python310_toml_fallback_parser_matches_pyproject():

    txt = (ROOT / "pyproject.toml").read_text(encoding="utf-8")

    parsed = _MiniToml.loads(txt)

    assert parsed["project"]["version"] == "0.1"

    assert len(parsed["project"]["dependencies"]) == 6

    assert parsed["project"]["requires-python"] == ">=3.10"

    if sys.version_info >= (3, 11):
        import tomllib as std_tomllib

        full_proj = std_tomllib.loads(txt)["project"]

        assert parsed["project"] == {k: full_proj[k] for k in ("dependencies", "version", "requires-python")}


def test_core_package_ast_separation_docstrings_and_py310_syntax():

    pkg_dir = ROOT / "power_market"

    py_files = sorted(pkg_dir.glob("*.py"))

    assert len(py_files) == 12, f"核心包模块数预期 12，实际 {len(py_files)}"

    missing_docs: list[str] = []

    for p in py_files:
        src = p.read_text(encoding="utf-8")

        tree = ast.parse(src, filename=str(p), feature_version=(3, 10))

        if not ast.get_docstring(tree):
            missing_docs.append(f"{p.name}:<module>")

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]

                    assert top not in UI_FORBIDDEN_IN_CORE, f"{p.name} 违规 import 了 {top}"

            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                top = node.module.split(".")[0]

                assert top not in UI_FORBIDDEN_IN_CORE, f"{p.name} 违规 from {top} import"

            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if not node.name.startswith("_") and not ast.get_docstring(node):
                    missing_docs.append(f"{p.name}:{node.name}")

    assert not missing_docs, f"公开接口缺少 docstring：{missing_docs}"

    # plots.py 按 AST 节点禁止调用 rcdefaults()（不影响宿主全局 matplotlib 样式）

    ptree = ast.parse((pkg_dir / "plots.py").read_text(encoding="utf-8"))

    for node in ast.walk(ptree):
        if isinstance(node, ast.Call):
            fn = node.func

            fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")

            assert fname != "rcdefaults", "plots.py 不得调用 rcdefaults() 污染全局 rcParams"


def test_ui_charts_and_app_import_only_declared_libraries():
    """ui_charts.py 只构建 Plotly Figure，不 import streamlit（保持图表纯函数可单测）。"""

    utree = ast.parse((ROOT / "ui_charts.py").read_text(encoding="utf-8"))

    u_imports: set[str] = set()

    for node in ast.walk(utree):
        if isinstance(node, ast.Import):
            u_imports.update(a.name.split(".")[0] for a in node.names)

        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            u_imports.add(node.module.split(".")[0])

    assert "streamlit" not in u_imports

    assert "plotly" in u_imports


def test_declared_dependencies_match_actual_third_party_imports():

    reqs = [
        line.strip()
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#") and not line.startswith("-")
    ]

    proj = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    py_deps = proj["project"]["dependencies"]

    assert {_norm_dep(d) for d in reqs} == {_norm_dep(d) for d in py_deps}

    assert proj["project"]["version"] == "0.1" and len(py_deps) == 6

    stdlib = sys.stdlib_module_names

    local_pkgs = {"power_market", "ui_charts"}

    core_tp: set[str] = set()

    app_tp: set[str] = set()

    for p in list((ROOT / "power_market").glob("*.py")) + [ROOT / "app.py", ROOT / "ui_charts.py"]:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

        for node in ast.walk(tree):
            mods: list[str] = []

            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]

            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods = [node.module.split(".")[0]]

            for m in mods:
                if m not in stdlib and m not in local_pkgs and not m.startswith("_"):
                    target = core_tp if p.parent.name == "power_market" else app_tp

                    target.add(m)

    allowed = {_norm_dep(d) for d in py_deps}

    assert core_tp <= allowed, f"核心包使用了未声明依赖：{core_tp - allowed}"

    assert core_tp <= CORE_THIRD_PARTY_ALLOWED, f"核心包第三方依赖越界：{core_tp - CORE_THIRD_PARTY_ALLOWED}"

    assert "streamlit" not in core_tp and "plotly" not in core_tp

    assert app_tp <= allowed, f"app.py 使用了未声明依赖：{app_tp - allowed}"

    # requirements-dev.txt 与 pyproject dev extra 同步

    dev_txt = (ROOT / "requirements-dev.txt").read_text(encoding="utf-8")

    assert "-r requirements.txt" in dev_txt

    assert "pytest" in dev_txt and "ruff" in dev_txt


def test_benchmark_json_deep_matches_live_run():

    from power_market.benchmark import run_benchmark

    live = run_benchmark()

    doc = json.loads((ROOT / "docs" / "benchmark_results.json").read_text(encoding="utf-8"))

    assert set(doc.keys()) == set(live.keys())

    assert _deep_close(doc, live), "docs/benchmark_results.json 与当前环境实跑不一致"

    assert live["checks"]["hand_check_max_abs_diff"] < 1e-12

    assert live["checks"]["clean_conservation_max_abs_residual"] == 0

    assert all(abs(v) < 1e-12 for v in live["checks"]["csv_roundtrip_max_abs_diff"].values())


def test_readme_locks_all_benchmark_tables_strings_and_badges(request):

    from power_market.benchmark import build_check_strings, run_benchmark
    from power_market.config import DEMO_DATA_LABEL, PARAM_BADGE

    live = run_benchmark()

    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert "__" + "EXPECTED" not in readme and "__TABLE_" not in readme

    assert "__PLACEHOLDER__" not in readme and "TODO_FILL" not in readme

    for frag in ("{b[", "{str(", "{cov.", "{cr[", "{ef[", "{len(", "{{str(", "{{cov."):
        assert frag not in readme, f"README residue fragment: {frag}"

    collected = int(os.environ.get("P6_COLLECTED_TEST_COUNT", "0"))

    assert EXPECTED_TEST_COUNT > 130

    assert f"{EXPECTED_TEST_COUNT} 项" in readme, f"README 未声明 {EXPECTED_TEST_COUNT} 项测试"

    if _is_full_suite_invocation(request.config) and collected > 0:
        assert collected == EXPECTED_TEST_COUNT, (
            f"全量运行收集到 {collected} 项测试，README 声明 {EXPECTED_TEST_COUNT} 项；请同步两者"
        )

    cs = build_check_strings(live)

    assert cs == live["check_strings"] and len(cs) >= 100

    for key, val in cs.items():
        assert val, f"check_strings[{key}] 为空"

        assert val in readme, f"README 缺少逐字校验串 [{key}]: {val[:80]}"

    assert len(live["readme_tables"]) == 16

    for name, lines in live["readme_tables"].items():
        block = "\n".join(lines) if isinstance(lines, list) else str(lines)

        assert block in readme, f"README 缺少连续完整表格块 [{name}]"

    assert DEMO_DATA_LABEL in readme and PARAM_BADGE in readme

    for cmd in (
        "pip install -r requirements.txt",
        "pip install -r requirements-dev.txt",
        "streamlit run app.py",
        "pytest",
        "python examples/01_quickstart_analysis.py",
        "python examples/02_upload_clean_and_anomaly.py",
        "python scripts/export_readme_figures.py --check",
    ):
        assert cmd in readme, f"README 缺少运行命令：{cmd}"

    from power_market.plots import FIG_FILENAMES

    assert len(FIG_FILENAMES) == 4

    for fname in FIG_FILENAMES.values():
        p = ROOT / "docs" / "images" / fname

        assert p.stat().st_size > 25_000

        assert f"docs/images/{fname}" in readme

        assert not (ROOT / "docs" / fname).exists()

    # 诚实声明：Dockerfile 未实机构建、演示数据非真实出清、OLS 非因果且未做 HAC

    assert "Docker" in readme and "未在本机" in readme

    assert "非真实出清数据" in readme

    assert "HAC" in readme and "因果" in readme


def test_export_script_offline_check_cli_exit_zero():

    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "export_readme_figures.py"), "--check"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=180,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "MPLBACKEND": "Agg"},
    )

    assert res.returncode == 0, f"--check 失败：\n{res.stdout}\n{res.stderr}"

    assert "README_CONSISTENCY_CHECK_PASS" in res.stdout


def test_examples_run_cleanly_from_any_cwd_without_writing_files(tmp_path):

    scripts = sorted((ROOT / "examples").glob("*.py"))

    assert len(scripts) == 2

    for script in scripts:
        work = tmp_path / script.stem

        work.mkdir()

        res = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(work),
            capture_output=True,
            text=True,
            timeout=180,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "MPLBACKEND": "Agg"},
        )

        assert res.returncode == 0, f"{script.name} 退出码非 0：\n{res.stdout}\n{res.stderr}"

        assert "Traceback" not in res.stderr

        assert list(work.iterdir()) == [], f"{script.name} 向工作目录写入了未声明文件"


def test_ci_start_scripts_and_license_complete():

    for rel in (
        ".github/workflows/ci.yml",
        ".gitignore",
        ".gitattributes",
        "LICENSE",
        "Dockerfile",
        "run_app.py",
        "start.bat",
        "start.sh",
        "scripts/start_unix.sh",
        "scripts/start_windows.ps1",
        "scripts/smoke_streamlit.py",
        "scripts/export_readme_figures.py",
        ".streamlit/config.toml",
        ".dockerignore",
    ):
        p = ROOT / rel

        assert p.exists() and p.stat().st_size > 0, f"缺少工程文件：{rel}"

    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")

    for step in (
        "ruff check power_market app.py run_app.py ui_charts.py scripts examples tests",
        "ruff format --check power_market app.py run_app.py ui_charts.py scripts examples tests",
        "pytest -q",
        "python examples/01_quickstart_analysis.py",
        "python scripts/export_readme_figures.py --check",
        "python scripts/smoke_streamlit.py --port 8518",
    ):
        assert step in ci

    for sh in ("start.sh", "scripts/start_unix.sh"):
        raw = (ROOT / sh).read_bytes()

        assert b"\r\n" not in raw, f"{sh} 应为 LF 换行以兼容 Linux/macOS"

        assert raw.startswith(b"#!")

    assert "MIT" in (ROOT / "LICENSE").read_text(encoding="utf-8")

    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")

    for pat in ("__pycache__", ".venv", ".env", ".pytest_cache", ".ruff_cache"):
        assert pat in gi


def test_repo_no_secret_files_and_no_forbidden_personal_tokens():

    forbidden_names = {".env", "secrets.toml"}

    forbidden_suffixes = {".pem", ".key", ".pfx"}

    win_user = re.compile(r"[A-Za-z]:" + chr(92) * 2 + r"Users" + chr(92) * 2)

    posix_user = re.compile(r"/" + "Users" + r"/[A-Za-z0-9_]+/")

    personal_tok = "大" + "屿"

    sentinel_tok = "温室能耗" + "哨兵"

    contest_re = re.compile(r"(?<![A-Za-z])" + "sa" + "sr" + r"(?![A-Za-z])", re.IGNORECASE)

    sk_re = re.compile(r"\b" + "s" + "k-[A-Za-z0-9_-]{24,}\b")

    aws_re = re.compile(r"\b" + "AK" + "IA[0-9A-Z]{16}\b")

    skip_dirs = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}

    text_exts = {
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
    }

    for p in ROOT.rglob("*"):
        if set(p.relative_to(ROOT).parts) & skip_dirs:
            continue

        if not p.is_file():
            continue

        assert p.name not in forbidden_names, f"发现敏感配置文件：{p}"

        assert p.suffix.lower() not in forbidden_suffixes, f"发现密钥文件：{p}"

        assert p.suffix.lower() != ".csv", (
            f"仓库不应提交落盘原始 CSV 数据文件：{p}（示例 CSV 由代码内存生成）"
        )

        if p.suffix.lower() in text_exts or p.name in {
            ".gitignore",
            ".gitattributes",
            "LICENSE",
            "Dockerfile",
        }:
            try:
                txt = p.read_text(encoding="utf-8")

            except UnicodeDecodeError:
                continue

            for bad, label in (
                (win_user, "win_user"),
                (posix_user, "posix_user"),
                (personal_tok, "personal"),
                (sentinel_tok, "sentinel"),
            ):
                hit = bad.search(txt) if hasattr(bad, "search") else (bad in txt)

                assert not hit, f"{p.relative_to(ROOT)} 命中禁词 {label}"

            assert not contest_re.search(txt), f"{p.relative_to(ROOT)} 命中外部受限代码标识"

            assert not sk_re.search(txt) and not aws_re.search(txt), f"{p.relative_to(ROOT)} 疑似密钥"
