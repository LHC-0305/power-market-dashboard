"""P6 spearman_vec Spearman 相关矩阵向量化与旧参考一致性测试。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from power_market.correlation import correlation_matrix, spearman_corr  # noqa: E402


def _reference_spearman_matrix(df: pd.DataFrame, min_periods: int) -> pd.DataFrame:
    """独立参考实现：按列对 dropna 后调用 spearman_corr。"""
    cols = list(df.columns)
    k = len(cols)
    mat = np.full((k, k), np.nan)
    for i in range(k):
        for j in range(i, k):
            pair = df[[cols[i], cols[j]]].dropna(how="any")
            r = (
                float("nan")
                if len(pair) < min_periods
                else float(spearman_corr(pair.iloc[:, 0].to_numpy(float), pair.iloc[:, 1].to_numpy(float)))
            )
            mat[i, j] = mat[j, i] = r
    return pd.DataFrame(mat, index=cols, columns=cols)


def test_spearman_with_ties_and_constant_matches_reference():
    """含大量并列值与常数列的 Spearman 矩阵与参考逻辑一致，NaN 位置完全一致。"""
    rng = np.random.default_rng(42)
    n = 600
    x = np.round(rng.normal(0, 10, size=(n, 8)), 0)
    df = pd.DataFrame(x, columns=[f"c{i}" for i in range(8)])
    df["const"] = 1.0
    mp = max(5, int(np.ceil(0.2 * n)))
    got = correlation_matrix(df, columns=list(df.columns), method="spearman", min_periods=mp)
    ref = _reference_spearman_matrix(df, mp)
    np.testing.assert_allclose(got.to_numpy(), ref.to_numpy(), atol=1e-12, equal_nan=True)


def test_spearman_pairwise_missing_matches_reference():
    """不同列随机缺失（非整行同缺）时成对非缺失口径与 min_periods 与参考一致。"""
    rng = np.random.default_rng(43)
    arr = rng.normal(0, 1, size=(500, 12))
    for j in range(12):
        arr[rng.choice(500, size=20 * (j % 5 + 1), replace=False), j] = np.nan
    df = pd.DataFrame(arr, columns=[f"v{i}" for i in range(12)])
    got = correlation_matrix(df, columns=list(df.columns), method="spearman")
    ref = _reference_spearman_matrix(df, max(5, int(np.ceil(0.2 * 500))))
    np.testing.assert_allclose(got.to_numpy(), ref.to_numpy(), atol=1e-12, equal_nan=True)


def test_spearman_vec_benchmark_offline_check():
    """export_spearman_vec_benchmark.py --check 离线返回码 0。"""
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/export_spearman_vec_benchmark.py"), "--check"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
