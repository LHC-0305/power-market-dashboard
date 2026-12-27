"""现货电价相关性矩阵与多元线性回归（纯 numpy 实现，不依赖 scipy/sklearn/statsmodels）。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from power_market.config import COLUMN_LABELS

CORR_METHODS: tuple[str, ...] = ("pearson", "spearman")
DEFAULT_CORR_CANDIDATES: tuple[str, ...] = ("price", "load", "pv", "wind", "net_load")

OLS_NOTES = (
    "多元线性 OLS 仅刻画统计关联而非因果关系；标准误与 t 统计量基于经典同方差、无序列自相关假设，"
    "未做 Newey-West HAC 自相关/异方差稳健修正（现货电价自相关较强，t 值绝对值可能偏乐观），"
    "仅作特征关联强度与弹性量级参考。数值秩判定容差为最大奇异值的 1e-7 倍。"
)


def correlation_matrix(
    df: pd.DataFrame,
    columns: tuple[str, ...] | list[str] | None = None,
    method: str = "pearson",
    min_periods: int | None = None,
) -> pd.DataFrame:
    """计算数值列两两 Pearson 或 Spearman 相关系数矩阵（成对非缺失口径）。

    - 只纳入输入数据中真实存在且显式请求的数值列；未上传光伏/风电时不会伪造 `pv/wind` 列；
    - `min_periods` 默认 `max(5, ceil(0.2 * 行数))`：任意两列有效重叠样本数低于该阈值时返回 NaN；
    - 常数列（方差为 0）的相关系数按数学定义为 NaN，不做伪值替换。
    """
    if method not in CORR_METHODS:
        raise ValueError(f"method 仅支持 {CORR_METHODS}，收到 {method!r}")
    candidates = list(DEFAULT_CORR_CANDIDATES) if columns is None else list(dict.fromkeys(columns))
    cols = [c for c in candidates if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if len(cols) == 0:
        raise ValueError("没有可用于相关性分析的数值列")
    if min_periods is None:
        min_periods = max(5, int(math.ceil(0.2 * len(df)))) if len(df) > 0 else 5
    if min_periods < 2:
        raise ValueError("min_periods 必须不小于 2")
    sub = df[cols].apply(pd.to_numeric, errors="coerce")
    mp = int(min_periods)
    if method == "pearson":
        # pandas Pearson 内部走纯 NumPy `_pearson_corr`（nanops.get_corr_func 实证不导入 scipy）
        return sub.corr(method="pearson", min_periods=mp)
    # Spearman：显式“平均秩 + 纯 NumPy Pearson”，成对非缺失口径与 min_periods 完全对齐；
    # 绝不调用 pandas `corr(method="spearman")`（该路径在 pandas 内部硬编码 from scipy.stats import spearmanr）。
    k = len(cols)
    mat = np.full((k, k), np.nan, dtype=float)
    vals = sub.to_numpy(dtype=float, copy=True)
    finite_mask = np.isfinite(vals)

    def _rank_pearson(rx: np.ndarray, ry: np.ndarray) -> float:
        # rx, ry 已由 average_ranks 在有限子样本上生成，无需重复做 isfinite 掩码与 ravel 拷贝；
        # 算术表达式与 pearson_corr 完全一致以保证结果逐位可比。
        xc = rx - float(np.mean(rx))
        yc = ry - float(np.mean(ry))
        ssx = float(np.dot(xc, xc))
        ssy = float(np.dot(yc, yc))
        if ssx <= 0.0 or ssy <= 0.0:
            return float("nan")
        r_val = float(np.dot(xc, yc)) / math.sqrt(ssx * ssy)
        return max(-1.0, min(1.0, r_val))

    if bool(finite_mask.all()):
        # 无缺失数据时：两两交集即全集，平均秩只需对每列计算一次（O(k) 次排序替代 O(k²) 次）。
        ranks = np.empty_like(vals)
        for col_idx in range(k):
            ranks[:, col_idx] = average_ranks(vals[:, col_idx])
        for i in range(k):
            for j in range(i, k):
                r = _rank_pearson(ranks[:, i], ranks[:, j]) if mp <= len(vals) else float("nan")
                mat[i, j] = r
                mat[j, i] = r
    else:
        # 含缺失数据时：直接对预提取的 NumPy 列视图取布尔掩码，消除逐对 DataFrame 切片与 dropna 分配。
        for i in range(k):
            ci = vals[:, i]
            mi = finite_mask[:, i]
            for j in range(i, k):
                m = mi & finite_mask[:, j]
                if int(np.count_nonzero(m)) < mp:
                    r = float("nan")
                else:
                    r = _rank_pearson(average_ranks(ci[m]), average_ranks(vals[m, j]))
                mat[i, j] = r
                mat[j, i] = r
    return pd.DataFrame(mat, index=cols, columns=cols)


def average_ranks(values: np.ndarray) -> np.ndarray:
    """纯 NumPy 计算平均秩（ties 取并列名次的算术平均，名次从 1 开始；不依赖 scipy）。"""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError("average_ranks 只接受一维数组")
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=float)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    starts = np.concatenate(([0], np.flatnonzero(sorted_vals[1:] != sorted_vals[:-1]) + 1))
    ends = np.concatenate((starts[1:], [n]))
    group_avg_rank = (starts + 1 + ends) / 2.0
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.repeat(group_avg_rank, ends - starts)
    return ranks


def pearson_corr(x: np.ndarray | list[float], y: np.ndarray | list[float]) -> float:
    """纯 NumPy Pearson 线性相关系数（成对非缺失；样本数 <2 或任一序列方差为 0 时返回 NaN）。"""
    xa = np.asarray(x, dtype=float).ravel()
    ya = np.asarray(y, dtype=float).ravel()
    if xa.size != ya.size:
        raise ValueError("pearson_corr 输入长度必须相等")
    mask = np.isfinite(xa) & np.isfinite(ya)
    if int(mask.sum()) < 2:
        return float("nan")
    xc = xa[mask] - float(np.mean(xa[mask]))
    yc = ya[mask] - float(np.mean(ya[mask]))
    ssx = float(np.dot(xc, xc))
    ssy = float(np.dot(yc, yc))
    if ssx <= 0.0 or ssy <= 0.0:
        return float("nan")
    r = float(np.dot(xc, yc)) / math.sqrt(ssx * ssy)
    return max(-1.0, min(1.0, r))


def spearman_corr(x: np.ndarray | list[float], y: np.ndarray | list[float]) -> float:
    """纯 NumPy Spearman 秩相关：``rho = Pearson(average_rank(x), average_rank(y))``（不依赖 scipy）。

    与 ``scipy.stats.spearmanr`` 在无缺失序列上的数学定义完全一致（并列值采用平均秩），
    对成对非缺失子样本计算；有效配对 <2 或任一列常数时按数学定义返回 NaN。
    """
    xa = np.asarray(x, dtype=float).ravel()
    ya = np.asarray(y, dtype=float).ravel()
    if xa.size != ya.size:
        raise ValueError("spearman_corr 输入长度必须相等")
    mask = np.isfinite(xa) & np.isfinite(ya)
    if int(mask.sum()) < 2:
        return float("nan")
    rx = average_ranks(xa[mask])
    ry = average_ranks(ya[mask])
    return pearson_corr(rx, ry)


def correlation_label(col: str) -> str:
    """返回相关系数热力图使用的中文短标签。"""
    short_map = {
        "price": "电价",
        "load": "负荷",
        "pv": "光伏出力",
        "wind": "风电出力",
        "net_load": "净负荷",
        "renewable_output": "新能源出力",
    }
    return short_map.get(col, COLUMN_LABELS.get(col, col))


def _is_finite_float(x: float) -> float | None:
    """将非有限浮点（NaN/Inf）转为 None 以便严格 JSON 序列化。"""
    return float(x) if math.isfinite(float(x)) else None


@dataclass(frozen=True)
class OLSResult:
    """多元线性回归 OLS 结果（含截距、参数、标准误、t 值、标准化系数与方差分解量）。

    `params`、`std_errors`、`t_stats` 均为 pandas Series，索引首项为 `"intercept"`，其余为 `features`。
    """

    params: pd.Series
    std_errors: pd.Series
    t_stats: pd.Series
    standardized_betas: dict[str, float]
    r_squared: float
    adjusted_r_squared: float
    residual_std_error: float
    ss_total: float
    ss_reg: float
    ss_res: float
    f_statistic: float
    n_obs: int
    n_dropped_na_rows: int
    df_resid: int
    df_model: int
    target: str
    features: tuple[str, ...]
    dropped_missing: tuple[str, ...]
    dropped_constant: tuple[str, ...]
    dropped_collinear: tuple[str, ...]
    condition_number: float
    condition_number_standardized: float
    notes: str = OLS_NOTES

    def predict(self, df: pd.DataFrame) -> pd.Series:
        """按回归系数预测目标列（对缺失任一所需特征的样本行返回 NaN，保留原索引）。

        公式：`y_hat_i = b_0 + sum_{j} b_j * x_{i,j}`，可逐行手算对账。
        """
        missing_cols = [c for c in self.features if c not in df.columns]
        if missing_cols:
            raise ValueError(f"预测数据缺少模型所需特征列：{missing_cols}")
        out = pd.Series(float(self.params.loc["intercept"]), index=df.index, dtype=float)
        valid_mask = pd.Series(True, index=df.index)
        for f in self.features:
            col = pd.to_numeric(df[f], errors="coerce")
            out = out + float(self.params.loc[f]) * col
            valid_mask = valid_mask & col.notna()
        out = out.where(valid_mask, np.nan)
        out.name = f"{self.target}_predicted"
        return out

    def variance_decomposition_residual(self) -> float:
        """方差分解恒等式残差 `|SST - (SSR + SSE)|`，理论上应接近 0（浮点精度内）。"""
        return abs(self.ss_total - (self.ss_reg + self.ss_res))

    def to_dict(self) -> dict:
        """返回纯原生类型、严格可 JSON 序列化的字典（NaN/Inf 转为 None）。"""
        return {
            "target": self.target,
            "features": list(self.features),
            "params": {str(k): _is_finite_float(v) for k, v in self.params.items()},
            "std_errors": {str(k): _is_finite_float(v) for k, v in self.std_errors.items()},
            "t_stats": {str(k): _is_finite_float(v) for k, v in self.t_stats.items()},
            "standardized_betas": {str(k): _is_finite_float(v) for k, v in self.standardized_betas.items()},
            "r_squared": _is_finite_float(self.r_squared),
            "adjusted_r_squared": _is_finite_float(self.adjusted_r_squared),
            "residual_std_error": _is_finite_float(self.residual_std_error),
            "ss_total": _is_finite_float(self.ss_total),
            "ss_reg": _is_finite_float(self.ss_reg),
            "ss_res": _is_finite_float(self.ss_res),
            "f_statistic": _is_finite_float(self.f_statistic),
            "n_obs": int(self.n_obs),
            "n_dropped_na_rows": int(self.n_dropped_na_rows),
            "df_resid": int(self.df_resid),
            "df_model": int(self.df_model),
            "dropped_missing": list(self.dropped_missing),
            "dropped_constant": list(self.dropped_constant),
            "dropped_collinear": list(self.dropped_collinear),
            "condition_number": _is_finite_float(self.condition_number),
            "condition_number_standardized": _is_finite_float(self.condition_number_standardized),
            "variance_decomposition_residual": _is_finite_float(self.variance_decomposition_residual()),
            "notes": self.notes,
        }


def ols_price_regression(
    df: pd.DataFrame,
    features: tuple[str, ...] | list[str] = ("load", "pv", "wind"),
    target: str = "price",
) -> OLSResult:
    """以 `target`（默认现货电价 price）为因变量做含截距多元线性最小二乘回归。

    稳健工程处理（全部显式披露，绝不静默吞掉数值奇异）：
    1. 只使用数据中实际存在的特征列，缺失特征列入 `dropped_missing`；
    2. 列表式（listwise）成组完整样本：目标或任一保留特征为 NaN 的行整行剔除并计入 `n_dropped_na_rows`；
    3. 剔除近常数列（极差 <= 1e-12 × 最大绝对值量级）列入 `dropped_constant`；
    4. 贪心矩阵秩检测剔除共线列（新增列后 SVD 数值秩未增加即判为线性相关），列入 `dropped_collinear`；
       由此保证最终设计矩阵 X 列满秩，基于 SVD 最小二乘解唯一且标准误有限可解释。
    """
    if not features or len(features) == 0:
        raise ValueError("OLS 特征列表不能为空")
    feat_list = [str(f) for f in features]
    if len(set(feat_list)) != len(feat_list):
        raise ValueError(f"OLS 特征列表存在重复项：{feat_list}")
    if target not in df.columns:
        raise ValueError(f"回归目标列 {target!r} 不存在于数据中")
    if target in feat_list:
        raise ValueError(f"回归特征不能包含目标列本身（{target!r}），会造成完全共线恒等式")

    present = [c for c in feat_list if c in df.columns]
    dropped_missing = tuple(c for c in feat_list if c not in df.columns)
    if not present:
        raise ValueError(f"请求的特征列在数据中均不存在：{feat_list}")

    need_cols = [target] + present
    complete_mask = df[need_cols].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
    n_total = int(len(df))
    sub = df.loc[complete_mask]
    n_obs = int(len(sub))
    n_dropped_na = n_total - n_obs
    if n_obs < 8:
        raise ValueError(f"完整配对有效样本数不足（{n_obs} 行 < 8 行），无法进行回归估计")

    kept: list[str] = []
    dropped_constant: list[str] = []
    dropped_collinear: list[str] = []
    x_cols: list[np.ndarray] = [np.ones(n_obs, dtype=float)]
    current_rank = 1

    for c in present:
        arr = pd.to_numeric(sub[c], errors="coerce").to_numpy(dtype=float)
        scale_ref = max(1.0, float(np.max(np.abs(arr))))
        if float(np.ptp(arr)) <= 1e-12 * scale_ref:
            dropped_constant.append(c)
            continue
        x_try = np.column_stack([*x_cols, arr])
        svals = np.linalg.svd(x_try, compute_uv=False)
        rank_try = int(np.sum(svals > (svals[0] * 1e-7 if len(svals) > 0 and svals[0] > 0 else 1e-7)))
        if rank_try > current_rank:
            x_cols.append(arr)
            kept.append(c)
            current_rank = rank_try
        else:
            dropped_collinear.append(c)

    if not kept:
        raise ValueError("所有候选解释变量均为常数或相互共线，没有可独立进入回归的解释变量")

    x_mat = np.column_stack(x_cols)
    y_arr = pd.to_numeric(sub[target], errors="coerce").to_numpy(dtype=float)
    k = len(kept)
    p_params = k + 1
    df_resid = n_obs - p_params
    if df_resid < 1:
        raise ValueError(
            f"有效样本数 ({n_obs}) 不足以估计 {p_params} 个参数（含截距），请减少特征数或增加数据量"
        )

    y_std = float(np.std(y_arr, ddof=1))
    if y_std <= 1e-15 * max(1.0, abs(float(np.mean(y_arr)))):
        raise ValueError(f"回归目标列 {target!r} 在有效样本上为常数（标准差为 0），无法计算回归指标")

    # 使用最小二乘 SVD 分解求解 beta 与 (X'X)^{-1}，避免法方程 X'X 把条件数平方
    u_svd, svals_final, vt_svd = np.linalg.svd(x_mat, full_matrices=False)
    beta = vt_svd.T @ ((u_svd.T @ y_arr) / svals_final)
    xtx_inv = (vt_svd.T / (svals_final * svals_final)) @ vt_svd
    y_hat = x_mat @ beta
    resid = y_arr - y_hat
    ss_res = float(np.sum(resid * resid))
    y_mean = float(np.mean(y_arr))
    ss_tot = float(np.sum((y_arr - y_mean) ** 2))
    ss_reg = max(0.0, ss_tot - ss_res)

    r_squared = float(1.0 - ss_res / ss_tot)
    adjusted_r2 = float(1.0 - (1.0 - r_squared) * (n_obs - 1) / df_resid)
    sigma2 = max(0.0, ss_res) / df_resid
    cov = sigma2 * xtx_inv
    diag = np.clip(np.diag(cov), 0.0, None)
    se = np.sqrt(diag)
    t_stat = np.zeros_like(beta)
    np.divide(beta, se, out=t_stat, where=se > 0)
    f_stat = (ss_reg / k) / sigma2 if sigma2 > 0 else float("inf")

    cond_num = float(svals_final[0] / svals_final[-1])
    # 标准化设计矩阵（仅非截距列 z-score 标准化 + 截距 1）的条件数：排除 MW 与截距尺度差干扰，刻画真实共线性
    z_cols = [np.ones(n_obs, dtype=float)]
    for j in range(1, p_params):
        col_vals = x_mat[:, j]
        sd_c = float(np.std(col_vals, ddof=1))
        z_cols.append(
            (col_vals - float(np.mean(col_vals))) / sd_c if sd_c > 0 else np.zeros(n_obs, dtype=float)
        )
    x_z = np.column_stack(z_cols)
    sv_z = np.linalg.svd(x_z, compute_uv=False)
    cond_std = float(sv_z[0] / sv_z[-1]) if len(sv_z) > 0 and sv_z[-1] > 0 else float("inf")

    params = pd.Series(beta, index=["intercept", *kept], dtype=float)
    std_errors = pd.Series(se, index=["intercept", *kept], dtype=float)
    t_stats = pd.Series(t_stat, index=["intercept", *kept], dtype=float)
    std_betas: dict[str, float] = {}
    for j, c in enumerate(kept, start=1):
        x_std = float(np.std(x_mat[:, j], ddof=1))
        std_betas[c] = float(beta[j] * x_std / y_std) if y_std > 0 else float("nan")

    return OLSResult(
        params=params,
        std_errors=std_errors,
        t_stats=t_stats,
        standardized_betas=std_betas,
        r_squared=r_squared,
        adjusted_r_squared=adjusted_r2,
        residual_std_error=float(math.sqrt(sigma2)),
        ss_total=ss_tot,
        ss_reg=ss_reg,
        ss_res=ss_res,
        f_statistic=float(f_stat),
        n_obs=n_obs,
        n_dropped_na_rows=int(n_dropped_na),
        df_resid=int(df_resid),
        df_model=int(k),
        target=target,
        features=tuple(kept),
        dropped_missing=dropped_missing,
        dropped_constant=tuple(dropped_constant),
        dropped_collinear=tuple(dropped_collinear),
        condition_number=cond_num,
        condition_number_standardized=cond_std,
    )
