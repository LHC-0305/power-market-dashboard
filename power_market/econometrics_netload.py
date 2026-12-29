"""现货电价计量经济学与因果回测深化模块（纯 NumPy/pandas 实现，不依赖 scipy/statsmodels/sklearn）。

本模块直接回应原版本方法边界说明中的两处局限：
1. 原多元线性 OLS 仅给出经典同方差无自相关标准误，而现货电价残差存在显著 AR(1) 自相关（演示数据 rho≈0.78），
   经典 t 统计量绝对值被高估；本模块实现 Bartlett 核 Newey–West HAC 稳健协方差与带宽敏感性，
   并用独立随机流生成真零斜率 Monte Carlo 量化“伪显著”拒绝率。
2. 原 merit-order 仅用全局线性拟合与分箱均值，无法刻画供给曲线两端凸性；本模块采用连续分段线性 hinge 基函数，
   严格按时间先后 80/20 划分训练与测试集、仅由训练段净负荷分位数确定折点，并对净负荷分箱负电价频率给出 Wilson 95% 置信区间。

另提供两类严格因果回测（全部只使用决策时点之前的数据）：
- 因果滚动窗口异常检测（先 `shift(1)` 再滚动均值/标准差，当前时点值绝不进入自身基线）；
- 因果储能峰谷套利回测（每日仅由过去最近若干已完成交易日的分时段均价决定充放时段，
  与当日事后完美前瞻 Oracle 共用同一现金流函数；由交换论证可证逐日 `π_因果 <= π_Oracle` 恒成立）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from power_market.features import resolve_interval_hours

Z_CRIT_975 = 1.959963984540054  # 标准正态双侧 95% 分位数（纯常数，不依赖 scipy.stats.norm.ppf）


@dataclass(frozen=True)
class StorageBacktestConfig:
    """因果储能回测参数（所有数值均为显式演示假设）。

    能量平衡约定（往返效率只乘一次）：
    每个充电时段从电网购入电量 `e_in = power_mw * step_h`（MWh），
    每个放电时段向电网送出电量 `e_out = e_in * round_trip_efficiency`（MWh），
    充、放电时段数均为 `m = max(1, round(duration_hours / step_h))`（要求 `2m <= 每日时段数` 保证充放不重叠）。
    """

    power_mw: float = 1.0
    duration_hours: float = 2.0
    round_trip_efficiency: float = 0.88
    lookback_days: int = 14
    min_history_days: int = 3
    deg_cost_yuan_per_mwh_discharge: float = 0.0


def two_sided_normal_pvalue(z: float) -> float:
    """用标准库 `math.erfc` 精确计算标准正态双侧 p 值：`2Φ(-|z|) = erfc(|z|/√2)`。"""
    if not math.isfinite(z):
        return float("nan")
    return float(math.erfc(abs(float(z)) / math.sqrt(2.0)))


def _sort_and_resolve_netload(df: pd.DataFrame) -> tuple[pd.DataFrame, str, bool]:
    """按时间升序排序副本，并按“绝不伪造净负荷”原则解析净负荷来源与精确性标识。"""
    if "price" not in df.columns or "load" not in df.columns:
        raise ValueError("输入数据必须包含 price 与 load 列")
    out = df.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
        out = (
            out.dropna(subset=["timestamp"]).sort_values("timestamp", kind="mergesort").reset_index(drop=True)
        )
    else:
        out["timestamp"] = pd.date_range("2025-01-01", periods=len(out), freq="1h")
    ren_cols = [c for c in ("pv", "wind") if c in out.columns]
    if "net_load" in out.columns and out["net_load"].notna().any():
        out["_nl"] = pd.to_numeric(out["net_load"], errors="coerce")
        return out, "net_load_column", True
    if ren_cols:
        nl = pd.to_numeric(out["load"], errors="coerce").astype(float)
        for c in ren_cols:
            nl = nl - pd.to_numeric(out[c], errors="coerce").astype(float)
        out["_nl"] = nl
        return out, "load_minus_available_renewables", True
    # 无新能源列：提供总负荷代理并在返回值与 UI 中显式声明非精确净负荷
    out["_nl"] = pd.to_numeric(out["load"], errors="coerce").astype(float)
    return out, "load_proxy_without_renewables", False


def _full_rank_columns(x: np.ndarray, names: list[str], tol: float = 1e-8) -> tuple[list[int], list[str]]:
    """贪心 SVD 满秩筛选（首列截距强制保留，后续列仅当其使数值秩严格增加时保留）。"""
    selected = [0]
    dropped: list[str] = []
    for j in range(1, x.shape[1]):
        trial = selected + [j]
        sub = x[:, trial].astype(float)
        norms = np.linalg.norm(sub, axis=0)
        norms[norms == 0.0] = 1.0
        sub_n = sub / norms
        rank = int(np.linalg.matrix_rank(sub_n, tol=tol))
        if rank == len(trial):
            selected.append(j)
        else:
            dropped.append(names[j])
    return selected, dropped


def newey_west_covariance(
    x: np.ndarray, u: np.ndarray, max_lag: int, small_sample_correction: bool = True
) -> np.ndarray:
    """计算 Newey–West HAC 协方差矩阵（Bartlett 核，保证半正定）。

    公式：`V = c * (X'X)^{-1} [ S_0 + sum_{l=1}^{L} w_l (Γ_l + Γ_l') ] (X'X)^{-1}`，其中：
    - `S_0 = sum_t u_t^2 x_t x_t'`（White 异方差肉矩阵），`Γ_l = sum_{t=l+1}^{n} u_t u_{t-l} x_t x_{t-l}'`；
    - Bartlett 权重 `w_l = 1 - l / (L + 1)`（非负且单调递减，保证 HAC 矩阵正定半定）；
    - 小样本修正因子 `c = n / (n - k)`（当 `small_sample_correction=True` 且 `n > k` 时，否则 `c = 1`）。
    当 `max_lag=0` 且 `small_sample_correction=False` 时严格退化为 White HC0 协方差。
    """
    x = np.asarray(x, dtype=float)
    u = np.asarray(u, dtype=float)
    n, k = x.shape
    if len(u) != n:
        raise ValueError("残差长度必须与样本行数一致")
    if max_lag < 0:
        raise ValueError("max_lag 必须非负")
    xt_x_inv = np.linalg.pinv(x.T @ x, rcond=1e-12)
    scores = x * u[:, None]  # 逐观测得分向量 s_t = u_t * x_t（长度 k 的列向量，外积为 s_t s_t'）
    s_mat = scores.T @ scores  # S_0 = sum_t u_t^2 x_t x_t'
    l_max = min(int(max_lag), n - 1)
    for lag in range(1, l_max + 1):
        w_l = 1.0 - lag / (float(max_lag) + 1.0)
        gamma_l = scores[lag:].T @ scores[:-lag]  # Gamma_l = sum_{t=l+1}^{n} u_t u_{t-l} x_t x_{t-l}'
        s_mat = s_mat + w_l * (gamma_l + gamma_l.T)
    c_ss = (n / (n - k)) if (small_sample_correction and n > k) else 1.0
    cov = c_ss * (xt_x_inv @ s_mat @ xt_x_inv)
    return 0.5 * (cov + cov.T)


def fit_ols_hac(
    df: pd.DataFrame,
    x_cols: tuple[str, ...] | list[str] = ("load", "pv", "wind"),
    y_col: str = "price",
    max_lag: int = 24,
    small_sample_correction: bool = True,
    sensitivity_lags: tuple[int, ...] = (0, 6, 12, 24, 48),
) -> dict[str, Any]:
    """对电价做含常数项的多元 OLS，并同时输出经典标准误与 Newey–West HAC 标准误。

    完全共线解释变量通过归一化 SVD 自动剔除并记录在 `dropped_features`（例如同时传入 load/pv/wind/net_load 时剔除 net_load）。
    显著性判定采用正态近似临界值 `|t| >= Z_CRIT_975 = 1.959963984540054`（明确记录，不冒称精确 t 分布分位数）。
    """
    cols = list(dict.fromkeys(str(c) for c in x_cols))
    missing = [c for c in [y_col, *cols] if c not in df.columns]
    if missing:
        raise ValueError(f"缺少回归所需列：{missing}")
    sub = df[[y_col, *cols]].apply(pd.to_numeric, errors="coerce").dropna()
    n = len(sub)
    if n < max(20, len(cols) + 5):
        raise ValueError(f"有效样本量 {n} 不足以进行多元回归")
    y = sub[y_col].to_numpy(dtype=float)
    raw_cols = [np.ones(n, dtype=float)] + [sub[c].to_numpy(dtype=float) for c in cols]
    x_raw = np.column_stack(raw_cols)
    names_raw = ["const", *cols]
    keep_idx, dropped = _full_rank_columns(x_raw, names_raw)
    x = x_raw[:, keep_idx]
    names = [names_raw[i] for i in keep_idx]
    k = x.shape[1]

    beta, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    u = y - x @ beta
    rss = float(np.dot(u, u))
    y_bar = float(np.mean(y))
    sst = float(np.sum((y - y_bar) ** 2))
    df_resid = n - k
    if df_resid <= 0:
        raise ValueError("残差自由度必须为正，请减少解释变量数量")
    r2 = (1.0 - rss / sst) if sst > 0.0 else 1.0
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1.0) / df_resid
    s2 = rss / df_resid
    xt_x_inv = np.linalg.pinv(x.T @ x, rcond=1e-12)
    cov_ols = s2 * xt_x_inv
    cov_hac = newey_west_covariance(x, u, max_lag=max_lag, small_sample_correction=small_sample_correction)
    se_ols = np.sqrt(np.maximum(np.diag(cov_ols), 0.0))
    se_hac = np.sqrt(np.maximum(np.diag(cov_hac), 0.0))
    t_ols = np.where(se_ols > 0, beta / np.where(se_ols > 0, se_ols, 1.0), 0.0)
    t_hac = np.where(se_hac > 0, beta / np.where(se_hac > 0, se_hac, 1.0), 0.0)
    sig_ols = np.abs(t_ols) >= Z_CRIT_975
    sig_hac = np.abs(t_hac) >= Z_CRIT_975

    feat_table = pd.DataFrame(
        {
            "feature": names,
            "coef": beta,
            "se_classical_ols": se_ols,
            "t_classical_ols": t_ols,
            "p_classical_normal": [two_sided_normal_pvalue(v) for v in t_ols],
            "se_hac": se_hac,
            "t_hac": t_hac,
            "p_hac_normal": [two_sided_normal_pvalue(v) for v in t_hac],
            "se_inflation_ratio": np.where(se_ols > 0, se_hac / np.where(se_ols > 0, se_ols, 1.0), np.nan),
            "hac_ci95_low": beta - Z_CRIT_975 * se_hac,
            "hac_ci95_high": beta + Z_CRIT_975 * se_hac,
            "sig95_classical": sig_ols,
            "sig95_hac": sig_hac,
        }
    )

    lag_rows: list[dict[str, Any]] = []
    unique_lags = sorted({int(lag_v) for lag_v in sensitivity_lags if int(lag_v) >= 0} | {int(max_lag), 0})
    for lag in unique_lags:
        cov_l = newey_west_covariance(x, u, max_lag=lag, small_sample_correction=small_sample_correction)
        se_l = np.sqrt(np.maximum(np.diag(cov_l), 0.0))
        t_l = np.where(se_l > 0, beta / np.where(se_l > 0, se_l, 1.0), 0.0)
        row: dict[str, Any] = {"max_lag": int(lag), "n_sig95": int(np.sum(np.abs(t_l) >= Z_CRIT_975))}
        for j, fname in enumerate(names):
            row[f"se__{fname}"] = float(se_l[j])
            row[f"t__{fname}"] = float(t_l[j])
        lag_rows.append(row)

    # 残差 Durbin–Watson 统计量与一阶自相关系数（纯 numpy 直接公式，不调用 pandas .corr）
    denom_u = float(np.dot(u, u))
    dw = float(np.sum(np.diff(u) ** 2) / denom_u) if denom_u > 0 else float("nan")
    u0, u1 = u[:-1], u[1:]
    rho1_denom = float(np.sqrt(np.dot(u0, u0) * np.dot(u1, u1)))
    rho1 = float(np.dot(u0, u1) / rho1_denom) if rho1_denom > 0 else float("nan")

    return {
        "feature_table": feat_table,
        "lag_sensitivity": pd.DataFrame(lag_rows),
        "summary": {
            "n_obs": int(n),
            "k_params": int(k),
            "max_lag": int(max_lag),
            "small_sample_correction": bool(small_sample_correction),
            "dropped_features": list(dropped),
            "r_squared": float(r2),
            "adj_r_squared": float(adj_r2),
            "resid_std": float(math.sqrt(s2)),
            "resid_ar1_corr": rho1,
            "durbin_watson": dw,
            "n_sig95_classical": int(np.sum(sig_ols)),
            "n_sig95_hac": int(np.sum(sig_hac)),
            "n_slopes_sig95_classical": int(np.sum(sig_ols[1:])),
            "n_slopes_sig95_hac": int(np.sum(sig_hac[1:])),
        },
    }


def monte_carlo_hac_size_distortion(
    n_obs: int = 2000,
    ar1_rho: float = 0.80,
    max_lag: int = 24,
    n_rep: int = 500,
    seed: int = 2026,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Monte Carlo 实证：误差强自相关但真实斜率为 0 时，朴素 OLS t 检验与 HAC t 检验的伪阳性拒绝率。

    为保证真零假设 `E[u_t | X_t] = 0` 成立（排除内生性干扰，纯隔离“标准误失真”单一机制）：
    用 `SeedSequence(seed).spawn(2)` 派生两条**完全独立**的随机流分别生成解释变量 X 与 AR(1) 扰动 u；
    真实模型 `y = 300 + 0*x1 + 0*x2 + u` 两个斜率参数精确为 0。
    临界值固定使用标准正态双侧分位数 `z_{1-alpha/2}`（默认 α=0.05 时 1.96），每个拒绝率附二项 Monte Carlo 标准误
    `sqrt(p_hat*(1-p_hat)/n_rep)`。
    """
    if n_obs < 200 or n_rep < 20:
        raise ValueError("Monte Carlo 样本量或重复次数过小")
    if not (-0.98 < ar1_rho < 0.98):
        raise ValueError("ar1_rho 必须在 (-0.98, 0.98) 内以保证平稳性")
    z_crit = float(_norm_ppf_approx(1.0 - alpha / 2.0)) if abs(alpha - 0.05) > 1e-12 else Z_CRIT_975
    ss = np.random.SeedSequence(int(seed)).spawn(2)
    rng_x = np.random.default_rng(ss[0])
    rng_e = np.random.default_rng(ss[1])

    # 固定一条跨重复共用的外生解释变量序列（独立流生成 AR(1) 负荷代理与确定性日周期项）
    n_total = n_obs
    eps_x = rng_x.normal(0.0, 1.0, size=n_total + 200)
    x1_raw = np.zeros(n_total + 200)
    phi_x = 0.6
    for t in range(1, n_total + 200):
        x1_raw[t] = phi_x * x1_raw[t - 1] + eps_x[t]
    x1_raw = x1_raw[200:] * (1.0 - phi_x**2) ** 0.5
    # 第二个解释变量：独立 AR(1) 序列（φ=0.4），模拟具持续性但与误差流独立的光伏/风电/备用特征；
    # 经济学关键前提：HAC 修正自相关误差的方差膨胀，要求解释变量本身具备序列相关（否则 i.i.d. 解释变量下 E[x_t x_{t-l}]=0 抵消交叉协方差项）
    eps_x2 = rng_x.normal(0.0, 1.0, size=n_total + 200)
    x2_full = np.zeros(n_total + 200)
    phi_x2 = 0.40
    for t in range(1, n_total + 200):
        x2_full[t] = phi_x2 * x2_full[t - 1] + eps_x2[t]
    x2_raw = x2_full[200:] * math.sqrt(1.0 - phi_x2 * phi_x2)
    x = np.column_stack([np.ones(n_total), x1_raw, x2_raw])
    xt_x_inv = np.linalg.pinv(x.T @ x, rcond=1e-12)
    innov_sd = math.sqrt(1.0 - ar1_rho * ar1_rho)  # 使平稳 AR(1) 误差方差=1，均值理论为 0

    ols_rej = np.zeros(2, dtype=int)
    hac_rej = np.zeros(2, dtype=int)
    for _ in range(int(n_rep)):
        e_innov = rng_e.normal(0.0, innov_sd, size=n_total + 200)
        u = np.zeros(n_total + 200)
        for t in range(1, n_total + 200):
            u[t] = ar1_rho * u[t - 1] + e_innov[t]
        y = 300.0 + u[200:]
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        resid = y - x @ beta
        s2 = float(np.dot(resid, resid)) / (n_total - 3)
        se_ols = np.sqrt(np.maximum(np.diag(s2 * xt_x_inv), 1e-30))
        cov_h = newey_west_covariance(x, resid, max_lag=max_lag, small_sample_correction=True)
        se_h = np.sqrt(np.maximum(np.diag(cov_h), 1e-30))
        for j_pos, j in enumerate((1, 2)):
            ols_rej[j_pos] += int(abs(beta[j] / se_ols[j]) > z_crit)
            hac_rej[j_pos] += int(abs(beta[j] / se_h[j]) > z_crit)

    r_count = float(n_rep)
    ols_r = ols_rej / r_count
    hac_r = hac_rej / r_count
    ols_mean = float(np.mean(ols_r))
    hac_mean = float(np.mean(hac_r))
    return {
        "n_obs": int(n_obs),
        "n_rep": int(n_rep),
        "ar1_rho": float(ar1_rho),
        "max_lag": int(max_lag),
        "nominal_alpha": float(alpha),
        "critical_value": float(z_crit),
        "ols_rejection_x1": float(ols_r[0]),
        "ols_rejection_x2": float(ols_r[1]),
        "hac_rejection_x1": float(hac_r[0]),
        "hac_rejection_x2": float(hac_r[1]),
        "ols_mean_rejection_rate": ols_mean,
        "hac_mean_rejection_rate": hac_mean,
        "ols_mc_se": float(math.sqrt(max(ols_mean * (1.0 - ols_mean), 0.0) / r_count)),
        "hac_mc_se": float(math.sqrt(max(hac_mean * (1.0 - hac_mean), 0.0) / r_count)),
    }


def _norm_ppf_approx(p: float) -> float:
    """Acklam 标准正态分位数有理逼近（最大误差 < 1.15e-9，仅用于非 0.05 的 alpha 参数）。"""
    a = (
        -3.969683028665376e1,
        2.209460984245205e2,
        -2.759285104469687e2,
        1.383577518672690e2,
        -3.066479806614716e1,
        2.506628277459239,
    )
    b = (
        -5.447609879822406e1,
        1.615858368580409e2,
        -1.556989798598866e2,
        6.680131188771972e1,
        -1.328068155288572e1,
    )
    c = (
        -7.784894002430293e-3,
        -3.223964580411365e-1,
        -2.400758277161838,
        -2.549732539343734,
        4.374664141464968,
        2.938163982698783,
    )
    d = (7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416)
    p_low, p_high = 0.02425, 1.0 - 0.02425
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p > p_high:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    q = p - 0.5
    r = q * q
    return (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
        * q
        / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    )


def _hinge_matrix(nl: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """构造连续分段线性（线性样条 hinge）设计矩阵 `[1, nl, (nl - k_j)_+, ...]`。"""
    nl = np.asarray(nl, dtype=float)
    cols = [np.ones_like(nl), nl]
    for k in np.asarray(knots, dtype=float):
        cols.append(np.maximum(0.0, nl - float(k)))
    return np.column_stack(cols)


def _ols_fit_predict(x_tr: np.ndarray, y_tr: np.ndarray, x_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """最小二乘拟合训练矩阵并返回（训练预测, 评估预测）。"""
    beta = np.linalg.lstsq(x_tr, y_tr, rcond=None)[0]
    return x_tr @ beta, x_ev @ beta


def fit_piecewise_merit_order(
    df: pd.DataFrame,
    n_knots: int = 6,
    train_frac: float = 0.8,
) -> dict[str, Any]:
    """拟合净负荷分段线性 merit-order 电价曲线并与全局线性模型严格按时间留出对比。

    反泄漏规则：先按 `timestamp` 升序排序，前 `floor(train_frac*n)` 个样本为训练集，其余为样本外测试集；
    折点仅取训练集净负荷分位数（默认 0.10–0.90 等距分位，相邻折点最小间隔为训练净负荷极差的 1%），测试集价格或净负荷变化绝不改变折点与拟合参数。
    嵌套性质：分段 hinge 模型包含纯线性模型（所有折点斜率增量为 0 即纯线性），故训练集必有 `R2_piece >= R2_linear`。
    """
    if not (0.5 <= train_frac <= 0.95):
        raise ValueError("train_frac 必须在 [0.5, 0.95] 内")
    if not (1 <= n_knots <= 20):
        raise ValueError("n_knots 必须在 [1, 20] 内")
    sdf, basis, is_exact = _sort_and_resolve_netload(df)
    sdf["price"] = pd.to_numeric(sdf["price"], errors="coerce")
    valid = sdf.dropna(subset=["_nl", "price"]).reset_index(drop=True)
    n = len(valid)
    n_train = int(n * train_frac)
    if n_train < max(40, n_knots * 6) or (n - n_train) < 10:
        raise ValueError(f"有效样本 {n} 过少，无法做时间留出回归（训练需 ≥{max(40, n_knots * 6)}）")

    nl_all = valid["_nl"].to_numpy(dtype=float)
    p_all = valid["price"].to_numpy(dtype=float)
    nl_tr, nl_te = nl_all[:n_train], nl_all[n_train:]
    p_tr, p_te = p_all[:n_train], p_all[n_train:]

    q_knots = np.linspace(0.10, 0.90, int(n_knots))
    raw_knots = np.quantile(nl_tr, q_knots)
    min_sep = 0.01 * max(float(np.max(nl_tr) - np.min(nl_tr)), 1e-9)
    kept_knots: list[float] = []
    for kval in raw_knots:
        kv = float(kval)
        if not kept_knots or (kv - kept_knots[-1]) >= min_sep:
            kept_knots.append(kv)
    knots = np.array(kept_knots, dtype=float)

    x_lin_tr = _hinge_matrix(nl_tr, np.empty(0))
    x_lin_te = _hinge_matrix(nl_te, np.empty(0))
    x_pw_tr = _hinge_matrix(nl_tr, knots)
    x_pw_te = _hinge_matrix(nl_te, knots)

    lin_tr_hat, lin_te_hat = _ols_fit_predict(x_lin_tr, p_tr, x_lin_te)
    pw_tr_hat, pw_te_hat = _ols_fit_predict(x_pw_tr, p_tr, x_pw_te)

    def _metrics(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
        res = y - yhat
        rmse = float(np.sqrt(np.mean(res**2)))
        mae = float(np.mean(np.abs(res)))
        sst = float(np.sum((y - np.mean(y)) ** 2))
        r2 = (1.0 - float(np.sum(res**2)) / sst) if sst > 0 else 1.0
        return {"rmse": rmse, "mae": mae, "r_squared": r2}

    lin_train_m = _metrics(p_tr, lin_tr_hat)
    lin_test_m = _metrics(p_te, lin_te_hat)
    pw_train_m = _metrics(p_tr, pw_tr_hat)
    pw_test_m = _metrics(p_te, pw_te_hat)

    # 20 个训练分位区间（作用于全样本展示条件均价散点）与平滑预测曲线
    q_edges = np.quantile(nl_tr, np.linspace(0.0, 1.0, 21))
    inner_edges = q_edges[1:-1]
    bin_idx = np.searchsorted(inner_edges, nl_all, side="right")
    bin_rows: list[dict[str, Any]] = []
    for b in range(len(q_edges) - 1):
        mask = bin_idx == b
        if np.any(mask):
            bin_rows.append(
                {
                    "bin": int(b + 1),
                    "n": int(np.sum(mask)),
                    "mean_net_load": float(np.mean(nl_all[mask])),
                    "mean_price": float(np.mean(p_all[mask])),
                }
            )
    grid_nl = np.linspace(float(np.min(nl_all)), float(np.max(nl_all)), 240)
    lin_grid_hat = _hinge_matrix(grid_nl, np.empty(0)) @ np.linalg.lstsq(x_lin_tr, p_tr, rcond=None)[0]
    pw_grid_hat = _hinge_matrix(grid_nl, knots) @ np.linalg.lstsq(x_pw_tr, p_tr, rcond=None)[0]
    curve_df = pd.DataFrame({"net_load": grid_nl, "linear_pred": lin_grid_hat, "piecewise_pred": pw_grid_hat})

    imp_te_rmse_pct = (
        (1.0 - pw_test_m["rmse"] / lin_test_m["rmse"]) * 100.0 if lin_test_m["rmse"] > 0 else 0.0
    )
    imp_train_rmse_pct = (
        (1.0 - pw_train_m["rmse"] / lin_train_m["rmse"]) * 100.0 if lin_train_m["rmse"] > 0 else 0.0
    )
    summary = {
        "n_obs": int(n),
        "n_train": int(n_train),
        "n_test": int(n - n_train),
        "train_frac": float(train_frac),
        "n_knots_requested": int(n_knots),
        "n_knots_used": int(len(knots)),
        "knots": [float(v) for v in knots],
        "net_load_basis": basis,
        "is_net_load_exact": bool(is_exact),
        "train_end_timestamp": pd.Timestamp(valid["timestamp"].iloc[n_train - 1]).strftime("%Y-%m-%d %H:%M"),
        "test_start_timestamp": pd.Timestamp(valid["timestamp"].iloc[n_train]).strftime("%Y-%m-%d %H:%M"),
        "linear_train": lin_train_m,
        "linear_test": lin_test_m,
        "piecewise_train": pw_train_m,
        "piecewise_test": pw_test_m,
        "train_rmse_reduction_pct": float(imp_train_rmse_pct),
        "test_rmse_reduction_pct": float(imp_te_rmse_pct),
        "piecewise_minus_linear_test_rmse": float(pw_test_m["rmse"] - lin_test_m["rmse"]),
    }
    return {
        "summary": summary,
        "binned_curve": pd.DataFrame(bin_rows),
        "curve": curve_df,
    }


def wilson_interval(k: int, n: int, z: float = Z_CRIT_975) -> tuple[float, float]:
    """二项比例 Wilson score 95% 置信区间闭式解（边界显式截断到 [0, 1]）。

    `center = (p_hat + z²/(2n)) / (1 + z²/n)`，`half = z*sqrt(p_hat(1-p_hat)/n + z²/(4n²)) / (1 + z²/n)`。
    性质：`k=0` 时下界精确为 0 而上界为 `z²/(n+z²) > 0`（0 次观测不等于真实概率为 0）；`k=n` 时上界为 1。
    """
    if n <= 0:
        raise ValueError("样本量 n 必须为正整数")
    if not (0 <= k <= n):
        raise ValueError("成功次数 k 必须满足 0 <= k <= n")
    p_hat = float(k) / float(n)
    z2 = float(z) ** 2
    denom = 1.0 + z2 / float(n)
    center = (p_hat + z2 / (2.0 * float(n))) / denom
    half = (float(z) * math.sqrt(p_hat * (1.0 - p_hat) / float(n) + z2 / (4.0 * float(n) ** 2))) / denom
    low = max(0.0, center - half)
    high = min(1.0, center + half)
    if k == 0:
        low = 0.0
    if k == n:
        high = 1.0
    return float(low), float(high)


def net_load_negative_price_bins(df: pd.DataFrame, n_bins: int = 10) -> dict[str, Any]:
    """按净负荷十分位分箱统计负电价（严格 `< 0`）频率并给出 Wilson 95% 置信区间。

    分箱边界由全样本净负荷分位数确定（纯描述统计用途，不参与预测模型训练，无预测泄漏含义）；
    区间边界采用左闭右开（首箱含最小值）等频分箱，全部有效样本数守恒：`sum(n) == 有效配对行数`。
    """
    if not (2 <= n_bins <= 50):
        raise ValueError("n_bins 必须在 [2, 50] 内")
    sdf, basis, is_exact = _sort_and_resolve_netload(df)
    sub = sdf[["_nl", "price"]].copy()
    sub["price"] = pd.to_numeric(sub["price"], errors="coerce")
    sub = sub.dropna().reset_index(drop=True)
    n_total = len(sub)
    if n_total < n_bins * 2:
        raise ValueError("有效样本数不足以支撑分箱统计")
    nl = sub["_nl"].to_numpy(dtype=float)
    p = sub["price"].to_numpy(dtype=float)
    edges = np.quantile(nl, np.linspace(0.0, 1.0, n_bins + 1))
    inner = np.unique(edges[1:-1])
    b_idx = np.searchsorted(inner, nl, side="right")
    rows: list[dict[str, Any]] = []
    for b in range(len(inner) + 1):
        mask = b_idx == b
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        k_neg = int(np.sum(p[mask] < 0.0))
        low, high = wilson_interval(k_neg, cnt)
        rows.append(
            {
                "bin": int(b + 1),
                "n": cnt,
                "n_negative": k_neg,
                "neg_share": k_neg / cnt,
                "wilson_low": low,
                "wilson_high": high,
                "mean_net_load": float(np.mean(nl[mask])),
                "min_net_load": float(np.min(nl[mask])),
                "max_net_load": float(np.max(nl[mask])),
                "mean_price": float(np.mean(p[mask])),
            }
        )
    out = pd.DataFrame(rows)
    return {
        "bins": out,
        "summary": {
            "n_bins_requested": int(n_bins),
            "n_bins_used": int(len(out)),
            "n_total_valid": int(n_total),
            "n_negative_total": int(out["n_negative"].sum()),
            "overall_neg_share": float(out["n_negative"].sum() / n_total),
            "sum_bin_counts": int(out["n"].sum()),
            "net_load_basis": basis,
            "is_net_load_exact": bool(is_exact),
        },
    }


def causal_rolling_price_anomaly(
    df: pd.DataFrame, window_days: float = 14.0, z_thresh: float = 3.5
) -> dict[str, Any]:
    """严格非前瞻的因果滚动 z-score 异常检测，并与全样本静态阈值对比。

    时点 t 的均值与标准差仅由 `s.shift(1).rolling(window)` 计算——即严格使用 `[t - window, t - 1]` 的历史价格，
    当前时点价格本身绝不进入基线。历史有效点不足 `max(6, window//2)` 的预热期 `z` 记为 NaN、标记恒为 False（不伪造得分）。
    静态基准使用全样本均值与标准差（含有未来信息，仅作非前瞻对照基准展示）。
    """
    if window_days <= 0 or z_thresh <= 0:
        raise ValueError("window_days 与 z_thresh 必须为正数")
    sdf = df.copy()
    if "timestamp" not in sdf.columns or "price" not in sdf.columns:
        raise ValueError("输入数据必须包含 timestamp 与 price 列")
    sdf["timestamp"] = pd.to_datetime(sdf["timestamp"])
    sdf = sdf.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    s = pd.to_numeric(sdf["price"], errors="coerce")
    interval_h = resolve_interval_hours(sdf)
    window = max(12, int(round(window_days * 24.0 / interval_h)))
    min_p = max(6, window // 2)

    past = s.shift(1)
    mu = past.rolling(window, min_periods=min_p).mean()
    sd = past.rolling(window, min_periods=min_p).std(ddof=1)
    z_vals = (s.to_numpy() - mu.to_numpy()) / np.where(sd.to_numpy() > 1e-9, sd.to_numpy(), np.nan)
    z_vals = np.where(sd.to_numpy() <= 1e-9, 0.0, z_vals)
    # 预热期 mu 为 NaN 的位置保持 NaN
    z_vals = np.where(np.isnan(mu.to_numpy()), np.nan, z_vals)
    c_flag = np.nan_to_num(np.abs(z_vals) >= z_thresh, nan=False).astype(bool)
    c_high = np.nan_to_num(z_vals >= z_thresh, nan=False).astype(bool)
    c_low = np.nan_to_num(z_vals <= -z_thresh, nan=False).astype(bool)

    mu_g = float(s.mean())
    sd_g = float(s.std(ddof=1))
    g_z = (s.to_numpy() - mu_g) / sd_g if sd_g > 1e-12 else np.zeros(len(s))
    g_flag = np.abs(g_z) >= z_thresh

    both = c_flag & g_flag
    union_n = int(np.sum(c_flag | g_flag))
    table = pd.DataFrame(
        {
            "timestamp": sdf["timestamp"],
            "price": s,
            "causal_mean": mu,
            "causal_std": sd,
            "causal_upper_band": mu + z_thresh * sd,
            "causal_lower_band": mu - z_thresh * sd,
            "causal_z": z_vals,
            "causal_flag": c_flag,
            "causal_upper_flag": c_high,
            "causal_lower_flag": c_low,
            "global_z": g_z,
            "global_flag": g_flag,
        }
    )
    n_c = int(np.sum(c_flag))
    n_g = int(np.sum(g_flag))
    summary = {
        "n_obs": int(len(s)),
        "window_steps": int(window),
        "window_days": float(window_days),
        "z_thresh": float(z_thresh),
        "n_warmup_points": int(np.sum(np.isnan(z_vals))),
        "n_causal_flag": n_c,
        "n_causal_upper_flag": int(np.sum(c_high)),
        "n_causal_lower_flag": int(np.sum(c_low)),
        "n_global_flag": n_g,
        "n_both_flag": int(np.sum(both)),
        "n_only_causal": int(n_c - np.sum(both)),
        "n_only_global": int(n_g - np.sum(both)),
        "jaccard": (float(np.sum(both) / union_n) if union_n > 0 else 0.0),
        "global_mean": mu_g,
        "global_std": sd_g,
        "global_upper": mu_g + z_thresh * sd_g,
        "global_lower": mu_g - z_thresh * sd_g,
    }
    return {"table": table, "summary": summary}


def _day_storage_profit(
    p_slots: np.ndarray, chg_idx: np.ndarray, dis_idx: np.ndarray, cfg: StorageBacktestConfig, step_h: float
) -> tuple[float, float, float, float, float]:
    """按统一物理口径计算单日储能收益。

    返回 `(gross_yuan, net_yuan, mean_chg_price, mean_dis_price, deg_cost_yuan)`。
    其中充电购电量 `m * power_mw * step_h`，放电售出电量 `m * power_mw * step_h * eta_rt`（效率只乘一次）。
    """
    m = len(chg_idx)
    if m == 0 or len(dis_idx) != m:
        raise ValueError("充、放电时段数必须相等且非空")
    if len(set(int(i) for i in chg_idx) & set(int(i) for i in dis_idx)) > 0:
        raise ValueError("同一时段不能既充电又放电")
    e_in_slot = cfg.power_mw * step_h
    e_out_slot = e_in_slot * cfg.round_trip_efficiency
    sum_p_chg = float(np.sum(p_slots[chg_idx]))
    sum_p_dis = float(np.sum(p_slots[dis_idx]))
    mean_chg = sum_p_chg / m
    mean_dis = sum_p_dis / m
    gross = e_out_slot * sum_p_dis - e_in_slot * sum_p_chg
    deg_cost = float(cfg.deg_cost_yuan_per_mwh_discharge) * (m * e_out_slot)
    return float(gross), float(gross - deg_cost), float(mean_chg), float(mean_dis), float(deg_cost)


def causal_storage_backtest(df: pd.DataFrame, cfg: StorageBacktestConfig | None = None) -> dict[str, Any]:
    """因果储能峰谷套利回测：仅用过去最近 `lookback_days` 个完整交易日同时段均价排程。

    与当日事后完美前瞻（Oracle）对照：
    - Oracle 在当日实现电价上取价格最低的 `m` 个时段充电、价格最高的 `m` 个时段放电（因 `2m <= S` 二者必然不相交）。
      由交换论证：对任意权重 `e_in, e_out > 0` 的线性目标 `e_out Σ_D p - e_in Σ_C p`，若 D 中某价格高于未入 D 的某价格，
      将该时段换入 D（若原为空置则直接增益 `e_out*Δp`；若与 C 中价格更低者互换则增益 `(e_out+e_in)*Δp`）严格改善目标。
      因此“前 m 高放、后 m 低充”是当日全局精确最优解，从而对**每一天**（含负电价、含亏损日）都有 `π_因果(d) <= π_Oracle(d)`。
    - 两个策略调用完全相同的 `_day_storage_profit` 函数（退化成本按放电量计且两者放电量相同，故退化成本差额逐日精确为 0，
      退化成本只会同比例压低净收益、绝不改变 Oracle 上界性质）。
    - 历史交易日不足 `min_history_days` 的前若干完整日记为 warmup 跳过日（不持仓、收益记 0 但不计入交易天数均值），满足严格天数守恒。
    """
    if cfg is None:
        cfg = StorageBacktestConfig()
    if cfg.power_mw <= 0 or cfg.duration_hours <= 0:
        raise ValueError("储能功率与时长必须为正数")
    if not (0.3 < cfg.round_trip_efficiency <= 1.0):
        raise ValueError("往返效率必须在 (0.3, 1.0] 内")
    if cfg.lookback_days < 1 or cfg.min_history_days < 1 or cfg.min_history_days > cfg.lookback_days:
        raise ValueError("须满足 1 <= min_history_days <= lookback_days")
    if cfg.deg_cost_yuan_per_mwh_discharge < 0:
        raise ValueError("放电退化成本单价不能为负")

    sdf = df[["timestamp", "price"]].copy()
    sdf["timestamp"] = pd.to_datetime(sdf["timestamp"])
    sdf = sdf.dropna(subset=["timestamp"]).sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    sdf["price"] = pd.to_numeric(sdf["price"], errors="coerce")
    step_h = resolve_interval_hours(sdf)
    steps_per_day = int(round(24.0 / step_h))
    m = max(1, int(round(cfg.duration_hours / step_h)))
    if steps_per_day < 4 or 2 * m > steps_per_day:
        raise ValueError(f"日内时段数 {steps_per_day} 不足以安排各 {m} 个互不重叠的充/放电时段")

    slot_sec = int(round(step_h * 3600))
    ts_s = sdf["timestamp"]
    day_key = ts_s.dt.strftime("%Y-%m-%d")
    sec_of_day = (ts_s.dt.hour * 3600 + ts_s.dt.minute * 60 + ts_s.dt.second).to_numpy()
    slot_arr = sec_of_day // slot_sec

    day_prices: dict[str, np.ndarray] = {}
    n_calendar_days = int(day_key.nunique())
    n_incomplete = 0
    for dk, grp_idx in pd.Series(np.arange(len(sdf))).groupby(day_key.to_numpy()):
        indices = np.asarray(grp_idx, dtype=int)
        slots_d = slot_arr[indices]
        prices_d = sdf["price"].to_numpy(dtype=float)[indices]
        # 完整交易日定义：每个时段 0..S-1 恰好出现一次且价格非缺失
        if len(indices) == steps_per_day and len(np.unique(slots_d)) == steps_per_day:
            ordered = np.empty(steps_per_day, dtype=float)
            ordered[slots_d] = prices_d
            if np.all(np.isfinite(ordered)):
                day_prices[str(dk)] = ordered
                continue
        n_incomplete += 1

    complete_dates = sorted(day_prices.keys())
    n_complete = len(complete_dates)
    rows: list[dict[str, Any]] = []
    skipped_warmup_dates: list[str] = []
    for pos, dk in enumerate(complete_dates):
        hist_dates = complete_dates[max(0, pos - int(cfg.lookback_days)) : pos]  # 严格 < 当前日！
        if len(hist_dates) < cfg.min_history_days:
            skipped_warmup_dates.append(dk)
            continue
        hist_mat = np.vstack([day_prices[hd] for hd in hist_dates])
        mu_slot = np.mean(hist_mat, axis=0)
        order_asc = np.argsort(mu_slot, kind="stable")
        chg_idx = order_asc[:m]
        dis_idx = order_asc[steps_per_day - m :]

        p_today = day_prices[dk]
        o_order = np.argsort(p_today, kind="stable")
        o_chg = o_order[:m]
        o_dis = o_order[steps_per_day - m :]

        g_c, n_c, mc_c, md_c, deg_c = _day_storage_profit(p_today, chg_idx, dis_idx, cfg, step_h)
        g_o, n_o, mc_o, md_o, deg_o = _day_storage_profit(p_today, o_chg, o_dis, cfg, step_h)
        rows.append(
            {
                "date": dk,
                "n_history_days_used": int(len(hist_dates)),
                "causal_charge_mean_price": mc_c,
                "causal_discharge_mean_price": md_c,
                "causal_gross_yuan": g_c,
                "deg_cost_yuan": deg_c,
                "causal_net_yuan": n_c,
                "oracle_charge_mean_price": mc_o,
                "oracle_discharge_mean_price": md_o,
                "oracle_gross_yuan": g_o,
                "oracle_net_yuan": n_o,
                "daily_profit_gap_yuan": float(n_o - n_c),
                "causal_gross_positive": bool(mc_c > 0 and (md_c * cfg.round_trip_efficiency) > mc_c),
                "oracle_gross_positive": bool(md_o * cfg.round_trip_efficiency > mc_o),
            }
        )

    daily = pd.DataFrame(rows)
    if len(daily) > 0:
        daily["cum_causal_net_yuan"] = daily["causal_net_yuan"].cumsum()
        daily["cum_oracle_net_yuan"] = daily["oracle_net_yuan"].cumsum()
        daily["month"] = daily["date"].str.slice(0, 7)
        monthly = (
            daily.groupby("month", as_index=False)
            .agg(
                causal_net_yuan=("causal_net_yuan", "sum"),
                oracle_net_yuan=("oracle_net_yuan", "sum"),
                traded_days=("date", "count"),
            )
            .sort_values("month")
            .reset_index(drop=True)
        )
        c_tot_net = float(daily["causal_net_yuan"].sum())
        o_tot_net = float(daily["oracle_net_yuan"].sum())
        c_tot_gross = float(daily["causal_gross_yuan"].sum())
        o_tot_gross = float(daily["oracle_gross_yuan"].sum())
        n_traded = int(len(daily))
        cap_net = (100.0 * c_tot_net / o_tot_net) if o_tot_net > 1e-9 else None
        cap_gross = (100.0 * c_tot_gross / o_tot_gross) if o_tot_gross > 1e-9 else None
        max_daily_violation = float(
            np.max(daily["causal_net_yuan"].to_numpy() - daily["oracle_net_yuan"].to_numpy())
        )
        summary: dict[str, Any] = {
            "n_calendar_days": n_calendar_days,
            "n_complete_days": int(n_complete),
            "n_incomplete_days_excluded": int(n_incomplete),
            "n_warmup_skipped_days": int(len(skipped_warmup_dates)),
            "n_traded_days": n_traded,
            "power_mw": float(cfg.power_mw),
            "duration_hours": float(cfg.duration_hours),
            "round_trip_efficiency": float(cfg.round_trip_efficiency),
            "slots_per_direction": int(m),
            "lookback_days": int(cfg.lookback_days),
            "deg_cost_yuan_per_mwh_discharge": float(cfg.deg_cost_yuan_per_mwh_discharge),
            "causal_total_gross_yuan": c_tot_gross,
            "causal_total_net_yuan": c_tot_net,
            "oracle_total_gross_yuan": o_tot_gross,
            "oracle_total_net_yuan": o_tot_net,
            "causal_avg_daily_net_yuan": float(daily["causal_net_yuan"].mean()),
            "oracle_avg_daily_net_yuan": float(daily["oracle_net_yuan"].mean()),
            "capture_ratio_net_pct": cap_net,
            "capture_ratio_gross_pct": cap_gross,
            "vopi_backtest_yuan": float(o_tot_net - c_tot_net),
            "max_daily_causal_minus_oracle_yuan": max_daily_violation,
            "causal_profitable_day_share_pct": float(100.0 * np.mean(daily["causal_gross_positive"])),
            "causal_net_positive_day_share_pct": float(100.0 * np.mean(daily["causal_net_yuan"] > 0.0)),
            "avg_causal_charge_price": float(daily["causal_charge_mean_price"].mean()),
            "avg_causal_discharge_price": float(daily["causal_discharge_mean_price"].mean()),
            "avg_oracle_charge_price": float(daily["oracle_charge_mean_price"].mean()),
            "avg_oracle_discharge_price": float(daily["oracle_discharge_mean_price"].mean()),
            "monthly": monthly.to_dict(orient="records"),
        }
    else:
        monthly = pd.DataFrame(columns=["month", "causal_net_yuan", "oracle_net_yuan", "traded_days"])
        summary = {
            "n_calendar_days": n_calendar_days,
            "n_complete_days": int(n_complete),
            "n_incomplete_days_excluded": int(n_incomplete),
            "n_warmup_skipped_days": int(len(skipped_warmup_dates)),
            "n_traded_days": 0,
            "power_mw": float(cfg.power_mw),
            "duration_hours": float(cfg.duration_hours),
            "round_trip_efficiency": float(cfg.round_trip_efficiency),
            "slots_per_direction": int(m),
            "lookback_days": int(cfg.lookback_days),
            "deg_cost_yuan_per_mwh_discharge": float(cfg.deg_cost_yuan_per_mwh_discharge),
            "causal_total_net_yuan": 0.0,
            "oracle_total_net_yuan": 0.0,
            "capture_ratio_net_pct": None,
            "vopi_backtest_yuan": 0.0,
            "max_daily_causal_minus_oracle_yuan": 0.0,
            "monthly": [],
        }
    return {
        "daily": daily,
        "monthly": monthly,
        "skipped_warmup_dates": skipped_warmup_dates,
        "summary": summary,
    }


def causal_vs_oracle_vopi_by_uncertainty_proxy(
    df: pd.DataFrame, cfg: StorageBacktestConfig | None = None
) -> dict[str, Any]:
    """量化“负荷/价格可预测性变化”下因果储能收益与完美信息价值 VoPI 的关系。

    提供两个可解释的横截面对照：
    - 全部交易日的原始因果策略 vs 当日 Oracle；
    - 历史窗口缩短（仅看最近 1 个完整交易日，即“昨日复用今日”基线）的因果策略表现，
      用于说明简单外推基线与多日均值基线的差异（全部仍严格因果，不偷看未来）。
    """
    base_cfg = cfg or StorageBacktestConfig()
    full = causal_storage_backtest(df, base_cfg)
    short_cfg = StorageBacktestConfig(
        power_mw=base_cfg.power_mw,
        duration_hours=base_cfg.duration_hours,
        round_trip_efficiency=base_cfg.round_trip_efficiency,
        lookback_days=1,
        min_history_days=1,
        deg_cost_yuan_per_mwh_discharge=base_cfg.deg_cost_yuan_per_mwh_discharge,
    )
    short = causal_storage_backtest(df, short_cfg)
    return {
        "lookback_full_summary": full["summary"],
        "lookback_1_summary": short["summary"],
    }


def build_econometrics_excel_bytes(
    hac_features: pd.DataFrame,
    merit_bins: pd.DataFrame,
    neg_price_bins: pd.DataFrame,
    storage_daily: pd.DataFrame,
    summary_rows: pd.DataFrame,
) -> bytes:
    """在内存中生成包含 5 个工作表的深化分析 Excel（BytesIO，不在磁盘落任何数据文件）。"""
    from io import BytesIO

    from openpyxl import Workbook
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    sheets = [
        ("深化汇总指标", summary_rows),
        ("HAC回归系数", hac_features),
        ("供给曲线分箱", merit_bins),
        ("负电价Wilson区间", neg_price_bins),
        ("因果储能逐日回测", storage_daily.head(400)),
    ]
    for s_idx, (name, frame) in enumerate(sheets):
        ws = wb.active if s_idx == 0 else wb.create_sheet()
        ws.title = name
        cols = [str(c) for c in frame.columns]
        ws.append(cols)
        for row in frame.itertuples(index=False, name=None):
            clean_row: list[Any] = []
            for v in row:
                if isinstance(v, (np.integer,)):
                    clean_row.append(int(v))
                elif isinstance(v, (np.floating, float)):
                    fv = float(v)
                    clean_row.append(fv if math.isfinite(fv) else None)
                elif isinstance(v, (np.bool_, bool)):
                    clean_row.append(bool(v))
                elif pd.isna(v):
                    clean_row.append(None)
                else:
                    clean_row.append(str(v))
            ws.append(clean_row)
        for c_i in range(1, len(cols) + 1):
            ws.column_dimensions[get_column_letter(c_i)].width = 20
    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()


def build_econometrics_markdown_report(
    hac_res: dict[str, Any],
    size_mc: dict[str, Any],
    merit_res: dict[str, Any],
    neg_res: dict[str, Any],
    storage_res: dict[str, Any],
    data_label: str,
    mad_res: dict[str, Any] | None = None,
) -> str:
    """用纯 Python 字符串生成深化分析报告（不依赖第三方 tabulate 库）。"""
    hs = hac_res["summary"]
    ms = merit_res["summary"]
    ss = storage_res["summary"]
    lines = [
        "# 电力市场计量经济学与因果回测深化报告",
        "",
        f"- 数据来源标识：{data_label}",
        f"- 有效样本：{hs['n_obs']:,} 点，Newey–West Bartlett 滞后阶数 L={hs['max_lag']}，残差 AR(1) 自相关系数={hs['resid_ar1_corr']:.4f}，Durbin–Watson={hs['durbin_watson']:.4f}",
        f"- 5% 显著性判定（正态临界值 1.959964）：经典 OLS 显著系数 {hs['n_sig95_classical']}/{hs['k_params']} 个，HAC 显著系数 {hs['n_sig95_hac']}/{hs['k_params']} 个",
        f"- 自相关零斜率 Monte Carlo（{size_mc['n_rep']} 次，AR(1) ρ={size_mc['ar1_rho']:.2f}）：朴素 OLS 平均伪阳性拒绝率 {size_mc['ols_mean_rejection_rate'] * 100:.2f}%（名义 5%），HAC 平均拒绝率 {size_mc['hac_mean_rejection_rate'] * 100:.2f}%",
        f"- 分段 merit-order（折点 {ms['n_knots_used']} 个，训练 {ms['n_train']} / 测试 {ms['n_test']}）：样本外 RMSE 线性 {ms['linear_test']['rmse']:.2f} → 分段 {ms['piecewise_test']['rmse']:.2f} 元/MWh（相对变化 {ms['test_rmse_reduction_pct']:+.2f}%）",
        f"- 净负荷分箱负电价：共观测 {neg_res['summary']['n_negative_total']} 个负电价时段，总体占比 {neg_res['summary']['overall_neg_share'] * 100:.2f}%，各分箱均附 Wilson 95% 区间（注意 0 观测区间的 Wilson 上界仍大于 0）",
        f"- 因果储能回测（{ss['power_mw']:.2f} MW / {ss['duration_hours']:.2f} h / η={ss['round_trip_efficiency']:.2f}，回看 {ss['lookback_days']} 天）：交易 {ss['n_traded_days']} 天，因果净收益 {ss['causal_total_net_yuan']:,.2f} 元，当日事后 Oracle {ss['oracle_total_net_yuan']:,.2f} 元，净收益捕获率 {ss.get('capture_ratio_net_pct') if ss.get('capture_ratio_net_pct') is not None else float('nan'):.2f}%，回测口径完美信息价值 VoPI={ss['vopi_backtest_yuan']:,.2f} 元",
        "",
        "## HAC 回归系数明细",
        "",
        "| 变量 | 系数 | 经典SE | 经典t | HAC SE | HAC t | SE放大倍数 | HAC 95%CI |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    ft = hac_res["feature_table"]
    for r in ft.itertuples(index=False):
        lines.append(
            f"| {r.feature} | {r.coef:.4f} | {r.se_classical_ols:.4f} | {r.t_classical_ols:.2f} | "
            f"{r.se_hac:.4f} | {r.t_hac:.2f} | {r.se_inflation_ratio:.2f} | [{r.hac_ci95_low:.2f}, {r.hac_ci95_high:.2f}] |"
        )
    lines += [
        "",
        "> 边界声明：HAC 修正的是序列相关/异方差下的标准误，不能把统计关联升级为因果效应；",
        "> 储能回测中的 Oracle 是事后完美前瞻的理论上界而非可执行策略，退化成本为演示参数。",
        "",
    ]
    if mad_res is not None:
        mr = mad_res["summary"]
        lines += [
            "## 滚动 MAD 稳健尺度与物理地板硬规则对照",
            "",
            f"- 尺度定义：1.4826 × 历史 14 天滚动 MAD，阈值 ±{mr['z_mad_thresh']:.2f}，预热期 {mr['n_warmup_points']} 点 NaN",
            f"- 全年检出：滚动 z {mr['n_old_causal_flag']} 点 → MAD {mr['n_mad_flag']} 点（硬触底规则命中 {mr['n_floor_touch']} 点）",
            f"- 10 月负电价识别：滚动 z {mr['oct_negative_captured_by_old_z']}/{mr['oct_negative_price_total']}，MAD {mr['oct_negative_captured_by_mad']}/{mr['oct_negative_price_total']}，全局静态 {mr['oct_negative_captured_by_global']}/{mr['oct_negative_price_total']}",
            "",
        ]
    return "\n".join(lines)


def _mad_of_nonnan(values: np.ndarray, min_count: int) -> float:
    """剔除窗口内 NaN 后计算中位数绝对偏差（MAD）；有效点少于 min_count 返回 NaN。"""
    clean = values[~np.isnan(values)]
    if clean.size < min_count or clean.size == 0:
        return float("nan")
    center = float(np.median(clean))
    return float(np.median(np.abs(clean - center)))


def causal_mad_and_floor_diagnostic(
    df: pd.DataFrame,
    window_days: float = 14.0,
    z_mad_thresh: float = 3.5,
    floor_price: float | None = None,
    cap_price: float | None = None,
) -> dict[str, Any]:
    """滚动 MAD 稳健尺度 z 分数与物理地板/顶板硬触及规则联合诊断（严格非前瞻）。

    针对经典滚动 z 在高方差时段 σ 膨胀导致 `μ - 3.5σ` 跌破价格地板、负电价尾部失明的问题：
    - 中心用历史窗口中位数 `median(s.shift(1))`，尺度用 `1.4826 * MAD`（正态一致性因子 1.4826）；
    - 窗口内有效非 NaN 点少于 `min_periods = max(6, window//2)` 时为预热期，`mad_z` 为 NaN、标记 False；
    - 显式物理触及规则：`price <= floor_price + 1e-9` 或 `price >= cap_price - 1e-9` 独立成立即标记；
    - 同时回算同口径滚动均值/标准差 z 与全局静态 z 标记，输出当月负电价识别数与总体检出规模对照。
    """
    if window_days <= 0 or z_mad_thresh <= 0:
        raise ValueError("window_days 与 z_mad_thresh 必须为正数")
    sdf = df.copy()
    if "timestamp" not in sdf.columns or "price" not in sdf.columns:
        raise ValueError("输入数据必须包含 timestamp 与 price 列")
    sdf["timestamp"] = pd.to_datetime(sdf["timestamp"])
    sdf = sdf.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    s = pd.to_numeric(sdf["price"], errors="coerce")

    from power_market.config import MarketConfig

    mcfg = MarketConfig()
    fp = float(mcfg.floor_price if floor_price is None else floor_price)
    cp = float(mcfg.cap_price if cap_price is None else cap_price)
    if fp >= cp:
        raise ValueError("floor_price 必须严格小于 cap_price")

    interval_h = resolve_interval_hours(sdf)
    window = max(12, int(round(window_days * 24.0 / interval_h)))
    min_p = max(6, window // 2)
    past = s.shift(1)
    med = past.rolling(window, min_periods=min_p).median()
    mad_raw = past.rolling(window, min_periods=min_p).apply(lambda arr: _mad_of_nonnan(arr, min_p), raw=True)
    sd_past = past.rolling(window, min_periods=min_p).std(ddof=1)
    # 与 power_market.anomaly.py 仓库既有约定一致：常数平台期 MAD=0 时回退普通样本标准差，并记录回退标记
    fallback_mask = (~med.isna()) & (mad_raw <= 1e-12)
    scale = (1.4826 * mad_raw).where(~fallback_mask, sd_past)

    med_np = med.to_numpy(dtype=float)
    s_np = s.to_numpy(dtype=float)
    sc_np = scale.to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        z_raw = np.where(sc_np > 1e-12, (s_np - med_np) / np.where(sc_np > 1e-12, sc_np, 1.0), 0.0)
    z_mad = np.where(np.isnan(med_np) | np.isnan(sc_np), np.nan, z_raw)
    mad_flag = (~np.isnan(z_mad)) & (np.abs(z_mad) >= z_mad_thresh)
    mad_upper = (~np.isnan(z_mad)) & (z_mad >= z_mad_thresh)
    mad_lower = (~np.isnan(z_mad)) & (z_mad <= -z_mad_thresh)
    floor_flag = np.where(np.isnan(s_np), False, s_np <= fp + 1e-9)
    cap_flag = np.where(np.isnan(s_np), False, s_np >= cp - 1e-9)
    comb_flag = mad_flag | floor_flag | cap_flag

    base = causal_rolling_price_anomaly(sdf, window_days=window_days, z_thresh=z_mad_thresh)["table"]
    table = pd.DataFrame(
        {
            "timestamp": sdf["timestamp"],
            "price": s,
            "mad_center": med,
            "mad_scale": scale,
            "mad_z": z_mad,
            "mad_scale_fallback_flag": fallback_mask.to_numpy(dtype=bool),
            "mad_flag": mad_flag,
            "floor_touch_flag": floor_flag,
            "cap_touch_flag": cap_flag,
            "combined_flag": comb_flag,
            "causal_z_flag": base["causal_flag"].to_numpy(dtype=bool),
            "global_flag": base["global_flag"].to_numpy(dtype=bool),
        }
    )
    month_arr = sdf["timestamp"].dt.month.to_numpy()
    is_oct = month_arr == 10
    neg_all = ~np.isnan(s_np) & (s_np < 0)
    oct_neg = is_oct & neg_all
    both_mg = comb_flag & table["global_flag"].to_numpy(dtype=bool)
    union_mg = comb_flag | table["global_flag"].to_numpy(dtype=bool)

    summary = {
        "n_obs": int(len(s)),
        "window_steps": int(window),
        "window_days": float(window_days),
        "z_mad_thresh": float(z_mad_thresh),
        "min_periods": int(min_p),
        "gaussian_consistency_factor": 1.4826,
        "n_warmup_points": int(np.isnan(z_mad).sum()),
        "n_scale_fallback_points": int(fallback_mask.sum()),
        "n_mad_flag": int(mad_flag.sum()),
        "n_mad_upper_flag": int(mad_upper.sum()),
        "n_mad_lower_flag": int(mad_lower.sum()),
        "n_old_causal_flag": int(table["causal_z_flag"].sum()),
        "n_global_flag": int(table["global_flag"].sum()),
        "floor_price": fp,
        "cap_price": cp,
        "n_floor_touch": int(floor_flag.sum()),
        "n_cap_touch": int(cap_flag.sum()),
        "n_combined_flag": int(comb_flag.sum()),
        "jaccard_combined_vs_global": (float(both_mg.sum() / union_mg.sum()) if union_mg.sum() > 0 else 0.0),
        "n_negative_price_total": int(neg_all.sum()),
        "n_negative_captured_by_mad": int((mad_flag & neg_all).sum()),
        "n_negative_captured_by_combined": int((comb_flag & neg_all).sum()),
        "n_negative_captured_by_old_z": int((table["causal_z_flag"].to_numpy(dtype=bool) & neg_all).sum()),
        "n_negative_captured_by_global": int((table["global_flag"].to_numpy(dtype=bool) & neg_all).sum()),
        "has_october": bool(is_oct.any()),
        "oct_negative_price_total": int(oct_neg.sum()),
        "oct_negative_captured_by_mad": int((mad_flag & oct_neg).sum()),
        "oct_negative_captured_by_floor_rule": int((floor_flag & oct_neg).sum()),
        "oct_negative_captured_by_combined": int((comb_flag & oct_neg).sum()),
        "oct_negative_captured_by_old_z": int((table["causal_z_flag"].to_numpy(dtype=bool) & oct_neg).sum()),
        "oct_negative_captured_by_global": int((table["global_flag"].to_numpy(dtype=bool) & oct_neg).sum()),
    }
    return {"table": table, "summary": summary}
