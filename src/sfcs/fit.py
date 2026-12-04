"""模型拟合与模型选择。

只报 R² 是不够的：高阶模型几乎总能把 R² 抬高一点，却把参数变成不可解释的。
所以这里同时给 AIC / BIC，并默认用信息准则挑模型。
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit
import warnings

from . import models


def _r2(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot <= 0:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def fit(tau: np.ndarray, g: np.ndarray, model: str = "g2d") -> dict:
    """单模型拟合，返回参数字典 + 拟合优度 + 信息准则。"""
    if model not in models.MODELS:
        raise KeyError(f"unknown model {model!r}; available: {list(models.MODELS)}")
    tau = np.asarray(tau, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    ok = np.isfinite(tau) & np.isfinite(g) & (tau > 0)
    tau, g = tau[ok], g[ok]
    if tau.size < 5:
        return {"model": model, "ok": False, "reason": "too few points"}

    fn = models.MODELS[model]["func"]
    pnames = models.MODELS[model]["pnames"]
    p0 = models.default_p0(model, tau, g)
    lo, hi = models.default_bounds(model, tau)
    p0 = [min(max(v, lo[i] + 1e-12), hi[i] - 1e-12) for i, v in enumerate(p0)]

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            popt, pcov = curve_fit(fn, tau, g, p0=p0, bounds=(lo, hi), maxfev=40000)
    except Exception as exc:  # noqa: BLE001
        return {"model": model, "ok": False, "reason": repr(exc)}

    yhat = fn(tau, *popt)
    rss = float(np.sum((g - yhat) ** 2))
    n, k = tau.size, len(pnames)
    perr = np.sqrt(np.clip(np.diag(pcov), 0, None)) if pcov is not None else np.full(k, np.nan)

    return {
        "model": model,
        "ok": True,
        "params": dict(zip(pnames, map(float, popt))),
        "stderr": dict(zip(pnames, map(float, perr))),
        "r2": _r2(g, yhat),
        "rss": rss,
        "n": int(n),
        "k": int(k),
        "aic": float(n * np.log(rss / n) + 2 * k) if rss > 0 else float("-inf"),
        "bic": float(n * np.log(rss / n) + k * np.log(n)) if rss > 0 else float("-inf"),
        "yhat": yhat,
    }


def compare_models(
    tau: np.ndarray,
    g: np.ndarray,
    candidates: tuple[str, ...] = ("exp", "g2d", "g2d_double"),
    criterion: str = "bic",
) -> dict:
    """多模型对比，按信息准则选优。

    Returns
    -------
    dict
        {'best': 最优结果, 'all': [全部结果], 'criterion': 准则名}
    """
    results = [fit(tau, g, m) for m in candidates]
    good = [r for r in results if r.get("ok")]
    if not good:
        return {"best": None, "all": results, "criterion": criterion}
    best = min(good, key=lambda r: r[criterion])
    return {"best": best, "all": results, "criterion": criterion}
