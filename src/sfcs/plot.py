"""出图。

风格固定，方便多批次之间直接对比：
左右两栏（左 ACF、右 CCF），半透明实心散点 + 模型拟合光滑线，
纵轴 G(τ)-1，横轴 Lag (s) 对数，图例标 G0 / τ / R²。
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "axes.linewidth": 0.9,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.grid": False,
    "figure.facecolor": "white",
})


def _panel(ax, tau, g, fit=None, label="ACF", smooth_n=400):
    ax.scatter(tau, g, s=18, alpha=0.5, edgecolors="none", color="#2A6F97", zorder=2)
    if fit is not None:
        t = np.geomspace(tau[tau > 0].min(), tau.max(), smooth_n)
        fn = fit.get("func")
        params = fit.get("params", {})
        names = fit.get("pnames", list(params))
        if fn is not None:
            y = fn(t, *[params[n] for n in names])
            ax.plot(t, y, lw=1.8, color="#B5446E", zorder=3, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("Lag (s)", fontsize=11)
    ax.set_ylabel(r"$G(\tau)-1$", fontsize=11)
    ax.tick_params(labelsize=9)


def plot_acf_ccf(
    tau_acf, g_acf, tau_ccf, g_ccf,
    fit_acf=None, fit_ccf=None,
    title: str = "",
    out_path: str = "acf_ccf.png",
    dpi: int = 300,
):
    """双栏图：左 ACF，右 CCF。"""
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), dpi=dpi)
    _panel(axes[0], np.asarray(tau_acf), np.asarray(g_acf), fit_acf, "ACF")
    _panel(axes[1], np.asarray(tau_ccf), np.asarray(g_ccf), fit_ccf, "CCF")

    for ax, name in zip(axes, ("ACF", "CCF")):
        ax.set_title(name, fontsize=11)

    if fit_acf:
        p = fit_acf["params"]
        axes[0].legend(
            [f"G0 = {p.get('g0', float('nan')):.3g}\n"
             f"tau = {_fmt_tau(p)}\n"
             f"R2 = {fit_acf['r2']:.3f}"],
            loc="upper right", fontsize=8.5, frameon=False,
        )
    if fit_ccf:
        p = fit_ccf["params"]
        axes[1].legend(
            [f"G0 = {p.get('g0', float('nan')):.3g}\n"
             f"tau = {_fmt_tau(p)}\n"
             f"R2 = {fit_ccf['r2']:.3f}"],
            loc="upper right", fontsize=8.5, frameon=False,
        )

    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _fmt_tau(p: dict) -> str:
    for key in ("tau", "td"):
        if key in p:
            v = p[key]
            return f"{v * 1e3:.2f} ms"
    if "td1" in p:
        return f"{p['td1'] * 1e3:.2f} / {p['td2'] * 1e3:.2f} ms"
    return "n/a"

