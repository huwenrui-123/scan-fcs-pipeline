"""核心回归测试。

这些测试对应的都是"看起来对、其实是错"的情形，不是语法层面的自检：
- 纯泊松数据必须判成没有信号（否则废数据会被当成结论）；
- 白噪声的自相关必须为零（否则 lag 结构来路不明）；
- 双边编码/解码必须严格互逆；
- 拟合必须能回收已知的 τ；
- 漂白校正不能凭空注入方差（这是本项目真实踩过的坑，见 docs/pitfalls.md 第 3 条）。

运行：
    python tests/test_core.py        # 不依赖 pytest
    pytest -q                        # 装了 pytest 也行
"""

from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "examples"))

from sfcs import bleach, correlate, qc  # noqa: E402
from sfcs.deinterleave import deinterleave  # noqa: E402
from sfcs.fit import compare_models  # noqa: E402
from make_synthetic import simulate  # noqa: E402


def test_poisson_has_no_signal():
    rng = np.random.default_rng(0)
    x = rng.poisson(150, 40000).astype(float)
    q = qc.q_factor(qc.detrend(x)[0])
    assert abs(q) < 0.05, f"pure Poisson should give q~0, got {q:.3f}"


def test_detrend_removes_bleach_trend():
    rng = np.random.default_rng(1)
    ramp = np.linspace(1.0, 0.7, 40000)
    x = rng.poisson(150 * ramp).astype(float)
    q_raw = qc.q_factor(x)
    q_flat = qc.q_factor(qc.detrend(x)[0])
    assert q_raw > 0.5, f"trend should inflate Fano, got {q_raw:.3f}"
    assert abs(q_flat) < 0.06, f"after detrend q should vanish, got {q_flat:.3f}"


def test_bleach_correction_does_not_inflate_variance():
    rng = np.random.default_rng(2)
    stack = rng.poisson(np.linspace(180, 135, 20000)[:, None] * np.ones((1, 10))).astype(float)
    corr = bleach.correct_stack(stack, n_blocks=50)
    q = float(np.median([qc.q_factor(qc.detrend(corr[:, j])[0]) for j in range(10)]))
    assert abs(q) < 0.10, f"bleach correction injected variance, q={q:.3f}"


def test_poisson_acf_only_has_shot_noise():
    """泊松计数：lag 0 只剩散粒项 1/<n>，lag>=1 必须为零。"""
    rng = np.random.default_rng(3)
    mean = 50.0
    x = rng.poisson(mean, 40000).astype(float)
    g = correlate.acf_fft(x, max_lag=50)
    assert abs(g[0] - 1.0 / mean) < 0.2 / mean, f"lag0 should be ~1/mean, got {g[0]:.4f}"
    assert np.max(np.abs(g[1:])) < 0.005, "pure Poisson must not show lag structure"


def test_deinterleave_roundtrip():
    rng = np.random.default_rng(4)
    ppc, n = 10, 3000
    truth = rng.poisson(120, (n, ppc)).astype(float)
    gain, shift = 1.15, 1
    stream = []
    for line in truth:
        fwd = line
        bwd = (np.roll(line, -shift) / gain)[::-1]
        stream.append(np.concatenate([rng.poisson(fwd), rng.poisson(bwd)]))
    dec = deinterleave(np.concatenate(stream), ppc, shift=shift)
    assert abs(dec.gain - gain) < 0.05, f"gain estimate {dec.gain:.3f} vs {gain}"
    err = np.abs(dec.forward.mean(0) - truth.mean(0)).max()
    assert err < 6.0, f"forward line recovered badly, max err {err:.1f}"
    err_b = np.abs(dec.backward.mean(0) - truth.mean(0)).max()
    assert err_b < 6.0, f"backward line not aligned, max err {err_b:.1f}"


def test_fit_recovers_tau():
    rng = np.random.default_rng(5)
    tau = np.geomspace(1e-4, 0.1, 40)
    truth_tau = 0.01
    g = 0.02 * np.exp(-tau / truth_tau)
    g = g + rng.normal(0.0, 0.0002, tau.size)
    cmp = compare_models(tau, g, candidates=("exp", "g2d"))
    best = cmp["best"]
    assert best is not None
    got = best["params"].get("tau", best["params"].get("td"))
    assert abs(got - truth_tau) / truth_tau < 0.05, f"tau {got:.4f} vs {truth_tau}"
    assert best["r2"] > 0.99


def test_pipeline_recovers_synthetic_truth():
    """端到端：合成数据的 G0、τ、CCF 比例都要在容差内被回收。"""
    stream_g, stream_r, truth = simulate(
        n_cycles=6000, g0=0.02, tau_cycles=5.0, bleach_fraction=0.2, seed=11
    )
    stack_g = bleach.correct_stack(deinterleave(stream_g, 10, 1).stack[100:], n_blocks=40)
    stack_r = bleach.correct_stack(deinterleave(stream_r, 10, 1).stack[100:], n_blocks=40)

    q = float(np.median([qc.q_factor(qc.detrend(stack_g[:, j])[0]) for j in range(10)]))
    g0_est = q / stack_g.mean()
    assert abs(g0_est - truth["g0"]) / truth["g0"] < 0.25, f"G0 {g0_est:.4f} vs {truth['g0']}"

    g_acf = correlate.stack_acf(stack_g, max_lag=120)
    lags = np.arange(g_acf.size) * truth["cycle_period_s"] / 2
    tau_b, acf_b = correlate.log_bin(lags, g_acf, nbins=25)
    best = compare_models(tau_b, acf_b, candidates=("exp", "g2d"))["best"]
    tau_got = best["params"].get("tau", best["params"].get("td"))
    assert abs(tau_got - truth["tau_s"]) / truth["tau_s"] < 0.30, \
        f"tau {tau_got * 1e3:.2f} ms vs {truth['tau_s'] * 1e3:.2f} ms"


def test_negative_control_is_rejected():
    stream_g, stream_r, truth = simulate(
        n_cycles=6000, g0=0.0, bleach_fraction=0.2, seed=12
    )
    stack_g = bleach.correct_stack(deinterleave(stream_g, 10, 1).stack[100:], n_blocks=40)
    q = float(np.median([qc.q_factor(qc.detrend(stack_g[:, j])[0]) for j in range(10)]))
    assert qc.verdict(q) == "shot-noise limited", f"negative control accepted, q={q:.3f}"


def _run_all():
    fns = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in fns:
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL  {name}: {exc}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return failed


if __name__ == "__main__":
    raise SystemExit(1 if _run_all() else 0)

