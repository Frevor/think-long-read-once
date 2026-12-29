"""Reproducible Zero-GPU Diagnostics for Appendix B & Main-Text Theory Sync.

Computes and persists to `data/rem_finite_n_diag.json`:
  1. Zero-parameter finite-n (n=1,000 and n=2,000) Gaussian REM Monte Carlo curves
     of E[V_(1)] and Std[V_(1)] across kappa in [0.30, 1.30] (5,000 draws/point,
     common random numbers, seed=42), plus 10,000-draw evaluation at the exact
     9 empirical kappa_hat_{1k} (and 6 empirical kappa_hat_{2k}) values from
     `src/theory/shapley_gauge_inv_9models.json`.
  2. Exact Pitman-Yor (1997, Prop. 17) single-integral reference table for
     kappa in {1.05, 1.07, 1.09, 1.10, 1.20, 1.25, 1.50, 2.00, 3.00}, cross-checked
     against independent 20,000-draw Poisson-point-process Monte Carlo.
  3. Corollary 1.1 numerical verification: non-monotonicity counterexample
     (s_{r*}=5.0, s_peak=5.1, 1,000 tail tokens at 0.0) and multi-token (tau=4)
     verification of both inequalities in Eq. (3).
  4. Raw-ledger diagnostics on the locally archived `Llama-3.1-8B` GraphWalks
     `mechanism.jsonl` (96 items x 9 heads = 864 instances): distractor row-LSE
     normality (skewness, excess kurtosis, normal Q-Q R^2), token-max vs row-LSE
     peak coincidence rate, exact n = m - |U| vs m = 1,000 sensitivity,
     Theorem 1(1) instance-wise sufficient-condition satisfaction rates, and
     micro-Shapley MC SE (64 vs 256 antithetic pairs).
  5. Direct verification of Section 5.2 Eq. (4) bilinear decomposition, shift-invariant
     9-head margin 2x2 interaction (behavioral arms & fixed-q/k cross-product),
     and Corollary 1.1 branch-level vs per-head negative-margin rates from the
     4 protagonist `p0b_singleq_surgery.jsonl` files (N=97, G=47).

Strictly READ-ONLY with respect to `src/` and all raw logs.
"""
from __future__ import annotations

# Ensure sibling `src/*` modules resolve cleanly when invoked from repository root
from pathlib import Path as _SrcPath
import sys as _src_sys
_SRC_ROOT = _SrcPath(__file__).resolve().parents[1]
for _sub in ("common", "theory", "scaling", "kv_surgery", "prose_and_shortkv"):
    _cand = _SRC_ROOT / _sub
    if _cand.is_dir() and str(_cand) not in _src_sys.path:
        _src_sys.path.insert(0, str(_cand))


import json
import math
from pathlib import Path

import numpy as np
from scipy import integrate, special, stats

SEED = 42
REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = REPO_ROOT / "data" / "rem_finite_n_diag.json"

SHAPLEY_9M_JSON = REPO_ROOT / "data" / "shapley_gauge_inv_9models.json"
GEMS_JSON = REPO_ROOT / "data" / "gems_z1_z4.json"
LLAMA_MECH_JSONL = REPO_ROOT / "data" / "raw" / "llama_mechanism.jsonl"
P0B_DIR = REPO_ROOT / "src" / "kv_surgery"
P0B_MODELS = ["Qwen3-8B", "Qwen3-14B", "Qwen3-32B", "Magistral-24B"]


def pitman_yor_ev1(kappa: float) -> float:
    """Exact Pitman-Yor (1997, Prop. 17) expected largest atom E[V_(1)] under PD(1/kappa, 0)."""
    if kappa <= 1.0:
        return 0.0
    a = 1.0 / kappa
    ga = float(special.gamma(1.0 - a))

    def integrand(s: float) -> float:
        inner, _ = integrate.quad(
            lambda v: math.exp(-s * v) * (v ** (-1.0 - a)), 1.0, np.inf, limit=120
        )
        return math.exp(-s) / (ga * (s ** a) + a * inner)

    val, _ = integrate.quad(integrand, 0.0, np.inf, limit=120)
    return float(val)


def pitman_yor_ev1_mc(kappa: float, n_draws: int = 20_000, n_atoms: int = 2000, seed: int = SEED) -> float:
    """Independent Poisson-point-process Monte Carlo check of E[V_(1)] for PD(1/kappa, 0).

    If Gamma_1 < Gamma_2 < ... are arrival times of a unit-rate Poisson process on (0, inf),
    then X_k = Gamma_k^{-1/alpha} has intensity proportional to x^{-1-alpha} dx, and
    V_(1) = X_1 / sum_{k>=1} X_k (with tail truncation corrected analytically for small alpha).
    """
    if kappa <= 1.0:
        return 0.0
    a = 1.0 / kappa
    rng = np.random.default_rng(seed + int(round(kappa * 1000)))
    # Process in chunks to keep memory modest
    chunk = 2000
    v1_sum = 0.0
    for start in range(0, n_draws, chunk):
        b = min(chunk, n_draws - start)
        gaps = rng.exponential(1.0, size=(b, n_atoms))
        gammas = np.cumsum(gaps, axis=1)
        xs = gammas ** (-1.0 / a)
        # Analytical remainder E[sum_{k>K} Gamma_k^{-1/a} | Gamma_K] = integral_{Gamma_K}^inf u^{-1/a} du
        # = Gamma_K^{1 - 1/a} / (1/a - 1)
        rem = (gammas[:, -1] ** (1.0 - 1.0 / a)) / (1.0 / a - 1.0)
        v1 = xs[:, 0] / (xs.sum(axis=1) + rem)
        v1_sum += float(v1.sum())
    return v1_sum / n_draws


def gaussian_rem_finite_n(Z: np.ndarray, kappa: float) -> dict[str, float]:
    """Evaluate finite-n Gaussian REM statistics on standard normal matrix Z of shape (n_draws, n)."""
    n = Z.shape[1]
    sigma = kappa * math.sqrt(2.0 * math.log(n))
    A = sigma * Z
    mx = A.max(axis=1, keepdims=True)
    w = np.exp(A - mx)
    z_all = w.sum(axis=1)
    v1 = 1.0 / z_all
    herf = (w * w).sum(axis=1) / (z_all * z_all)
    # Also log(Z_tail / Z_peak) / ln(n)
    z_tail_over_peak = np.maximum(z_all - 1.0, 1e-300)
    scaled_log_ratio = np.log(z_tail_over_peak) / math.log(n)
    return {
        "kappa": round(float(kappa), 6),
        "sigma_A": round(float(sigma), 6),
        "mean_v1": float(v1.mean()),
        "std_v1": float(v1.std(ddof=1)),
        "se_v1": float(v1.std(ddof=1) / math.sqrt(len(v1))),
        "q05_v1": float(np.quantile(v1, 0.05)),
        "q50_v1": float(np.quantile(v1, 0.50)),
        "q95_v1": float(np.quantile(v1, 0.95)),
        "mean_herfindahl": float(herf.mean()),
        "mean_scaled_log_tail_over_peak": float(scaled_log_ratio.mean()),
        "asymptotic_log_ratio_limit": float(max(0.0, 1.0 - kappa) ** 2),
        "asymptotic_py_ev1": float(pitman_yor_ev1(kappa)),
    }


def compute_finite_n_curves(j9: dict) -> dict:
    rng = np.random.default_rng(SEED)
    # 5,000 common random draws for n=1,000 and n=2,000 grid curves
    Z_1k_grid = rng.standard_normal((5000, 1000))
    Z_2k_grid = rng.standard_normal((5000, 2000))
    kappas = [round(0.30 + 0.02 * i, 4) for i in range(51)]  # 0.30 .. 1.30

    curve_1k = [gaussian_rem_finite_n(Z_1k_grid, k) for k in kappas]
    curve_2k = [gaussian_rem_finite_n(Z_2k_grid, k) for k in kappas]

    # High-precision 10,000-draw evaluation at the exact 9 empirical kappa_hat_{1k} values
    Z_1k_emp = rng.standard_normal((10_000, 1000))
    Z_2k_emp = rng.standard_normal((10_000, 2000))

    emp_1k_rows = []
    for row in j9["rem_cross_model"]["uniform_1000_models"]:
        sim = gaussian_rem_finite_n(Z_1k_emp, row["kappa_1000"])
        emp_pct = float(row["peak_share_1000_pct"])
        mc_pct = sim["mean_v1"] * 100.0
        emp_1k_rows.append({
            "model": row["model"],
            "family": row["family"],
            "sigma_A_60": row["sigma_A_60"],
            "sigma_A_1000": row["sigma_A_1000"],
            "kappa_1000": row["kappa_1000"],
            "empirical_peak_share_1000_pct": emp_pct,
            "finite_n1000_mc_ev1_pct": round(mc_pct, 4),
            "finite_n1000_mc_std_pct": round(sim["std_v1"] * 100.0, 4),
            "finite_n1000_mc_se_pct": round(sim["se_v1"] * 100.0, 4),
            "asymptotic_py_ev1_pct": round(sim["asymptotic_py_ev1"] * 100.0, 4),
            "diff_mc_minus_emp_pp": round(mc_pct - emp_pct, 4),
        })

    emp_vals = np.array([r["empirical_peak_share_1000_pct"] for r in emp_1k_rows])
    kap_vals = np.array([r["kappa_1000"] for r in emp_1k_rows])
    mc_vals = np.array([r["finite_n1000_mc_ev1_pct"] for r in emp_1k_rows])

    r_kap, p_kap = stats.pearsonr(kap_vals, emp_vals)
    rho_kap, sp_kap = stats.spearmanr(kap_vals, emp_vals)
    r_mc, p_mc = stats.pearsonr(mc_vals, emp_vals)
    rho_mc, sp_mc = stats.spearmanr(mc_vals, emp_vals)
    mae_pp = float(np.mean(np.abs(mc_vals - emp_vals)))
    rmse_pp = float(np.sqrt(np.mean((mc_vals - emp_vals) ** 2)))

    # 6 models with m=2,000
    emp_2k_rows = []
    for mrec in j9["models"]:
        if "hex_2000" not in mrec["by_cell"]:
            continue
        c2k = mrec["by_cell"]["hex_2000"]
        sim = gaussian_rem_finite_n(Z_2k_emp, c2k["kappa_hat"])
        emp_pct = float(c2k["peak_share_pct"])
        mc_pct = sim["mean_v1"] * 100.0
        emp_2k_rows.append({
            "model": mrec["model"],
            "family": mrec["family"],
            "sigma_A_2000": c2k["sigma_A"],
            "kappa_2000": c2k["kappa_hat"],
            "empirical_peak_share_2000_pct": emp_pct,
            "finite_n2000_mc_ev1_pct": round(mc_pct, 4),
            "finite_n2000_mc_std_pct": round(sim["std_v1"] * 100.0, 4),
            "asymptotic_py_ev1_pct": round(sim["asymptotic_py_ev1"] * 100.0, 4),
            "diff_mc_minus_emp_pp": round(mc_pct - emp_pct, 4),
        })

    return {
        "seed": SEED,
        "grid_n_draws": 5000,
        "emp_n_draws": 10_000,
        "curve_n1000": curve_1k,
        "curve_n2000": curve_2k,
        "empirical_9models_n1000": emp_1k_rows,
        "empirical_9models_n1000_fit": {
            "kappa_vs_emp_pearson_r": round(float(r_kap), 4),
            "kappa_vs_emp_pearson_p": float(p_kap),
            "kappa_vs_emp_spearman_rho": round(float(rho_kap), 4),
            "kappa_vs_emp_spearman_p": float(sp_kap),
            "finite_n1000_mc_vs_emp_pearson_r": round(float(r_mc), 4),
            "finite_n1000_mc_vs_emp_pearson_p": float(p_mc),
            "finite_n1000_mc_vs_emp_spearman_rho": round(float(rho_mc), 4),
            "finite_n1000_mc_vs_emp_spearman_p": float(sp_mc),
            "finite_n1000_mc_mae_pp": round(mae_pp, 4),
            "finite_n1000_mc_rmse_pp": round(rmse_pp, 4),
        },
        "empirical_6models_n2000": emp_2k_rows,
    }


def compute_pitman_yor_table() -> list[dict]:
    kappas = [1.05, 1.07, 1.09, 1.10, 1.20, 1.25, 1.50, 2.00, 3.00]
    rows = []
    for k in kappas:
        herf = 1.0 - 1.0 / k
        ev1 = pitman_yor_ev1(k)
        ev1_mc = pitman_yor_ev1_mc(k, n_draws=20_000, n_atoms=2000, seed=SEED)
        assert herf < ev1 < 1.0, (k, herf, ev1)
        assert abs(ev1 - ev1_mc) < 0.005, (k, ev1, ev1_mc)
        rows.append({
            "kappa": k,
            "alpha": round(1.0 / k, 6),
            "herfindahl_1_minus_inv_k": round(herf, 6),
            "exact_pitman_yor_ev1": round(ev1, 6),
            "ppp_mc_20k_ev1": round(ev1_mc, 6),
            "abs_integral_vs_mc_diff": round(abs(ev1 - ev1_mc), 6),
            "gap_ev1_minus_herfindahl": round(ev1 - herf, 6),
        })
    return rows


def verify_corollary_1_1() -> dict:
    # 1) Non-monotonicity counterexample: single target token s_r* = 5.0, peak = 5.1, 1000 tail tokens at 0.0
    s_t = 5.0
    s_pk = 5.1
    n_tail = 1000
    s_tail = 0.0
    delta_m = s_t - s_pk  # -0.1
    delta_lse = s_t - s_pk  # -0.1 (tau = 1)
    tau = 1

    betas = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0, 20.0, 50.0]
    sweep = []
    for b in betas:
        # shift by b * s_pk for numerical stability
        num = math.exp(b * (s_t - s_pk))
        den_non_t = 1.0 + n_tail * math.exp(b * (s_tail - s_pk))
        odds = num / den_non_t
        p = num / (num + den_non_t)
        bound_lse = math.exp(delta_lse - (b - 1.0) * abs(delta_m))
        bound_tau = tau * math.exp(-b * abs(delta_m))
        p_bound = bound_lse / (1.0 + bound_lse)
        assert odds <= bound_lse + 1e-12
        assert bound_lse <= bound_tau + 1e-12
        assert p < 0.5
        sweep.append({
            "beta": b,
            "p_target": round(p, 6),
            "odds_target": round(odds, 6),
            "eq3_lse_odds_bound": round(bound_lse, 6),
            "eq3_tau_odds_bound": round(bound_tau, 6),
            "eq3_p_upper_bound": round(p_bound, 6),
        })

    # Find exact maximum of p_target(beta) on [1, 20]
    grid_b = np.linspace(1.0, 20.0, 19001)
    num_g = np.exp(grid_b * (s_t - s_pk))
    den_g = 1.0 + n_tail * np.exp(grid_b * (s_tail - s_pk))
    p_g = num_g / (num_g + den_g)
    idx_max = int(np.argmax(p_g))
    beta_peak = float(grid_b[idx_max])
    p_peak = float(p_g[idx_max])
    assert p_peak > sweep[0]["p_target"] and p_peak < 0.5

    # 2) Multi-token target check (tau = 4) verifying both inequalities of Eq. (3)
    target_scores = np.array([5.0, 4.5, 3.0, 2.0])
    d_m = 5.1
    t_max = float(target_scores.max())
    a_rstar = float(special.logsumexp(target_scores))
    dm_mt = t_max - d_m  # -0.1
    dlse_mt = a_rstar - d_m  # > 0 here (tau=4 gives LSE > T)
    tau_mt = len(target_scores)
    multi_tok_ok = True
    mt_samples = []
    for b in [1.0, 2.0, 5.0, 10.0, 20.0]:
        num = float(np.sum(np.exp(b * (target_scores - d_m))))
        den_non_t = 1.0 + 100.0 * math.exp(b * (0.0 - d_m))
        odds = num / den_non_t
        b1 = math.exp(dlse_mt - (b - 1.0) * abs(dm_mt))
        b2 = tau_mt * math.exp(-b * abs(dm_mt))
        if not (odds <= b1 + 1e-12 and b1 <= b2 + 1e-12):
            multi_tok_ok = False
        mt_samples.append({
            "beta": b,
            "odds_target": round(odds, 6),
            "eq3_lse_bound": round(b1, 6),
            "eq3_tau_bound": round(b2, 6),
        })
    assert multi_tok_ok

    return {
        "counterexample_spec": {
            "s_target": s_t,
            "s_peak": s_pk,
            "n_tail": n_tail,
            "s_tail": s_tail,
            "delta_m": delta_m,
            "delta_m_lse": delta_lse,
            "tau": tau,
        },
        "non_monotonicity_confirmed": bool(p_peak > sweep[0]["p_target"]),
        "p_at_beta_1": sweep[0]["p_target"],
        "p_at_beta_2": next(r["p_target"] for r in sweep if r["beta"] == 2.0),
        "p_max_over_beta_ge_1": round(p_peak, 6),
        "beta_at_p_max": round(beta_peak, 4),
        "p_at_beta_50": sweep[-1]["p_target"],
        "uniformly_below_half": bool(p_peak < 0.5),
        "beta_sweep": sweep,
        "multi_token_tau4_check": {
            "target_scores": target_scores.tolist(),
            "D_m": d_m,
            "A_rstar": round(a_rstar, 6),
            "delta_m": round(dm_mt, 6),
            "delta_m_lse": round(dlse_mt, 6),
            "all_eq3_bounds_verified": multi_tok_ok,
            "samples": mt_samples,
        },
    }


def compute_llama_raw_diagnostics() -> dict:
    """Direct audit on the locally archived Llama-3.1-8B GraphWalks raw mechanism.jsonl (96 x 9 = 864 instances)."""
    if not LLAMA_MECH_JSONL.exists():
        return {"available": False, "path": str(LLAMA_MECH_JSONL)}

    records = [json.loads(ln) for ln in LLAMA_MECH_JSONL.open(encoding="utf-8") if ln.strip()]
    n_items = len(records)
    H = len(records[0]["cells"]["hex_1000"]["arms"]["Vanilla"]["row_lse"])

    skews, kurts, qq_r2s = [], [], []
    peak_coincide = 0
    total_instances = 0
    n_dist_list = []

    # Theorem 1(1) instance-wise checks on hex_S (60) -> hex_1000 (1000)
    delta_peak_pos = 0
    all_bg_nonneg = 0
    non_core_bg_nonneg = 0
    new_tail_all_pos = 0
    n_new_rows_list = []
    peak_is_new_count = 0

    # Also check MC SE of clean micro-Shapley: compare 64 antithetic pairs vs 256 pairs on 864 instances
    from itertools import permutations
    perms_5 = [list(p) for p in permutations(range(5))]

    rng64 = np.random.default_rng(202701)
    rng256 = np.random.default_rng(202702)
    mac5_peak_list, mic64_peak_list, mic256_peak_list = [], [], []
    mac5_tail_list, mic64_tail_list, mic256_tail_list = [], [], []
    mac5_new_list, mic64_new_list, mic256_new_list = [], [], []
    inst_peak_strict_ok = 0
    inst_tail_strict_ok = 0

    # Precompute normal quantiles for fast Q-Q R^2
    qq_cache: dict[int, np.ndarray] = {}

    for rec in records:
        c0 = rec["cells"]["hex_S"]
        c1 = rec["cells"]["hex_1000"]
        v0 = c0["arms"]["Vanilla"]
        v1 = c1["arms"]["Vanilla"]

        good0 = np.asarray(c0["good"], dtype=bool)
        good1 = np.asarray(c1["good"], dtype=bool)
        lse1 = np.asarray(v1["row_lse"], dtype=np.float64)
        max1 = np.asarray(v1["row_max"], dtype=np.float64)
        t1 = lse1[:, c1["target_index"]]

        # Centered odds ratios
        g4_names = ("top1_dist_mass", "tail_dist_mass", "other_valid_mass", "outside_mass")
        w0_4 = np.asarray([v0[k] for k in g4_names], dtype=np.float64) / np.asarray(v0["target_mass"], dtype=np.float64)[None, :]
        w1_4 = np.asarray([v1[k] for k in g4_names], dtype=np.float64) / np.asarray(v1["target_mass"], dtype=np.float64)[None, :]

        right_key_to_idx = {tuple(k): i for i, k in enumerate(c1["row_keys"])}
        s0_dist_in_1 = {right_key_to_idx[tuple(k)] for k, g in zip(c0["row_keys"], good0) if not g}
        dist1_idx = np.where(~good1)[0]
        nd = len(dist1_idx)
        n_dist_list.append(nd)
        if nd not in qq_cache:
            probs = (np.arange(1, nd + 1) - 0.5) / nd
            qq_cache[nd] = stats.norm.ppf(probs)
        zq = qq_cache[nd]

        for h in range(H):
            total_instances += 1
            d_lse = lse1[h, dist1_idx]
            d_max = max1[h, dist1_idx]
            arg_max_local = int(np.argmax(d_max))
            arg_lse_local = int(np.argmax(d_lse))
            if arg_max_local == arg_lse_local:
                peak_coincide += 1

            skews.append(float(stats.skew(d_lse)))
            kurts.append(float(stats.kurtosis(d_lse, fisher=True)))
            r_qq = float(np.corrcoef(zq, np.sort(d_lse))[0, 1])
            qq_r2s.append(r_qq * r_qq)

            arg1 = int(dist1_idx[arg_max_local])
            if arg1 not in s0_dist_in_1:
                peak_is_new_count += 1
            w1_rows = np.exp(lse1[h] - t1[h])
            core_idx = [int(i) for i in dist1_idx if i != arg1 and int(i) in s0_dist_in_1]
            new_idx = [int(i) for i in dist1_idx if i != arg1 and int(i) not in s0_dist_in_1]
            n_new_rows_list.append(len(new_idx))
            w1_core_raw = float(w1_rows[core_idx].sum()) if core_idx else 0.0
            w1_new_vec = w1_rows[new_idx].copy()
            denom_raw = w1_core_raw + float(w1_new_vec.sum())
            scale = (w1_4[1, h] / denom_raw) if denom_raw > 0 else 1.0
            w1_core = w1_core_raw * scale
            w1_new_vec *= scale
            w1_new = float(w1_new_vec.sum())

            if np.all(w1_new_vec > 0.0):
                new_tail_all_pos += 1

            dpk = float(w1_4[0, h] - w0_4[0, h])
            dcore = float(w1_core - w0_4[1, h])
            dov = float(w1_4[2, h] - w0_4[2, h])
            dout = float(w1_4[3, h] - w0_4[3, h])
            if dpk > 0.0:
                delta_peak_pos += 1
            if dcore >= -1e-12 and dov >= -1e-12 and dout >= -1e-12:
                all_bg_nonneg += 1
            if dov >= -1e-12 and dout >= -1e-12:
                non_core_bg_nonneg += 1

            # 5-group exact macro
            a5 = np.array([w0_4[0, h], w0_4[1, h], 0.0, w0_4[2, h], w0_4[3, h]], dtype=np.float64)
            b5 = np.array([w1_4[0, h], w1_core, w1_new, w1_4[2, h], w1_4[3, h]], dtype=np.float64)
            d5 = b5 - a5
            W0 = float(a5.sum())
            c5 = np.zeros(5, dtype=np.float64)
            for p in perms_5:
                ca = W0 + np.cumsum(d5[p])
                cb = np.empty(5, dtype=np.float64)
                cb[0] = W0
                cb[1:] = ca[:-1]
                c5[p] += -np.log(ca / cb)
            c5 /= 120.0
            mac5_peak_list.append(float(c5[0]))
            mac5_new_list.append(float(c5[2]))
            mac5_tail_list.append(float(c5[1] + c5[2]))

            # Clean micro with 64 vs 256 antithetic pairs (check MC convergence on first 24 items x 9 = 216, full 64 on all 864)
            a_m = np.concatenate([[w0_4[0, h], w0_4[1, h], w0_4[2, h], w0_4[3, h]], np.zeros(len(w1_new_vec))])
            b_m = np.concatenate([[w1_4[0, h], w1_core, w1_4[2, h], w1_4[3, h]], w1_new_vec])
            dm = b_m - a_m
            Nm = len(dm)

            def run_mc(rng_obj: np.random.Generator, n_pairs: int) -> tuple[float, float, float]:
                acc = np.zeros(Nm, dtype=np.float64)
                for _ in range(n_pairs):
                    perm = rng_obj.permutation(Nm)
                    for p in (perm, perm[::-1]):
                        ca = W0 + np.cumsum(dm[p])
                        cb = np.empty(Nm, dtype=np.float64)
                        cb[0] = W0
                        cb[1:] = ca[:-1]
                        acc[p] += -np.log(ca / cb)
                acc /= (2.0 * n_pairs)
                return float(acc[0]), float(acc[4:].sum()), float(acc[1] + acc[4:].sum())

            pk64, nt64, tt64 = run_mc(rng64, 64)
            mic64_peak_list.append(pk64)
            mic64_new_list.append(nt64)
            mic64_tail_list.append(tt64)

            if dpk > 0.0 and pk64 > float(c5[0]):
                inst_peak_strict_ok += 1
            if tt64 < float(c5[1] + c5[2]):
                inst_tail_strict_ok += 1

            if len(mic256_peak_list) < 180:  # first 20 items x 9 heads = 180 instances
                pk256, nt256, tt256 = run_mc(rng256, 256)
                mic256_peak_list.append(pk256)
                mic256_new_list.append(nt256)
                mic256_tail_list.append(tt256)

    mean_n_dist = float(np.mean(n_dist_list))
    sqrt_2ln_m = math.sqrt(2.0 * math.log(1000.0))
    sqrt_2ln_n = math.sqrt(2.0 * math.log(mean_n_dist))
    rel_diff_denom_pct = 100.0 * (sqrt_2ln_m - sqrt_2ln_n) / sqrt_2ln_n

    diff_pk_64_256 = np.array(mic64_peak_list[:180]) - np.array(mic256_peak_list)
    diff_tt_64_256 = np.array(mic64_tail_list[:180]) - np.array(mic256_tail_list)

    return {
        "available": True,
        "model": "Llama-3.1-8B",
        "path": "src/theory/llama_family/mechanism.jsonl",
        "note": (
            "Raw mechanism.jsonl for Llama-3.1-8B (96 items x 9 heads = 864 instances) is locally archived; "
            "the other 8 models' raw mechanism.jsonl ledgers were processed into shapley_gauge_inv_9models.json."
        ),
        "n_items": n_items,
        "n_heads": H,
        "n_instances": total_instances,
        "mean_n_distractors_at_m1000": round(mean_n_dist, 2),
        "sqrt_2ln_1000_vs_sqrt_2ln_n_rel_diff_pct": round(rel_diff_denom_pct, 4),
        "token_max_vs_row_lse_peak_coincidence": {
            "count": peak_coincide,
            "total": total_instances,
            "pct": round(100.0 * peak_coincide / total_instances, 2),
        },
        "distractor_row_lse_normality_m1000": {
            "skewness_mean": round(float(np.mean(skews)), 4),
            "skewness_median": round(float(np.median(skews)), 4),
            "skewness_iqr": [round(float(np.quantile(skews, 0.25)), 4), round(float(np.quantile(skews, 0.75)), 4)],
            "excess_kurtosis_mean": round(float(np.mean(kurts)), 4),
            "excess_kurtosis_median": round(float(np.median(kurts)), 4),
            "excess_kurtosis_iqr": [round(float(np.quantile(kurts, 0.25)), 4), round(float(np.quantile(kurts, 0.75)), 4)],
            "normal_qq_r2_mean": round(float(np.mean(qq_r2s)), 4),
            "normal_qq_r2_median": round(float(np.median(qq_r2s)), 4),
            "normal_qq_r2_iqr": [round(float(np.quantile(qq_r2s, 0.25)), 4), round(float(np.quantile(qq_r2s, 0.75)), 4)],
        },
        "theorem_1_1_instance_wise_audit_60_to_1000": {
            "new_tail_all_strictly_positive_pct": round(100.0 * new_tail_all_pos / total_instances, 2),
            "peak_is_newly_added_row_pct": round(100.0 * peak_is_new_count / total_instances, 2),
            "n_new_rows_min_max": [int(min(n_new_rows_list)), int(max(n_new_rows_list))],
            "delta_O_peak_gt_0_count": delta_peak_pos,
            "delta_O_peak_gt_0_pct": round(100.0 * delta_peak_pos / total_instances, 2),
            "all_bg_delta_O_ge_0_pct": round(100.0 * all_bg_nonneg / total_instances, 2),
            "non_core_bg_delta_O_ge_0_pct": round(100.0 * non_core_bg_nonneg / total_instances, 2),
            "micro_peak_gt_macro_peak_given_delta_peak_pos_pct": round(100.0 * inst_peak_strict_ok / max(1, delta_peak_pos), 2),
            "micro_tail_lt_macro_tail_all_instances_pct": round(100.0 * inst_tail_strict_ok / total_instances, 2),
        },
        "micro_shapley_mc_convergence_64_vs_256_antithetic": {
            "n_instances_compared": 180,
            "peak_mean_64": round(float(np.mean(mic64_peak_list[:180])), 6),
            "peak_mean_256": round(float(np.mean(mic256_peak_list)), 6),
            "peak_mean_abs_diff": round(float(np.abs(np.mean(diff_pk_64_256))), 6),
            "peak_per_instance_rms_diff": round(float(np.sqrt(np.mean(diff_pk_64_256 ** 2))), 6),
            "tail_mean_64": round(float(np.mean(mic64_tail_list[:180])), 6),
            "tail_mean_256": round(float(np.mean(mic256_tail_list)), 6),
            "tail_mean_abs_diff": round(float(np.abs(np.mean(diff_tt_64_256))), 6),
            "tail_per_instance_rms_diff": round(float(np.sqrt(np.mean(diff_tt_64_256 ** 2))), 6),
            "full_864_mean_macro5_peak": round(float(np.mean(mac5_peak_list)), 5),
            "full_864_mean_micro64_peak": round(float(np.mean(mic64_peak_list)), 5),
            "full_864_mean_macro5_tail": round(float(np.mean(mac5_tail_list)), 5),
            "full_864_mean_micro64_tail": round(float(np.mean(mic64_tail_list)), 5),
        },
    }


def verify_p0b_eq4_and_margins() -> dict:
    """Directly verify Eq. (4), shift-invariant margin 2x2 interaction, and per-head negative margins on P0b (N=97)."""
    per_model = {}
    all_rows = []

    for model in P0B_MODELS:
        fp = P0B_DIR / f"{model}.p0b_singleq_surgery.jsonl"
        recs = [json.loads(ln) for ln in fp.open(encoding="utf-8") if ln.strip()]
        m_tot, m_pk, m_pq, m_syn, m_rm = [], [], [], [], []
        m_van, m_kv, m_upvan_dnkv, m_upkv_dnvan, m_upkv_dnk = [], [], [], [], []
        m_qvan_kkv, m_qkv_kvan = [], []
        van_branch_neg = 0
        van_head_neg = 0
        van_head_tot = 0
        van_head_neg_ge5 = 0
        van_head_neg_ge1 = 0
        max_id_err = 0.0
        l_splits = set()

        for r in recs:
            l_splits.add(int(r["split_layer_zero_based"]))
            co = r["coalignment"]
            max_id_err = max(max_id_err, float(co["bilinear_identity_max_abs_error"]))
            bt = co["bilinear_target_token"]
            mg = co["margin"]

            tot_h = float(np.mean(bt["total_at_kv_arg"]))
            pk_h = float(np.mean(bt["pure_K_at_kv_arg"]))
            pq_h = float(np.mean(bt["pure_Q_at_kv_arg"]))
            syn_h = float(np.mean(bt["synergy_at_kv_arg"]))
            rm_h = float(np.mean(bt["rowmax_synergy"]))

            m_tot.append(tot_h)
            m_pk.append(pk_h)
            m_pq.append(pq_h)
            m_syn.append(syn_h)
            m_rm.append(rm_h)

            van_vec = np.asarray(mg["Vanilla"], dtype=np.float64)
            kv_vec = np.asarray(mg["K+V"], dtype=np.float64)
            uvdk_vec = np.asarray(mg["Up-Vanilla_Down-KV"], dtype=np.float64)
            ukdv_vec = np.asarray(mg["Up-KV_Down-Vanilla"], dtype=np.float64)
            ukdk_vec = np.asarray(mg["Up-KV_Down-K"], dtype=np.float64)
            qvkk_vec = np.asarray(mg["q_Van_x_K_KV"], dtype=np.float64)
            qkkv_vec = np.asarray(mg["q_KV_x_K_Van"], dtype=np.float64)

            m_van.append(float(van_vec.mean()))
            m_kv.append(float(kv_vec.mean()))
            m_upvan_dnkv.append(float(uvdk_vec.mean()))
            m_upkv_dnvan.append(float(ukdv_vec.mean()))
            m_upkv_dnk.append(float(ukdk_vec.mean()))
            m_qvan_kkv.append(float(qvkk_vec.mean()))
            m_qkv_kvan.append(float(qkkv_vec.mean()))

            if float(van_vec.mean()) < 0.0:
                van_branch_neg += 1
            n_neg_h = int(np.sum(van_vec < 0.0))
            van_head_neg += n_neg_h
            van_head_tot += len(van_vec)
            if n_neg_h >= 5:
                van_head_neg_ge5 += 1
            if n_neg_h >= 1:
                van_head_neg_ge1 += 1

            all_rows.append({
                "model": model,
                "table_id": r["table_id"],
                "total": tot_h, "pure_K": pk_h, "pure_Q": pq_h, "synergy": syn_h, "rowmax_synergy": rm_h,
                "m_van": float(van_vec.mean()), "m_kv": float(kv_vec.mean()),
                "m_upvan_dnkv": float(uvdk_vec.mean()), "m_upkv_dnvan": float(ukdv_vec.mean()),
                "m_qvan_kkv": float(qvkk_vec.mean()), "m_qkv_kvan": float(qkkv_vec.mean()),
                "van_neg_branch": int(float(van_vec.mean()) < 0.0),
                "van_neg_heads": n_neg_h, "van_tot_heads": len(van_vec),
            })

        beh_inter = float(np.mean(m_kv) - np.mean(m_upvan_dnkv) - np.mean(m_upkv_dnvan) + np.mean(m_van))
        cross_inter = float(np.mean(m_kv) - np.mean(m_qvan_kkv) - np.mean(m_qkv_kvan) + np.mean(m_van))
        per_model[model] = {
            "n_branches": len(recs),
            "split_layer_zero_based": sorted(l_splits)[0],
            "max_bilinear_identity_error": max_id_err,
            "eq4_total": round(float(np.mean(m_tot)), 4),
            "eq4_pure_K": round(float(np.mean(m_pk)), 4),
            "eq4_pure_Q": round(float(np.mean(m_pq)), 4),
            "eq4_synergy": round(float(np.mean(m_syn)), 4),
            "eq4_rowmax_synergy": round(float(np.mean(m_rm)), 4),
            "margin_Vanilla": round(float(np.mean(m_van)), 4),
            "margin_K_plus_V": round(float(np.mean(m_kv)), 4),
            "margin_UpVan_DownKV": round(float(np.mean(m_upvan_dnkv)), 4),
            "margin_UpKV_DownVan": round(float(np.mean(m_upkv_dnvan)), 4),
            "margin_UpKV_DownK": round(float(np.mean(m_upkv_dnk)), 4),
            "margin_qVan_x_KKV": round(float(np.mean(m_qvan_kkv)), 4),
            "margin_qKV_x_KVan": round(float(np.mean(m_qkv_kvan)), 4),
            "margin_2x2_behavioral_interaction": round(beh_inter, 4),
            "margin_2x2_cross_product_interaction": round(cross_inter, 4),
            "vanilla_neg_margin_branch_count": van_branch_neg,
            "vanilla_neg_margin_branch_pct": round(100.0 * van_branch_neg / len(recs), 2),
            "vanilla_neg_margin_head_count": van_head_neg,
            "vanilla_neg_margin_head_total": van_head_tot,
            "vanilla_neg_margin_head_pct": round(100.0 * van_head_neg / van_head_tot, 2),
            "vanilla_branches_with_ge5_neg_heads_pct": round(100.0 * van_head_neg_ge5 / len(recs), 2),
            "vanilla_branches_with_ge1_neg_head_pct": round(100.0 * van_head_neg_ge1 / len(recs), 2),
        }

    N = len(all_rows)
    G = len({r["table_id"] for r in all_rows})
    tot_p = float(np.mean([r["total"] for r in all_rows]))
    pk_p = float(np.mean([r["pure_K"] for r in all_rows]))
    pq_p = float(np.mean([r["pure_Q"] for r in all_rows]))
    syn_p = float(np.mean([r["synergy"] for r in all_rows]))
    rm_p = float(np.mean([r["rowmax_synergy"] for r in all_rows]))
    assert abs((pk_p + pq_p + syn_p) - tot_p) < 1e-4

    mv = float(np.mean([r["m_van"] for r in all_rows]))
    mkv = float(np.mean([r["m_kv"] for r in all_rows]))
    muv = float(np.mean([r["m_upvan_dnkv"] for r in all_rows]))
    muk = float(np.mean([r["m_upkv_dnvan"] for r in all_rows]))
    mqv = float(np.mean([r["m_qvan_kkv"] for r in all_rows]))
    mqk = float(np.mean([r["m_qkv_kvan"] for r in all_rows]))

    beh_p = mkv - muv - muk + mv
    cross_p = mkv - mqv - mqk + mv
    tot_neg_b = sum(r["van_neg_branch"] for r in all_rows)
    tot_neg_h = sum(r["van_neg_heads"] for r in all_rows)
    tot_h = sum(r["van_tot_heads"] for r in all_rows)

    return {
        "n_branches": N,
        "n_unique_tables": G,
        "pooled": {
            "eq4_total": round(tot_p, 4),
            "eq4_pure_K": round(pk_p, 4),
            "eq4_pure_Q": round(pq_p, 4),
            "eq4_synergy": round(syn_p, 4),
            "eq4_rowmax_synergy": round(rm_p, 4),
            "margin_Vanilla": round(mv, 4),
            "margin_K_plus_V": round(mkv, 4),
            "margin_UpVan_DownKV": round(muv, 4),
            "margin_UpKV_DownVan": round(muk, 4),
            "margin_qVan_x_KKV": round(mqv, 4),
            "margin_qKV_x_KVan": round(mqk, 4),
            "margin_2x2_behavioral_interaction": round(beh_p, 4),
            "margin_2x2_cross_product_interaction": round(cross_p, 4),
            "vanilla_neg_margin_branch_count": tot_neg_b,
            "vanilla_neg_margin_branch_pct": round(100.0 * tot_neg_b / N, 2),
            "vanilla_neg_margin_head_count": tot_neg_h,
            "vanilla_neg_margin_head_total": tot_h,
            "vanilla_neg_margin_head_pct": round(100.0 * tot_neg_h / tot_h, 2),
        },
        "per_model": per_model,
    }


def extract_appendix_b_tables(j9: dict, gz: dict) -> dict:
    """Extract clean v11.1 Appendix B summary tables from shapley_gauge_inv_9models.json & gems_z1_z4.json."""
    shapley_1k = []
    shapley_2k = []
    two_pop_slopes = []

    for mrec in j9["models"]:
        s1k = mrec["shapley_from_60"]["hex_1000"]
        g4 = s1k["gauge_inv_4group"]
        g5 = s1k["gauge_inv_5group"]
        mi = s1k["micro_clean_new_tail"]
        ig = s1k["aumann_ig"]
        c60 = mrec["by_cell"]["hex_S"]
        c1k = mrec["by_cell"]["hex_1000"]
        shapley_1k.append({
            "model": mrec["model"],
            "family": mrec["family"],
            "delta_logit_p": round(g4["log_odds"]["estimate"], 4),
            "g4_tail": round(g4["tail_dist_mass"]["estimate"], 4),
            "g4_peak": round(g4["top1_dist_mass"]["estimate"], 4),
            "g4_other_valid": round(g4["other_valid_mass"]["estimate"], 4),
            "g4_outside": round(g4["outside_mass"]["estimate"], 4),
            "g4_ratio": round(g4["tail_over_peak_ratio"], 2) if g4["tail_over_peak_ratio"] is not None else None,
            "g5_core_tail": round(g5["core_tail_mass"]["estimate"], 4),
            "g5_new_tail": round(g5["new_tail_mass"]["estimate"], 4),
            "g5_tail": round(g5["tail_dist_mass"]["estimate"], 4),
            "g5_peak": round(g5["top1_dist_mass"]["estimate"], 4),
            "g5_ratio": round(g5["tail_over_peak_ratio"], 2) if g5["tail_over_peak_ratio"] is not None else None,
            "micro_tail": round(mi["tail_dist_mass"]["estimate"], 4),
            "micro_tail_ci95": [round(x, 4) for x in mi["tail_dist_mass"]["ci95"]],
            "micro_peak": round(mi["top1_dist_mass"]["estimate"], 4),
            "micro_peak_ci95": [round(x, 4) for x in mi["top1_dist_mass"]["ci95"]],
            "micro_ratio": round(mi["tail_over_peak_ratio"], 2) if mi["tail_over_peak_ratio"] is not None else None,
            "aumann_ig_tail": round(ig["tail_dist_mass"]["estimate"], 4),
            "aumann_ig_peak": round(ig["top1_dist_mass"]["estimate"], 4),
            "aumann_ig_ratio": round(ig["tail_over_peak_ratio"], 2) if ig["tail_over_peak_ratio"] is not None else None,
            "new_tail_pct_pos": round(s1k["new_tail_pct_strictly_positive"], 2),
            "peak_odds_positive": bool(s1k["peak_odds_positive"]),
            "antibundling_verified": bool(s1k["model_mean_antibundling_verified"]),
            "ratio_amplification_verified": bool(s1k["ratio_amplification_verified"]),
        })

        if "hex_2000" in mrec["shapley_from_60"]:
            s2k = mrec["shapley_from_60"]["hex_2000"]
            g4_2, g5_2, mi_2, ig_2 = (
                s2k["gauge_inv_4group"], s2k["gauge_inv_5group"],
                s2k["micro_clean_new_tail"], s2k["aumann_ig"],
            )
            shapley_2k.append({
                "model": mrec["model"],
                "family": mrec["family"],
                "delta_logit_p": round(g4_2["log_odds"]["estimate"], 4),
                "g4_tail": round(g4_2["tail_dist_mass"]["estimate"], 4),
                "g4_peak": round(g4_2["top1_dist_mass"]["estimate"], 4),
                "g4_ratio": round(g4_2["tail_over_peak_ratio"], 2) if g4_2["tail_over_peak_ratio"] is not None else None,
                "g5_tail": round(g5_2["tail_dist_mass"]["estimate"], 4),
                "g5_peak": round(g5_2["top1_dist_mass"]["estimate"], 4),
                "g5_ratio": round(g5_2["tail_over_peak_ratio"], 2) if g5_2["tail_over_peak_ratio"] is not None else None,
                "micro_tail": round(mi_2["tail_dist_mass"]["estimate"], 4),
                "micro_peak": round(mi_2["top1_dist_mass"]["estimate"], 4),
                "micro_ratio": round(mi_2["tail_over_peak_ratio"], 2) if mi_2["tail_over_peak_ratio"] is not None else None,
                "aumann_ig_tail": round(ig_2["tail_dist_mass"]["estimate"], 4),
                "aumann_ig_peak": round(ig_2["top1_dist_mass"]["estimate"], 4),
                "aumann_ig_ratio": round(ig_2["tail_over_peak_ratio"], 2) if ig_2["tail_over_peak_ratio"] is not None else None,
                "antibundling_verified": bool(s2k["model_mean_antibundling_verified"]),
            })

        sc = mrec["scaling"]
        two_pop_slopes.append({
            "model": mrec["model"],
            "family": mrec["family"],
            "n_cells": len(mrec["cells"]),
            "m_max": int(mrec["by_cell"][mrec["cells"][-1]]["m"]),
            "sigma_A_60": round(c60["sigma_A"], 4),
            "sigma_A_1000": round(c1k["sigma_A"], 4),
            "sigma_A_max": round(mrec["by_cell"][mrec["cells"][-1]]["sigma_A"], 4),
            "logit_p_r2_ln_m": round(sc["logit_p"]["ln_m"]["r2"], 4),
            "logit_p_r2_sqrt2ln_m": round(sc["logit_p"]["sqrt_2ln_m"]["r2"], 4),
            "tail_log_odds_slope_ln_m": round(sc["tail_log_odds"]["ln_m"]["slope"], 4),
            "tail_log_odds_r2_ln_m": round(sc["tail_log_odds"]["ln_m"]["r2"], 4),
        })

    return {
        "shapley_9models_60_to_1000": shapley_1k,
        "shapley_6models_60_to_2000": shapley_2k,
        "two_population_scaling_and_sigma_drift": two_pop_slopes,
        "rem_cross_scale_60_to_1000": j9["rem_cross_model"]["cross_scale_sigma60_to_peak1000"],
        "rem_four_family_mean_1000": j9["rem_cross_model"]["four_family_mean_1000"],
        "cross_task_13_cells": gz["z2_phase_transition_and_singleq_crosstask"]["cross_task_13_singleq"],
    }


def main() -> None:
    import argparse

    global SHAPLEY_9M_JSON, GEMS_JSON, OUT_JSON
    ap = argparse.ArgumentParser(description="Recompute finite-n Gaussian REM MC curves, Pitman-Yor table, and Corollary 1.1 checks.")
    ap.add_argument("--shapley-json", type=Path, default=SHAPLEY_9M_JSON)
    ap.add_argument("--gems-json", type=Path, default=GEMS_JSON)
    ap.add_argument("--out", type=Path, default=OUT_JSON)
    args = ap.parse_args()
    SHAPLEY_9M_JSON, GEMS_JSON, OUT_JSON = args.shapley_json, args.gems_json, args.out

    j9 = json.loads(SHAPLEY_9M_JSON.read_text(encoding="utf-8"))
    gz = json.loads(GEMS_JSON.read_text(encoding="utf-8"))

    finite_n = compute_finite_n_curves(j9)
    py_table = compute_pitman_yor_table()
    cor11 = verify_corollary_1_1()
    llama_diag = compute_llama_raw_diagnostics() if LLAMA_MECH_JSONL.is_file() else {"skipped": "raw mechanism.jsonl not bundled"}
    p0b_eq4 = (
        verify_p0b_eq4_and_margins()
        if all((P0B_DIR / f"{m}.p0b_singleq_surgery.jsonl").is_file() for m in P0B_MODELS)
        else {"skipped": "raw p0b_singleq_surgery.jsonl not bundled"}
    )
    app_b_tables = extract_appendix_b_tables(j9, gz)

    payload = {
        "metadata": {
            "seed": SEED,
            "version": "v11.1",
            "script": "src/theory/rem_finite_n_diag.py",
        },
        "finite_n_gaussian_rem": finite_n,
        "pitman_yor_reference_table": py_table,
        "corollary_1_1_verification": cor11,
        "llama_raw_mechanism_diagnostics": llama_diag,
        "p0b_eq4_and_margin_verification": p0b_eq4,
        "appendix_b_tables": app_b_tables,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Concise console verification summary
    fit = finite_n["empirical_9models_n1000_fit"]
    print(f"[PASS] Wrote {OUT_JSON}")
    print(
        f"  Finite-n=1000 Gaussian REM vs 9 models: "
        f"r(kappa, emp)={fit['kappa_vs_emp_pearson_r']:.4f}, "
        f"r(MC, emp)={fit['finite_n1000_mc_vs_emp_pearson_r']:.4f}, "
        f"MAE={fit['finite_n1000_mc_mae_pp']:.2f} pp, RMSE={fit['finite_n1000_mc_rmse_pp']:.2f} pp"
    )
    print(
        f"  Pitman-Yor integral vs 20k PPP MC: max diff = "
        f"{max(r['abs_integral_vs_mc_diff'] for r in py_table):.6f}"
    )
    print(
        f"  Corollary 1.1 counterexample: p(1)={cor11['p_at_beta_1']:.4f} < "
        f"p(2)={cor11['p_at_beta_2']:.4f} (p_max={cor11['p_max_over_beta_ge_1']:.4f} at beta={cor11['beta_at_p_max']:.2f} < 0.5), "
        f"p(50)={cor11['p_at_beta_50']:.4f}"
    )
    if llama_diag.get("available"):
        norm = llama_diag["distractor_row_lse_normality_m1000"]
        inst = llama_diag["theorem_1_1_instance_wise_audit_60_to_1000"]
        mc = llama_diag["micro_shapley_mc_convergence_64_vs_256_antithetic"]
        print(
            f"  Llama-3.1-8B raw (864 inst): peak coincide={llama_diag['token_max_vs_row_lse_peak_coincidence']['pct']:.2f}%, "
            f"QQ R^2={norm['normal_qq_r2_mean']:.4f}, skew={norm['skewness_mean']:+.3f}, kurt={norm['excess_kurtosis_mean']:+.3f}"
        )
        print(
            f"  Llama-3.1-8B Thm 1(1): new_pos={inst['new_tail_all_strictly_positive_pct']:.1f}%, "
            f"dO_pk>0={inst['delta_O_peak_gt_0_pct']:.1f}%, peak_antibundle|dO_pk>0={inst['micro_peak_gt_macro_peak_given_delta_peak_pos_pct']:.1f}%, "
            f"MC64-256 mean diff: peak={mc['peak_mean_abs_diff']:.5f}, tail={mc['tail_mean_abs_diff']:.5f}"
        )
    if "pooled" in p0b_eq4:
        pp = p0b_eq4["pooled"]
        print(
            f"  P0b Eq.(4) (N={p0b_eq4['n_branches']}, G={p0b_eq4['n_unique_tables']}): "
            f"{pp['eq4_total']:+.3f} = {pp['eq4_pure_K']:+.3f} + {pp['eq4_pure_Q']:+.3f} + {pp['eq4_synergy']:+.3f} "
            f"(rowmax={pp['eq4_rowmax_synergy']:+.3f}); "
            f"Margin 2x2: beh={pp['margin_2x2_behavioral_interaction']:+.3f}, cross={pp['margin_2x2_cross_product_interaction']:+.3f}; "
            f"Van neg margin: {pp['vanilla_neg_margin_branch_count']}/{p0b_eq4['n_branches']} ({pp['vanilla_neg_margin_branch_pct']:.2f}%) branches, "
            f"{pp['vanilla_neg_margin_head_count']}/{pp['vanilla_neg_margin_head_total']} ({pp['vanilla_neg_margin_head_pct']:.2f}%) heads"
        )


if __name__ == "__main__":
    main()
