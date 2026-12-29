"""Paper Exact Clustered & Multiplicity-Controlled Statistical Protocol.

Provides publication-grade, assumption-transparent statistical estimators and tests for
paired multi-hop reasoning evaluations with cluster structure (e.g., G disjoint tables
with m_g questions per table) as well as unclustered item-level benchmarks:

1. Cluster-Structure Diagnostics:
   - One-way random-effects ANOVA Intra-Cluster Correlation (ICC), supporting both
     balanced (m_g == m) and unbalanced (variable m_g via Searle's m_0) clusters.
   - Kish / Donner Design Effect (DEFF) and Effective Sample Size (N_eff).

2. Paired Cluster-Robust Confidence Intervals & Exact Randomization Tests:
   - Cluster-level percentile bootstrap 95% CIs (20,000 draws, deterministic seed) for
     both mean differences (accuracy, margin, CoT length) and ratio-of-sums differences
     (pooled hop-level read-error rates where denominators vary across arms).
   - Leave-One-Cluster-Out (LOCO / LOTO) range sensitivity.
   - Exact Two-Sided Conditional Cluster Sign-Flip / Wilcoxon Signed-Rank Test on
     cluster-level differences (exact DP over tied ranks for arbitrary G).
   - Exact / Monte-Carlo Cluster-Level Arm-Swap Randomization Test directly targeting
     the ratio-of-sums `pooled_delta` estimand (eliminating the estimand mismatch
     between pooled ratio CIs and complete-case question-level Wilcoxon tests).
   - Uncentered cluster-sum McNemar score test (Z = sum d_g / sqrt(sum d_g^2),
     cf. Obuchowski, 1998) alongside exact unclustered conditional McNemar.

3. Family-Wise Multiple Testing Control:
   - Holm-Bonferroni step-down FWER adjustment (strong control under arbitrary
     dependence across correlated contrasts).
   - Benjamini-Hochberg (BH) step-up FDR adjustment.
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


from collections import defaultdict
from math import comb, erfc, sqrt
from typing import Iterable, Sequence

import numpy as np


DEFAULT_BOOT = 20_000
DEFAULT_SEED = 1201


def _grouped_indices(cluster_ids: Sequence) -> tuple[list, list[np.ndarray]]:
    """Preserve first-seen cluster order and return index arrays per cluster."""
    buckets: dict = defaultdict(list)
    order: list = []
    for idx, cid in enumerate(cluster_ids):
        if cid not in buckets:
            order.append(cid)
        buckets[cid].append(idx)
    return order, [np.asarray(buckets[cid], dtype=int) for cid in order]


def icc_and_deff(values: Sequence[float], cluster_ids: Sequence) -> dict:
    """Compute one-way random-effects ANOVA ICC, DEFF, and N_eff (supports unequal cluster sizes)."""
    y = np.asarray(values, dtype=float)
    if len(y) != len(cluster_ids):
        raise ValueError(f"Length mismatch: len(values)={len(y)} vs len(cluster_ids)={len(cluster_ids)}")
    valid = np.isfinite(y)
    y = y[valid]
    cids = [cid for cid, ok in zip(cluster_ids, valid) if ok]
    n_total = len(y)
    _, groups = _grouped_indices(cids)
    g_count = len(groups)
    if g_count < 2 or n_total <= g_count:
        return dict(
            n_items=int(n_total),
            n_clusters=int(g_count),
            mean_cluster_size=float(n_total / g_count) if g_count else 0.0,
            icc=0.0,
            deff=1.0,
            n_eff=float(n_total),
        )

    sizes = np.asarray([len( idx ) for idx in groups], dtype=float)
    grand_mean = float(y.mean())
    cluster_means = np.asarray([float(y[idx].mean()) for idx in groups], dtype=float)

    ss_between = float(np.sum(sizes * np.square(cluster_means - grand_mean)))
    ss_within = float(sum(np.sum(np.square(y[idx] - mu)) for idx, mu in zip(groups, cluster_means)))

    ms_between = ss_between / (g_count - 1)
    ms_within = ss_within / (n_total - g_count)

    # Searle's effective cluster size m_0 for unbalanced one-way ANOVA
    m0 = (n_total - float(np.sum(np.square(sizes))) / n_total) / (g_count - 1)
    denom = ms_between + (m0 - 1.0) * ms_within
    if denom <= 0.0:
        icc_raw = 0.0
    else:
        icc_raw = (ms_between - ms_within) / denom

    # Truncate negative finite-sample ANOVA estimates at 0 for conservative DEFF
    icc_pos = max(0.0, min(1.0, float(icc_raw)))
    # Kish / Donner cluster-size-weighted design effect: 1 + (sum(m_g^2)/N - 1) * icc
    avg_cluster_load = float(np.sum(np.square(sizes))) / n_total
    deff = 1.0 + (avg_cluster_load - 1.0) * icc_pos
    n_eff = n_total / deff
    return dict(
        n_items=int(n_total),
        n_clusters=int(g_count),
        m0=float(m0),
        mean_cluster_size=float(n_total / g_count),
        icc_raw=float(icc_raw),
        icc=float(icc_pos),
        deff=float(deff),
        n_eff=float(n_eff),
    )


def exact_mcnemar_unclustered(before: Sequence[bool], after: Sequence[bool]) -> dict:
    """Exact two-sided conditional binomial McNemar test (valid ONLY for independent items)."""
    b = np.asarray(before, dtype=bool)
    a = np.asarray(after, dtype=bool)
    if b.shape != a.shape:
        raise ValueError(f"Shape mismatch: {b.shape} vs {a.shape}")
    repair = int(np.sum(~b & a))
    harm = int(np.sum(b & ~a))
    n_disc = repair + harm
    if n_disc == 0:
        p = 1.0
    else:
        tail = sum(comb(n_disc, k) for k in range(min(repair, harm) + 1))
        p = min(1.0, 2.0 * tail / (2 ** n_disc))
    return dict(repair=repair, harm=harm, n_discordant=n_disc, p=float(p))


def obuchowski_clustered_mcnemar(
    before: Sequence[bool], after: Sequence[bool], cluster_ids: Sequence
) -> dict:
    """Uncentered cluster-sum McNemar score test for correlated pairs (cf. Obuchowski, 1998)."""
    b = np.asarray(before, dtype=bool)
    a = np.asarray(after, dtype=bool)
    _, groups = _grouped_indices(cluster_ids)
    g_count = len(groups)
    # Per-cluster net discordant counts d_g = (# repair in g) - (# harm in g)
    d_g = np.asarray([int(np.sum(~b[idx] & a[idx])) - int(np.sum(b[idx] & ~a[idx])) for idx in groups], dtype=float)
    m_disc_g = np.asarray([int(np.sum(b[idx] ^ a[idx])) for idx in groups], dtype=float)
    total_disc = int(m_disc_g.sum())
    net = float(d_g.sum())
    if total_disc == 0 or g_count < 2:
        return dict(z=0.0, chi2=0.0, p=1.0, n_clusters=g_count, n_discordant=total_disc)
    # Uncentered H0 second moment (Z = sum d_g / sqrt(sum d_g^2); cf. Obuchowski, 1998):
    # Exact under symmetric cluster sign-flip H0: E[d_g] = 0 without finite-cluster centering.
    var_h0 = float(np.sum(np.square(d_g)))
    if var_h0 <= 0.0:
        return dict(z=0.0, chi2=0.0, p=1.0, n_clusters=g_count, n_discordant=total_disc)
    z = net / sqrt(var_h0)
    p = float(erfc(abs(z) / sqrt(2.0)))
    return dict(z=float(z), chi2=float(z * z), p=p, n_clusters=int(g_count), n_discordant=total_disc)


def exact_wilcoxon_signed_rank(differences: Sequence[float]) -> dict:
    """Exact two-sided conditional Wilcoxon signed-rank test via integer-doubled subset-sum DP."""
    vals = np.asarray(differences, dtype=float)
    vals = np.round(vals[np.isfinite(vals)], 12)
    nonzero = vals[vals != 0.0]
    n_nz = len(nonzero)
    if len(vals) == 0:
        return dict(p=None, n_paired=0, n_nonzero=0)
    if n_nz == 0:
        return dict(p=1.0, n_paired=int(len(vals)), n_nonzero=0)

    ordered = nonzero[np.argsort(np.abs(nonzero), kind="stable")]
    # Doubled mid-ranks are always positive integers: 2 * ((start + 1 + end) / 2) = start + 1 + end
    doubled_ranks: list[int] = []
    start = 0
    while start < n_nz:
        end = start + 1
        while end < n_nz and abs(ordered[end]) == abs(ordered[start]):
            end += 1
        doubled_ranks.extend([start + 1 + end] * (end - start))
        start = end

    total = sum(doubled_ranks)
    observed = sum(r for r, v in zip(doubled_ranks, ordered) if v > 0)
    cutoff = min(observed, total - observed)
    counts = np.zeros(cutoff + 1, dtype=object)
    counts[0] = 1
    extent = 0
    for r in doubled_ranks:
        hi = min(extent + r, cutoff)
        for k in range(hi, r - 1, -1):
            counts[k] += counts[k - r]
        extent = hi
    tail = int(sum(counts))
    p = min(1.0, 2.0 * tail / (2 ** n_nz))
    return dict(p=float(p), n_paired=int(len(vals)), n_nonzero=int(n_nz))


def cluster_paired_mean_test(
    before: Sequence[float],
    after: Sequence[float],
    cluster_ids: Sequence | None = None,
    n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Full paired comparison for item-level metric (binary accuracy or continuous margin/length).

    When `cluster_ids` is provided, primary inference (CI, LOTO, Wilcoxon, cluster-sum McNemar) is
    performed at the cluster level while preserving item-weighted overall point estimates,
    and reporting ICC / DEFF / N_eff transparently alongside item-level statistics.
    """
    xa = np.asarray(before, dtype=float)
    xb = np.asarray(after, dtype=float)
    if xa.shape != xb.shape:
        raise ValueError(f"Shape mismatch: {xa.shape} vs {xb.shape}")
    n = len(xa)
    if cluster_ids is None:
        cluster_ids = list(range(n))
    c_order, groups = _grouped_indices(cluster_ids)
    g_count = len(groups)

    delta_item = xb - xa
    est = float(np.mean(delta_item))
    rng_item = np.random.default_rng(seed)
    item_draws = rng_item.integers(0, n, size=(n_boot, n))
    ci_item = np.quantile(delta_item[item_draws].mean(axis=1), [0.025, 0.975]).tolist()

    # Cluster-level sums and sizes (exact for unequal cluster sizes: sum(sum_g) / sum(m_g))
    sum_g = np.asarray([float(delta_item[idx].sum()) for idx in groups], dtype=float)
    size_g = np.asarray([len(idx) for idx in groups], dtype=float)
    mean_g = sum_g / size_g

    rng_clus = np.random.default_rng(seed)
    clus_draws = rng_clus.integers(0, g_count, size=(n_boot, g_count))
    boot_clus = sum_g[clus_draws].sum(axis=1) / size_g[clus_draws].sum(axis=1)
    ci_clus = np.quantile(boot_clus, [0.025, 0.975]).tolist()

    # Leave-one-cluster-out (LOCO / LOTO) range
    if g_count >= 2:
        total_sum = float(sum_g.sum())
        total_n = float(size_g.sum())
        loto_vals = (total_sum - sum_g) / (total_n - size_g)
        loto_range = [float(loto_vals.min()), float(loto_vals.max())]
    else:
        loto_range = [est, est]

    diag = icc_and_deff(delta_item, cluster_ids)
    wilc_clus = exact_wilcoxon_signed_rank(mean_g)
    wilc_item = exact_wilcoxon_signed_rank(delta_item)

    result = dict(
        estimate=est,
        ci95_cluster=[float(ci_clus[0]), float(ci_clus[1])],
        ci95_item=[float(ci_item[0]), float(ci_item[1])],
        loto_range=loto_range,
        cluster_wilcoxon=wilc_clus,
        item_wilcoxon=wilc_item,
        cluster_diagnostics=diag,
        cluster_deltas=dict(zip(c_order, [float(x) for x in sum_g])),
    )
    # If inputs are binary {0, 1}, attach both exact unclustered McNemar and Obuchowski clustered McNemar
    if np.all(np.isin(xa, [0.0, 1.0])) and np.all(np.isin(xb, [0.0, 1.0])):
        ba, bb = xa.astype(bool), xb.astype(bool)
        result["mcnemar_unclustered"] = exact_mcnemar_unclustered(ba, bb)
        result["mcnemar_clustered_obuchowski"] = obuchowski_clustered_mcnemar(ba, bb, cluster_ids)
    return result


def cluster_paired_ratio_test(
    num_a: Sequence[float],
    den_a: Sequence[float],
    num_b: Sequence[float],
    den_b: Sequence[float],
    cluster_ids: Sequence | None = None,
    n_boot: int = DEFAULT_BOOT,
    n_perm_max_exact: int = 16,
    n_perm_mc: int = 50_000,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Exact estimand-matched paired ratio-of-sums test (e.g. hop 2+ misread rates).

    Fixes the estimand mismatch in legacy `module03/report.py` by testing the EXACT
    `pooled_delta = sum(num_b)/sum(den_b) - sum(num_a)/sum(den_a)` estimand via
    cluster-level arm-swap randomization (exact 2^G enumeration for G <= 16, or
    50,000-draw Monte Carlo sign-flip randomization with Phipson-Smyth (b+1)/(M+1)
    exact validity for G > 16), alongside cluster-level Wilcoxon on cluster rate deltas.
    """
    wa = np.asarray(num_a, dtype=float)
    na = np.asarray(den_a, dtype=float)
    wb = np.asarray(num_b, dtype=float)
    nb = np.asarray(den_b, dtype=float)
    n = len(wa)
    if not (len(na) == len(wb) == len(nb) == n):
        raise ValueError("Input numerator/denominator arrays must have equal length.")
    if cluster_ids is None:
        cluster_ids = list(range(n))
    _, groups = _grouped_indices(cluster_ids)
    g_count = len(groups)

    wa_g = np.asarray([float(wa[idx].sum()) for idx in groups], dtype=float)
    na_g = np.asarray([float(na[idx].sum()) for idx in groups], dtype=float)
    wb_g = np.asarray([float(wb[idx].sum()) for idx in groups], dtype=float)
    nb_g = np.asarray([float(nb[idx].sum()) for idx in groups], dtype=float)

    rate_a = float(wa_g.sum() / na_g.sum()) if na_g.sum() > 0 else np.nan
    rate_b = float(wb_g.sum() / nb_g.sum()) if nb_g.sum() > 0 else np.nan
    obs_delta = float(rate_b - rate_a)

    # Cluster-resampled bootstrap CI for pooled_delta
    rng = np.random.default_rng(seed)
    cdraws = rng.integers(0, g_count, size=(n_boot, g_count))
    da_boot = na_g[cdraws].sum(axis=1)
    db_boot = nb_g[cdraws].sum(axis=1)
    valid_boot = (da_boot > 0) & (db_boot > 0)
    boot_deltas = (
        wb_g[cdraws][valid_boot].sum(axis=1) / db_boot[valid_boot]
        - wa_g[cdraws][valid_boot].sum(axis=1) / da_boot[valid_boot]
    )
    ci_clus = np.quantile(boot_deltas, [0.025, 0.975]).tolist() if len(boot_deltas) else [None, None]

    # Cluster-level arm-swap randomization test for the EXACT pooled_delta estimand!
    # Under H0 of cluster-level arm exchangeability, within each cluster g, (wa_g, na_g) and (wb_g, nb_g)
    # swap with probability 1/2 independently across clusters.
    active = [
        g for g in range(g_count) if (wa_g[g] != wb_g[g]) or (na_g[g] != nb_g[g])
    ]
    g_act = len(active)
    if g_act == 0 or not np.isfinite(obs_delta):
        p_perm = 1.0
        perm_mode = "exact"
    elif g_act <= n_perm_max_exact:
        perm_mode = "exact"
        # Vectorized exact enumeration over all 2^g_act cluster swaps
        bits = ((np.arange(1 << g_act, dtype=np.uint32)[:, None] >> np.arange(g_act, dtype=np.uint32)) & 1).astype(bool)
        # Base sums from inactive clusters
        inact = [g for g in range(g_count) if g not in set(active)]
        base_wa = float(wa_g[inact].sum()) if inact else 0.0
        base_na = float(na_g[inact].sum()) if inact else 0.0
        base_wb = float(wb_g[inact].sum()) if inact else 0.0
        base_nb = float(nb_g[inact].sum()) if inact else 0.0

        wa_sub, na_sub = wa_g[active], na_g[active]
        wb_sub, nb_sub = wb_g[active], nb_g[active]

        perm_wa = base_wa + np.where(bits, wb_sub, wa_sub).sum(axis=1)
        perm_na = base_na + np.where(bits, nb_sub, na_sub).sum(axis=1)
        perm_wb = base_wb + np.where(bits, wa_sub, wb_sub).sum(axis=1)
        perm_nb = base_nb + np.where(bits, na_sub, nb_sub).sum(axis=1)
        perm_deltas = perm_wb / perm_nb - perm_wa / perm_na
        p_perm = float(np.mean(np.abs(perm_deltas) >= abs(obs_delta) - 1e-12))
    else:
        perm_mode = "monte_carlo_exact_valid"
        rng_p = np.random.default_rng(seed + 17)
        bits = rng_p.integers(0, 2, size=(n_perm_mc, g_count), dtype=bool)
        perm_wa = np.where(bits, wb_g, wa_g).sum(axis=1)
        perm_na = np.where(bits, nb_g, na_g).sum(axis=1)
        perm_wb = np.where(bits, wa_g, wb_g).sum(axis=1)
        perm_nb = np.where(bits, na_g, nb_g).sum(axis=1)
        perm_deltas = perm_wb / perm_nb - perm_wa / perm_na
        # Phipson & Smyth (2010) exact finite-sample Monte Carlo p-value: (1 + #{|T| >= |T_obs|}) / (M + 1)
        exceed = int(np.sum(np.abs(perm_deltas) >= abs(obs_delta) - 1e-12))
        p_perm = float((exceed + 1) / (n_perm_mc + 1))

    # Also compute cluster-level Wilcoxon on valid per-cluster rates
    valid_g = (na_g > 0) & (nb_g > 0)
    clus_rate_diff = wb_g[valid_g] / nb_g[valid_g] - wa_g[valid_g] / na_g[valid_g]
    wilc_clus = exact_wilcoxon_signed_rank(clus_rate_diff)

    # Complete-case item-level Wilcoxon (for backward comparison only)
    valid_i = (na > 0) & (nb > 0)
    item_rate_diff = wb[valid_i] / nb[valid_i] - wa[valid_i] / na[valid_i]
    wilc_item = exact_wilcoxon_signed_rank(item_rate_diff)

    return dict(
        rate_a=rate_a,
        rate_b=rate_b,
        pooled_delta=obs_delta,
        ci95_cluster=ci_clus,
        cluster_swap_perm_p=p_perm,
        cluster_swap_mode=perm_mode,
        n_active_clusters=int(g_act),
        cluster_wilcoxon=wilc_clus,
        complete_case_item_wilcoxon=wilc_item,
        n_comparable_items=int(valid_i.sum()),
    )


def holm_bonferroni(p_values: dict[str, float] | Sequence[float]) -> dict[str, dict] | list[float]:
    """Holm (1979) step-down FWER adjustment (valid under arbitrary dependence)."""
    if isinstance(p_values, dict):
        keys = list(p_values.keys())
        raw = np.asarray([p_values[k] for k in keys], dtype=float)
        adj = _holm_array(raw)
        return {
            k: dict(p_raw=float(r), p_holm=float(a), significant_05=bool(a < 0.05))
            for k, r, a in zip(keys, raw, adj)
        }
    raw = np.asarray(p_values, dtype=float)
    return _holm_array(raw).tolist()


def _holm_array(raw: np.ndarray) -> np.ndarray:
    m = len(raw)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(raw, kind="stable")
    sorted_p = raw[order]
    scaled = sorted_p * (m - np.arange(m))
    enforced = np.maximum.accumulate(scaled)
    enforced = np.minimum(1.0, enforced)
    out = np.empty(m, dtype=float)
    out[order] = enforced
    return out


def benjamini_hochberg(p_values: dict[str, float] | Sequence[float]) -> dict[str, dict] | list[float]:
    """Benjamini-Hochberg (1995) step-up FDR adjustment."""
    if isinstance(p_values, dict):
        keys = list(p_values.keys())
        raw = np.asarray([p_values[k] for k in keys], dtype=float)
        adj = _bh_array(raw)
        return {
            k: dict(p_raw=float(r), q_bh=float(a), significant_05=bool(a < 0.05))
            for k, r, a in zip(keys, raw, adj)
        }
    raw = np.asarray(p_values, dtype=float)
    return _bh_array(raw).tolist()


def _bh_array(raw: np.ndarray) -> np.ndarray:
    m = len(raw)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(raw, kind="stable")
    sorted_p = raw[order]
    scaled = sorted_p * m / (np.arange(m) + 1)
    enforced = np.minimum.accumulate(scaled[::-1])[::-1]
    enforced = np.minimum(1.0, enforced)
    out = np.empty(m, dtype=float)
    out[order] = enforced
    return out
