"""Python port of the SMAI alignability test.

Ported from ``align`` and its nested ``align.test`` in
https://github.com/rongstat/SMAI (``R/SMAI-fun2.R``, MIT license). Reference:
Ma, Sun, Donoho and Zou (2024), PNAS 121(10), e2313719121.
Reference commit: f237aecf249de32861a40cd69ed8e97675ec5332.

Differences from the R original:

* The z-scores and chi-square statistic are returned, not only the asymptotic
  p-value, so that a simulated reference distribution can replace the
  chi-square null.
* ``K`` (the number of eigenvalues compared) can be fixed, because the
  original re-estimates it on every call.
* Integrated data are not returned, and indices are 0-based.
* The matched samples are exposed (``match_samples``) so several statistics
  can be computed from the same matching.
* ``denoise="screeNOT"`` is not supported.
"""

import warnings
from typing import NamedTuple

import numpy as np
from scipy.sparse.linalg import svds
from scipy.spatial.distance import cdist
from scipy.stats import chi2


def top_svd(x, k):
    """Leading ``k`` singular triplets (u, d, v) in decreasing order."""
    if k >= min(x.shape):
        u, d, vt = np.linalg.svd(x, full_matrices=False)
        return u[:, :k], d[:k], vt[:k].T
    u, d, vt = svds(x, k=k, random_state=0)  # ARPACK's start vector is random otherwise
    order = np.argsort(d)[::-1]
    return u[:, order], d[order], vt[order].T


def center(x):
    """Subtract each row's mean."""
    return x - x.mean(axis=1, keepdims=True)


def scree_rank(d, cutoff):
    """Last position where consecutive singular values drop by more than ``cutoff``."""
    jumps = np.nonzero(d[:-1] / d[1:] > cutoff)[0]
    if jumps.size == 0:
        raise ValueError("cutoff too large")
    return int(jumps.max()) + 1


def count_spikes(lam, n, p, cutoff_t):
    """Estimate the number of spiked eigenvalues from successive ratios."""
    small = np.nonzero(lam < 1e-3)[0]
    r0 = min(int(small[0]), 30) if small.size else min(n, p)
    jumps = np.nonzero(lam[: r0 - 1] / lam[1:r0] > cutoff_t)[0]
    if jumps.size == 0:
        warnings.warn("smaller cutoff_t recommended")
        return r0
    return int(jumps.max()) + 1


def alignment_test(a, b, *, K=None, cutoff_t=1.5):
    """SMAI-test statistic comparing leading eigenvalues of two matched samples.

    Parameters
    ----------
    a, b : ndarray, shape (cells, genes)
        Row-centered matched samples (``align.test``'s ``data1`` and ``data2``).
        Eigenvalues are those of the cells-by-cells Gram matrices over genes.
    K : int, optional
        Number of eigenvalues compared. Estimated from ``a`` and ``b`` if None.
    cutoff_t : float
        Eigenvalue-ratio threshold used to estimate ``K``.

    Returns
    -------
    dict with ``z`` (length ``K``), ``K``, ``statistic`` (sum of squared
    z-scores) and ``p_value`` (asymptotic chi-square with ``K`` degrees of
    freedom).
    """
    p, n = a.shape
    lam1 = np.linalg.svd(a, compute_uv=False) ** 2 / n
    lam2 = np.linalg.svd(b, compute_uv=False) ** 2 / n

    if K is None:
        K = min(count_spikes(lam1, n, p, cutoff_t), count_spikes(lam2, n, p, cutoff_t))
    if K == 1:
        warnings.warn("cutoff_t too small, using K=2")
        K = 2

    lam1 = lam1 * lam2[:K].sum() / lam1[:K].sum()
    gamma = p / n

    def asymptotic_variance(lam):
        tail = lam[K:]
        var = np.empty(K)
        for i in range(K):
            z = lam[i]
            m = -(1 - gamma) / z + np.sum(1 / (tail - z)) / lam.size
            m_prime = -(1 - gamma) / z**2 + np.sum(1 / (tail - z) ** 2) / lam.size
            alpha = -1 / m
            psi = 1 / alpha**2 / m_prime
            var[i] = 2 * alpha**2 * psi
        return var

    z = np.sqrt(n) * (lam1[:K] - lam2[:K]) / np.sqrt(
        asymptotic_variance(lam1) + asymptotic_variance(lam2)
    )
    statistic = float(np.sum(z**2))
    return {"z": z, "K": K, "statistic": statistic, "p_value": float(chi2.sf(statistic, K))}


# Spectral alignment ###########################################################


def scree_denoise(x, r_max, cutoff):
    """Truncated SVD reconstruction at the scree rank; returns (denoised, rank)."""
    u, d, v = top_svd(x, r_max)
    r = scree_rank(d, cutoff)
    return (u[:, :r] * d[:r]) @ v[:, :r].T, r


def denoise_pair(data1, data2, r_max, cutoff, denoise):
    """Denoise both datasets; returns (data1_d, data2_d, r0)."""
    if denoise == "none":
        return data1, data2, r_max
    if denoise != "scree":
        raise ValueError("denoise must be 'scree' or 'none'")
    data1_d, r1 = scree_denoise(data1, r_max, cutoff)
    data2_d, r2 = scree_denoise(data2, r_max, cutoff)
    return data1_d, data2_d, min(r1, r2)


def draw_cells(n, prop, rng, pool=None):
    """Random subset of ``int(n * prop)`` cells, from ``pool`` if given."""
    pool = np.arange(n) if pool is None else np.asarray(pool)
    if n * prop > pool.size:
        raise ValueError("not enough cells to draw; prop_align or prop_inf too large")
    return rng.choice(pool, int(n * prop), replace=False)


def match_sample_sizes(cells1, cells2, rng):
    """Subsample the larger set (columns) so both have the same number of cells."""
    n1, n2 = cells1.shape[1], cells2.shape[1]
    if n1 >= n2:
        return cells1[:, rng.choice(n1, n2, replace=False)], cells2
    return cells1, cells2[:, rng.choice(n2, n1, replace=False)]


class Step(NamedTuple):
    """One round of sample- and feature-space rotation."""

    rot: np.ndarray  # feature rotation
    beta: float  # scale
    gamma: np.ndarray  # mean of the second dataset's cells
    gamma_pair: np.ndarray  # mean of the first dataset's cells
    res: np.ndarray  # residuals after mapping dataset 1 to dataset 2
    res_pair: np.ndarray  # residuals after mapping dataset 2 to dataset 1


def procrustes_step(cells1, cells2, prev_rot, r0):
    """Rotate the sample space, then the feature space, with rank-``r0`` SVDs."""
    c1, c2 = center(cells1), center(cells2)
    start = c1 if prev_rot is None else prev_rot.T @ c1

    # sample space
    prod = start.T @ c2
    u, _, v = top_svd(prod, min(r0, *prod.shape))
    rot_samples = u @ v.T
    reg1 = cells1 @ rot_samples
    reg2 = cells2 @ rot_samples.T

    # feature space
    prod2 = center(reg1) @ c2.T
    u2, _, v2 = top_svd(prod2, min(r0, *prod2.shape))
    rot = u2 @ v2.T
    reg1 = rot.T @ center(reg1)
    reg2 = rot @ center(reg2)

    beta = np.sum(reg1 * c2) / np.sum(reg1**2)
    return Step(
        rot, beta, cells2.mean(axis=1), cells1.mean(axis=1),
        beta * reg1 - c2, reg2 - c1 * beta,
    )


def preferred_direction(dir_map, dist, dist_pair):
    """Mapping direction for one iteration: '1to2', '2to1', or None for a tie under 'auto'."""
    if dir_map == "auto":
        if dist == dist_pair:
            return None
        return "1to2" if dist < dist_pair else "2to1"
    return dir_map


def trim(kept, residuals, outlier_cut):
    """Drop cells whose residual exceeds ``outlier_cut`` times the mean of the better half."""
    cost = np.sum(residuals**2, axis=0)
    bar = np.sort(cost)[: cost.size // 2].mean() * outlier_cut
    return kept[cost <= bar]


class Alignment(NamedTuple):
    """Final state of the spectral alignment."""

    cells1: np.ndarray  # kept aligned cells of dataset 1
    cells2: np.ndarray  # kept aligned cells of dataset 2
    step: Step  # the last rotation computed
    forward: bool  # True if dataset 1 is mapped onto dataset 2
    proc_dist: np.ndarray
    proc_dist_pair: np.ndarray


def spectral_alignment(sub1, sub2, *, r0, t, dir_map, outlier_cut):
    """Iterate Procrustes steps until the distance in the chosen direction stops improving."""
    kept1 = kept2 = np.arange(sub1.shape[1])
    dist, dist_pair = np.zeros(t), np.zeros(t)
    step = None
    for tt in range(t):
        step = procrustes_step(
            sub1[:, kept1], sub2[:, kept2], None if step is None else step.rot, r0
        )
        dist[tt], dist_pair[tt] = np.mean(step.res**2), np.mean(step.res_pair**2)
        if tt == 0:
            continue

        direction = preferred_direction(dir_map, dist[tt], dist_pair[tt])
        if direction is None:
            continue
        previous = dist[tt - 1] if direction == "1to2" else dist_pair[tt - 1]
        current = dist[tt] if direction == "1to2" else dist_pair[tt]
        if current >= previous:
            break
        kept2 = trim(kept2, step.res, outlier_cut)
        kept1 = trim(kept1, step.res_pair, outlier_cut)

    forward = preferred_direction(dir_map, dist[tt - 1], dist_pair[tt - 1]) == "1to2"
    return Alignment(
        sub1[:, kept1], sub2[:, kept2], step, forward, dist[: tt + 1], dist_pair[: tt + 1]
    )


# Matching held-out cells ######################################################


def random_neighbor(queries, pool, knn, rng, block=2000):
    """For each query column, a random one of its ``knn`` nearest pool columns.

    Distances are computed ``block`` queries at a time to bound memory; the
    random choices are drawn in one call, so blocking does not change results.
    """
    nearest = np.concatenate(
        [
            np.argpartition(cdist(queries[:, i : i + block].T, pool.T, "sqeuclidean"), knn - 1, axis=1)[:, :knn]
            for i in range(0, queries.shape[1], block)
        ]
    )
    return nearest[np.arange(queries.shape[1]), rng.integers(knn, size=queries.shape[1])]


def match_held_out(alignment, pool1, pool2, knn, rng):
    """Match held-out cells across datasets by mapping aligned cells between them.

    ``pool1`` and ``pool2`` are the (denoised) held-out cells. Returns the
    matched column indices into each pool.
    """
    s1, s2, step = alignment.cells1, alignment.cells2, alignment.step
    if alignment.forward:
        pick1 = random_neighbor(s1, pool1, knn, rng)
        mapped = step.beta * step.rot.T @ center(s1) + step.gamma[:, None]
        pick2 = random_neighbor(mapped, pool2, knn, rng)
    else:
        pick2 = random_neighbor(s2, pool2, knn, rng)
        mapped = step.rot @ center(s2) / step.beta + step.gamma_pair[:, None]
        pick1 = random_neighbor(mapped, pool1, knn, rng)
    return pick1, pick2


# Full test ####################################################################


class MatchedSamples(NamedTuple):
    """Matched held-out cells from two datasets."""

    cells1: np.ndarray  # row-centered, shape (cells, genes)
    cells2: np.ndarray  # row-centered, shape (cells, genes)
    proc_dist: np.ndarray
    proc_dist_pair: np.ndarray


def match_samples(
    data1, data2, *, sel1=None, sel2=None, r_max=200, t=5,
    dir_map="auto", outlier_cut=20, knn=30, prop_align=0.3, prop_inf=0.5,
    cutoff=1.001, denoise="scree", random_state=None,
):
    """Spectral alignment followed by matching of held-out cells.

    Parameters mirror R's ``align``. ``data1`` and ``data2`` are (genes, cells)
    arrays with the same genes. ``sel1`` and ``sel2`` are optional 0-based cell
    subsets for the alignment step.

    Returns
    -------
    MatchedSamples
        Row-centered matched samples, shape (cells, genes), and the Procrustes
        distances per iteration.
    """
    if prop_align + prop_inf > 1:
        raise ValueError("prop_align + prop_inf must not exceed 1")
    if t < 2:
        raise ValueError("t must be at least 2")
    if dir_map not in ("1to2", "2to1", "auto"):
        raise ValueError("dir_map must be '1to2', '2to1' or 'auto'")
    rng = np.random.default_rng(random_state)
    data1, data2 = np.asarray(data1, float), np.asarray(data2, float)
    n1, n2 = data1.shape[1], data2.shape[1]
    r_max = min(r_max, *data1.shape, *data2.shape)
    data1_d, data2_d, r0 = denoise_pair(data1, data2, r_max, cutoff, denoise)

    # align on one subset of cells
    id1 = draw_cells(n1, prop_align, rng, sel1)
    id2 = draw_cells(n2, prop_align, rng, sel2)
    sub1, sub2 = match_sample_sizes(data1_d[:, id1], data2_d[:, id2], rng)
    alignment = spectral_alignment(
        sub1, sub2, r0=r0, t=t, dir_map=dir_map, outlier_cut=outlier_cut
    )

    # match other cells
    held1 = draw_cells(n1, prop_inf, rng, np.setdiff1d(np.arange(n1), id1))
    held2 = draw_cells(n2, prop_inf, rng, np.setdiff1d(np.arange(n2), id2))
    pick1, pick2 = match_held_out(alignment, data1_d[:, held1], data2_d[:, held2], knn, rng)
    return MatchedSamples(
        center(data1[:, held1][:, pick1]).T,
        center(data2[:, held2][:, pick2]).T,
        alignment.proc_dist,
        alignment.proc_dist_pair,
    )


def log_spectrum_statistic(a, b, *, K1=10):
    """Sum of squared differences of the first ``K1`` log eigenvalues.

    Parameters
    ----------
    a, b : ndarray, shape (cells, genes)
        Row-centered matched samples.
    K1 : int
        Number of leading eigenvalues compared. The spectrum of ``a`` is first
        rescaled so that its leading ``K1`` eigenvalues sum to those of ``b``.

    Returns
    -------
    float
        The statistic; smaller means more similar spectra. Eigenvalues are
        floored at ``1e-12`` times the largest of ``b`` so rank-deficient
        samples give a finite value.
    """
    lam_a = np.linalg.svd(a, compute_uv=False) ** 2 / a.shape[1]
    lam_b = np.linalg.svd(b, compute_uv=False) ** 2 / b.shape[1]
    if K1 > min(lam_a.size, lam_b.size):
        raise ValueError("K1 exceeds the length of the spectrum")
    lam_a = lam_a * lam_b[:K1].sum() / lam_a[:K1].sum()
    floor = 1e-12 * lam_b[0]
    lam_a, lam_b = np.maximum(lam_a[:K1], floor), np.maximum(lam_b[:K1], floor)
    return float(np.sum((np.log(lam_a) - np.log(lam_b)) ** 2))


def smai_statistics(
    data1, data2, *, K=None, K1=10, sensitivity=(5, 20), cutoff_t=1.5, **match_options
):
    """Match two datasets once and compute every alignability statistic.

    Parameters
    ----------
    data1, data2 : ndarray, shape (genes, cells)
        Datasets with the same genes in the same order.
    K : int, optional
        Fixed number of eigenvalues for the fixed-K ``S0``. If None, the fixed
        entries are NaN.
    K1 : int
        Eigenvalues compared by ``S1``.
    sensitivity : sequence of int
        Further values of ``K1`` reported as ``s1_{k}``.
    cutoff_t : float
        Eigenvalue-ratio threshold for estimating K.
    **match_options
        Passed to :func:`match_samples`.

    Returns
    -------
    dict
        ``s0_auto``, ``K_auto``, ``p_auto`` (K estimated), ``s0_fixed``,
        ``p_fixed`` (K fixed), ``s1`` and one ``s1_{k}`` per ``sensitivity``.
    """
    m = match_samples(data1, data2, **match_options)
    auto = alignment_test(m.cells2, m.cells1, cutoff_t=cutoff_t)
    out = {"s0_auto": auto["statistic"], "K_auto": auto["K"], "p_auto": auto["p_value"]}
    if K is None:
        out.update(s0_fixed=np.nan, p_fixed=np.nan)
    else:
        fixed = alignment_test(m.cells2, m.cells1, K=K, cutoff_t=cutoff_t)
        out.update(s0_fixed=fixed["statistic"], p_fixed=fixed["p_value"])
    out["s1"] = log_spectrum_statistic(m.cells2, m.cells1, K1=K1)
    for k in sensitivity:
        out[f"s1_{k}"] = log_spectrum_statistic(m.cells2, m.cells1, K1=k)
    return out
