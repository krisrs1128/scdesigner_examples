"""Match cells across two datasets that share their genes.

Python port of the spectral alignment step of SMAI (``align`` in
https://github.com/rongstat/SMAI, ``R/SMAI-fun2.R``, MIT license; Ma, Sun,
Donoho and Zou (2024), PNAS 121(10), e2313719121; reference commit
f237aecf249de32861a40cd69ed8e97675ec5332). The SMAI hypothesis test is not
included. Indices are 0-based and ``denoise="screeNOT"`` is not supported.

The mapping direction is fixed by default. Under ``dir_map="auto"`` the two
directions often tie up to floating-point error.
"""

from typing import NamedTuple

import numpy as np
from scipy.sparse.linalg import svds
from scipy.spatial.distance import cdist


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


class MatchedSamples(NamedTuple):
    """Matched held-out cells from two datasets."""

    cells1: np.ndarray  # row-centered, shape (pairs, genes)
    cells2: np.ndarray  # row-centered, shape (pairs, genes)
    index1: np.ndarray  # column of data1 for each pair
    index2: np.ndarray  # column of data2 for each pair


def match_samples(
    data1, data2, *, sel1=None, sel2=None, r_max=200, t=5,
    dir_map="1to2", outlier_cut=20, knn=30, prop_align=0.3, prop_inf=0.5,
    cutoff=1.001, denoise="scree", random_state=None,
):
    """Spectral alignment followed by matching of held-out cells.

    Parameters mirror R's ``align``. ``data1`` and ``data2`` are (genes, cells)
    arrays with the same genes. ``sel1`` and ``sel2`` are optional 0-based cell
    subsets for the alignment step.

    Returns
    -------
    MatchedSamples
        Row-centered matched samples, shape (pairs, genes), and the column of
        each input behind every pair. A cell can appear in several pairs.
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
    index1, index2 = held1[pick1], held2[pick2]
    return MatchedSamples(
        center(data1[:, index1]).T,
        center(data2[:, index2]).T,
        index1,
        index2,
    )
