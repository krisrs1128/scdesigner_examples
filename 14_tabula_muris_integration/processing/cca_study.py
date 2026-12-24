"""Power study: canonical correlation between matched RNA and ATAC cells.

Each run draws cells for both modalities, matches them (see
:mod:`processing.matching`), removes cell type and sequencing depth from each
modality, and records the first canonical correlation across matched pairs.
Simulated runs come from copies of the fitted simulators whose latent effects are
scaled by ``s``. The null is ``s = 0``; larger correlations are evidence against it.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import linalg, sparse
from scdesigner.transform import amplify
from tqdm.auto import tqdm

from .matching import match_samples

MODALITIES = ("rna", "atac")
DEPTH = {"rna": "log_total_counts", "atac": "log_accessible_peaks"}
REAL, SIM = 0, 1


def scale_latent(simulators: Mapping, strength: float) -> dict:
    """Copies of fitted simulators with every latent effect on the mean scaled.

    ``strength=0`` removes the latent effects and ``1`` leaves the fitted model.
    """
    return {
        name: amplify(sim, strength - 1, "sp_mean", ".", "mean") for name, sim in simulators.items()
    }


def model_input(adata, genes: Sequence[str], modality: str) -> np.ndarray:
    """Dense (cells, genes) array in ``genes`` order; RNA is ``log1p`` transformed."""
    x = adata[:, list(genes)].X
    x = x.toarray() if sparse.issparse(x) else np.asarray(x)
    x = x.astype(np.float64)
    return np.log1p(x) if modality == "rna" else x


def choose_rows(n: int, n_cells: int | None, seed: int) -> np.ndarray:
    """Positions of ``n_cells`` rows drawn without replacement, or all rows in order."""
    if n_cells is None:
        return np.arange(n)
    return np.random.default_rng(seed).choice(n, n_cells, replace=False)


def derived_seed(*key: int) -> int:
    """One seed from several integers."""
    return int(np.random.SeedSequence(list(key)).generate_state(1)[0])


def draw_inputs(simulators: Mapping, obs: Mapping, genes: Sequence[str], *, n_cells, random_state) -> dict:
    """Simulate each modality at a random subset of its training covariates.

    Returns ``{modality: (values, obs)}`` with ``values`` of shape (cells, genes).
    """
    out = {}
    for position, name in enumerate(MODALITIES):
        seed = derived_seed(random_state, position)
        cells = obs[name].iloc[choose_rows(len(obs[name]), n_cells, seed)]
        np.random.seed(seed)
        torch.manual_seed(seed)
        out[name] = (model_input(simulators[name].sample(obs=cells), genes, name), cells)
    return out


def real_inputs(training, genes: Sequence[str], *, n_cells, random_state) -> dict:
    """Like :func:`draw_inputs`, but using observed cells from ``training``."""
    out = {}
    for position, name in enumerate(MODALITIES):
        adata = training.mod[name]
        rows = choose_rows(adata.n_obs, n_cells, derived_seed(random_state, position))
        out[name] = (model_input(adata[rows], genes, name), adata.obs.iloc[rows])
    return out


def residualize(x: np.ndarray, obs: pd.DataFrame, covariates: Sequence[str] = ()) -> np.ndarray:
    """Residuals of each column of ``x`` after regressing on cell type and ``covariates``."""
    design = pd.get_dummies(obs["cell_type"].astype(str)).to_numpy(float)
    if covariates:
        design = np.c_[design, obs[list(covariates)].to_numpy(float)]
    return x - design @ np.linalg.lstsq(design, x, rcond=None)[0]


def left_singular_vectors(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(u, d)`` of the thin SVD, using LAPACK ``gesvd`` if ``gesdd`` fails.

    Apple Accelerate's ``gesdd`` can fail to converge on finite matrices.
    """
    try:
        u, d, _ = np.linalg.svd(x, full_matrices=False)
    except np.linalg.LinAlgError:
        u, d, _ = linalg.svd(x, full_matrices=False, lapack_driver="gesvd")
    return u, d


def top_canonical_correlation(a: np.ndarray, b: np.ndarray, n_components: int = 20) -> float:
    """First canonical correlation between the leading principal components of ``a`` and ``b``.

    Rows of ``a`` and ``b`` are paired observations.
    """
    bases = [left_singular_vectors(x - x.mean(axis=0))[0][:, :n_components] for x in (a, b)]
    return float(min(1.0, left_singular_vectors(bases[0].T @ bases[1])[1][0]))


def matched_cca(inputs: Mapping, *, n_components=20, depth=DEPTH, **match_options) -> float:
    """Match the two modalities and correlate them across the matched pairs.

    Parameters
    ----------
    inputs : mapping
        Output of :func:`draw_inputs` or :func:`real_inputs`.
    n_components : int
        Principal components per modality entering the CCA.
    depth : mapping of str to str
        Depth column of each modality's ``obs`` to regress out, if any.
    **match_options
        Passed to :func:`processing.matching.match_samples`.
    """
    (rna, rna_obs), (atac, atac_obs) = inputs["rna"], inputs["atac"]
    m = match_samples(rna.T, atac.T, **match_options)
    matched = []
    for name, values, obs, index in [("rna", rna, rna_obs, m.index1), ("atac", atac, atac_obs, m.index2)]:
        covariates = [depth[name]] if name in depth else []
        matched.append(residualize(values[index], obs.iloc[index], covariates))
    return top_canonical_correlation(*matched, n_components=n_components)


def run_study(
    simulators, obs, training, genes, *, levels=(0, 0.25, 0.5, 0.75, 1), n_draws=100,
    n_real=100, n_cells=2000, random_state=1, cache=None, **options,
) -> pd.DataFrame:
    """Compute the matched canonical correlation on real and simulated data.

    Parameters
    ----------
    simulators : mapping of str to Simulator
        Fitted simulators for ``rna`` and ``atac``.
    obs : mapping of str to DataFrame
        Training covariates per modality, including latent coordinates.
    training : MuData
        Observed data with modalities ``rna`` and ``atac``.
    genes : sequence of str
        Shared genes, in the order used for every run.
    levels : sequence of float
        Latent strengths to simulate; ``0`` is the null.
    n_draws, n_real : int
        Runs per level and runs on the real data.
    n_cells : int or None
        Cells per modality and run; ``None`` uses every cell.
    random_state : int
        Seeds every run.
    cache : path-like, optional
        CSV receiving each finished run. Runs already in it are skipped. Delete
        it after changing any setting other than the run counts and levels.
    **options
        Passed to :func:`matched_cca`.

    Returns
    -------
    DataFrame
        One row per run: ``source``, ``s`` (NaN for real), ``draw``, ``cc``.
    """
    def key(source, s, draw):
        return (source, -1 if source == "real" else int(round(1000 * s)), int(draw))

    cached = None
    if cache is not None and Path(cache).exists():
        cached = pd.read_csv(cache, float_precision="round_trip")
    rows = [] if cached is None else cached.to_dict("records")
    done = {key(r["source"], r["s"], r["draw"]) for r in rows}

    plan = [("real", np.nan, d) for d in range(n_real)]
    plan += [("sim", float(s), d) for s in levels for d in range(n_draws)]
    controls = {}
    for source, s, draw in tqdm([p for p in plan if key(*p) not in done], desc="CCA runs"):
        if source == "real":
            seed = derived_seed(random_state, REAL, 0, draw)
            inputs = real_inputs(training, genes, n_cells=n_cells, random_state=seed)
        else:
            if s not in controls:
                controls[s] = scale_latent(simulators, s)
            seed = derived_seed(random_state, SIM, int(round(1000 * s)), draw)
            inputs = draw_inputs(controls[s], obs, genes, n_cells=n_cells, random_state=seed)
        row = {"source": source, "s": s, "draw": draw, "cc": matched_cca(inputs, random_state=seed, **options)}
        if cache is not None:
            path = Path(cache)
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["source", "s", "draw"]).reset_index(drop=True)


def p_value(real: float, null: Sequence[float]) -> float:
    """``(1 + #{null >= real}) / (1 + len(null))``."""
    null = np.asarray(null, dtype=float)
    return float((1 + np.sum(null >= real)) / (1 + null.size))


def power_table(study: pd.DataFrame, alpha: float = 0.05) -> pd.Series:
    """Share of runs at each ``s`` above the ``1 - alpha`` quantile of the ``s = 0`` runs."""
    sim = study[study["source"] == "sim"]
    cutoff = np.quantile(sim.loc[sim["s"] == 0, "cc"], 1 - alpha)
    return sim.groupby("s")["cc"].agg(lambda cc: float(np.mean(cc > cutoff))).rename("power")
