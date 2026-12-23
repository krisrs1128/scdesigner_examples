"""Simulated negative-control study for SMAI alignability.

Real and simulated (RNA, ATAC) datasets are each run through SMAI. Simulated
datasets come from copies of the fitted simulators whose latent effects are
scaled by ``s``; ``s = 0`` is the control. A smaller statistic means more
aligned.
"""

import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .smai import smai_statistics
from .smai_control import draw_inputs, real_inputs, scale_latent

STATISTICS = ("s0_auto", "s0_fixed", "s1")
REAL, SIM, PILOT = 0, 1, 2


def control_p_value(real: float, reference: Sequence[float], tail: str = "lower") -> float:
    """Share of the reference at least as extreme as ``real``, counting ``real`` itself.

    Parameters
    ----------
    real : float
        Statistic of the real data.
    reference : sequence of float
        Statistics simulated under the null.
    tail : {"lower", "upper"}
        Which side counts as extreme: values ``<= real`` or ``>= real``.

    Returns
    -------
    float
        ``(1 + #{extreme reference values}) / (1 + len(reference))``.
    """
    reference = np.asarray(reference, dtype=float)
    extreme = reference >= real if check_tail(tail) == "upper" else reference <= real
    return float((1 + np.sum(extreme)) / (1 + reference.size))


def check_tail(tail: str) -> str:
    """Return ``tail`` if it is ``"lower"`` or ``"upper"``."""
    if tail not in ("lower", "upper"):
        raise ValueError("tail must be 'lower' or 'upper'")
    return tail


def power_at(
    reference: Sequence[float], alternative: Sequence[float], alpha: float = 0.05, tail: str = "lower"
) -> float:
    """Share of ``alternative`` strictly beyond the level-``alpha`` cutoff of ``reference``.

    The cutoff is the ``alpha`` quantile for ``tail="lower"`` and the
    ``1 - alpha`` quantile for ``tail="upper"``.
    """
    reference = np.asarray(reference, dtype=float)
    alternative = np.asarray(alternative, dtype=float)
    if check_tail(tail) == "upper":
        return float(np.mean(alternative > np.quantile(reference, 1 - alpha)))
    return float(np.mean(alternative < np.quantile(reference, alpha)))


def fixed_k(k_auto: Sequence[int], cap: int = 30) -> int:
    """Median of the estimated K values, capped at ``cap``."""
    return min(cap, int(np.median(k_auto)))


def run_seed(random_state: int, kind: int, s: float, draw: int) -> int:
    """Seed for one run, shared by the cell draw and SMAI."""
    key = [random_state, kind, int(round(1000 * s)), draw]
    return int(np.random.SeedSequence(key).generate_state(1)[0])


def key_of(source: str, s: float, draw: int) -> tuple:
    """Hashable run key; real runs have no level."""
    return (source, -1 if source == "real" else int(round(1000 * s)), int(draw))


def read_cache(cache) -> pd.DataFrame | None:
    """Finished runs from the cache file, or None if there is none."""
    if cache is None or not Path(cache).exists():
        return None
    return pd.read_csv(cache, float_precision="round_trip")


def append_row(cache, row: dict) -> None:
    """Append one run to the cache file, writing the header the first time."""
    path = Path(cache)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def run_study(
    simulators, obs, training, genes, *, levels=(0, 0.25, 0.5, 0.75, 1), n_draws=100,
    n_real=100, n_pilot=10, n_cells=500, K1=10, sensitivity=(5, 20), random_state=1,
    cache=None, **match_options,
) -> pd.DataFrame:
    """Run SMAI on real data and on control simulations at each latent strength.

    Parameters
    ----------
    simulators : mapping of str to SCD3Simulator
        Fitted simulators for ``rna`` and ``atac``.
    obs : mapping of str to DataFrame
        Training covariates per modality (``cell_type``, ``latent_1``, ``latent_2``).
    training : MuData
        Training data, with modalities ``rna`` and ``atac``.
    genes : sequence of str
        Shared genes, in the order used for every source.
    levels : sequence of float
        Latent strengths ``s`` to simulate; ``0`` is the control.
    n_draws, n_real : int
        Runs per level and number of runs on the real data.
    n_pilot : int
        Extra real runs used only to choose the fixed ``K``.
    n_cells : int or None
        Cells per modality and run; ``None`` uses every training cell.
    K1, sensitivity
        See :func:`processing.smai.smai_statistics`.
    random_state : int
        Seeds every run.
    cache : path-like, optional
        CSV file that receives each finished run. Runs already in it are
        skipped, so an interrupted study resumes. Delete it after changing any
        setting other than the run counts.
    **match_options
        Passed to :func:`processing.smai.match_samples` (for example ``prop_align``).

    Returns
    -------
    DataFrame
        One row per run: ``source``, ``s`` (NaN for real), ``draw``,
        ``K_fixed``, the statistics, and ``seconds``.
    """
    cached = read_cache(cache)
    done = set() if cached is None else {key_of(*r) for r in zip(cached["source"], cached["s"], cached["draw"])}
    rows = [] if cached is None else cached.to_dict("records")

    if cached is not None and len(cached):
        k_fixed = int(cached["K_fixed"].iloc[0])
    else:
        pilot = []
        for draw in range(n_pilot):
            seed = run_seed(random_state, PILOT, 0, draw)
            data = real_inputs(training, genes, n_cells=n_cells, random_state=seed)
            out = smai_statistics(
                data["rna"], data["atac"], K=None, K1=K1, sensitivity=sensitivity,
                random_state=seed, **match_options,
            )
            pilot.append(out["K_auto"])
        k_fixed = fixed_k(pilot)

    plan = [("real", np.nan, d) for d in range(n_real)]
    plan += [("sim", float(s), d) for s in levels for d in range(n_draws)]
    todo = [item for item in plan if key_of(*item) not in done]
    controls = {}
    for source, s, draw in tqdm(todo, desc="SMAI runs"):
        start = time.perf_counter()
        if source == "real":
            seed = run_seed(random_state, REAL, 0, draw)
            data = real_inputs(training, genes, n_cells=n_cells, random_state=seed)
        else:
            if s not in controls:
                controls[s] = scale_latent(simulators, s)
            seed = run_seed(random_state, SIM, s, draw)
            data = draw_inputs(controls[s], obs, genes, n_cells=n_cells, random_state=seed)
        out = smai_statistics(
            data["rna"], data["atac"], K=k_fixed, K1=K1, sensitivity=sensitivity,
            random_state=seed, **match_options,
        )
        row = {"source": source, "s": s, "draw": draw, "K_fixed": k_fixed, **out,
               "seconds": time.perf_counter() - start}
        if cache is not None:
            append_row(cache, row)
        rows.append(row)

    table = pd.DataFrame(rows)
    return table.sort_values(["source", "s", "draw"], na_position="last").reset_index(drop=True)


def null_runs(results: pd.DataFrame, null_s: float) -> pd.DataFrame:
    """Simulated runs at the null strength ``null_s``."""
    runs = results[(results["source"] == "sim") & np.isclose(results["s"], null_s)]
    if runs.empty:
        raise ValueError(f"no simulated runs at s = {null_s}")
    return runs


def real_p_values(
    results: pd.DataFrame, statistics=STATISTICS, *, null_s: float = 0, tail: str = "lower"
) -> pd.Series:
    """P-value of the median real statistic against the runs at ``s = null_s``."""
    real = results[results["source"] == "real"]
    null = null_runs(results, null_s)
    return pd.Series(
        {name: control_p_value(real[name].median(), null[name], tail) for name in statistics}
    )


def power_table(
    results: pd.DataFrame, alpha: float = 0.05, statistics=STATISTICS, *,
    null_s: float = 0, tail: str = "lower",
) -> pd.DataFrame:
    """Rejection rate at level ``alpha`` of each statistic at every simulated ``s``.

    The cutoff comes from the runs at ``s = null_s``; see :func:`power_at`.
    """
    sim = results[results["source"] == "sim"]
    null = null_runs(results, null_s)
    table = {
        name: {s: power_at(null[name], group[name], alpha, tail) for s, group in sim.groupby("s")}
        for name in statistics
    }
    out = pd.DataFrame(table)
    out.index.name = "s"
    return out


def asymptotic_rejection(results: pd.DataFrame, alpha: float = 0.05) -> pd.Series:
    """Share of runs whose fixed-K asymptotic p-value is below ``alpha``, by ``s``.

    The real runs appear under ``"real"``. Rejection here means the chi-square
    test rejects alignability.
    """
    sim = results[results["source"] == "sim"]
    out = {s: float((g["p_fixed"] < alpha).mean()) for s, g in sim.groupby("s")}
    real = results[results["source"] == "real"]
    out["real"] = float((real["p_fixed"] < alpha).mean())
    return pd.Series(out)
