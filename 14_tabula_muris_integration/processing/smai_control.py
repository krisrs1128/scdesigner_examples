"""Negative-control simulators and SMAI inputs.

A control simulator is a copy of a fitted simulator whose spatial (latent)
effects on the mean are scaled by a strength ``s``. The ``cell_type`` effects are
untouched, so ``s = 0`` keeps what cell types share and removes what the
latent coordinates share.
"""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scdesigner.transform import amplify

MODALITIES = ("rna", "atac")


def scale_latent(simulators: Mapping, strength: float) -> dict:
    """Copies of fitted simulators with the latent effects on the mean scaled.

    Parameters
    ----------
    simulators : mapping of str to SCD3Simulator
        Fitted simulators, one per modality.
    strength : float
        Multiplier ``s`` for every ``sp_mean`` coefficient. ``0`` removes the
        latent effects, ``1`` leaves the fitted model.

    Returns
    -------
    dict
        Scaled copies; the inputs are unchanged.
    """
    return {
        name: amplify(sim, strength - 1, "sp_mean", ".", "mean") for name, sim in simulators.items()
    }


def smai_input(adata, genes: Sequence[str], modality: str) -> np.ndarray:
    """Dense (genes, cells) float64 array in ``genes`` order, as SMAI expects.

    Parameters
    ----------
    adata : AnnData
        Cells by genes.
    genes : sequence of str
        Genes to keep, in the order of the returned rows.
    modality : str
        ``"rna"`` is transformed with ``log1p``; other modalities are unchanged.
    """
    x = adata[:, list(genes)].X
    x = x.toarray() if sparse.issparse(x) else np.asarray(x)
    x = x.astype(np.float64).T
    return np.log1p(x) if modality == "rna" else x


def choose_rows(index: pd.Index, n_cells: int | None, rng: np.random.Generator) -> np.ndarray:
    """Positions of ``n_cells`` rows drawn without replacement, or all rows in order."""
    if n_cells is None:
        return np.arange(len(index))
    return rng.choice(len(index), n_cells, replace=False)


def modality_seed(random_state: int, position: int) -> int:
    """Seed for one modality derived from ``random_state``."""
    return int(np.random.SeedSequence([random_state, position]).generate_state(1)[0])


def draw_inputs(simulators: Mapping, obs: Mapping, genes: Sequence[str], *, n_cells, random_state) -> dict:
    """Sample every modality at a random subset of its training rows.

    Parameters
    ----------
    simulators : mapping of str to SCD3Simulator
        Simulator per modality (real or control).
    obs : mapping of str to DataFrame
        Training covariates per modality: ``cell_type``, ``latent_1``, ``latent_2``.
    genes : sequence of str
        Genes to keep, in the order of the returned rows.
    n_cells : int or None
        Cells per modality; ``None`` uses every training row.
    random_state : int
        Seeds the row choice and the sampling.

    Returns
    -------
    dict of str to ndarray
        (genes, cells) arrays ready for SMAI.
    """
    out = {}
    for position, name in enumerate(MODALITIES):
        seed = modality_seed(random_state, position)
        rows = choose_rows(obs[name].index, n_cells, np.random.default_rng(seed))
        np.random.seed(seed)
        torch.manual_seed(seed)
        out[name] = smai_input(simulators[name].sample(obs=obs[name].iloc[rows]), genes, name)
    return out


def real_inputs(training, genes: Sequence[str], *, n_cells, random_state) -> dict:
    """The same row choice as :func:`draw_inputs`, taken from the training data.

    Parameters
    ----------
    training : MuData
        Training data with one modality per entry of ``rna`` and ``atac``.
    genes : sequence of str
        Genes to keep, in the order of the returned rows.
    n_cells : int or None
        Cells per modality; ``None`` uses every cell.
    random_state : int
        Seeds the row choice.

    Returns
    -------
    dict of str to ndarray
        (genes, cells) arrays with the same preprocessing as simulated data.
    """
    out = {}
    for position, name in enumerate(MODALITIES):
        adata = training.mod[name]
        rng = np.random.default_rng(modality_seed(random_state, position))
        rows = choose_rows(adata.obs_names, n_cells, rng)
        out[name] = smai_input(adata[rows], genes, name)
    return out
