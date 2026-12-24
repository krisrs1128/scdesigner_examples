"""Shared fixtures."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def fitted_pair():
    """Fitted RNA and ATAC simulators on synthetic cells whose mean depends on ``latent_1``."""
    import types

    import torch
    from mudata import MuData
    from scdesigner.simulators import SpatialBernoulliCopula, SpatialNegBinCopula

    rng = np.random.default_rng(0)
    n, p = 200, 12
    genes = [f"g{i}" for i in range(p)]
    cell_type = pd.Categorical(rng.choice(["a", "b", "c"], n))
    cells = [f"c{i}" for i in range(n)]
    effect = rng.normal(size=p)
    shift = rng.normal(size=(3, p))
    coordinates, training_mods, fitted = {}, {}, {}
    settings = dict(spatial_cols=("latent_1", "latent_2"), basis="gp", mean_df=10, n_landmarks=20, lam=1)
    np.random.seed(0)
    torch.manual_seed(0)
    for name, family in [("rna", SpatialNegBinCopula), ("atac", SpatialBernoulliCopula)]:
        coords = pd.DataFrame(rng.normal(size=(n, 2)), index=cells, columns=["latent_1", "latent_2"])
        eta = 0.3 + shift[cell_type.codes] * 0.5 + np.outer(coords["latent_1"], effect)
        if name == "rna":
            x = rng.poisson(np.exp(eta)).astype(float)
        else:
            x = rng.binomial(1, 1 / (1 + np.exp(-eta))).astype(float)
        obs = pd.DataFrame({"cell_type": cell_type}, index=cells)
        adata = ad.AnnData(x, obs=obs, var=pd.DataFrame(index=genes))
        sim = family("~ cell_type", **settings)
        fit_data = adata.copy()
        fit_data.obs = obs.join(coords)
        sim.fit(fit_data, max_epochs=20, verbose=False)
        coordinates[name], training_mods[name], fitted[name] = coords, adata, sim
    return types.SimpleNamespace(
        simulators=fitted, coordinates=coordinates, training=MuData(training_mods), genes=genes
    )
