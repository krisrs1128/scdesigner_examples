"""Summaries of observed, simulated and fitted data for the notebook."""

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def assay(data):
    """Dense measurements for these small diagnostic tables only."""
    return data.X.toarray() if sparse.issparse(data.X) else np.asarray(data.X)


def compare_features(observed, simulated, genes):
    """Per-gene mean and detection rate of observed and simulated data.

    ``observed`` and ``simulated`` are MuData objects whose modalities have
    ``genes`` as columns. RNA values are ``log1p`` transformed first.
    """
    tables = []
    for name, data in observed.mod.items():
        observed_values, simulated_values = assay(data), assay(simulated.mod[name])
        if name == "rna":
            observed_values, simulated_values = np.log1p(observed_values), np.log1p(simulated_values)

        tables.append(pd.DataFrame({
            "gene": genes, "modality": name,
            "observed_mean": observed_values.mean(axis=0),
            "simulated_mean": simulated_values.mean(axis=0),
            "observed_detection": (observed_values > 0).mean(axis=0),
            "simulated_detection": (simulated_values > 0).mean(axis=0),
        }))

    return pd.concat(tables, ignore_index=True)


def predicted_adata(mean, obs, genes):
    """Fitted means as AnnData, with the latent coordinates for plotting."""
    return ad.AnnData(
        X=mean,
        obs=obs[["latent_1", "latent_2"]].copy(),
        var=pd.DataFrame(index=genes),
    )
