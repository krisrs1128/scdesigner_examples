"""Tiny source files in the layout of the real downloads."""

import gzip

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.io import mmwrite


def tm_labels(path, cells):
    rows = [{"cell": c, "tissue": "Liver", "cell_ontology_class": "Hepatocyte"} for c in cells]
    pd.DataFrame(rows).to_csv(path, index=False)


@pytest.fixture
def facs(tmp_path):
    """Two tissues, three cells; 'unlabelled' has no annotation."""
    (tmp_path / "FACS").mkdir()
    for tissue, cells in [("Liver", ["A1.x", "B1.x"]), ("Heart", ["C1.x", "unlabelled"])]:
        counts = pd.DataFrame([[1] * len(cells), [0] * len(cells)], index=["Gene1", "Gene2"], columns=cells)
        counts.to_csv(tmp_path / "FACS" / f"{tissue}-counts.csv")
    tm_labels(tmp_path / "labels.csv", ["A1.x", "B1.x", "C1.x"])
    return tmp_path, tmp_path / "labels.csv"


@pytest.fixture
def droplet(tmp_path):
    """Two libraries sharing a barcode; 'GGGG-1' has no annotation."""
    for library, barcodes in [("Liver-10X_P1_1", ["AAAA-1", "GGGG-1"]), ("Liver-10X_P1_2", ["AAAA-1"])]:
        folder = tmp_path / "droplet" / library
        folder.mkdir(parents=True)
        (folder / "barcodes.tsv").write_text("\n".join(barcodes) + "\n")
        (folder / "genes.tsv").write_text("g1\tGene1\ng2\tGene2\n")
        mmwrite(str(folder / "matrix.mtx"), sparse.csc_matrix(np.ones((2, len(barcodes)), dtype=int)))
    tm_labels(tmp_path / "labels.csv", ["10X_P1_1_AAAA", "10X_P1_2_AAAA"])
    return tmp_path, tmp_path / "labels.csv"


@pytest.fixture
def atac_files(tmp_path):
    with gzip.open(tmp_path / "counts.mtx.gz", "wb") as f:
        mmwrite(f, sparse.csc_matrix(np.array([[1, 0], [0, 1]])))
    (tmp_path / "cells.txt").write_text("c1\nc2\n")
    (tmp_path / "genes.txt").write_text("GENE1\nGENE2\n")
    pd.DataFrame(
        {"cell": ["c1", "c2"], "tissue": ["Liver", "Heart"], "cell_label": ["Hepatocyte", "unknown"]}
    ).to_csv(tmp_path / "labels.txt", sep="\t", index=False)
    return [tmp_path / n for n in ("counts.mtx.gz", "cells.txt", "genes.txt", "labels.txt")]


def make_adata(prefix, tissue, cell_type, eligible=None, genes=("GENE1", "GENE2")):
    n = len(tissue)
    obs = pd.DataFrame({"tissue": tissue, "cell_type": cell_type}, index=[f"{prefix}:{i}" for i in range(n)])
    if eligible is not None:
        obs["scjoint_eligible"] = eligible
    X = sparse.csr_matrix(np.arange(n * len(genes)).reshape(n, len(genes)) % 3)
    return ad.AnnData(X, obs=obs, var=pd.DataFrame(index=list(genes)))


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
