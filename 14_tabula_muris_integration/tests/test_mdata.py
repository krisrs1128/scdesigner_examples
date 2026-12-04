import muon as mu
import scipy.sparse
from processing.mdata import build_mdata
from conftest import make_adata


def test_mdata_round_trip_keeps_unpaired_modalities(tmp_path):
    rna = make_adata("rna", ["liver"], ["a"])
    atac = make_adata("atac", ["liver"], ["a"])
    mdata = build_mdata(rna, atac)
    mdata.write(tmp_path / "out.h5mu")
    restored = mu.read(tmp_path / "out.h5mu")
    assert restored.mod["rna"].obs_names.tolist() == ["rna:0"]
    assert restored.mod["atac"].obs_names.tolist() == ["atac:0"]
    assert scipy.sparse.issparse(restored.mod["rna"].X)
    assert restored.uns["source_studies"] == {
        "rna": "Tabula Muris FACS and droplet data for gene expression",
        "atac": "Cusanovich mouse atlas, binarized gene activity from gene accessibility",
    }
    assert restored.uns["modelling_distributions"] == {
        "rna": "negative_binomial",
        "atac": "bernoulli",
    }
    assert restored.uns["scjoint_commit"] == "cbbfa5d7e7faa35f3d725bd5257507a01a22810f"
