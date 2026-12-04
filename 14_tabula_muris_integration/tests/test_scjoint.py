import runpy

import numpy as np
import pytest
import scipy.sparse
from processing import scjoint

from conftest import make_adata


def test_write_inputs_keeps_selected_cell_order_and_binary_shared_genes(tmp_path):
    rna = make_adata(
        "rna", ["liver"] * 3, ["a", "b", "c"],
        genes=["GENE_B", "GENE_A", "ONLY_RNA"],
    )
    atac = make_adata("atac", ["liver"] * 2, ["a", "c"], genes=["GENE_A", "GENE_B"])
    n_genes, n_types = scjoint.write_inputs(rna, atac, tmp_path)
    assert (n_genes, n_types) == (2, 3)
    np.testing.assert_array_equal(
        scipy.sparse.load_npz(tmp_path / "rna_matrix.npz").toarray(),
        [[1, 0], [1, 0], [1, 0]],
    )
    np.testing.assert_array_equal(
        scipy.sparse.load_npz(tmp_path / "atac_matrix.npz").toarray(),
        [[0, 1], [1, 0]],
    )
    assert np.loadtxt(tmp_path / "rna_labels.txt").tolist() == [0, 1, 2]


@pytest.mark.parametrize("settings", [{}, {"epochs_stage1": 2, "epochs_stage3": 3, "seed": 7}])
def test_run_writes_config_and_reads_embeddings(tmp_path, monkeypatch, settings):
    (tmp_path / "output").mkdir()
    expected = {"rna": np.arange(128).reshape(2, 64), "atac": np.ones((3, 64))}
    for name, values in expected.items():
        np.savetxt(tmp_path / "output" / f"{name}_matrix_embeddings.txt", values)
    monkeypatch.setattr(scjoint.subprocess, "run", lambda *a, **k: None)
    rna, atac = scjoint.run(tmp_path, tmp_path / "inputs", n_genes=7, n_types=3, **settings)
    config = runpy.run_path(str(tmp_path / "config.py"))["Config"]()
    assert config.input_size == 7 and config.number_of_class == 3
    assert config.batch_size == 32
    assert config.epochs_stage1 == settings.get("epochs_stage1", 10)
    assert config.epochs_stage3 == settings.get("epochs_stage3", 10)
    assert config.seed == settings.get("seed", 1)
    assert config.embedding_size == 64
    np.testing.assert_array_equal(rna, expected["rna"])
    np.testing.assert_array_equal(atac, expected["atac"])
