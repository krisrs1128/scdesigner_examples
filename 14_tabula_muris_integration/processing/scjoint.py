"""Retrain scJoint on selected RNA and ATAC cells.

scJoint is a script, not a package: we clone a pinned commit, overwrite its
`config.py`, patch its progress bar, and run `main.py`.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA

REPO_URL = "https://github.com/SydneyBioX/scJoint.git"
COMMIT = "cbbfa5d7e7faa35f3d725bd5257507a01a22810f"
N_DIMS = 64
STTY_CALL = "_, term_width = os.popen('stty size', 'r').read().split()"
TERM_WIDTH_CALL = "term_width = __import__('shutil').get_terminal_size((80, 24)).columns"

CONFIG = """\
import numpy as np
import torch

np.float = float  # scJoint still uses np.float

class Config:
    def __init__(self):
        self.use_cuda = False
        self.threads = 1
        self.device = torch.device('cpu')
        self.number_of_class = {n_types}
        self.input_size = {n_genes}
        self.rna_paths = ['{in_dir}/rna_matrix.npz']
        self.rna_labels = ['{in_dir}/rna_labels.txt']
        self.atac_paths = ['{in_dir}/atac_matrix.npz']
        self.atac_labels = []
        self.rna_protein_paths = []
        self.atac_protein_paths = []
        self.batch_size = {batch_size}
        self.lr_stage1 = 0.01
        self.lr_stage3 = 0.01
        self.lr_decay_epoch = 20
        self.epochs_stage1 = {epochs_stage1}
        self.epochs_stage3 = {epochs_stage3}
        self.p = 0.8
        self.embedding_size = {n_dims}
        self.momentum = 0.9
        self.center_weight = 1
        self.with_crossentorpy = True
        self.seed = {seed}
        self.checkpoint = ''
"""


def write_inputs(rna, atac, in_dir):
    """Export binary common-gene inputs and labels in selected cell order."""
    in_dir.mkdir(parents=True, exist_ok=True)
    genes = sorted(set(rna.var_names) & set(atac.var_names))

    # save to disk
    for name, adata in [("rna", rna), ("atac", atac)]:
        counts = sparse.csr_matrix(adata[:, genes].X)
        sparse.save_npz(in_dir / f"{name}_matrix.npz", (counts > 0).astype(np.int8))
    codes, types = pd.factorize(rna.obs["cell_type"], sort=True)
    np.savetxt(in_dir / "rna_labels.txt", codes, fmt="%d")
    return len(genes), len(types)


def clone(repo):
    """Check out the pinned scJoint commit into `repo`."""
    if not repo.exists():
        subprocess.run(["git", "clone", REPO_URL, repo], check=True)
    subprocess.run(["git", "-C", repo, "checkout", "--force", COMMIT], check=True)

    # The progress bar needs to be disabled to work in a notebook
    utils = repo / "util" / "utils.py"
    utils.write_text(utils.read_text().replace(STTY_CALL, TERM_WIDTH_CALL))


def run(
    repo, in_dir, n_genes, n_types, *, batch_size=32,
    epochs_stage1=10, epochs_stage3=10, seed=1,
) -> tuple[np.ndarray, np.ndarray]:
    """Train scJoint and return native RNA and ATAC embeddings in input order."""
    config = CONFIG.format(
        in_dir=in_dir.resolve(), n_genes=n_genes, n_types=n_types, n_dims=N_DIMS,
        batch_size=batch_size, epochs_stage1=epochs_stage1,
        epochs_stage3=epochs_stage3, seed=seed,
    )
    (repo / "config.py").write_text(config)
    subprocess.run([sys.executable, "main.py"], cwd=repo, check=True)
    rna = np.loadtxt(repo / "output" / "rna_matrix_embeddings.txt", ndmin=2)
    atac = np.loadtxt(repo / "output" / "atac_matrix_embeddings.txt", ndmin=2)
    return rna, atac


class ScJointIntegrator:
    """Retrain scJoint and project pooled native embeddings onto two coordinates.

    Parameters
    ----------
    work_dir : str or pathlib.Path
        Parent of the reusable ``scjoint/`` and ``scjoint_inputs/`` directories.
        Each fit overwrites training inputs and outputs.
    batch_size : int, default=32
        Number of cells per scJoint training batch.
    epochs_stage1, epochs_stage3 : int, default=10
        Training epochs for each scJoint stage.
    random_state : int, default=1
        Training seed and default seed for conditioning-row bootstrap. This
        does not seed measurement draws from component simulators.

    Attributes
    ----------
    embeddings_ : dict of str to numpy.ndarray
        Native 64-dimensional embeddings, in each modality's input cell order.
    pca_ : sklearn.decomposition.PCA
        Two-component PCA fitted to the pooled RNA and ATAC embeddings.
    coordinates_ : dict of str to pandas.DataFrame
        Cell-indexed ``latent_1`` and ``latent_2`` coordinates.
    reference_obs_ : pandas.DataFrame
        Pooled coordinates, tissue, cell type, and source modality for bootstrap.

    Examples
    --------
    >>> integrator = ScJointIntegrator("data/raw", batch_size=32)
    >>> coordinates = integrator.fit_transform({"rna": rna, "atac": atac})
    >>> conditioning = integrator.sample(200, random_state=1)
    """

    def __init__(
        self, work_dir, *, batch_size=32, epochs_stage1=10,
        epochs_stage3=10, random_state=1,
    ):
        self.work_dir = Path(work_dir)
        self.batch_size = batch_size
        self.epochs_stage1 = epochs_stage1
        self.epochs_stage3 = epochs_stage3
        self.random_state = random_state

    def fit_transform(self, modalities) -> dict[str, pd.DataFrame]:
        """Train on selected cells and return a pooled-PCA coordinate system.

        Parameters
        ----------
        modalities : mapping of str to anndata.AnnData
            Selected ``rna`` and ``atac`` cells with shared genes and observation
            columns ``tissue`` and ``cell_type``. Original matrices are unchanged;
            only the temporary integration inputs are binarized.

        Returns
        -------
        dict of str to pandas.DataFrame
            Two coordinates per cell, indexed in each input's cell order. For
            pooled embeddings :math:`E`, coordinates are :math:`(E-\\bar E)V_2`,
            where :math:`V_2` contains the leading two pooled PCA directions.
        """
        repo = self.work_dir / "scjoint"
        in_dir = self.work_dir / "scjoint_inputs"
        n_genes, n_types = write_inputs(modalities["rna"], modalities["atac"], in_dir)
        clone(repo)
        rna, atac = run(
            repo, in_dir, n_genes, n_types, batch_size=self.batch_size,
            epochs_stage1=self.epochs_stage1, epochs_stage3=self.epochs_stage3,
            seed=self.random_state,
        )
        self.embeddings_ = {"rna": rna, "atac": atac}
        self.pca_ = PCA(n_components=2, svd_solver="full")
        projected = self.pca_.fit_transform(np.concatenate([rna, atac]))
        self.coordinates_ = {}
        reference = []
        offset = 0
        for name in ("rna", "atac"):
            data = modalities[name]
            coordinates = pd.DataFrame(
                projected[offset:offset + data.n_obs], index=data.obs_names,
                columns=["latent_1", "latent_2"],
            )
            self.coordinates_[name] = coordinates
            reference.append(
                coordinates.join(data.obs[["tissue", "cell_type"]])
                .assign(source_modality=name)
            )
            offset += data.n_obs
        self.reference_obs_ = pd.concat(reference)
        return self.coordinates_

    def sample(self, n, random_state=None) -> pd.DataFrame:
        """Bootstrap whole reference rows with new synthetic cell IDs.

        Parameters
        ----------
        n : int
            Number of conditioning rows to draw with replacement.
        random_state : int, optional
            Local NumPy seed; defaults to the integrator's training seed.

        Returns
        -------
        pandas.DataFrame
            Coordinates and their corresponding metadata, indexed by new IDs.
            This samples the empirical reference distribution, not a fitted
            continuous latent density.
        """
        rng = np.random.default_rng(self.random_state if random_state is None else random_state)
        sampled = self.reference_obs_.iloc[rng.integers(len(self.reference_obs_), size=n)].copy()
        sampled.index = pd.Index([f"synthetic:{i}" for i in range(n)])
        return sampled
