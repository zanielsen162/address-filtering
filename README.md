# Address Filtering

This repository currently contains functions to compare address activity on Ethereum given some dataset generated in format given by [ethereum-etl](https://github.com/blockchain-etl/ethereum-etl) and a collection of addresses under the same class using methods outlined by [Defining user spectra to classify Ethereum users based on their behavior](https://link.springer.com/content/pdf/10.1186/s40537-022-00586-3.pdf).

## Repository layout

| Path | Purpose |
| --- | --- |
| `scripts/` | CLI, matrix extraction, dimensionality reduction, and comparison functions. |
| `data/raw/` | Local transaction exports and address lists; ignored by Git. |
| `data/examples/` | Bundled example feature matrix. |
| `data/processed/` | Existing research results and generated outputs. |
| `notebooks/` | Exploratory demonstrations, formerly in `Demos/`. |
| `tests/` | Numerical regression tests. |

See [data/README.md](data/README.md) for the input formats and which datasets
are included. The existing CSV and NumPy files have been moved without changing
their contents.

## Setup

Run these commands from the repository root:

```bash
python3 -m pip install -r requirements.txt
python3 scripts/filtering.py --help
```

The Python modules live together in `scripts/`, so the CLI runs directly without
installing the repository as a package. The notebooks set up the same imports
when opened from the repository root or the `notebooks/` directory.

## Functionality

- **Matrix Representation**: Given a dataset with Ethereum transaction data and a dataset of addresses of interest, it extracts the following values for each given address in each block: out_tx, in_tx, out_value, in_value, unique_receivers, and unique_senders.
- **Eros Distance**: Calculates the [Eros Distance](https://static.aminer.org/pdf/PDF/000/504/527/a_pca_based_similarity_measure_for_multivariate_time_series.pdf) between two matrices constructed based on the transaction data. This distance, while traditionally based in PCA, can be modified in this program to work with diffusion maps and use different similarity metrics.
- **Comparison**: Compare how two different versions of the Eros distance may perform. This is done by calculating the difference between addresses of the same class and addresses that are not a part of the class, taking the average of the giving values, and outputting the mean and standard deviation. These values can be used to compare and determine what Eros distance is optimal.

## Functions

#### `compare_distances(folder1, folder2, similarity, dim_red_1, dim_red_2, max_iter=100):`

- `folder1`: folder containing the matrices of the class of interest
- `folder2`: folder containing matrices not in the class of interest
- `similarity`: similarity metric used in Eros definition. Input is two vectors of same dimension and output is scalar value
- `dim_red_1`: dimensionality reduction technique that takes a matrix as input and outputs eigenvalues and eigenvectors
- `dim_red_2`: dimensionality reduction technique that takes a matrix as input and outputs eigenvalues and eigenvectors
- `max_iter`: maximum number of matrices in `folder1` and `folder2` to look at

**Outputs:**

- Print summary with mean and standard deviation comparing the two methods.


#### `construct_matrix(path, blacklist, output_folder=..., summary_folder=...)`

- `path` (str): Path to the Ethereum transaction CSV dataset.
- `blacklist` (str): Path to the CSV file containing a list of addresses of interest.
- `output_folder`: Directory for per-address matrices; defaults to `data/processed/matrices/`.
- `summary_folder`: Directory for filtered transaction CSVs; defaults to `data/processed/`.

**Outputs:**

- CSV files: `interesting_senders.csv` and `interesting_receivers.csv` in `summary_folder` containing the filtered transactions.
- Matrices: CSV files for each address in `output_folder` containing the block-level features.


#### `construct_matrix_not_interest(path, blacklist, output_folder=...)`

- `path` (str): Path to the Ethereum transaction CSV dataset.
- `blacklist` (str): Path to the CSV file containing a list of addresses of interest.
- `output_folder`: Directory for per-address matrices; defaults to `data/processed/comparison_matrices/`.

**Outputs:**

- Matrices: CSV files for each address outside the list of interest, written to `output_folder`.

## Reproducible CLI example

The `--eros-dist` command accepts two matrix CSV paths, a NumPy weights file,
a similarity function, and a dimensionality-reduction method. CSV rows are
observations and columns are features, with a header row.

This example creates two small synthetic matrices in a temporary directory
and compares them using PCA and cosine similarity. It needs no API access or
external dataset:

```bash
python3 - <<'PY'
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    a = np.array([[4, 2], [0, 2], [2, 3], [2, 1]], dtype=float)
    b = np.array([[3, 2], [1, 2], [2, 4], [2, 0]], dtype=float)
    for name, matrix in (("a", a), ("b", b)):
        np.savetxt(root / f"{name}.csv", matrix, delimiter=",",
                   header="feature_1,feature_2", comments="")
    np.save(root / "weights.npy", np.array([0.5, 0.5]))
    subprocess.run([sys.executable, "scripts/filtering.py", "--eros-dist",
                    str(root / "a.csv"), str(root / "b.csv"),
                    str(root / "weights.npy"), "cosine", "pca"], check=True)
PY
```

Expected output:

```text
Eros distance: 0.0
```

## Workflow with transaction data

Supply a transaction export at `data/raw/eth_transactions.csv` and an address
list at `data/raw/addresses.csv`. These external datasets are not bundled;
`data/examples/transaction_data.csv` is an already constructed feature matrix.

```bash
python3 scripts/filtering.py --build-folder data/raw/eth_transactions.csv data/raw/addresses.csv data/processed/matrices
python3 scripts/filtering.py --comp-build-folder data/raw/eth_transactions.csv data/raw/addresses.csv data/processed/comparison_matrices
python3 scripts/filtering.py --eig-matrix data/processed/matrices pca
python3 scripts/filtering.py --calc-weights data/processed/eig_mat.npy norm data/processed/weights.npy
python3 scripts/filtering.py --define-spectra data/processed/matrices pca mean
```

Automatically named files (`eig_mat.npy`, `eig_vec.npy`, `spectra.npy`, and the
filtered transaction CSVs) go to this repository's `data/processed/` directory,
even if the CLI is launched from another working directory. Use `--output-dir`
to choose a different location, for example:

```bash
python3 scripts/filtering.py --output-dir data/processed/run1 --eig-matrix data/processed/matrices pca
```

Explicit output paths, such as the matrix directory and the weights filename,
are used as supplied. Missing output directories are created automatically.
Keep filtered transaction CSVs separate from the matrix directories used for
analysis. New files under `data/raw/` and `data/processed/` are ignored by Git;
previously tracked research outputs remain versioned.

## Notebooks

Open `notebooks/demo2.ipynb` or `notebooks/eros.ipynb` in Jupyter using the same
Python environment. Their setup cells resolve paths from the repository root.
The notebooks require additional external datasets described in their setup
notes and in [data/README.md](data/README.md). The synthetic CLI example above
and regression tests run without those datasets.

## Regression tests

Run the focused comparison tests from the repository root:

```bash
python3 -m unittest discover -s tests -v
```

The tests check that the CLI compares the two supplied matrices and that
`compare_distances` applies each chosen dimensionality-reduction method to
both within-class and between-class comparisons.
