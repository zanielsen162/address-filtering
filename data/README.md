# Data

| Directory | Contents |
| --- | --- |
| `raw/` | Local input datasets, such as Ethereum transaction exports and address lists. These are not bundled and are ignored by Git. |
| `examples/` | The bundled `transaction_data.csv` feature matrix, preserved from the original repository. |
| `processed/` | Generated address matrices, filtered transactions, eigenvalues, eigenvectors, spectra, and weights. Existing results are preserved here; newly generated files are ignored by Git. |

## Input formats

The extraction commands expect a transaction CSV with at least the columns
`block_number`, `from_address`, `to_address`, and `value`. The address-list CSV
must contain an `ADDRESS` column. Put these files in `raw/`, or supply their
paths explicitly to the CLI.

`examples/transaction_data.csv` contains block-level features (`block_numbers`,
`out_tx`, `in_tx`, `out_value`, `in_value`, `unique_receivers`, and
`unique_senders`). It is an example matrix for comparisons, not a transaction
export for the extraction commands.

## Outputs

Keep per-address matrices in `processed/matrices/` and comparison-class matrices
in `processed/comparison_matrices/`. Filtered transaction CSVs belong directly in
`processed/`, separate from matrix folders so analysis commands do not read them
as feature matrices.

The existing `eig_mat.npy`, `eig_vec.npy`, `spectra.npy`, `weights.npy`,
`interesting_senders.csv`, and `interesting_receivers.csv` were moved here
without changing their contents. They are retained research outputs, not the
inputs needed to reproduce every notebook.

The CLI writes automatically named outputs to `processed/`. Use `--output-dir`
to choose another directory for these files, and pass explicit matrix/weights
output paths when running separate experiments. Directories are created as
needed. Explicit relative paths are resolved from the working directory.

The notebooks document additional external files they require. In particular,
`eros.ipynb` expects exchange-address feature matrices under
`processed/time_series_data/`; those files are not bundled.
