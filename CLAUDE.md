# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Purpose

Personal coursework for ML Zoomcamp. Each `homework-N.ipynb` is a self-contained Jupyter notebook answering the questions for week N, working off the shared dataset `car_fuel_efficiency.csv` at the repo root.

## Layout

- `car_fuel_efficiency.csv` — single shared dataset (9704 rows, 11 columns; target column is `fuel_efficiency_mpg`). Notebooks load it via `pd.read_csv('car_fuel_efficiency.csv')` using a relative path, so a kernel started anywhere other than the repo root will fail.
- `homework-N.ipynb` — one notebook per homework. Cells are ordered: load → clean → split → train → evaluate. Later cells depend on names defined earlier in the same notebook.
- `test.py` — scratch file, not part of any pipeline.

There is no package, no `requirements.txt`, no test suite, and no lint config. Don't add abstractions (utility modules, a shared `src/` package) unless explicitly asked — the homework convention is that each notebook is self-contained and re-derives helpers like `train_linear_regression` inline, so cells can be graded in isolation.

## Conventions in the notebooks

- **Linear regression is implemented from scratch with NumPy**, not scikit-learn. The standard pattern is:
  ```python
  def train_linear_regression(X, y):
      ones = np.ones(X.shape[0])
      X = np.column_stack([ones, X])
      w = np.linalg.inv(X.T.dot(X)).dot(X.T).dot(y)
      return w[0], w[1:]   # intercept, weights
  ```
  Ridge variant adds `r * I` (with `I[0,0] = 0` so the intercept is not regularized). Preserve this style when extending — don't swap in `sklearn.linear_model`.
- **Splits** use `np.random.seed(...)` + `np.arange(n)` + `np.random.shuffle(idx)`, then 60/20/20 slicing. Seed values are part of the homework answer (e.g. homework-2 iterates seeds 0–9 to compute RMSE std, then uses seed 9 for the final test).
- **Missing values**: filled with `0` or column mean per the question; impute statistics are computed on the training split only.
- **Metric**: RMSE, computed inline as `np.sqrt(np.mean((y - y_pred)**2))`.
- Predictions on val/test re-augment with a ones column: `X_aug = np.column_stack([np.ones(X.shape[0]), X])` then `X_aug.dot(np.concatenate([[intercept], weights]))`. Match this rather than refactoring to a `predict()` helper.

## Working with the notebooks

- Run cells top-to-bottom from a fresh kernel; mid-notebook cells reference earlier `df_train`, `df_val`, `train_linear_regression`, etc.
- Watch for one bug pattern already present in `homework-2.ipynb` cell 1: `df_val` and `df_test` are sliced from the start of `df_shuffled` instead of after `n_train`. Later cells in the same notebook redo the split correctly. If editing, check whether the cell is the buggy setup cell or one of the corrected re-splits before "fixing" it.
- pandas 2.3.2, NumPy 2.x semantics (scalars print as `np.float64(...)`).

## Git

Work on the branch specified in the task; do not push to `main`. Commits in history are short and descriptive (e.g. `Add files via upload`); match that brevity unless the change warrants more.
