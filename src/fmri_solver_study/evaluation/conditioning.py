from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def _load_result_tables(results):
    if isinstance(results, (str, Path)):
        return pd.read_csv(results)
    if isinstance(results, pd.DataFrame):
        return results.copy()

    tables = []
    for item in results:
        if isinstance(item, pd.DataFrame):
            tables.append(item.copy())
        else:
            tables.append(pd.read_csv(item))
    if not tables:
        raise ValueError("At least one results table is required.")
    return pd.concat(tables, ignore_index=True)


def _spearman(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    x = np.asarray(x)[valid]
    y = np.asarray(y)[valid]
    if len(x) < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return np.nan
    return float(spearmanr(x, y).statistic)


def analyze_conditioning(results, output_path=None):
    """Relate fold-specific design conditioning to solver behavior.

    This is an observational analysis of the design matrices already used
    in E1-E4, not an intervention that artificially changes conditioning.
    Correlations are computed across overlapping outer splits within each
    subject, experiment, condition, and solver; they are descriptive.
    """
    table = _load_result_tables(results)
    required = {
        "design_condition_number", "solver", "fit_time", "n_iter",
        "gradient_norm", "objective_value", "scope",
    }
    missing = required - set(table.columns)
    if missing:
        raise ValueError(
            "Results are missing conditioning fields: " + ", ".join(sorted(missing))
        )

    valid_scopes = {"pooled", "subject_independent"}
    table = table[table["scope"].isin(valid_scopes)].copy()
    grouping = [
        column for column in ("experiment", "condition", "solver", "scope", "subject_id")
        if column in table.columns
    ]
    if not grouping:
        raise ValueError("Results must include experiment/condition/solver identifiers.")

    rows = []
    for key, subset in table.groupby(grouping, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(grouping, key))
        condition_number = subset["design_condition_number"].to_numpy(dtype=float)
        row.update({
            "n_splits": int(len(subset)),
            "condition_number_mean": float(np.nanmean(condition_number)),
            "condition_number_std": float(np.nanstd(condition_number, ddof=1)) if len(subset) > 1 else np.nan,
            "spearman_condition_vs_fit_time": _spearman(
                condition_number, subset["fit_time"].to_numpy(dtype=float)
            ),
            "spearman_condition_vs_iterations": _spearman(
                condition_number, subset["n_iter"].to_numpy(dtype=float)
            ),
            "spearman_condition_vs_gradient_norm": _spearman(
                condition_number, subset["gradient_norm"].to_numpy(dtype=float)
            ),
            "spearman_condition_vs_objective": _spearman(
                condition_number, subset["objective_value"].to_numpy(dtype=float)
            ),
            "finished_without_warning_rate": float(subset["finished_without_warning"].mean()) if "finished_without_warning" in subset else np.nan,
            "warning_rate": float(subset["convergence_warning"].mean()) if "convergence_warning" in subset else np.nan,
            "iteration_limit_rate": float(subset["max_iter_reached"].mean()) if "max_iter_reached" in subset else np.nan,
        })
        rows.append(row)

    summary = pd.DataFrame(rows)
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(output_path, index=False)

    return summary
