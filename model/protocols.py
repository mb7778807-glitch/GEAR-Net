"""Fit-only statistics, M1 material masks and M2 source selection."""

import hashlib
import warnings

import numpy as np


def standardize_by_train(X, train_idx):
    mean = X[train_idx].mean(axis=0).astype(np.float32)
    std = X[train_idx].std(axis=0).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std


def build_task_stats_from_values(tasks, values_by_task, fit_idx):
    means = np.full(len(tasks), np.nan, dtype=np.float32)
    stds = np.full(len(tasks), np.nan, dtype=np.float32)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    for task in tasks:
        tid = int(task["task_id"])
        y = values_by_task[tid][fit_idx].astype(np.float32)
        y = y[np.isfinite(y)]
        if len(y) >= 2:
            means[tid] = float(np.mean(y))
            sd = float(np.std(y))
            stds[tid] = sd if np.isfinite(sd) and sd >= 1e-8 else 1.0
    return means, stds


def build_value_rows(sample_idx, tasks, values_by_task, means, stds, proto_z_by_task):
    sample_ids, task_ids, y_z, y_raw, proto_z = [], [], [], [], []
    sample_idx = np.asarray(sample_idx, dtype=np.int64)
    for task in tasks:
        tid = int(task["task_id"])
        mu, sd = means[tid], stds[tid]
        if not (np.isfinite(mu) and np.isfinite(sd)):
            continue
        values = values_by_task[tid][sample_idx].astype(np.float32)
        finite = np.where(np.isfinite(values))[0]
        if len(finite) == 0:
            continue
        idx = sample_idx[finite]
        vals = values[finite]
        sample_ids.extend(idx.tolist())
        task_ids.extend([tid] * len(idx))
        y_raw.extend(vals.tolist())
        y_z.extend(((vals - mu) / sd).astype(np.float32).tolist())
        proto_z.extend(proto_z_by_task[idx, tid].astype(np.float32).tolist())
    if not sample_ids:
        return None
    return {
        "sample_idx": np.asarray(sample_ids, dtype=np.int64),
        "task_id": np.asarray(task_ids, dtype=np.int64),
        "y_z": np.asarray(y_z, dtype=np.float32),
        "y_raw": np.asarray(y_raw, dtype=np.float32),
        "proto_z": np.asarray(proto_z, dtype=np.float32),
    }


ALPHAS = (0., .25, .5, .75, 1.)


EPOCHS = (0, 2, 4, 8, 12)


def stable(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def source_values(frame, ids, tasks, envs, forbidden):
    values, columns = {}, {}
    forbidden = set(forbidden)
    for task in tasks:
        allowed = [e for e in envs if e not in forbidden | {task['env']}]
        cols = [f'{task["trait"]}_{e}' for e in allowed if f'{task["trait"]}_{e}' in frame]
        columns[str(task['task_id'])] = cols
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            values[task['task_id']] = (np.nanmean(frame.loc[ids, cols].to_numpy(float), axis=1).astype(np.float32)
                if cols else np.full(len(ids), np.nan, np.float32))
    return values, columns


def check_permissions(columns, tasks, envs, forbidden):
    """Match exact column names (traits/environments can themselves contain '_')."""
    for task in tasks:
        allowed = {f'{task["trait"]}_{e}' for e in envs if e not in set(forbidden) | {task['env']}}
        if not set(columns[str(task['task_id'])]) <= allowed:
            raise ValueError('Forbidden label in shared-task training')


def plan(frame, ids, tasks, envs, min_n, count=3):
    result = {}
    for task in tasks:
        sources = [e for e in envs if e != task['env'] and f'{task["trait"]}_{e}' in frame]
        supported = [e for e in sources if np.isfinite(frame.loc[ids, f'{task["trait"]}_{e}'].to_numpy(float)).sum() >= min_n]
        if len(supported) < 2 or len(sources) < 3:
            raise ValueError(f'Insufficient source environments for {task}')
        result[task['task_id']] = sorted(supported, key=stable)[:count]
    return result


def corr(y, prediction):
    y, prediction = np.asarray(y, float), np.asarray(prediction, float)
    if y.shape != prediction.shape or len(y) < 3 or not np.isfinite(y).all() or not np.isfinite(prediction).all():
        raise ValueError('Invalid source comparison support')
    # Undefined correlations do not silently remove difficult tasks/candidates.
    if min(y.std(), prediction.std()) <= 1e-12:
        raise ValueError('Undefined source PCC; cannot select a candidate')
    return float(np.corrcoef(y, prediction)[0, 1])


def choose(records, candidates):
    """Equal environments within trait, then equal traits. Same units for all."""
    grid = []
    expected = None
    for candidate in candidates:
        subset = [r for r in records if r['candidate'] == candidate]
        keys = [(r['trait'], r['held']) for r in subset]
        if not keys or len(set(keys)) != len(keys):
            raise ValueError('Missing or duplicate source validation units')
        if expected is None:
            expected = set(keys)
        if set(keys) != expected or not all(np.isfinite(r['pcc']) for r in subset):
            raise ValueError('Candidate support differs')
        means = [np.mean([r['pcc'] for r in subset if r['trait'] == trait]) for trait in sorted({k[0] for k in keys})]
        grid.append(dict(candidate=candidate, pcc=float(np.mean(means))))
    best = max(r['pcc'] for r in grid)
    selected = min(r['candidate'] for r in grid if r['pcc'] >= best-1e-12)
    return dict(selected=selected, grid=grid, tie='smaller_candidate', outer_test_used=False)


def check_split(fit, valid, n, test=None):
    """Check material indices before any fit or validation operation."""
    groups = [fit, valid] if test is None else [fit, valid, test]
    for group in groups:
        a = np.asarray(group)
        if a.ndim != 1 or not a.size or a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= n:
            raise ValueError("Invalid material indices")
    indices = np.concatenate(groups)
    if np.unique(indices).size != indices.size:
        raise ValueError("Material splits overlap or contain duplicate rows")


def m1_values(frame, ids, tasks, fit, valid, test):
    """Mask every shared task outside FIT and VALID before computing statistics."""
    check_split(fit, valid, len(ids), test)
    source = np.zeros(len(ids), dtype=bool)
    source[np.r_[fit, valid]] = True
    values = {}
    for task in tasks:
        y = frame.loc[ids, task["col"]].to_numpy(np.float32).copy()
        y[~source] = np.nan
        values[task["task_id"]] = y
    return values


def m2_values(frame, ids, tasks, envs, outer, held=None):
    """Create training targets for one outer or double-held source fit."""
    if outer not in envs or (held is not None and (held not in envs or held == outer)):
        raise ValueError("Unknown or repeated held environment")
    excluded = {outer} if held is None else {outer, held}
    values, columns = source_values(frame, ids, tasks, envs, excluded)
    check_permissions(columns, tasks, envs, excluded)
    changed = frame.copy()
    for task in tasks:
        for env in excluded:
            column = f"{task['trait']}_{env}"
            if column in changed:
                changed[column] = 123456.0 + np.arange(len(changed))
    altered, _ = source_values(changed, ids, tasks, envs, excluded)
    for tid in values:
        np.testing.assert_array_equal(values[tid], altered[tid])
    return values, columns


def choose_m2_genetics(cases, outer):
    """Select one epoch per outer environment and one alpha per task.

    Each case contains the trait, task_id, held, observed, neural, and additive
    fields. Arrays must be aligned to the same eligible source cohort.
    """
    cases = list(cases)
    by_task = {}
    rows = []
    for case in cases:
        if case["held"] == outer:
            raise ValueError("Outer labels cannot be supplied to selection")
        by_task.setdefault(case["task_id"], []).append(case)
        for ep in EPOCHS:
            rows.append(dict(trait=case["trait"], held=case["held"], candidate=ep,
                             pcc=corr(case["observed"], case["neural"][ep])))
    if not by_task or any(len(v) != 3 for v in by_task.values()):
        raise ValueError("Three held source environments per task are required")
    epoch = choose(rows, EPOCHS)
    alpha = {}
    for tid, subset in by_task.items():
        grid = []
        for case in subset:
            g = case["neural"][epoch["selected"]]
            for weight in ALPHAS:
                pred = g + weight * (case["additive"] - g)
                grid.append(dict(trait=case["trait"], held=case["held"], candidate=weight,
                                 pcc=corr(case["observed"], pred)))
        alpha[tid] = choose(grid, ALPHAS)
    return dict(epoch=epoch, alpha=alpha)
