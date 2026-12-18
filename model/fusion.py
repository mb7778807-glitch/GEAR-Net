"""Source-only wrappers for the frozen history, weather and G/H selections."""
from types import SimpleNamespace
import numpy as np

from .readout import history_features, select_source_parameters, predict_components, pcc
from .selection import HGRID, BETAS, source_choice
from .weather import features, summaries


def build_history(frame, sequences, *, outer, held=None):
    """Build one trait's history on aligned materials.

    Provide a DataFrame with *only* permitted source environment names as
    columns. Sequences must include the query weather. For an inner case the
    query is held, while the outer target is still forbidden. Returns all
    rows, so subset them to the evaluation cohort after computing statistics.
    """
    query = outer if held is None else held
    if held is not None and held == outer:
        raise ValueError("Outer and held environments must differ")
    if not frame.columns.is_unique or not frame.index.is_unique:
        raise ValueError("Duplicated environments or materials")
    if set(frame.columns) & {outer, held}:
        raise ValueError("Forbidden phenotype column supplied to history builder")
    values = frame.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("Missing labels must be NaN")
    sources = list(frame.columns[np.isfinite(values).sum(axis=0) >= 3])
    if len(sources) < 2:
        raise ValueError("At least two supported source environments are required")
    daily = {e: np.asarray(sequences[e], dtype=float) for e in [*sources, query]}
    for e, seq in daily.items():
        if seq.ndim != 2 or len(seq) < 5 or not seq.shape[1] or not np.isfinite(seq).all():
            raise ValueError(f"Invalid daily weather for {e}")
    if len({seq.shape[1] for seq in daily.values()}) != 1:
        raise ValueError("Weather channels must match")
    h = history_features(values, prior_strength=2., stability_tau=1., min_count=2)
    payload, info = features(frame, summaries(daily), query, sources)
    scale = float(np.mean([np.nanstd(frame[e]) for e in sources]))
    return h, scale * payload["weather_contrast"], info


def _check_sources(outer, cases):
    held = [case["held"] for case in cases]
    if len(held) != 3 or len(set(held)) != 3 or outer in held or None in held:
        raise ValueError("Expected three distinct source cases excluding the outer target")


def select_history(outer, cases):
    """Select the initial history multiplier before fitting the response.

    Each case contains held, observed, g and h_old_raw for the held cohort.
    """
    _check_sources(outer, cases)
    args = SimpleNamespace(v78_history_min_envs=3, v78_history_min_mean_gain=.002,
                           v78_history_min_gain_floor=-.03, v78_history_min_pos_frac=.6)
    triples = []
    for case in cases:
        y, g, h = (np.asarray(case[k]) for k in ("observed", "g", "h_old_raw"))
        if y.ndim != 1 or y.shape != g.shape or y.shape != h.shape or not np.isfinite([y,g,h]).all():
            raise ValueError("Invalid source history case")
        triples.append((y, g, h))
    return source_choice(triples, HGRID, args)


def calibrate(outer, cases, target):
    """Freeze weather beta, then calibrate G/H, then score an unlabeled target.

    Each source case has held, observed, inputs and contrast. Target has
    only inputs and contrast. Inputs are keyword arguments to
    predict_components except q_weighted and parameters. contrast is the
    phenotype-scale weather contrast returned by build_history.
    """
    _check_sources(outer, cases)
    if set(target) != {"inputs", "contrast"}:
        raise ValueError("Target accepts only inputs and contrast")
    def with_beta(case, beta):
        return dict(**case["inputs"], q_weighted=beta * np.asarray(case["contrast"]))

    grid = []
    for beta in BETAS:
        gains = []
        for case in cases:
            d = case["inputs"]
            y = case["observed"]
            b = d["g"] + d["h_original"] + d["e_weighted"]
            correction = beta * np.asarray(case["contrast"])
            if np.ndim(b) != 1 or np.shape(b) != np.shape(correction):
                raise ValueError("Weather and baseline rows must align")
            gains.append(pcc(y, b + correction) - pcc(y, b))
        grid.append(dict(beta=beta, mean=float(np.mean(gains)),
                         worst=float(np.min(gains)), positive=float(np.mean(np.array(gains) > 0))))
    eligible = [r for r in grid if r["beta"] > 0 and r["mean"] >= .001
                and r["worst"] >= -.002 and r["positive"] >= 2 / 3]
    beta = max(eligible, key=lambda r: (r["mean"], -r["beta"]))["beta"] if eligible else 0.
    gh = select_source_parameters([dict(inputs=with_beta(case, beta), observed=case["observed"])
                                   for case in cases])
    parts = predict_components(**with_beta(target, beta), parameters=gh["choice"]["parameters"])
    return dict(beta=beta, beta_grid=grid, fusion=gh, components=parts)
