"""In-memory training adapters for the frozen genetic branch."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from . import freeze
from .genetics import ThreeViewSNP, make_anchor, make_genetic
from .protocols import (
    EPOCHS, build_task_stats_from_values, build_value_rows, check_split,
    m1_values, m2_values, standardize_by_train,
)


@dataclass(frozen=True)
class Config:
    device: str = "cuda:0"
    seed: int = 20260612
    snp_seed_offset: int = 4200
    hidden_dim: int = 128
    task_dim: int = 32
    dropout: float = .15
    epochs: int = 60
    batch_size: int = 64
    patience: int = 8
    lr: float = .001
    weight_decay: float = .0001
    loss_beta: float = .75
    seq_pc_dim: int = 16
    seq_hidden_dim: int = 64
    seq_dropout: float = .15
    seq_conv_layers: int = 2
    seq_batch_size: int = 64
    seq_epochs: int = 50
    seq_patience: int = 8
    seq_lr: float = .001
    seq_weight_decay: float = .0001


def _prepare(views, tasks, values, fit, valid, args):
    position, marker, pc = views
    n = len(pc)
    check_split(fit, valid, n)
    if any(v.ndim != 2 or len(v) != n for v in views) or any(len(v) != n for v in values.values()):
        raise ValueError("All genotype views and source labels must share a material axis")
    if sorted(t["task_id"] for t in tasks) != list(range(len(tasks))):
        raise ValueError("Expected a zero-based contiguous task index")
    means, stds = build_task_stats_from_values(tasks, values, fit)
    proto = np.zeros((n, len(tasks)), np.float32)
    rows = [build_value_rows(index, tasks, values, means, stds, proto) for index in (fit, valid)]
    if any(r is None for r in rows):
        raise ValueError("No labeled training or validation rows")
    norm, inputs = {}, []
    for name, view in (("pos", position), ("marker", marker)):
        mean, sd = standardize_by_train(view, fit)
        norm[name + "_mean"], norm[name + "_std"] = mean, sd
        x = np.nan_to_num((view - mean) / sd, nan=0., posinf=0., neginf=0.)
        inputs.append(torch.as_tensor(x, dtype=torch.float32, device=args.device))
    inputs.append(torch.as_tensor(pc, dtype=torch.float32, device=args.device))
    return dict(inputs=tuple(inputs), rows=rows, means=means, stds=stds, norm=norm, values=values)


def _loader(rows, batch_size, shuffle, seed):
    data = TensorDataset(*(torch.as_tensor(rows[key]) for key in ("sample_idx", "task_id", "y_z")))
    generator = None if seed is None else torch.Generator().manual_seed(seed)
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle, generator=generator)


def _state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _fit(model, data, args, seed, mode, step=0):
    """Train a fresh model or continue it with a zero-initialized residual gain."""
    anchor = mode == "anchor"
    warm = mode == "warm"
    continuation = warm or mode == "continue"
    if warm:
        freeze.configure(model)
        frozen = freeze.snapshot(model)
    tr, va = data["rows"]
    offset = 23000 if continuation else 0
    train = _loader(tr, args.batch_size, True, None if anchor else seed + offset + 1)
    valid = _loader(va, args.batch_size, False, None if anchor else seed + offset + 2)
    gain = "marker_branch.residual_gain"
    weights = [v for k, v in model.named_parameters() if v.requires_grad and k != gain]
    groups = [dict(params=weights, weight_decay=args.weight_decay)]
    if hasattr(model.marker_branch, "residual_gain"):
        groups.append(dict(params=[model.marker_branch.residual_gain], weight_decay=0.))
    optimizer = torch.optim.AdamW(groups, lr=args.lr * (.2 if continuation else 1.))
    epochs = max(EPOCHS) if continuation else args.epochs
    patience = 4 if continuation else args.patience
    best, bad, curve, candidates = float("inf"), 0, [], {}

    def forward(ix, tid):
        x = tuple(v[ix.to(args.device)] for v in data["inputs"])
        if anchor:
            x += (torch.zeros((len(ix), 1), device=args.device),)
        return model(*x, tid.to(args.device))

    for epoch in range(0 if continuation else 1, epochs + 1):
        if not warm and bad >= patience:
            break
        if epoch:
            if warm:
                freeze.train_mode(model)
            else:
                model.train()
            for ix, tid, y in train:
                model.step = step
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.smooth_l1_loss(
                    forward(ix, tid), y.to(args.device), beta=args.loss_beta,
                )
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite genetic objective")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
                optimizer.step()
                step += 1
        if warm:
            freeze.assert_unchanged(model, frozen)
        model.eval()
        with torch.no_grad():
            pred = np.concatenate([forward(ix, tid).cpu().numpy() for ix, tid, _ in valid])
        score = float(np.sqrt(np.mean((pred - va["y_z"]) ** 2)))
        if not np.isfinite(score):
            raise ValueError("Nonfinite genetic validation loss")
        curve.append(dict(epoch=epoch, valid_rmse=score))
        if warm:
            if epoch in EPOCHS:
                candidates[epoch] = _state(model)
        elif score < best - 1e-5:
            best, bad, best_step = score, 0, step
            candidates = {epoch: _state(model)}
        else:
            bad += 1
    if not candidates:
        raise ValueError("No valid genetic checkpoint")
    if not warm:
        model.load_state_dict(next(iter(candidates.values())))
    return dict(curve=curve, states=candidates, step=step if warm else best_step)


def train_m1(crop, views, frame, ids, tasks, fit, valid, test, fold, args=Config()):
    """Train the M1 neural component for one supplied material fold."""
    if crop not in {"maize", "faba", "apple", "wheat", "rice_inia_tj"} or fold not in range(1, 6):
        raise ValueError("Unknown crop or fold")
    values = m1_values(frame, ids, tasks, fit, valid, test)
    data = _prepare(views, tasks, values, fit, valid, args)
    seed = args.seed + 3200 + fold
    dims = views[1].shape[1], views[2].shape[1], len(tasks)
    model = make_genetic(*dims, args, seed, residual=crop == "wheat").to(args.device)
    first = _fit(model, data, args, seed, "initial")
    if crop == "wheat":
        return model, data, [first]
    model = make_genetic(*dims, args, seed, state=model.state_dict()).to(args.device)
    second = _fit(model, data, args, seed, "continue", first["step"])
    return model, data, [first, second]


def train_m2(views, frame, ids, tasks, fit, valid, envs, outer, held=None, args=Config()):
    """Fit one isolated genetic job. Use held for inner source jobs."""
    values, columns = m2_values(frame, ids, tasks, envs, outer, held)
    data = _prepare(views, tasks, values, fit, valid, args)
    data["columns"] = columns
    seed = args.seed + args.snp_seed_offset
    dims = views[1].shape[1], views[2].shape[1], len(tasks)
    anchor = make_anchor(*dims, args, seed).to(args.device)
    first = _fit(anchor, data, args, seed, "anchor")
    state = ThreeViewSNP(anchor.cpu()).state_dict()
    model = make_genetic(*dims, args, seed, state=state).to(args.device)
    warm = _fit(model, data, args, seed, "warm")
    return model, data, [first, warm]


@torch.no_grad()
def predict_neural(model, data, task_id, batch_size=64):
    """Read the current model in original phenotype units for all materials."""
    model.eval()
    inputs = data["inputs"]
    parts = []
    for start in range(0, len(inputs[0]), batch_size):
        batch = [v[start:start + batch_size] for v in inputs]
        tid = torch.full((len(batch[0]),), task_id, device=batch[0].device, dtype=torch.long)
        parts.append(model(*batch, tid).cpu().numpy())
    return (np.concatenate(parts) * data["stds"][task_id] + data["means"][task_id]).astype(np.float32)
