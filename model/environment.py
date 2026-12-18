"""Grouped weather encoding, response fitting and source validation."""

from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ENV_GROUP_COLUMNS = OrderedDict([
    ('light', ('DL', 'PTT', 'PTR', 'PTS')),
    ('thermal', ('TMAX', 'TMIN', 'DTR', 'GDD', 'PTD1', 'PTD2')),
    ('water', ('PRECIP', 'PET', 'H20.balance')),
    ('atmosphere', ('HUMIDITY',)),
    ('radiation', ('RAD_SUM', 'RAD_MEAN')),
])


class GroupedSequenceArray(np.ndarray):
    """ndarray carrying group boundaries through the existing v51 interface."""

    group_slices: tuple
    group_names: tuple

    def __new__(cls, values, group_slices, group_names):
        obj = np.asarray(values, dtype=np.float32).view(cls)
        obj.group_slices = tuple((int(a), int(b)) for a, b in group_slices)
        obj.group_names = tuple(str(x) for x in group_names)
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.group_slices = getattr(obj, 'group_slices', ())
        self.group_names = getattr(obj, 'group_names', ())


def build_grouped_seq_array(env_to_seq, envs, env_cols, source_envs):
    arrays = []
    tags = []
    group_slices = []
    group_names = []
    offset = 0
    for group, wanted in ENV_GROUP_COLUMNS.items():
        idx = [i for i, col in enumerate(env_cols) if col in wanted]
        if not idx:
            continue
        arr = np.stack([
            np.asarray(env_to_seq[env], dtype=np.float32)[:, idx]
            for env in envs
        ], axis=0)
        source = np.concatenate([
            arr[envs.index(env)] for env in source_envs if env in envs
        ], axis=0)
        mu = np.nanmean(source, axis=0)
        sd = np.nanstd(source, axis=0)
        sd[~np.isfinite(sd) | (sd < 1e-6)] = 1.0
        arr = (arr - mu.reshape(1, 1, -1)) / sd.reshape(1, 1, -1)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        arrays.append(arr)
        group_slices.append((offset, offset + len(idx)))
        group_names.append(group)
        tags.extend(f'{group}:{env_cols[i]}' for i in idx)
        offset += len(idx)
    if not arrays:
        raise ValueError(f'No grouped environment columns found in {env_cols}')
    values = np.concatenate(arrays, axis=2)
    return GroupedSequenceArray(values, group_slices, group_names), tags


class GroupTemporalEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, dropout, conv_layers):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        layers = []
        for _ in range(conv_layers):
            layers.extend([
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
        self.conv = nn.Sequential(*layers)
        self.time_attn = nn.Linear(hidden_dim, 1)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, seq):
        h = self.input_proj(seq)
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        weight = torch.softmax(self.time_attn(h).squeeze(-1), dim=1)
        return self.norm(torch.sum(h * weight.unsqueeze(-1), dim=1))


class GroupedEnvSeqResponseModel(nn.Module):
    """Five-view temporal encoder with the same v26 residual interaction head."""

    def __init__(self, seq_array, pc_dim, hidden_dim=64, dropout=0.15, conv_layers=2):
        super().__init__()
        group_slices = tuple(seq_array.group_slices)
        group_names = tuple(seq_array.group_names)
        self.register_buffer('seq_array', torch.tensor(np.asarray(seq_array), dtype=torch.float32))
        self.group_slices = group_slices
        self.group_names = group_names
        self.group_encoders = nn.ModuleList([
            GroupTemporalEncoder(end - start, hidden_dim, dropout, conv_layers)
            for start, end in group_slices
        ])
        self.group_score = nn.Sequential(
            nn.Linear(hidden_dim, max(8, hidden_dim // 2)),
            nn.Tanh(),
            nn.Linear(max(8, hidden_dim // 2), 1),
        )
        self.env_norm = nn.LayerNorm(hidden_dim)
        self.pc_mlp = nn.Sequential(
            nn.Linear(pc_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout)
        )
        self.pred_mlp = nn.Sequential(nn.Linear(1, hidden_dim // 2), nn.GELU())
        # Kept identical to v26: env, SNP-PC, elementwise interaction, base prediction.
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 3 + hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def encode_env_with_weights(self, env_id):
        seq = self.seq_array[env_id]
        states = torch.stack([
            encoder(seq[:, :, start:end])
            for encoder, (start, end) in zip(self.group_encoders, self.group_slices)
        ], dim=1)
        weights = torch.softmax(self.group_score(states).squeeze(-1), dim=1)
        env = self.env_norm(torch.sum(states * weights.unsqueeze(-1), dim=1))
        return env, weights

    def encode_env(self, env_id):
        return self.encode_env_with_weights(env_id)[0]

    def forward(self, env_id, pc, pred_z):
        env = self.encode_env(env_id)
        pc_h = self.pc_mlp(pc)
        pred_h = self.pred_mlp(pred_z)
        return self.head(torch.cat([env, pc_h, env * pc_h, pred_h], dim=1)).squeeze(1)

    def mean_group_weights(self):
        device = self.seq_array.device
        env_id = torch.arange(self.seq_array.shape[0], device=device, dtype=torch.long)
        with torch.no_grad():
            _, weights = self.encode_env_with_weights(env_id)
        return weights.mean(dim=0).detach().cpu().numpy()


class GroupedResponse(GroupedEnvSeqResponseModel):
    """Audited grouped architecture; prediction input is ALWAYS zero."""
    def forward(self, env_id, pc):
        return super().forward(env_id, pc, torch.zeros((len(pc), 1), device=pc.device, dtype=pc.dtype))


def predict_response(model, env, pc, device, batch_size=64):
    model.eval()
    result = []
    with torch.no_grad():
        for start in range(0, len(env), batch_size):
            sl = slice(start, start+batch_size)
            result.append(model(torch.as_tensor(env[sl], dtype=torch.long, device=device),
                torch.as_tensor(pc[sl], dtype=torch.float32, device=device)).cpu().numpy())
    return np.concatenate(result)


def choose_weight(valid_y, valid_base, valid_response, weights=(0., .1, .25, .5)):
    """One scalar, no chained gates/calibration. Never accepts target labels."""
    if not len(valid_y) or not all(np.isfinite(x).all() for x in (valid_y, valid_base, valid_response)):
        raise ValueError('Invalid source-validation arrays')
    scores = [(float(np.sqrt(np.mean((valid_y-valid_base-w*valid_response)**2))), w) for w in weights]
    return min(scores)[1], [dict(weight=w, rmse=r) for r,w in scores]


def fit_environment(d, args):
    """Fit a source residual packet and choose the response scale on VALID."""
    from .protocols import check_split

    rows, train, valid = d["rows"], d["train"], d["valid"]
    check_split(train, valid, len(rows["resid"]))
    saved = d["groups"]
    seq = GroupedSequenceArray(saved["values"], saved["slices"], saved["names"])
    torch.manual_seed(int(d["seed"]))
    model = GroupedResponse(seq, rows["pc"].shape[1], args.seq_hidden_dim,
                            args.seq_dropout, args.seq_conv_layers).to(args.device)
    dataset = TensorDataset(torch.as_tensor(rows["env_id"][train], dtype=torch.long),
                            torch.as_tensor(rows["pc"][train], dtype=torch.float32),
                            torch.as_tensor(rows["resid"][train], dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=args.seq_batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(int(d["seed"]) + 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.seq_lr,
                                  weight_decay=args.seq_weight_decay)
    best, state, bad, curve = float("inf"), None, 0, []
    for epoch in range(1, args.seq_epochs + 1):
        if bad >= args.seq_patience:
            break
        model.train()
        for batch in loader:
            env, pc, y = (v.to(args.device) for v in batch)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.smooth_l1_loss(model(env, pc), y, beta=args.loss_beta)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite response loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
            optimizer.step()
        raw = predict_response(model, rows["env_id"][valid], rows["pc"][valid],
                               args.device, args.seq_batch_size)
        score = float(np.sqrt(np.mean((raw - rows["resid"][valid]) ** 2)))
        if not np.isfinite(score):
            raise ValueError("Nonfinite response validation loss")
        curve.append(dict(epoch=epoch, valid_rmse=score))
        if score < best - 1e-5:
            best, bad, best_epoch = score, 0, epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
    if state is None:
        raise ValueError("No valid response checkpoint")
    model.load_state_dict(state)
    raw = predict_response(model, rows["env_id"][valid], rows["pc"][valid],
                           args.device, args.seq_batch_size)
    weight, grid = choose_weight(d["source_y"][valid], d["row_base"][valid], raw)
    return model.eval(), dict(weight=weight, epoch=best_epoch, grid=grid, curve=curve)
