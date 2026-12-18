"""Three-view genotype encoder and its initialization scaffold."""

import copy

import torch
from torch import nn


class PositionConvBranch(nn.Module):
    def __init__(self, hidden_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=15, stride=8, padding=7),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(32, 64, kernel_size=9, stride=4, padding=4),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(64, hidden_dim, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        return self.net(x).squeeze(-1)


class MarkerMLPBranch(nn.Module):
    def __init__(self, marker_dim, hidden_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(marker_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class PCBranch(nn.Module):
    def __init__(self, pc_dim, hidden_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(pc_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class ProtoBranch(nn.Module):
    def __init__(self, hidden_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class FullProtoMultitaskModel(nn.Module):
    def __init__(self, variant, marker_dim, pc_dim, n_tasks, hidden_dim=128, task_dim=32, dropout=0.15):
        super().__init__()
        self.variant = variant
        self.position_branch = PositionConvBranch(hidden_dim, dropout)
        self.marker_branch = MarkerMLPBranch(marker_dim, hidden_dim, dropout)
        self.pc_branch = PCBranch(pc_dim, hidden_dim, dropout)
        self.proto_branch = ProtoBranch(hidden_dim, dropout)
        self.task_emb = nn.Embedding(n_tasks, task_dim)
        base_dim = hidden_dim * 4

        if variant == "full_shared":
            self.head = nn.Sequential(
                nn.Linear(base_dim + task_dim, hidden_dim * 2),
                nn.LayerNorm(hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 1),
            )
        elif variant in ("full_task_adapter", "full_task_adapter_proto_anchor"):
            self.shared = nn.Sequential(
                nn.Linear(base_dim, hidden_dim * 2),
                nn.LayerNorm(hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.gamma = nn.Linear(task_dim, hidden_dim)
            self.beta = nn.Linear(task_dim, hidden_dim)
            self.head = nn.Sequential(
                nn.Linear(hidden_dim + task_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )
        else:
            raise ValueError(f"Unknown variant: {variant}")

    def encode(self, x_pos, x_marker, x_pc, x_proto):
        return torch.cat(
            [
                self.position_branch(x_pos),
                self.marker_branch(x_marker),
                self.pc_branch(x_pc),
                self.proto_branch(x_proto),
            ],
            dim=1,
        )

    def forward(self, x_pos, x_marker, x_pc, x_proto, task_id):
        task = self.task_emb(task_id)
        z = self.encode(x_pos, x_marker, x_pc, x_proto)
        if self.variant == "full_shared":
            return self.head(torch.cat([z, task], dim=1)).squeeze(1)
        h = self.shared(z)
        h = h * (1.0 + self.gamma(task)) + self.beta(task)
        return self.head(torch.cat([h, task], dim=1)).squeeze(1)


class ThreeViewSNP(nn.Module):
    def __init__(self, original):
        super().__init__()
        if original.variant != 'full_task_adapter':
            raise ValueError('Only the audited full_task_adapter no_proto checkpoint is supported')
        for name in ('position_branch', 'marker_branch', 'pc_branch', 'task_emb',
                     'shared', 'gamma', 'beta', 'head'):
            setattr(self, name, copy.deepcopy(getattr(original, name)))
        old = self.shared[0]
        if old.in_features % 4:
            raise ValueError('Unexpected four-view width')
        width = old.in_features * 3 // 4
        layer = nn.Linear(width, old.out_features, bias=old.bias is not None)
        with torch.no_grad():
            layer.weight.copy_(old.weight[:, :width])
            if old.bias is not None:
                layer.bias.copy_(old.bias)
        self.shared[0] = layer

    def forward(self, position, marker, pc, task_id):
        task = self.task_emb(task_id)
        z = torch.cat((self.position_branch(position), self.marker_branch(marker), self.pc_branch(pc)), 1)
        h = self.shared(z)
        h = h * (1 + self.gamma(task)) + self.beta(task)
        return self.head(torch.cat((h, task), 1)).squeeze(1)


ARMS=('full','no_marker')


class PairedGenetic(nn.Module):
    def __init__(self,original,arm,seed):
        super().__init__()
        if arm not in ARMS:raise ValueError(arm)
        for name in ('position_branch','pc_branch','task_emb','shared','gamma','beta','head'):
            setattr(self,name,getattr(original,name))
        if arm=='full':
            self.marker_branch=original.marker_branch
        else:
            first=self.shared[0]
            if first.in_features%3:raise ValueError('Unexpected three-view shared input')
            width=first.in_features//3
            columns=torch.cat((torch.arange(width),torch.arange(2*width,3*width)))
            reduced=nn.Linear(2*width,first.out_features,bias=first.bias is not None)
            with torch.no_grad():
                reduced.weight.copy_(first.weight[:,columns])
                if first.bias is not None:reduced.bias.copy_(first.bias)
            self.shared[0]=reduced
        self.arm,self.paired_seed,self.step=arm,int(seed),0

    def component(self,module,value,component_id):
        if not self.training:return module(value)
        devices=[value.device.index if value.device.index is not None else torch.cuda.current_device()] if value.is_cuda else []
        # Removing a module must not shift common branches' dropout streams.
        seed=(self.paired_seed+self.step*131+component_id*1000003)%(2**63-1)
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if value.is_cuda:torch.cuda.manual_seed(seed)
            return module(value)

    def encode(self,position,marker,pc):
        parts=[self.component(self.position_branch,position,1)]
        if self.arm=='full':parts.append(self.component(self.marker_branch,marker,2))
        parts.append(self.component(self.pc_branch,pc,3))
        return self.component(self.shared,torch.cat(parts,1),4)

    def readout(self,z,task_id):
        task=self.task_emb(task_id)
        adapted=z*(1+self.gamma(task))+self.beta(task)
        return self.component(self.head,torch.cat((adapted,task),1),5).squeeze(1)

    def forward(self,position,marker,pc,task_id):
        return self.readout(self.encode(position,marker,pc),task_id)


class MarkerResidual(nn.Module):
    def __init__(self, branch, enabled):
        super().__init__()
        self.net = branch.net
        if len(self.net) != 7 or self.net[0].out_features != self.net[4].out_features:
            raise ValueError('Unexpected original marker topology')
        gain = torch.zeros(())
        if enabled:
            self.residual_gain = nn.Parameter(gain)
        else:
            self.register_buffer('residual_gain', gain)

    def forward(self, x):
        anchor = self.net[1](self.net[0](x))
        update = anchor
        for layer in list(self.net)[2:]:
            update = layer(update)
        # One global scalar, not an individual/task/environment-dependent gate.
        return update + self.residual_gain.tanh() * anchor


def zero_branch(module, inputs, output):
    return output * 0.0


def make_anchor(marker_dim, pc_dim, n_tasks, args, seed):
    """Build the original initializer and zero its prototype output."""
    torch.manual_seed(int(seed))
    model = FullProtoMultitaskModel(
        "full_task_adapter", marker_dim, pc_dim, n_tasks,
        args.hidden_dim, args.task_dim, args.dropout,
    )
    model.proto_branch.register_forward_hook(zero_branch)
    return model


def make_genetic(marker_dim, pc_dim, n_tasks, args, seed, *, residual=True, state=None):
    """Optionally initialize from a pruned, pre-residual state dictionary."""
    anchor = make_anchor(marker_dim, pc_dim, n_tasks, args, seed)
    model = PairedGenetic(ThreeViewSNP(anchor), "full", seed)
    if state is not None:
        model.load_state_dict(state, strict=True)
    if residual:
        model.marker_branch = MarkerResidual(model.marker_branch, True)
    return model
