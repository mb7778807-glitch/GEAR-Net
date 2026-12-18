"""Source-only M2 continuation with a fixed task readout."""

import torch


FROZEN = ('shared.', 'task_emb.', 'gamma.', 'beta.', 'head.')


def configure(model):
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not name.startswith(FROZEN))
    trainable = [name for name,p in model.named_parameters() if p.requires_grad]
    if not trainable or any(n.startswith(FROZEN) for n in trainable):
        raise ValueError('Invalid frozen readout')
    if 'marker_branch.residual_gain' not in trainable:
        raise ValueError('Internal marker residual must remain trainable')
    return trainable


def train_mode(model):
    model.train()
    # Keep dropout training exactly as in the unfrozen control. Only prevent
    # mutable normalization statistics inside frozen modules from updating.
    for name,module in model.named_modules():
        if (name+'.').startswith(FROZEN) and isinstance(module,torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


def snapshot(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items() if k.startswith(FROZEN)}


def assert_unchanged(model, initial):
    now=model.state_dict()
    if not initial:raise ValueError('No frozen tensors were audited')
    for k,v in initial.items():
        if not torch.equal(v,now[k].detach().cpu()):
            raise ValueError('Frozen tensor changed: '+k)
