"""Native marker head, certified Huber fit and source-side calibration."""

import time

import numpy as np
import torch
from torch import nn


class AdditiveTask(nn.Module):
    """The saved native full-marker head, evaluated from the marker input."""
    def __init__(self,state,marker_std,mean,sd):
        super().__init__()
        for key,value in dict(w=state['w'],b=state['b'],marker_std=marker_std).items():
            self.register_buffer(key,torch.as_tensor(value).detach().clone())
        self.mean=float(mean);self.sd=float(sd)

    def forward(self,normalized_marker):
        # Match the adopted FP32 feature construction followed by FP64 solve.
        x=(normalized_marker*self.marker_std/(normalized_marker.shape[1]**.5)).double()
        return ((x@self.w.double()+self.b.double())*self.sd+self.mean).float()


RATIOS = (.01, .1, 1., 10., 100.)


ALPHAS = (0., .25, .5, .75, 1.)


def select_lambda(records):
    import math
    if len(records) != len(RATIOS) or tuple(r['ratio'] for r in records) != RATIOS:
        raise ValueError('Complete ordered prespecified shrinkage grid required')
    if not all(math.isfinite(r['valid_huber']) for r in records):
        raise ValueError('Nonfinite source validation loss')
    best = min(r['valid_huber'] for r in records)
    return max((r for r in records if r['valid_huber'] <= best+1e-12), key=lambda r:r['ratio'])


def pcc(y, p):
    import numpy as np
    y, p = np.asarray(y, float), np.asarray(p, float)
    if min(y.std(), p.std()) < 1e-12:
        return None
    return float(np.corrcoef(y, p)[0, 1])


def select_alpha(y, g, candidate):
    import numpy as np
    y, g, candidate = (np.asarray(v, float) for v in (y, g, candidate))
    if y.ndim != 1 or y.shape != g.shape or y.shape != candidate.shape or len(y)<3:
        raise ValueError('Invalid source validation arrays')
    if not all(np.isfinite(v).all() for v in (y,g,candidate)):
        raise ValueError('Nonfinite source validation data')
    scores = [dict(alpha=a,pcc=pcc(y,(1-a)*g+a*candidate)) for a in ALPHAS]
    finite = [s for s in scores if s['pcc'] is not None]
    if not finite:
        return dict(alpha=0.,scores=scores,reason='undefined_fallback_G')
    best = max(s['pcc'] for s in finite)
    return dict(alpha=min(s['alpha'] for s in finite if s['pcc']>=best-1e-12),
                scores=scores,reason='source_VALID_PCC_tie_lower_alpha')


def variance_trace(x, chunk=256):
    # Keep the same per-marker mean and second moment in FP64. Only avoid
    # materializing square(x) for the entire high-dimensional marker matrix.
    terms = []
    for start in range(0, x.shape[1], chunk):
        z = x[:, start:start+chunk]
        terms.append(z.square().mean(0) - z.mean(0).square())
    return float(torch.cat(terms).sum())


def objective(x, y, w, b, coefficient, sample_weights):
    error = x@w+b-y
    losses = torch.nn.functional.smooth_l1_loss(error, torch.zeros_like(error), beta=.75, reduction='none')
    return .5*(losses*sample_weights).sum()/sample_weights.sum() + coefficient*w.square().sum()


def diagnostics(x, y, w, b, coefficient, sample_weights):
    with torch.no_grad():
        a = .5*sample_weights/sample_weights.sum()
        error = x@w+b-y
        primal = objective(x, y, w, b, coefficient, sample_weights)
        t = a*(error/.75).clamp(-1, 1)
        feasible = t-a*t.sum()/a.sum()
        scale = min(1., float((a/feasible.abs().clamp_min(1e-30)).min()))
        feasible *= scale
        dual = -feasible@y - .75/2*(feasible.square()/a).sum() - (x.T@feasible).square().sum()/(4*coefficient)
        gap, value = float(primal-dual), float(primal)
        if gap < -1e-8*max(1., abs(value)):
            raise ValueError('Invalid weighted dual certificate')
        gap = max(0., gap)
        gradient = x.T@t + 2*coefficient*w
        return dict(objective=value, dual_lower_bound=float(dual), gap=gap,
            relative_gap=gap/max(value, 1e-12), certified=gap <= 1e-8+1e-4*max(value, 1e-12),
            total_gradient_norm=float(gradient.norm()), intercept_gradient=float(t.sum()))


def lbfgs_solve(x, y, sample_weights, coefficient, maximum=6000, resume=None, checkpoint=None):
    if (sample_weights <= 0).any():
        raise ValueError('Fit weights must be positive')
    w = torch.zeros(x.shape[1], dtype=torch.float64, device=x.device, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([w,b], lr=1., max_iter=20, history_size=5,
        tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn='strong_wolfe')
    iterations, stall, curve = 0, 0, []
    if resume is not None:
        with torch.no_grad():
            w.copy_(resume['w'].to(x.device)); b.copy_(resume['b'].to(x.device))
        opt.load_state_dict(resume['optimizer'])
        iterations, stall, curve = resume['iterations'], resume['stall'], resume['curve']
    current = diagnostics(x,y,w,b,coefficient,sample_weights)
    started = time.time()
    def closure():
        opt.zero_grad(set_to_none=True)
        loss = objective(x,y,w,b,coefficient,sample_weights)
        if not torch.isfinite(loss): raise ValueError('Nonfinite weighted Huber loss')
        loss.backward(); return loss
    while iterations < maximum and not current['certified']:
        before = current['objective']; old = int(opt.state[w].get('n_iter',0))
        opt.param_groups[0]['max_iter'] = min(20,maximum-iterations)
        opt.step(closure)
        used = int(opt.state[w].get('n_iter',0))-old; iterations += used
        current = diagnostics(x,y,w,b,coefficient,sample_weights)
        if current['objective'] > before+1e-10*max(1.,abs(before)):
            raise ValueError('Weighted objective increased')
        stall = stall+1 if used == 0 or before-current['objective'] < 1e-14*max(1.,before) else 0
        curve.append(dict(iterations=iterations,**current))
        if checkpoint:
            checkpoint(dict(w=w.detach().cpu(),b=b.detach().cpu(),optimizer=opt.state_dict(),
                            iterations=iterations,stall=stall,curve=curve))
        if stall >= 2: break
    return dict(w=w.detach().cpu(),b=b.detach().cpu(),iterations=iterations,final=current,curve=curve,
                elapsed_seconds=time.time()-started)


def irls(x, y, sample_weights, coefficient, resume, checkpoint=None, maximum=200):
    started = time.time()
    w, b = resume['w'].to(x).clone(), resume['b'].to(x).clone()
    current = diagnostics(x, y, w, b, coefficient, sample_weights)
    initial = dict(current)
    curve = list(resume.get('curve', []))
    kernel = x @ x.T
    ones = torch.ones_like(y)
    a = .5 * sample_weights / sample_weights.sum()
    for iteration in range(maximum):
        if current['certified']:
            break
        with torch.no_grad():
            error = x @ w + b - y
            diagonal = 2 * coefficient * error.abs().clamp_min(.75) / a
            system = kernel.clone()
            system.diagonal().add_(diagonal)
            chol, info = torch.linalg.cholesky_ex(system)
            if int(info) != 0:
                raise ValueError('IRLS system not positive definite; no silent jitter')
            solved = torch.cholesky_solve(torch.stack((y, ones), dim=1), chol)
            next_b = solved[:, 0].sum() / solved[:, 1].sum()
            q = solved[:, 0] - next_b * solved[:, 1]
            next_w = x.T @ q
            after = diagnostics(x, y, next_w, next_b, coefficient, sample_weights)
            if after['objective'] > current['objective'] + 1e-10 * max(1., abs(current['objective'])):
                raise ValueError('IRLS objective increased')
            w, b, current = next_w, next_b, after
            curve.append(dict(method='sample_space_irls', irls_iteration=iteration + 1, **current))
            if checkpoint:
                checkpoint(dict(w=w.cpu(), b=b.cpu(), method='sample_space_irls',
                                iterations=resume.get('iterations', 0), curve=curve,
                                irls_iteration=iteration + 1))
    return dict(w=w.cpu(), b=b.cpu(), iterations=resume.get('iterations', 0),
                final=current, curve=curve, method='sample_space_irls',
                fallback_initial=initial, elapsed_seconds=time.time() - started)


def solve(x, y, sample_weights, coefficient, maximum=6000, resume=None, checkpoint=None):
    if resume is not None and resume.get('method') == 'sample_space_irls':
        state = resume
    else:
        state = lbfgs_solve(x, y, sample_weights, coefficient, maximum=maximum,
                               resume=resume, checkpoint=checkpoint)
        if state['final']['certified']:
            return state
    result = irls(x, y, sample_weights, coefficient, state, checkpoint)
    if not result['final']['certified']:
        raise ValueError('Same Huber objective still uncertified after IRLS fallback')
    return result


def fit_head(normalized_marker, marker_std, y, fit, valid, mean, sd):
    """Select shrinkage using FIT and VALID. Return the unexpanded model."""
    from .protocols import check_split

    check_split(fit, valid, len(y))
    fi = fit[np.isfinite(y[fit])]
    vi = valid[np.isfinite(y[valid])]
    if len(fi) < 2 or not len(vi) or not np.isfinite(sd) or sd <= 0:
        raise ValueError("Invalid additive fit or validation support")
    device = normalized_marker.device
    scale = torch.as_tensor(marker_std, device=device)
    x = (normalized_marker * scale / normalized_marker.shape[1] ** .5).double()
    xf = x[fi]
    target = torch.as_tensor((y[fi] - mean) / sd, dtype=torch.float64, device=device)
    trace = variance_trace(xf)
    if not np.isfinite(trace) or trace <= 0:
        raise ValueError("Nonpositive marker variance")
    grid, solutions = [], {}
    for ratio in RATIOS:
        coefficient = .5 * ratio * trace / (2 * .75 * len(fi))
        state = solve(xf, target, torch.ones_like(target), coefficient)
        with torch.no_grad():
            pred = (x[vi] @ state["w"].to(device) + state["b"].to(device)).cpu().numpy()
        error = abs((y[vi] - mean) / sd - pred)
        loss = np.where(error < .75, .5 * error**2 / .75, error - .375)
        grid.append(dict(ratio=ratio, coefficient=coefficient, valid_huber=float(loss.mean())))
        solutions[ratio] = state
    selected = select_lambda(grid)
    head = AdditiveTask(solutions[selected["ratio"]], marker_std, mean, sd).to(device)
    return head, dict(selected=selected, grid=grid, variance_trace=trace)


def expand_head(normalized_marker, marker_std, y, fit, valid, mean, sd, selection):
    """Refit the selected coefficient on FIT + VALID without reselecting it."""
    from .protocols import check_split

    check_split(fit, valid, len(y))
    ix = np.sort(np.r_[fit[np.isfinite(y[fit])], valid[np.isfinite(y[valid])]])
    device = normalized_marker.device
    scale = torch.as_tensor(marker_std, device=device)
    x = (normalized_marker[ix] * scale / normalized_marker.shape[1] ** .5).double()
    target = torch.as_tensor((y[ix] - mean) / sd, dtype=torch.float64, device=device)
    state = solve(x, target, torch.ones_like(target), selection["selected"]["coefficient"])
    return AdditiveTask(state, marker_std, mean, sd).to(device)
