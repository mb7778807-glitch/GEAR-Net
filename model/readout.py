"""History-preserving G/H calibration over fixed G, E and weather-history Q.

NumPy-only inference. No labels or crop-specific branches. The parameters must
be selected on permitted source validation and then frozen for inference.
"""
import warnings
import numpy as np


def history_features(source_phenotypes, prior_strength, stability_tau, min_count):
    """Input columns must contain permitted SOURCE environments only."""
    a=np.asarray(source_phenotypes,np.float32)
    if a.ndim!=2 or not a.shape[1]:
        raise ValueError('Expected material x permitted source environment matrix')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        count=np.isfinite(a).sum(1).astype(np.float32)
        mu=np.nanmean(a,axis=0);sd=np.nanstd(a,axis=0)
        z=(a-mu)/np.where(np.isfinite(sd)&(sd>1e-6),sd,1.)
        zm=np.nanmean(z,axis=1);zs=np.nanstd(z,axis=1)
        scales=np.nanstd(a.astype(float),axis=0)
    cr=count/np.maximum(count+prior_strength,1e-6)
    sr=np.exp(-.5*(np.nan_to_num(zs,nan=10.)/max(stability_tau,1e-6))**2)
    old=(np.clip(cr*sr,0.,1.).astype(np.float32)*zm).astype(np.float32)
    old[count<min_count]=np.nan
    scales=scales[np.isfinite(scales)&(scales>1e-6)]
    scale=float(scales.mean()) if len(scales) else 1.
    clean=lambda x:np.nan_to_num(x*scale,nan=0.,posinf=0.,neginf=0.).astype(np.float32)
    return dict(old=clean(old),preserved=clean(zm),count=count,available=count>0,
                environment_mean=mu,environment_sd=sd,scale=scale)


def predict_components(g,h_original,h_old_raw,h_preserved,e_weighted,q_weighted,
                       history_available,original_alpha,g_source_mean,parameters):
    """All inputs aligned by material ID. Returns phenotype-scale components.

M1 has no own-source history for unseen materials: history_available must be
false. The caller must enforce this eligibility, not infer it from phenotype
files. This fallback property alone is NOT M1 five-fold validation.
"""
    g,h_original,h_old_raw,h_preserved,e_weighted,q_weighted=[np.asarray(x,float)
        for x in (g,h_original,h_old_raw,h_preserved,e_weighted,q_weighted)]
    available=np.asarray(history_available,bool)
    if any(x.shape!=g.shape for x in (h_original,h_old_raw,h_preserved,e_weighted,q_weighted,available)):
        raise ValueError('All component arrays must have the same shape')
    if not all(np.isfinite(x).all() for x in (g,h_original,h_old_raw,h_preserved,e_weighted,q_weighted)):
        raise ValueError('Non-finite prediction input')
    preserve=int(parameters['preserve']);g_weight=float(parameters['g'])
    h_weight=float(original_alpha if parameters['h'] is None else parameters['h'])
    if preserve not in (0,1) or not (0<=g_weight<=1 and 0<=h_weight<=2):
        raise ValueError('Parameters outside frozen candidate bounds')
    fallback=preserve==0 and g_weight==1 and parameters['h'] is None
    selected=h_preserved if preserve else h_old_raw
    h_delta=np.where(available,h_weight*selected-h_original,0.)
    g_delta=np.where(available,(g_weight-1.)*(g-float(g_source_mean)),0.)
    if fallback:
        # Preserve exact baseline, including any original floating-point scaling.
        h_delta=np.zeros_like(g);g_delta=np.zeros_like(g)
    prediction=g+h_original+e_weighted+q_weighted+g_delta+h_delta
    return dict(G=g,G_adjustment=g_delta,H_original=h_original,H_final=h_original+h_delta,
                E=e_weighted,Q=q_weighted,prediction=prediction)


def pcc(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float)
    if y.shape!=p.shape or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('Invalid source validation arrays')
    if len(y)<3 or np.std(y)<1e-10 or np.std(p)<1e-10:return np.nan
    return float(np.corrcoef(y,p)[0,1])


def select_source_parameters(cases):
    """Exactly three source-held cases. Never pass target-environment labels.

Each case is {inputs: kwargs for predict_components excluding parameters,
              observed: source validation labels}.
"""
    if len(cases)!=3:raise ValueError('This frozen protocol requires three source cases')
    base=dict(preserve=0,g=1.,h=None)
    baseline=[pcc(case['observed'],predict_components(**case['inputs'],parameters=base)['prediction']) for case in cases]
    records=[]
    for preserve in (0,1):
        for g_weight in (0.,.25,.5,.75,1.):
            for h_weight in (None,0.,.25,.5,.75,1.,1.5,2.):
                params=dict(preserve=preserve,g=g_weight,h=h_weight)
                scores=np.array([pcc(case['observed'],predict_components(**case['inputs'],parameters=params)['prediction']) for case in cases])
                gains=scores-np.asarray(baseline);valid=np.isfinite(gains).all()
                mean=float(gains.mean()) if valid else None
                worst=float(gains.min()) if valid else None
                positive=int(np.sum(gains>1e-8))
                eligible=params==base or (valid and mean>=.001 and worst>=-.002 and positive>=2)
                records.append(dict(parameters=params,mean_gain=mean,worst_gain=worst,positive=positive,eligible=bool(eligible)))
    eligible=[r for r in records if r['eligible'] and r['parameters']!=base]
    def key(r):
        p=r['parameters'];return (r['mean_gain'],-p['preserve'],-abs(p['g']-1.),p['h'] is None)
    choice=max(eligible,key=key) if eligible else next(r for r in records if r['parameters']==base)
    return dict(choice=choice,grid=records,fallback=choice['parameters']==base)
