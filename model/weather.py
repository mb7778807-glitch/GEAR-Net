"""Five-window weather descriptors and masked source-history contrast."""

import numpy as np


def masked_weighted_mean(z, log_weights):
    mask=np.isfinite(z)
    masked=np.where(mask, np.asarray(log_weights)[None,:], -np.inf)
    top=np.max(masked,axis=1);top=np.where(np.isfinite(top),top,0.)
    weight=np.exp(masked-top[:,None]);den=weight.sum(1)
    return np.divide((np.nan_to_num(z)*weight).sum(1),den,out=np.zeros(len(z)),where=den>0)


def features(history,weather,query,source):
    assert query not in source
    values=history[source].to_numpy(float)
    counts=np.isfinite(values).sum(0)
    mu=np.divide(np.nansum(values,axis=0),counts,out=np.zeros(len(source)),where=counts>0)
    var=np.divide(np.nansum((values-mu)**2,axis=0),counts,out=np.zeros(len(source)),where=counts>0)
    sd=np.sqrt(var);sd=np.where(sd>1e-8,sd,1.)
    z=(values-mu)/sd;mask=np.isfinite(z)
    source_w=np.stack([weather[e] for e in source])
    m=source_w.mean(0);s=source_w.std(0);s=np.where(s>1e-8,s,1.)
    x=(source_w-m)/s;q=(weather[query]-m)/s
    distances=np.mean((x-q)**2,axis=1)
    pair=np.mean((x[:,None]-x[None,:])**2,axis=2)
    positive=pair[np.triu_indices(len(source),1)];positive=positive[positive>1e-10]
    bandwidth=float(np.median(positive)) if len(positive) else 1.
    log_weights=-distances/bandwidth
    weights=np.exp(log_weights-log_weights.max());weights/=weights.sum()
    np.testing.assert_allclose(weights.sum(),1.,atol=1e-12)
    uniform=masked_weighted_mean(z,np.zeros(len(source)))
    weather_mean=masked_weighted_mean(z,log_weights)
    shifted=masked_weighted_mean(z,np.roll(log_weights,1))
    return dict(uniform_history=uniform,weather_history=weather_mean,
        weather_contrast=weather_mean-uniform,shifted_weather_contrast=shifted-uniform),dict(
        source_envs=source,query=query,bandwidth=bandwidth,weights=weights.tolist(),
        available_counts=mask.sum(1),effective_environment_count=float(1/np.sum(weights**2)))


def summaries(raw):
    result={}
    for env,seq in raw.items():
        seq=np.asarray(seq,float)
        assert seq.ndim==2 and len(seq)>=5 and np.isfinite(seq).all(),env
        result[env]=np.concatenate([np.r_[block.mean(0),block.std(0)] for block in np.array_split(seq,5)])
    return result
