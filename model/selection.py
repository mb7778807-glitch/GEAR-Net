"""Initial source-only history coefficient selection from frozen v1."""

import numpy as np

HGRID = (0., .15, .3, .5, .7, 1.)
BETAS = (0., .05, .1, .25, .5)


def corr(y,x):
    if len(y)<3 or np.std(y)<1e-10 or np.std(x)<1e-10:return None
    return float(np.corrcoef(y,x)[0,1])


def source_choice(cases,grid,args):
    records=[]
    for value in grid:
        gains=[];errors=[]
        for y,b,f in cases:
            old=corr(y,b);new=corr(y,b+value*f)
            if old is None or new is None:raise ValueError('Undefined source PCC')
            gains.append(new-old);errors.append(float(np.sqrt(np.mean((y-b-value*f)**2))))
        records.append(dict(value=float(value),gain=float(np.mean(gains)),worst=float(min(gains)),
            positive=float(np.mean(np.asarray(gains)>0)),rmse=float(np.mean(errors))))
    eligible=[r for r in records if r['value']>0 and len(cases)>=args.v78_history_min_envs
        and r['gain']>=args.v78_history_min_mean_gain and r['worst']>=args.v78_history_min_gain_floor
        and r['positive']>=args.v78_history_min_pos_frac]
    chosen=max(eligible,key=lambda r:(r['gain'],-r['rmse'],-r['value'])) if eligible else records[0]
    return chosen['value'],records
