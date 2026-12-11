"""Korpelevich EG baselines and one residual-controlled inertia modification."""
from __future__ import annotations
import time, json
import numpy as np

DEFAULTS=dict(max_iterations=5000,tolerance=1e-6,gap_tolerance=1e-6,reference_step=1.,
              initial_step=1.,eta=.7,rho=.5,max_backtracks=60,alpha_cap=.3,
              perturbation=1.,exponent=1.1,feedback_gain=.02)
METHODS=['feedback','fixed_inertia','no_inertia','original_feedback','fixed_step_eg']

def solve(problem,method,seed,settings=None,out=None):
    if method not in METHODS: raise ValueError(method)
    cfg=DEFAULTS|dict(settings or {});x=problem.initial(seed);old=x.copy()
    # Setup/warm-up is identical and outside solve timing for all variants.
    problem.project(x);problem.reset_counters()
    hist=[];last_res=None;termination='iteration_cap';total_bt=0
    lam=cfg['initial_step'];start=time.perf_counter()
    for k in range(cfg['max_iterations']+1):
        fx=problem.F(x);p=problem.project(x-cfg['reference_step']*fx)
        residual=float(np.linalg.norm(x-p))/(cfg['reference_step']*max(1.,float(np.linalg.norm(x))))
        metrics=problem.metrics(x)
        row=dict(iteration=k,residual=residual,elapsed=time.perf_counter()-start,alpha=0.,
                 step=lam,backtracks=0,calls=problem.calls,projections=problem.projections,**metrics)
        hist.append(row)
        if not np.isfinite(residual) or metrics['relative_gap'] < -1e-8:
            termination='invalid_metrics';break
        if residual<=cfg['tolerance'] and metrics['relative_gap']<=cfg['gap_tolerance'] and max(metrics['balance_error'],metrics['nonnegative_error'])<=1e-8:
            termination='converged';break
        if k==cfg['max_iterations']:break
        ratio=residual/max(last_res or residual,1e-30)
        if method=='feedback':
            # Normalize relative residual progress by a prescribed progress scale.
            # This retains useful inertia without giving nearly-stalled descent
            # the same momentum as rapid descent. Growth resets the gate to zero.
            g=min(1.,max(0.,(1.-ratio)/cfg['feedback_gain'])) if last_res is not None else 0.
        elif method=='original_feedback':g=max(0.,1.-ratio) if last_res is not None else 0.
        elif method=='fixed_inertia':g=1.
        else:g=0.
        d=x-old;eps=cfg['perturbation']/(k+1)**cfg['exponent']
        alpha=min(cfg['alpha_cap']*g,eps/max(float(np.linalg.norm(d)),1e-30))
        if k==0:alpha=0.
        w=x+alpha*d;fw=problem.F(w)
        if method!='fixed_step_eg':lam=cfg['initial_step']
        accepted=False
        for bt in range(cfg['max_backtracks']+1):
            y=problem.project(w-lam*fw);fy=problem.F(y)
            if method=='fixed_step_eg' or lam*np.linalg.norm(fw-fy)<=cfg['eta']*np.linalg.norm(w-y)+1e-14:
                accepted=True;break
            lam*=cfg['rho']
        if not accepted:termination='line_search_failed';break
        new=problem.project(w-lam*fy)
        row.update(alpha=float(alpha),step=float(lam),backtracks=bt,displacement=float(np.linalg.norm(w-x)),bound=float(eps))
        total_bt+=bt;old,x=x,new;last_res=residual
    seconds=time.perf_counter()-start
    result=dict(problem=problem.name,method=method,seed=seed,termination=termination,iterations=k,
                residual=residual,seconds=seconds,operator_calls=problem.calls,projections=problem.projections,
                projection_seconds=problem.projection_seconds,backtracks=total_bt,
                max_primal=problem.max_primal,max_dual=problem.max_dual,max_complementarity=problem.max_complementarity,
                **metrics,settings=cfg)
    if out:
        import pandas as pd
        out.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(hist).to_csv(out/'history.csv',index=False)
        np.savez_compressed(out/'state.npz',x=x)
        (out/'status.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result,hist,x
