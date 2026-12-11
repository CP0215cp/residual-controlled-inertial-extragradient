"""Established forward-backward-forward baseline with identical norm line search.

Tseng (2000), DOI 10.1137/S0363012998338806. This baseline is separate
from the revised Korpelevich method and does not change its frozen source.
"""
from pathlib import Path
import json,time,hashlib,random
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from problems import ScaledMonotone,Traffic
ROOT=Path(__file__).resolve().parents[1]
def solve_tseng(p,seed,cfg,dest):
 x=p.initial(seed);p.project(x);p.reset_counters();hist=[];start=time.perf_counter();bt_total=0
 termination='iteration_cap'
 for k in range(cfg['max_iterations']+1):
  reported=p.project(x);freported=p.F(reported)
  z=p.project(reported-cfg['reference_step']*freported)
  R=float(np.linalg.norm(reported-z))/(cfg['reference_step']*max(1.,float(np.linalg.norm(reported))))
  met=p.metrics(reported)
  hist.append(dict(iteration=k,residual=R,elapsed=time.perf_counter()-start,alpha=0.,step=float('nan'),backtracks=0,calls=p.calls,projections=p.projections,**met))
  # FBF iterates may be infeasible; enforce the same explicit feasibility checks.
  if not np.isfinite(R) or met['relative_gap'] < -1e-8:termination='invalid_metrics';break
  if R<=cfg['tolerance'] and met['relative_gap']<=cfg['gap_tolerance'] and max(met['balance_error'],met['nonnegative_error'])<=1e-8:termination='converged';break
  if k==cfg['max_iterations']:break
  fx=p.F(x);lam=cfg['initial_step'];accepted=False
  for bt in range(cfg['max_backtracks']+1):
   y=p.project(x-lam*fx);fy=p.F(y)
   if lam*np.linalg.norm(fx-fy)<=cfg['eta']*np.linalg.norm(x-y)+1e-14:accepted=True;break
   lam*=cfg['rho']
  if not accepted:termination='line_search_failed';break
  x=y+lam*(fx-fy);bt_total+=bt
  hist[-1].update(step=lam,backtracks=bt)
 result=dict(problem=p.name,method='tseng_fbf',seed=seed,termination=termination,iterations=k,residual=R,seconds=time.perf_counter()-start,operator_calls=p.calls,projections=p.projections,projection_seconds=p.projection_seconds,backtracks=bt_total,max_primal=p.max_primal,max_dual=p.max_dual,max_complementarity=p.max_complementarity,**met,settings=cfg)
 dest.mkdir(parents=True,exist_ok=True);pd.DataFrame(hist).to_csv(dest/'history.csv',index=False);np.savez_compressed(dest/'state.npz',x=reported,internal_x=x)
 return result
def main():
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--suite',choices=['synthetic','traffic'],default='synthetic');args=parser.parse_args()
 threadpool_limits(1);cfg=json.loads((ROOT/'config/frozen.json').read_text())
 fingerprint=hashlib.sha256((Path(__file__).read_bytes()+json.dumps(cfg,sort_keys=True).encode())).hexdigest()
 jobs=[]
 if args.suite=='synthetic':
  for pseudo in [True,False]:
   for n in cfg['dimensions']:
    for c in cfg['conditions']:
     for r in cfg['rotations']:
      for seed in cfg['seeds']:jobs.append((dict(n=n,condition=c,nonmonotone=pseudo,rotation=r),seed))
 else:
  for d in cfg['demands']:
   for seed in cfg['traffic_seeds']:jobs.append((dict(multiplier=d,projection_tol=cfg['projection_tolerance']),seed))
 random.Random(8402).shuffle(jobs)
 for i,(params,seed) in enumerate(jobs):
  p=Traffic(**params) if args.suite=='traffic' else ScaledMonotone(**params)
  dest=ROOT/'outputs'/args.suite/(p.name+'__tseng_fbf__'+str(seed));sp=dest/'status.json'
  if sp.exists():
   assert json.loads(sp.read_text())['baseline_fingerprint']==fingerprint;continue
  settings=cfg['common']|cfg[args.suite];begin=time.time()
  try:result=solve_tseng(p,seed,settings,dest)
  except Exception as exc:dest.mkdir(parents=True,exist_ok=True);result=dict(problem=p.name,method='tseng_fbf',seed=seed,termination='failed',error=repr(exc),settings=settings)
  result.update(suite=args.suite,params=params,baseline_fingerprint=fingerprint,initial_sha256=hashlib.sha256(p.initial(seed).tobytes()).hexdigest(),started_unix=begin)
  sp.write_text(json.dumps(result,indent=2),encoding='utf-8')
  if args.suite=='traffic' or i%30==0:print(i+1,len(jobs),p.name,result['termination'],result.get('iterations'),flush=True)
 print('Finished Tseng baseline',args.suite,flush=True)
if __name__=='__main__':main()
