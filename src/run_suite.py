"""Frozen restartable experiments with paired independent initializations."""
from pathlib import Path
import argparse,json,hashlib,platform,sys,time,random
from importlib.metadata import version
import numpy as np
from threadpoolctl import threadpool_limits,threadpool_info
from problems import ScaledMonotone,Traffic
from solver import solve
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--suite',choices=['synthetic','traffic','sensitivity','all'],default='all');args=parser.parse_args()
    threadpool_limits(1)
    cfg=json.loads((ROOT/'config/frozen.json').read_text(encoding='utf-8'))
    code_hash=hashlib.sha256(''.join(sha(ROOT/'src'/n) for n in ['problems.py','solver.py','run_suite.py']).encode()).hexdigest()
    fingerprint=hashlib.sha256((json.dumps(cfg,sort_keys=True)+code_hash).encode()).hexdigest()
    env=dict(python=sys.version,platform=platform.platform(),machine=platform.machine(),processor=platform.processor(),packages={n:version(n) for n in ['numpy','scipy','pandas','matplotlib','osqp','threadpoolctl']},thread_pools=threadpool_info(),fingerprint=fingerprint,code_hash=code_hash,data_sha256={p.name:sha(p) for p in sorted((ROOT/'data/raw').glob('SiouxFalls_*.txt'))})
    OUT.mkdir(exist_ok=True);(ROOT/'environment').mkdir(exist_ok=True)
    (ROOT/'environment/runtime.json').write_text(json.dumps(env,indent=2),encoding='utf-8')
    jobs=[]
    if args.suite in ['synthetic','all']:
      for pseudo in [True,False]:
       for n in cfg['dimensions']:
        for cond in cfg['conditions']:
         for rot in cfg['rotations']:
          for seed in cfg['seeds']:
           for method in cfg['methods']+['fixed_step_eg']:
            jobs.append(('synthetic',dict(n=n,condition=cond,nonmonotone=pseudo,rotation=rot),method,seed,{}))
    if args.suite in ['traffic','all']:
      for d in cfg['demands']:
       for seed in cfg['traffic_seeds']:
        for method in cfg['methods']:
         jobs.append(('traffic',dict(multiplier=d,projection_tol=cfg['projection_tolerance']),method,seed,{}))
    if args.suite in ['sensitivity','all']:
      for rot in cfg['rotations']:
       for cap in [.1,.3,.6,.8]:
        for gain in [.005,.02,.1]:
         jobs.append(('sensitivity',dict(n=100,condition=10,nonmonotone=True,rotation=rot),'feedback',9090,dict(alpha_cap=cap,feedback_gain=gain)))
      for tol in [1e-8,1e-10,1e-12]:
       jobs.append(('projection_sensitivity',dict(multiplier=1.,projection_tol=tol),'feedback',9090,{}))
    random.Random(8401).shuffle(jobs)
    manifest=[]
    for i,(suite,params,method,seed,override) in enumerate(jobs):
      p=Traffic(**params) if suite in ['traffic','projection_sensitivity'] else ScaledMonotone(**params)
      settings=cfg['common']| (cfg['traffic'] if isinstance(p,Traffic) else cfg['synthetic']) | override
      if method=='fixed_step_eg':settings['initial_step']=cfg['common']['eta']/p.lipschitz_bound()
      label=p.name+'__'+method+'__'+str(seed)
      if override:label+='__a'+str(override['alpha_cap'])+'_g'+str(override['feedback_gain'])
      if suite=='projection_sensitivity':label+='__tol'+str(params['projection_tol'])
      dest=OUT/suite/label;status=dest/'status.json'
      if status.exists():
       old=json.loads(status.read_text(encoding='utf-8'))
       if old.get('fingerprint')!=fingerprint:raise RuntimeError('Existing run configuration/code mismatch: '+str(dest))
       manifest.append(old);continue
      begin=time.time()
      try:
       result,h,x=solve(p,method,seed,settings,dest)
       result.update(suite=suite,params=params,fingerprint=fingerprint,initial_sha256=hashlib.sha256(p.initial(seed).tobytes()).hexdigest(),started_unix=begin)
      except Exception as exc:
       result=dict(suite=suite,problem=p.name,method=method,seed=seed,params=params,settings=settings,fingerprint=fingerprint,termination='failed',error=repr(exc),started_unix=begin)
       dest.mkdir(parents=True,exist_ok=True)
      status.write_text(json.dumps(result,indent=2),encoding='utf-8');manifest.append(result)
      if suite!='synthetic' or i%20==0:print(f'{i+1}/{len(jobs)} {suite} {label} {result["termination"]} iter={result.get("iterations")} res={result.get("residual")} sec={result.get("seconds")}',flush=True)
    (OUT/f'manifest_{args.suite}.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(f'FINISHED {args.suite}: {len(manifest)} runs',flush=True)
if __name__=='__main__':main()
