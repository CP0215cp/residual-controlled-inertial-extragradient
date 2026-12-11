"""Recompute terminal metrics independently of the iteration implementation."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from problems import Traffic,ScaledMonotone
from generalization import ShiftedCubic
ROOT=Path(__file__).resolve().parents[1]

def coverage_audit():
 cfg=json.loads((ROOT/'config/frozen.json').read_text());design=json.loads((ROOT/'config/generalization.json').read_text())
 def key(suite,params,method,seed,override=None):
  return json.dumps([suite,params,method,seed,override or {}],sort_keys=True)
 expected=set()
 for pseudo in [True,False]:
  for n in cfg['dimensions']:
   for c in cfg['conditions']:
    for r in cfg['rotations']:
     for seed in cfg['seeds']:
      for m in cfg['methods']+['fixed_step_eg','tseng_fbf']:expected.add(key('synthetic',dict(n=n,condition=c,nonmonotone=pseudo,rotation=r),m,seed))
 for d in cfg['demands']:
  for seed in cfg['traffic_seeds']:
   for m in cfg['methods']+['tseng_fbf']:expected.add(key('traffic',dict(multiplier=d,projection_tol=cfg['projection_tolerance']),m,seed))
 for r in cfg['rotations']:
  for cap in [.1,.3,.6,.8]:
   for gain in [.005,.02,.1]:expected.add(key('sensitivity',dict(n=100,condition=10,nonmonotone=True,rotation=r),'feedback',9090,dict(alpha_cap=cap,feedback_gain=gain)))
 for tol in [1e-8,1e-10,1e-12]:expected.add(key('projection_sensitivity',dict(multiplier=1.,projection_tol=tol),'feedback',9090))
 for n in design['dimensions']:
  for c in design['conditions']:
   for r in design['rotations']:
    for seed in design['seeds']:
     for m in design['methods']:expected.add(key('generalization',dict(n=n,condition=c,rotation=r,cubic_coefficient=design['cubic_coefficient'],solution_shift=design['solution_shift'],nonmonotone=True,family='shifted_cubic'),m,seed))
 sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 code=hashlib.sha256(''.join(sha(ROOT/'src'/n) for n in ['problems.py','solver.py','run_suite.py']).encode()).hexdigest()
 primary=hashlib.sha256((json.dumps(cfg,sort_keys=True)+code).encode()).hexdigest()
 baseline=hashlib.sha256((ROOT/'src/tseng_baseline.py').read_bytes()+json.dumps(cfg,sort_keys=True).encode()).hexdigest()
 supplementary=hashlib.sha256(json.dumps([design,cfg],sort_keys=True).encode()+b''.join((ROOT/'src'/f).read_bytes() for f in ['generalization.py','problems.py','solver.py','tseng_baseline.py'])).hexdigest()
 actual=[];fingerprint_errors=[];settings_errors=[]
 for sp in (ROOT/'outputs').glob('*/*/status.json'):
  s=json.loads(sp.read_text());suite=s['suite'];settings=s['settings']
  override={k:settings[k] for k in ['alpha_cap','feedback_gain']} if suite=='sensitivity' else {}
  actual.append(key(suite,s['params'],s['method'],s['seed'],override))
  fpfield,fp=('supplement_fingerprint',supplementary) if suite=='generalization' else ('baseline_fingerprint',baseline) if s['method']=='tseng_fbf' else ('fingerprint',primary)
  if s.get(fpfield)!=fp:fingerprint_errors.append(str(sp))
  target=cfg['common']|cfg['traffic' if suite in ['traffic','projection_sensitivity'] else 'synthetic']|override
  if s['method']=='fixed_step_eg':target['initial_step']=cfg['common']['eta']/ScaledMonotone(**s['params']).lipschitz_bound()
  if any(settings.get(k)!=v for k,v in target.items()):settings_errors.append(str(sp))
 return dict(passed=set(actual)==expected and len(actual)==len(expected) and not fingerprint_errors and not settings_errors,expected=len(expected),actual=len(actual),missing=sorted(expected-set(actual)),unexpected=sorted(set(actual)-expected),duplicates=len(actual)-len(set(actual)),fingerprint_errors=fingerprint_errors,settings_errors=settings_errors)
def main():
 threadpool_limits(1);checks=[];pairs={};audits=[]
 for sp in sorted((ROOT/'outputs').glob('*/*/status.json')):
  s=json.loads(sp.read_text());label=str(sp.parent.relative_to(ROOT/'outputs'))
  if s['termination']=='failed':checks.append(dict(run=label,passed=False,error=s.get('error')));continue
  x=np.load(sp.parent/'state.npz')['x'];h=pd.read_csv(sp.parent/'history.csv');cfg=s['settings']
  key=(s['suite'],s['problem'],s['seed']);pairs.setdefault(key,set()).add(s['initial_sha256'])
  if s['suite'] in ['traffic','projection_sensitivity']:
   p=Traffic(s['params']['multiplier'],projection_tol=1e-12)
   fx=p.F(x);proj=p.project(x-cfg['reference_step']*fx)
   R=float(np.linalg.norm(x-proj))/(cfg['reference_step']*max(1.,float(np.linalg.norm(x))))
   met=p.metrics(x)
   ok=abs(R-s['residual'])<2e-7 and abs(met['relative_gap']-s['relative_gap'])<1e-10
   ok=ok and max(met['balance_error'],met['nonnegative_error'])<1e-8
   audits.append(dict(run=label,residual_stored=s['residual'],residual_tighter=R,primal=p.max_primal,dual=p.max_dual,complementarity=p.max_complementarity))
  else:
   n=s['params']['n'];w=np.geomspace(1,s['params']['condition'],n);omega=s['params']['rotation']
   star=s['params']['solution_shift']*np.where(np.arange(n)%2==0,1.,-1.) if s['suite']=='generalization' else np.zeros(n)
   z=x-star;v=w*z
   if s['suite']=='generalization':v=v+s['params']['cubic_coefficient']*z**3
   v=v.copy();v[0::2]-=omega*z[1::2];v[1::2]+=omega*z[0::2]
   fx=(2+np.sin(6*z[0]) if s['params']['nonmonotone'] else 1)*v
   proj=np.clip(x-cfg['reference_step']*fx,-1,1)
   R=float(np.linalg.norm(x-proj))/(cfg['reference_step']*max(1.,float(np.linalg.norm(x))))
   ok=abs(R-s['residual'])<1e-12 and abs(np.linalg.norm(x-star)-s['solution_error'])<1e-12
  ok=ok and len(h)==s['iterations']+1 and abs(h.iloc[-1]['residual']-s['residual'])<1e-12
  initial=p.initial(s['seed']) if s['suite'] in ['traffic','projection_sensitivity'] else np.random.default_rng(s['seed']).uniform(-1,1,s['params']['n'])
  ok=ok and hashlib.sha256(initial.tobytes()).hexdigest()==s['initial_sha256']
  if s['termination']=='iteration_cap':ok=ok and s['iterations']==cfg['max_iterations']
  if s['termination']=='converged':ok=ok and s['residual']<=cfg['tolerance'] and s['relative_gap']<=cfg['gap_tolerance']
  if s['method'] not in ['tseng_fbf']:
   upd=h.iloc[:-1]
   ok=ok and bool((upd['displacement']<=upd['bound']*(1+1e-10)+1e-14).all())
   k=s['iterations'];bt=s['backtracks'];expected=3*k+1+bt
   ok=ok and s['projections']==expected
   ok=ok and s['operator_calls']==expected+(k+1 if s['suite'] in ['traffic','projection_sensitivity'] else 0)
  else:
   k=s['iterations'];bt=s['backtracks']
   ok=ok and s['projections']==3*k+2+bt
   ok=ok and s['operator_calls']==3*k+1+bt+(k+1 if s['suite']=='traffic' else 0)
  checks.append(dict(run=label,passed=bool(ok),residual_recomputed=R,termination=s['termination']))
  if len(checks)%100==0:print('Validated',len(checks),flush=True)
 paired=all(len(v)==1 for v in pairs.values())
 cert=[]
 for n in [10,100,1000]:
  p=ScaledMonotone(n,100,True,100);cert.append(dict(n=n,nonmonotonicity_witness=p.witness(),known_solution_residual=float(np.linalg.norm(p.F(np.zeros(n))))))
 report=dict(passed=all(c['passed'] for c in checks) and paired and all(c['nonmonotonicity_witness']<0 for c in cert),runs=len(checks),paired_initialization_hashes=paired,certificates=cert,checks=checks,projection_audits=audits)
 nonlinear_cert=[]
 for n in [10,100,1000]:
  p=ShiftedCubic(n,100,100)
  nonlinear_cert.append(dict(n=n,nonmonotonicity_witness=p.witness(),known_solution_residual=float(np.linalg.norm(p.F(p.solution)))))
 report['supplementary_certificates']=nonlinear_cert
 report['coverage']=coverage_audit()
 report['expected_runs']=1644
 report['complete_design']=report['coverage']['passed']
 report['passed']=report['passed'] and report['complete_design'] and all(c['nonmonotonicity_witness']<0 and c['known_solution_residual']==0 for c in nonlinear_cert)
 (ROOT/'outputs/validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 print(json.dumps({k:v for k,v in report.items() if k not in ['checks','projection_audits']},indent=2),flush=True)
 if not report['passed']:raise SystemExit('Validation failed: inspect outputs/validation.json')
if __name__=='__main__':main()
