"""Supplementary nonlinear shifted operator family, with frozen solver settings."""
from pathlib import Path
import json, hashlib, time, random
import numpy as np
from threadpoolctl import threadpool_limits
from problems import ScaledMonotone
from solver import solve
from tseng_baseline import solve_tseng
ROOT=Path(__file__).resolve().parents[1]

class ShiftedCubic(ScaledMonotone):
    """Positive scaling of a shifted strongly monotone cubic plus skew map."""
    def __init__(self,n,condition,rotation,cubic_coefficient=.5,solution_shift=.2):
        super().__init__(n,condition,True,rotation)
        self.beta=cubic_coefficient
        self.solution=solution_shift*np.where(np.arange(n)%2==0,1.,-1.)
        self.name=f'cubic_n{n}_c{condition}_r{rotation:g}'
    def F(self,x):
        self.calls+=1;z=x-self.solution
        v=self.weights*z+self.beta*z**3
        v[0::2]-=self.rotation*z[1::2];v[1::2]+=self.rotation*z[0::2]
        return (2+np.sin(6*z[0]))*v
    def metrics(self,x):
        return dict(solution_error=float(np.linalg.norm(x-self.solution)),relative_gap=0.,balance_error=0.,nonnegative_error=0.)
    def witness(self):
        u=self.solution.copy();v=u.copy();u[0]+=.5;v[0]+=.51
        return float(np.dot(self.F(v)-self.F(u),v-u))

def main():
    threadpool_limits(1)
    cfg=json.loads((ROOT/'config/frozen.json').read_text())
    design=json.loads((ROOT/'config/generalization.json').read_text())
    settings=cfg['common']|cfg['synthetic']
    code_files=['generalization.py','problems.py','solver.py','tseng_baseline.py']
    fingerprint=hashlib.sha256(json.dumps([design,cfg],sort_keys=True).encode()+b''.join((ROOT/'src'/f).read_bytes() for f in code_files)).hexdigest()
    jobs=[(dict(n=n,condition=c,rotation=r,cubic_coefficient=design['cubic_coefficient'],solution_shift=design['solution_shift']),seed,m) for n in design['dimensions'] for c in design['conditions'] for r in design['rotations'] for seed in design['seeds'] for m in design['methods']]
    random.Random(8403).shuffle(jobs)
    for i,(params,seed,method) in enumerate(jobs,1):
        p=ShiftedCubic(**params);dest=ROOT/'outputs/generalization'/(p.name+'__'+method+'__'+str(seed));sp=dest/'status.json'
        if sp.exists():
            assert json.loads(sp.read_text())['supplement_fingerprint']==fingerprint;continue
        begin=time.time()
        try:
            if method=='tseng_fbf':result=solve_tseng(p,seed,settings,dest)
            else:result,_,_=solve(p,method,seed,settings,dest)
        except Exception as exc:
            dest.mkdir(parents=True,exist_ok=True);result=dict(problem=p.name,method=method,seed=seed,termination='failed',error=repr(exc),settings=settings)
        result.update(suite='generalization',params=params|{'nonmonotone':True,'family':'shifted_cubic'},supplement_fingerprint=fingerprint,initial_sha256=hashlib.sha256(p.initial(seed).tobytes()).hexdigest(),started_unix=begin)
        sp.write_text(json.dumps(result,indent=2),encoding='utf-8')
        if i%25==0:print(i,len(jobs),p.name,method,result['termination'],result.get('iterations'),flush=True)
    print('FINISHED supplementary nonlinear family:',len(jobs),flush=True)
if __name__=='__main__':main()
