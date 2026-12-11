"""Shared VI interface; analytic projections and audited network QP projection."""
from __future__ import annotations
import time
import numpy as np
from scipy import sparse
import osqp
from legacy_traffic import SiouxFalls

class ScaledMonotone:
    """Positive scaling of a strongly monotone linear map with skew blocks."""
    def __init__(self,n=100,condition=10,nonmonotone=True,rotation=0.):
        self.n=n; self.condition=condition; self.nonmonotone=nonmonotone
        self.rotation=rotation
        self.name=f'{"pseudo" if nonmonotone else "monotone"}_n{n}_c{condition}_r{rotation:g}'
        self.weights=np.geomspace(1,condition,n)
        self.calls=self.projections=0; self.projection_seconds=0.
        self.max_primal=self.max_dual=self.max_complementarity=0.
    def F(self,x):
        self.calls+=1
        v=self.weights*x
        v=v.copy();v[0::2]-=self.rotation*x[1::2];v[1::2]+=self.rotation*x[0::2]
        return (2+np.sin(6*x[0]) if self.nonmonotone else 1.)*v
    def lipschitz_bound(self):
        return (3*(self.condition+self.rotation)+6*(np.linalg.norm(self.weights)+self.rotation*np.sqrt(self.n))) if self.nonmonotone else self.condition+self.rotation
    def project(self,z):
        self.projections+=1
        return np.clip(z,-1.,1.)
    def initial(self,seed): return np.random.default_rng(seed).uniform(-1,1,self.n)
    def metrics(self,x):
        return {'solution_error':float(np.linalg.norm(x)), 'relative_gap':0., 'balance_error':0., 'nonnegative_error':0.}
    def reset_counters(self):
        self.calls=self.projections=0; self.projection_seconds=0.
    def witness(self):
        a=np.zeros(self.n); b=a.copy();a[0]=.5;b[0]=.51
        return float(np.dot(self.F(b)-self.F(a),b-a))

class Traffic:
    def __init__(self,multiplier=1.,projection_tol=1e-11):
        self.data=SiouxFalls.load();self.data.demand*=multiplier
        self.name=f'SiouxFalls_d{multiplier:g}';self.n=self.data.origins*self.data.link_count
        self.tol=projection_tol; self.multiplier=multiplier
        self.calls=self.projections=0;self.projection_seconds=0.
        self.max_primal=self.max_dual=self.max_complementarity=0.
        self.qp=[]
        # Separable origin subproblems preserve the full arc-flow feasible set.
        A=sparse.vstack([sparse.csc_matrix(self.data.A),sparse.eye(self.data.link_count)],format='csc')
        for b in self.data.balance_reduced:
            s=osqp.OSQP()
            s.setup(P=sparse.eye(self.data.link_count,format='csc'),q=np.zeros(self.data.link_count),A=A,
                    l=np.r_[b,np.zeros(self.data.link_count)],u=np.r_[b,np.full(self.data.link_count,np.inf)],
                    eps_abs=projection_tol,eps_rel=0.,max_iter=100000,polishing=True,verbose=False,
                    adaptive_rho=True,check_termination=25)
            self.qp.append(s)
    def F(self,x):
        self.calls+=1
        return self.data.cost(x,extended=True)[0]
    def project(self,z):
        t=time.perf_counter();self.projections+=1
        z=z.reshape(self.data.origins,self.data.link_count);out=np.empty_like(z)
        for r,s in enumerate(self.qp):
            s.update(q=-z[r]);res=s.solve(raise_error=False)
            if res.info.status_val not in [1,2]: raise RuntimeError(f'projection {res.info.status}')
            u=res.x;lam=res.y[:self.data.node_count-1];nu=res.y[self.data.node_count-1:]
            primal=max(float(np.max(np.abs(self.data.A@u-self.data.balance_reduced[r]))),max(0.,-float(u.min())))
            dual=max(float(np.max(np.abs(u-z[r]+self.data.A.T@lam+nu))),max(0.,float(nu.max())))
            comp=float(np.max(np.abs(u*nu)))
            self.max_primal=max(self.max_primal,primal);self.max_dual=max(self.max_dual,dual)
            self.max_complementarity=max(self.max_complementarity,comp)
            if max(primal,dual,comp)>max(5e-8,100*self.tol): raise RuntimeError(f'projection KKT {primal,dual,comp}')
            out[r]=u
        self.projection_seconds+=time.perf_counter()-t
        return out.ravel()
    def initial(self,seed):
        rng=np.random.default_rng(seed)
        # Feasible independently perturbed shortest-route assignments.
        return (self.data.shortest_path_flow(self.data.free_time*rng.uniform(.7,1.3,self.data.link_count))/self.data.Q).ravel()
    def metrics(self,x):
        self.calls+=1 # account for the cost evaluation inside the equilibrium-gap calculation
        gap,*_=self.data.relative_gap(x);bal,neg=self.data.feasible_errors(x)
        return {'solution_error':float('nan'),'relative_gap':float(gap),'balance_error':bal,'nonnegative_error':neg}
    def reset_counters(self):
        self.calls=self.projections=0;self.projection_seconds=0.
        self.max_primal=self.max_dual=self.max_complementarity=0.
