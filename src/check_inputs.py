"""Read-only input and analytic certificate verification before computation."""
from pathlib import Path
import hashlib,json
import numpy as np
from threadpoolctl import threadpool_limits
from problems import Traffic,ScaledMonotone
from generalization import ShiftedCubic

def main():
    threadpool_limits(1);root=Path(__file__).resolve().parents[1]
    env=json.loads((root/'environment/runtime.json').read_text(encoding='utf-8'))
    for name,digest in env['data_sha256'].items():assert hashlib.sha256((root/'data/raw'/name).read_bytes()).hexdigest()==digest,name
    p=Traffic();d=p.data
    assert np.all(np.isfinite(d.capacity)) and np.all(d.capacity>0)
    assert np.all(np.isfinite(d.free_time)) and np.all(d.free_time>0)
    assert np.all(d.bpr_alpha>=0) and np.all(d.power>=1)
    x=p.initial(2026);p.project(x)
    assert max(d.feasible_errors(x))<1e-12
    for n in [10,100,1000]:
        q=ScaledMonotone(n,100,True,100)
        assert q.witness()<0 and np.linalg.norm(q.F(np.zeros(n)))==0
        c=ShiftedCubic(n,100,100)
        assert c.witness()<0 and np.linalg.norm(c.F(c.solution))==0
    print(json.dumps(dict(input_hashes='passed',nodes=d.node_count,links=d.link_count,positive_od=int(np.count_nonzero(d.demand)),total_demand=d.Q,reference_time=d.T0,projection_primal=p.max_primal,projection_dual=p.max_dual,analytic_certificate='passed'),indent=2))

if __name__=='__main__':main()
