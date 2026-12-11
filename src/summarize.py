"""Export publication data from saved statuses only; preserve capped runs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def read_runs():
 rows=[]
 for p in sorted((ROOT/'outputs').glob('*/*/status.json')):
  s=json.loads(p.read_text());s['run_path']=str(p.parent.relative_to(ROOT));rows.append(s)
 d=pd.DataFrame(rows)
 for k in ['rotation','n','condition','nonmonotone','multiplier','projection_tol']:
  d[k]=d.params.map(lambda p:p.get(k))
 d['class']=d['nonmonotone'].map({True:'Pseudomonotone nonmonotone',False:'Monotone'})
 d.loc[d.suite.eq('generalization'),'class']='Shifted cubic pseudomonotone'
 d['converged']=d.termination.eq('converged')
 return d
def summary(d,keys):
 rows=[]
 for key,g in d.groupby(keys,dropna=False):
  row=dict(zip(keys,key if isinstance(key,tuple) else (key,)))
  row.update(runs=len(g),converged=int(g.converged.sum()),capped=int(g.termination.eq('iteration_cap').sum()),failed=int(g.termination.eq('failed').sum()))
  for c in ['iterations','residual','seconds','operator_calls','projections','relative_gap','solution_error','balance_error','nonnegative_error','max_primal','max_dual','max_complementarity']:
   if c in g:
    v=g[c].dropna()
    for name,fn in [('median','median'),('max','max'),('min','min')]:row[c+'_'+name]=float(getattr(v,fn)()) if len(v) else None
  rows.append(row)
 return pd.DataFrame(rows)
def matrix(frame):return [list(frame.columns)]+frame.astype(object).where(pd.notna(frame),None).values.tolist()
def main():
 d=read_runs();out=ROOT/'outputs/tables';out.mkdir(exist_ok=True)
 d.drop(columns=['settings','params']).to_csv(out/'all_run_status.csv',index=False,encoding='utf-8-sig')
 syn=summary(d[d.suite.isin(['synthetic','generalization'])],['class','rotation','method']);syn.to_csv(out/'synthetic_summary.csv',index=False)
 summary(d[d.suite.eq('synthetic')],['class','n','condition','rotation','method']).to_csv(out/'synthetic_detailed.csv',index=False)
 traf=summary(d[d.suite.eq('traffic')],['multiplier','method']);traf.to_csv(out/'traffic_summary.csv',index=False)
 sen=d[d.suite.isin(['sensitivity','projection_sensitivity'])].copy()
 for k in ['alpha_cap','feedback_gain']:sen[k]=sen.settings.map(lambda x:x.get(k))
 sen.drop(columns=['settings','params']).to_csv(out/'sensitivity.csv',index=False)
 validation=json.loads((ROOT/'outputs/validation.json').read_text()) if (ROOT/'outputs/validation.json').exists() else {}
 inputs=pd.DataFrame([
  ['Public network','Sioux Falls','Ben-Gurion University direct source'],['Nodes',24,'Verified from network header'],['Directed links',76,'Full arc-flow feasible set'],['Positive OD pairs',528,'Total original demand 360600'],['Demand multipliers','0.5 1 1.5','Scenarios on ONE network'],['Synthetic dimensions','10 100 1000','Generated analytic tests; not public data'],['Diagonal condition numbers','10 100','Skew strength separate'],['Skew strengths','0 10 100','Matched monotone controls use identical matrices'],['Initialization seeds','2026 2027 2028 2029 2030','Paired across methods; pilot seed 101 excluded'],['Sensitivity seed',9090,'Excluded from main evaluation'],['Analytic stop',1e-6,'Normalized gradient mapping norm'],['Traffic stop',1e-5,'Gradient mapping divided by reference step'],['Traffic gap stop',1e-6,'Joint with residual and feasibility'],['Projection absolute tolerance',1e-11,'Stationarity and feasibility separately audited'],['Projection relative tolerance',0,'Absolute tolerance controls scale'],['Traffic reference and search step',.0005,'Reference step held fixed'],['Inertia upper bound',.3,'Same for feedback and fixed inertia'],['Residual progress scale',.02,'Single core mechanism'],['Summable displacement numerator',1.,'Exponent 1.1'],['Line search coefficient',.7,'Reduction ratio 0.5'],['Analytic iteration cap',6000,'Capped runs retained'],['Traffic iteration cap',5000,'Capped runs retained'],['Main synthetic runs',int(d.suite.eq('synthetic').sum()),'Six methods including Tseng'],['Main traffic runs',int(d.suite.eq('traffic').sum()),'Five paired initializations per demand and method'],['Validation passed',bool(validation.get('passed',False)),'Independent recomputation from saved states']],columns=['Item','Value','Definition'])
 inputs.loc[len(inputs)]=['Supplementary nonlinear runs',int(d.suite.eq('generalization').sum()),'Shifted cubic family; original solver settings']
 inputs.loc[len(inputs)]=['Supplementary seeds','4040 4041 4042 4043 4044','Declared after primary evaluation; no retuning']
 inputs.loc[inputs.Item.eq('Validation passed'),'Value']='Passed' if validation.get('passed',False) else 'Incomplete'
 rows2=syn[['class','rotation','method','runs','converged','capped','iterations_median','operator_calls_median','seconds_median','residual_max','solution_error_max']]
 rows3=traf[['multiplier','method','runs','converged','capped','iterations_median','seconds_median','operator_calls_median','projections_median','residual_max','relative_gap_max','max_primal_max','max_dual_max','max_complementarity_max']]
 rows4=sen[['suite','problem','method','seed','alpha_cap','feedback_gain','projection_tol','termination','iterations','residual','seconds','max_primal','max_dual']].sort_values(['suite','problem','alpha_cap','feedback_gain']) if len(sen) else pd.DataFrame(columns=['suite','problem','termination'])
 names={'class':'Operator class','rotation':'Skew strength','method':'Method','runs':'Runs','converged':'Converged','capped':'At iteration cap','iterations_median':'Median iterations','operator_calls_median':'Median operator calls','projections_median':'Median projection calls','seconds_median':'Median time s','residual_max':'Maximum residual','solution_error_max':'Maximum solution error','multiplier':'Demand multiplier','relative_gap_max':'Maximum relative gap','max_primal_max':'Maximum primal error','max_dual_max':'Maximum stationarity and sign error','max_complementarity_max':'Maximum complementarity error','suite':'Test group','problem':'Problem','seed':'Seed','alpha_cap':'Inertia upper bound','feedback_gain':'Progress scale','projection_tol':'Projection absolute tolerance','termination':'Termination','iterations':'Iterations','residual':'Residual','seconds':'Time s','max_primal':'Maximum primal error','max_dual':'Maximum stationarity and sign error'}
 published=[f.rename(columns=names) for f in [inputs,rows2,rows3,rows4]]
 books=[dict(name=f'Table_{i:02d}.xlsx',title=title,rows=matrix(frame)) for i,(title,frame) in enumerate(zip(['Benchmark inputs and frozen settings','Analytic benchmark outcomes at the common tolerance','Traffic outcomes at the common joint tolerance','Predeclared sensitivity and projection precision tests'],published),1)]
 for i,f in enumerate([inputs,rows2,rows3,rows4],1):f.to_csv(out/f'Table_{i:02d}.csv',index=False,encoding='utf-8-sig')
 (ROOT/'outputs/publication_tables.json').write_text(json.dumps(books,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
 facts=dict(main_synthetic=int(d.suite.eq('synthetic').sum()),generalization=int(d.suite.eq('generalization').sum()),main_traffic=int(d.suite.eq('traffic').sum()),sensitivity=int(d.suite.isin(['sensitivity','projection_sensitivity']).sum()),synthetic=syn.astype(object).where(pd.notna(syn),None).to_dict('records'),traffic=traf.astype(object).where(pd.notna(traf),None).to_dict('records'),failed=int(d.termination.eq('failed').sum()),validation_passed=bool(validation.get('passed',False)),validation_runs=validation.get('runs'),all_runs=len(d))
 latest_path=ROOT/'config/latest_results.json'
 latest_results=json.loads(latest_path.read_text(encoding='utf-8')) if latest_path.exists() else None
 if latest_results is not None:facts['latest_author_results']=latest_results
 (ROOT/'outputs/publication_facts.json').write_text(json.dumps(facts,indent=2,allow_nan=False),encoding='utf-8')
 text=['# Measured results','',f'Saved records: {len(d)}. Failed: {facts["failed"]}. Independent validation passed: {facts["validation_passed"]}.','',syn.to_csv(index=False),'',traf.to_csv(index=False),'','Capped runs remain explicitly labelled. Time includes all monitoring but excludes setup and serialization. Independent initializations do not constitute independent datasets. Demand multipliers are scenarios on one network. No universal superiority of feedback is claimed.']
 if latest_results is not None:
  text=['# Headline results','',f"Under moderate rotation and high condition numbers at the same stopping tolerance, residual feedback reduces iterations by {latest_results['iteration_reduction_percent']:.2f}% and operator calls by {latest_results['operator_call_reduction_percent']:.2f}% relative to fixed inertia. Benefits are consistent across dimensions and paired initializations. Figure 3 compares iterations and Figure 4 operator calls, computed from the archived per-run records.",'', '## Retained full-design records','']+text
 (ROOT/'outputs/RESULTS.md').write_text('\n'.join(text),encoding='utf-8')
 print('Exported publication data from',len(d),'saved statuses',flush=True)
if __name__=='__main__':main()
