"""Export the supplied workflow illustration and seven measured result figures."""
from pathlib import Path
import json, shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from summarize import read_runs
ROOT=Path(__file__).resolve().parents[1];DEST=(ROOT.parents[1] if (ROOT.parents[1]/'FIGURES').is_dir() else ROOT)/'FIGURES'
LABEL={'feedback':'Normalized feedback','fixed_inertia':'Fixed inertia','no_inertia':'Line-search EG','original_feedback':'Original feedback','fixed_step_eg':'Fixed-step EG','tseng_fbf':'Tseng forward-backward-forward'}
COL=dict(zip(LABEL,['#126782','#d17a22','#477a42','#9364a8','#777777','#b33c4a']))
# Figure 1 is a supplied illustration. The labels and the parsing preview are corrected
# here so that the drawing agrees with the manuscript: the full public network is used,
# the preview carries the retained link attributes, the demand entry is positive and the
# header typo is removed.
FIG1_FONTS=('C:/Windows/Fonts/ARIALNB.TTF','/Library/Fonts/Arial Narrow Bold.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf')
FIG1_LINKS=(('1','2','25900','6','0.15'),('1','3','23403','4','0.15'),('2','1','25900','6','0.15'),('2','6','4958','5','0.15'),('3','1','23403','4','0.15'))
FIG1_CELLS=((530,556),(560,586),(589,633),(636,679),(682,715))
FIG1_BANDS=((168,181),(185,198),(202,215),(219,232),(236,249))
FIG1_BASE=(178,195,212,229,246)
def fig1_font(size):
 for path in FIG1_FONTS:
  if Path(path).exists():return ImageFont.truetype(path,size)
 raise FileNotFoundError('a condensed bold face is required to retouch Figure 1')
def correct_workflow(image):
 d=ImageDraw.Draw(image)
 d.rectangle([912,146,1078,170],fill='white')
 d.text((995,167),'SIOUX FALLS',font=fig1_font(18),fill='black',anchor='ms')
 d.rectangle([840,155,892,172],fill='white')
 d.text((878,170),'25900',font=fig1_font(11),fill='black',anchor='rs')
 d.rectangle([735,240,905,269],fill='white')
 d.text((831,251),'CAPACITY AND FREE-FLOW TIMES',font=fig1_font(15),fill='black',anchor='ms')
 d.text((831,267),'ARE POSITIVE & FINITE',font=fig1_font(15),fill='black',anchor='ms')
 d.rectangle([735,425,910,441],fill='white')
 d.text((820,438),'POSITIVE & FINITE',font=fig1_font(16),fill='black',anchor='ms')
 d.rectangle([683,131,714,147],fill=(8,60,104))
 d.text((698,145),'cost',font=fig1_font(11),fill='white',anchor='ms')
 for band,base,row in zip(FIG1_BANDS,FIG1_BASE,FIG1_LINKS):
  for cell,value in zip(FIG1_CELLS,row):
   d.rectangle([cell[0],band[0],cell[1],band[1]],fill='white')
   d.text(((cell[0]+cell[1])/2,base),value,font=fig1_font(11),fill='black',anchor='ms')
 return image
def save(fig,n):
 if n not in (2,8):fig.tight_layout()
 DEST.mkdir(exist_ok=True)
 fig.savefig(DEST/f'Figure_{n:02d}.pdf',bbox_inches='tight',metadata={'Creator':'Measured data from Project/vi_benchmark'})
 fig.savefig(ROOT/'outputs'/f'Figure_{n:02d}.png',dpi=150,bbox_inches='tight');plt.close(fig)
def history(row):return pd.read_csv(ROOT/row.run_path/'history.csv')
def export_workflow():
 source=ROOT/'assets'/'Figure_01_source.png'
 if not source.exists():source=ROOT/'assets'/'Figure_01.png'
 image=correct_workflow(Image.open(source).convert('RGB'))
 image.save(ROOT/'assets'/'Figure_01.png')
 pixels=np.asarray(image);height,width=pixels.shape[:2]
 DEST.mkdir(exist_ok=True);(ROOT/'outputs').mkdir(exist_ok=True)
 fig=plt.figure(figsize=(width/100,height/100),dpi=100)
 ax=fig.add_axes([0,0,1,1]);ax.imshow(pixels,interpolation='none');ax.set_axis_off()
 fig.savefig(DEST/'Figure_01.pdf',dpi=100,metadata={'Title':'Figure 1 Public network input validation workflow','Creator':'Author-provided workflow illustration'})
 plt.close(fig);image.save(ROOT/'outputs'/'Figure_01.png')
def main():
 d=read_runs();plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.grid':True,'grid.alpha':.2})
 syn=d[d.suite.eq('synthetic')];tr=d[d.suite.eq('traffic')]
 # 1: preserve the supplied input-validation schematic as a static asset.
 export_workflow()
 # 3-4: fixed-inertia comparisons recomputed from the archived records.
 from export_latest_author_figures import export_latest_author_figures
 export_latest_author_figures()
 # 6: all main traffic trajectories, central demand.
 fig,axs=plt.subplots(1,2,figsize=(10,3.5))
 for m in ['feedback','fixed_inertia','no_inertia','original_feedback','tseng_fbf']:
  z=tr[tr.method.eq(m)&tr.multiplier.eq(1)]
  for i,(_,row) in enumerate(z.iterrows()):
   h=history(row)
   for ax,col in zip(axs,['residual','relative_gap']):ax.semilogy(h.iteration,np.maximum(h[col],1e-16),c=COL[m],alpha=.6,lw=1,label=LABEL[m] if i==0 else None)
 axs[0].axhline(1e-5,c='black',ls=':');axs[1].axhline(1e-6,c='black',ls=':')
 axs[0].set_ylabel('Normalized gradient mapping');axs[1].set_ylabel('Relative Wardrop gap')
 for i,ax in enumerate(axs):ax.set_xlabel('Iteration');ax.set_title(chr(65+i))
 axs[1].legend(fontsize=7);save(fig,6)
 # 7: actual individual times, not false precision error bars.
 fig,axs=plt.subplots(1,3,figsize=(11,3.5))
 methods=['feedback','fixed_inertia','no_inertia','original_feedback','tseng_fbf']
 for ax,mult in zip(axs,[.5,1,1.5]):
  for j,m in enumerate(methods):
   z=tr[tr.method.eq(m)&tr.multiplier.eq(mult)]
   vals=z.seconds.to_numpy();offset=np.linspace(-.12,.12,len(vals))
   for pos,(_,row) in enumerate(z.iterrows()):ax.scatter(j+offset[pos],row.seconds,c=COL[m],s=24,marker='o' if row.converged else 'x')
   if len(vals):ax.plot([j-.2,j+.2],[np.median(vals)]*2,c='black',lw=1.5)
  ax.set_xticks(range(len(methods)),[LABEL[m] for m in methods],rotation=35,ha='right');ax.set_title(f'{chr(65+[.5,1,1.5].index(mult))}  Demand multiplier {mult}');ax.set_ylabel('Recorded execution time [s]');ax.set_yscale('log')
 save(fig,7)
 # 5: inertia and accepted steps on prescribed difficult skew case.
 fig,axs=plt.subplots(1,2,figsize=(10,3.5))
 z=syn[syn.nonmonotone.eq(True)&syn.n.eq(100)&syn.condition.eq(10)&syn.rotation.eq(100)&syn.seed.eq(2026)]
 for m in ['feedback','fixed_inertia','original_feedback']:
  h=history(z[z.method.eq(m)].iloc[0]).iloc[:-1];axs[0].plot(h.iteration,h.alpha,c=COL[m],lw=1,label=LABEL[m]);axs[1].step(h.iteration,h.step,c=COL[m],lw=.8,label=LABEL[m],where='post')
 axs[0].set(xlabel='Iteration',ylabel='Inertia coefficient',title='A');axs[1].set(xlabel='Iteration',ylabel='Accepted step',title='B');axs[1].set_yscale('log');axs[0].legend(fontsize=7);save(fig,5)
 # 8: independent held-out sensitivity.
 fig,axs=plt.subplots(1,3,figsize=(11,3.5))
 se=d[d.suite.eq('sensitivity')].copy()
 if len(se):
  se['cap']=se.settings.map(lambda s:s['alpha_cap']);se['gain']=se.settings.map(lambda s:s['feedback_gain'])
  for ax,rot in zip(axs,[0,10,100]):
   z=se[se.rotation.eq(rot)].pivot(index='cap',columns='gain',values='iterations').sort_index()
   im=ax.imshow(np.log10(z.values),origin='lower',aspect='auto',cmap='cividis',vmin=1,vmax=np.log10(6000))
   for i in range(len(z)):
    for j in range(len(z.columns)):ax.text(j,i,str(int(z.iloc[i,j])),ha='center',va='center',fontsize=8,color='white' if np.log10(z.iloc[i,j])<2.8 else 'black')
   ax.set_xticks(range(len(z.columns)),[str(v) for v in z.columns]);ax.set_yticks(range(len(z)),[str(v) for v in z.index]);ax.set(xlabel='Residual progress scale',ylabel='Inertia upper bound',title=f'{chr(65+[0,10,100].index(rot))}  Skew strength {rot}');ax.grid(False)
  fig.subplots_adjust(left=.06,right=.86,bottom=.19,top=.88,wspace=.38)
  cbax=fig.add_axes([.89,.22,.015,.59]);fig.colorbar(im,cax=cbax,label='log10 iterations')
 save(fig,8)
 # 2: projection accuracy and independent residual recomputation.
 fig,axs=plt.subplots(1,2,figsize=(10,4.4))
 for m in methods:
  z=tr[tr.method.eq(m)]
  for col,marker in [('max_primal','o'),('max_dual','x')]:
   axs[0].scatter(z.multiplier,np.maximum(z[col],1e-18),label=LABEL[m]+(' primal' if col=='max_primal' else ' dual-sign'),marker=marker,s=16,alpha=.75,color=COL[m])
 axs[0].set_yscale('log');axs[0].set(xlabel='Demand multiplier',ylabel='Maximum projection optimality component',title='A')
 au=json.loads((ROOT/'outputs/validation.json').read_text())['projection_audits'] if (ROOT/'outputs/validation.json').exists() else []
 if au:
  SHAPE={'feedback':'o','fixed_inertia':'s','no_inertia':'^','original_feedback':'D','tseng_fbf':'v'}
  for k,q in enumerate(au):
   m=next((x for x in SHAPE if '__'+x+'__' in q['run']),'feedback')
   axs[1].plot(k+1,max(abs(q['residual_tighter']-q['residual_stored']),1e-11),SHAPE[m],ms=4.5,color=COL[m],alpha=.8)
 axs[1].set_yscale('log');axs[1].set(xlabel='Audited traffic terminal state',ylabel='Residual change at tighter projection tolerance',title='B')
 h,l=axs[0].get_legend_handles_labels()
 fig.legend(h,l,loc='lower center',ncol=4,fontsize=7,frameon=False,bbox_to_anchor=(.5,-.03))
 fig.subplots_adjust(bottom=.30,wspace=.28)
 save(fig,2)
 print('Exported one supplied workflow illustration and seven measured PDF result figures',flush=True)
if __name__=='__main__':main()
