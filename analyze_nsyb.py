#!/usr/bin/env python3
"""Reproduce nSyb figures; run from repository root with .venv/bin/python."""
from pathlib import Path
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

root=Path('data/nSyb'); out=root/'Final'; out.mkdir(parents=True,exist_ok=True)
all_=pd.read_csv(root/'csv/nSyb_all_5_rmats_events.csv',low_memory=False)
sig=pd.read_csv(root/'csv/nSyb_significant_5_rmats_events.csv',low_memory=False)
assert set(sig.CompleteEventID).issubset(set(all_.CompleteEventID))
U=set(all_.GeneID.dropna().astype(str)); S=set(sig.GeneID.dropna().astype(str)) & U
sets={}
for kind in ('TF','RBP'):
 d=pd.read_csv(f'data/niranjan/{kind}_master_brain_csv/All events.csv',low_memory=False).dropna(subset=[kind,'gene_id'])
 sets[kind]={str(k):set(g.gene_id.astype(str)) for k,g in d.groupby(kind)}
# Two-set SuperExactTest upper tail is the hypergeometric survival probability.
def upper(N,K,n,x):
 if x<=0:return 1.0
 def lc(a,b):return math.lgamma(a+1)-math.lgamma(b+1)-math.lgamma(a-b+1)
 terms=[lc(K,i)+lc(N-K,n-i)-lc(N,n) for i in range(x,min(K,n)+1) if 0<=n-i<=N-K]
 if not terms:return 0.
 m=max(terms);return min(1.,math.exp(m)*sum(math.exp(t-m) for t in terms))
rows=[]
for kind,groups in sets.items():
 for name,genes in groups.items():
  tested=genes & U; hit=tested & S
  rows.append(dict(kind=kind,regulator=name,regulated_genes=len(genes),nsyb_significant_gene_overlap=len(hit),no_significant_nsyb_gene_overlap=len(genes-hit),percent_overlap=100*len(hit)/len(genes),nsyb_tested_regulated_genes=len(tested),nsyb_tested_genes=len(U),nsyb_significant_genes=len(S),p_value=upper(len(U),len(S),len(tested),len(hit))))
summary=pd.DataFrame(rows); summary.to_csv(out/'panel_ABCD_gene_counts.csv',index=False)
reg=['Clamp','fkh','Sox14']; rbps=['Hrb98DE','Sxl','TBPH']; pairs=[]
for tf in reg:
 for rbp in rbps:
  a=sets['TF'][tf]; b=sets['RBP'][rbp]; pairs.append(dict(TF=tf,RBP=rbp,TF_genes=len(a),RBP_genes=len(b),shared_genes=len(a&b),percent_TF_genes=100*len(a&b)/len(a)))
pairs=pd.DataFrame(pairs); pairs.to_csv(out/'panel_GH_shared_gene_counts.csv',index=False)
rbp_union=set().union(*sets['RBP'].values()); f=[]
for tf,genes in sets['TF'].items():
 f.append(dict(TF=tf,TF_genes=len(genes),shared_with_any_RBP=len(genes&rbp_union),percent_shared=100*len(genes&rbp_union)/len(genes)))
f=pd.DataFrame(f);f.to_csv(out/'panel_F_gene_counts.csv',index=False)
# Record every TF/RBP pair against nSyb; the three-way p-value is not inferred from a pairwise test.
pairsex=[]
for tf,a in sets['TF'].items():
 for rbp,b in sets['RBP'].items():
  common=a&b&U; hit=common&S
  pairsex.append(dict(TF=tf,RBP=rbp,shared_genes_tested_in_nSyb=len(common),shared_genes_significant_in_nSyb=len(hit),background_genes=len(U),p_value=upper(len(U),len(S),len(common),len(hit))))
pairtests=pd.DataFrame(pairsex)
order=np.argsort(pairtests.p_value.to_numpy()); ranked=pairtests.p_value.to_numpy()[order]*len(pairtests)/np.arange(1,len(pairtests)+1)
q=np.empty(len(order)); q[order]=np.minimum(1,np.minimum.accumulate(ranked[::-1])[::-1]); pairtests['BH_fdr']=q
pairtests.to_csv(out/'tf_rbp_shared_genes_nsyb_exact_tests.csv',index=False)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.dpi':140})
purple='#aa83d8'; peach='#ffc891'; green='#44bd82'; teal='#41bda9'
def save(fig,name):
 fig.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight'); plt.close(fig)
def label_stacked(ax, x, lower, upper):
 for xi,lo,hi in zip(x,lower,upper):
  total=lo+hi
  if total:
   for base,value in ((0,lo),(lo,hi)):
    if value:
     ax.text(xi,base+value/2,f'{100*value/total:.1f}%',ha='center',va='center',fontsize=5.5,rotation=90)
def bars(kind,percentage=False):
 d=summary[summary.kind==kind].sort_values('regulator',key=lambda s:s.str.lower()); x=np.arange(len(d)); hit=d.nsyb_significant_gene_overlap.to_numpy(); rest=d.no_significant_nsyb_gene_overlap.to_numpy(); total=hit+rest
 if percentage: hit=hit/total*100;rest=rest/total*100
 fig,ax=plt.subplots(figsize=(max(10,len(d)*.4),4.8)); ax.bar(x,hit,color=purple,label='Sex-specifically spliced gene overlap');ax.bar(x,rest,bottom=hit,color=peach,label='No significant sex-specific gene overlap');
 if percentage:
  label_stacked(ax,x,hit,rest)
 else:
  for xi,lo,hi in zip(x,hit,rest):
   ax.annotate(f'{100*lo/(lo+hi):.1f}% / {100*hi/(lo+hi):.1f}%',(xi,lo+hi),xytext=(0,3),textcoords='offset points',ha='center',va='bottom',fontsize=5.5,rotation=90)
  ax.margins(y=.30)
 ax.set_xticks(x,d.regulator,rotation=65,ha='right'); ax.set_ylabel('Percent of regulated genes' if percentage else 'Number of regulated genes');fig.text(.01,.99,('B' if percentage else 'A') if kind=='TF' else ('D' if percentage else 'C'),ha='left',va='top',fontweight='bold',fontsize=14);(fig.legend(loc='lower center',bbox_to_anchor=(.5,0),ncol=2,frameon=False,fontsize=8) if percentage else ax.legend(frameon=False,fontsize=8));ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);fig.tight_layout(rect=(0,.10,1,1) if percentage else None);save(fig,('B' if percentage else 'A') if kind=='TF' else ('D' if percentage else 'C'))
for k in ('TF','RBP'):
 for p in (False,True):bars(k,p)
fig,axes=plt.subplots(1,2,figsize=(10,4))
for ax,tf in zip(axes,['fkh','Sox14']):
 a=sets['TF'][tf]&U; b=S; hit=len(a&b);ax.add_patch(Circle((.42,.5),.29,color=green,alpha=.8));ax.add_patch(Circle((.62,.5),.29,color=teal,alpha=.8));ax.text(.28,.5,str(len(a-b)),ha='center');ax.text(.52,.5,str(hit),ha='center');ax.text(.75,.5,str(len(b-a)),ha='center');ax.text(.42,.87,f'{tf}: {len(a)}',ha='center');ax.text(.72,.87,f'Sex-specific: {len(b)}',ha='center');ax.text(.5,.1,f'Exact upper-tail p = {upper(len(U),len(b),len(a),hit):.2g}',ha='center');ax.set(xlim=(0,1),ylim=(0,1),aspect='equal',title=f'{tf} and sex-specifically spliced genes');ax.axis('off')
fig.text(.01,.99,'E',ha='left',va='top',fontweight='bold',fontsize=14);fig.suptitle('Overlap with sex-specifically spliced brain genes',fontweight='bold');fig.tight_layout();save(fig,'E')
d=f.sort_values('TF',key=lambda s:s.str.lower());fig,ax=plt.subplots(figsize=(12,4.8));x=np.arange(len(d));ax.bar(x,d.percent_shared,color=peach,label='Shared with ≥1 RBP');ax.bar(x,100-d.percent_shared,bottom=d.percent_shared,color='#a7dd9a',label='No RBP overlap');label_stacked(ax,x,d.percent_shared.to_numpy(),(100-d.percent_shared).to_numpy());ax.set_xticks(x,d.TF,rotation=65,ha='right');ax.set_ylabel('Percent of TF-regulated genes');fig.text(.01,.99,'F',ha='left',va='top',fontweight='bold',fontsize=14);fig.legend(loc='lower center',bbox_to_anchor=(.5,0),ncol=2,frameon=False);fig.tight_layout(rect=(0,.1,1,1));save(fig,'F')
colors=['#777777','#a630a1','#20a5c5']
for metric,panel,ylabel in [('percent_TF_genes','G','Percent of TF-regulated genes'),('shared_genes','H','Number of shared genes')]:
 fig,ax=plt.subplots(figsize=(6,4.4));x=np.arange(len(reg));width=.23
 for j,r in enumerate(rbps):
  dd=pairs.set_index(['TF','RBP']);v=[dd.loc[(t,r),metric] for t in reg];ax.bar(x+(j-1)*width,v,width,color=colors[j],label=r)
  percentages=[dd.loc[(t,r),'percent_TF_genes'] for t in reg]
  for xi,height,pct in zip(x+(j-1)*width,v,percentages):
   ax.annotate(f'{pct:.1f}%',(xi,height),xytext=(0,3),textcoords='offset points',ha='center',va='bottom',fontsize=7,rotation=90)
 ax.margins(y=.22)
 ax.set_xticks(x,['CLAMP','Fkh','Sox14']);ax.set_ylabel(ylabel);fig.text(.01,.99,panel,ha='left',va='top',fontweight='bold',fontsize=14);fig.legend(loc='lower center',bbox_to_anchor=(.5,0),ncol=3,frameon=False,title='RBP');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);fig.tight_layout(rect=(0,.15,1,1));save(fig,panel)
counts=all_.groupby('EventType').size().rename('all_tested').to_frame().join(sig.groupby('EventType').size().rename('significant')).fillna(0).astype(int);counts['not_in_significant_set']=counts.all_tested-counts.significant;counts.to_csv(out/'nSyb_event_type_counts.csv')
fig,ax=plt.subplots(figsize=(7,4.5));x=np.arange(len(counts));ax.bar(x,counts.significant,color=purple,label='Sex-specific');ax.bar(x,counts.not_in_significant_set,bottom=counts.significant,color=peach,label='Other tested events');
for xi,lo,hi in zip(x,counts.significant,counts.not_in_significant_set):
 total=lo+hi
 ax.annotate(f'{100*lo/total:.1f}%',(xi,lo),xytext=(0,5),textcoords='offset points',ha='center',va='bottom',fontsize=9,color='#553080')
 ax.text(xi,lo+hi*.55,f'{100*hi/total:.1f}%',ha='center',va='center',fontsize=9)
ax.set_xticks(x,counts.index);ax.set_ylabel('Number of rMATS events');ax.set_xlabel('Event type');ax.legend(frameon=False);fig.tight_layout();save(fig,'nSyb_event_types')
print('All events',len(all_),'significant',len(sig),'tested genes',len(U),'significant genes',len(S));print(summary.query("kind == 'TF' and regulator in ['fkh','Sox14']").to_string(index=False))
