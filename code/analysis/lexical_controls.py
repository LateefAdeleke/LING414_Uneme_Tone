import csv,collections as co,itertools as it
from pathlib import Path
def read(f):return list(csv.DictReader(open(f,encoding='utf-8-sig')))
D=read('phase13_positive_control/control_inventory.csv')
I=read('phase11/lexical_comparison_inventory.csv')
K=['cit','the','one','two']
E=[a for a in D if a['eligible']=='True' and a['construction'] in K]

import sys,os,tempfile
from statistics import mean,stdev
os.environ['MPLCONFIGDIR']=tempfile.mkdtemp()
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(sys.argv[1]);p.mkdir()
def save(n,d):
 with (p/(n+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in d for k in x)));w.writeheader();w.writerows(d)
def ids(g,k='lexical_item_id'):return {x[k] for x in g}
def ls(s):return ';'.join(sorted(s))
def group(d,*keys):
 z=co.defaultdict(list)
 for a in d:z[tuple(a[k] for k in keys)].append(a)
 return dict(sorted(z.items()))
def avg(g):return mean(float(x['central_ST']) for x in g)
def sub(g,k,v):return [x for x in g if x[k]==v]
def rec(g):return ids(g,'recording_id')
def vids(g):return ls(ids(g,'vowel_id'))
def summary(g):
 return dict(n=len(g),tokens=len(ids(g,'word_token_id')),items=len(ids(g)),H=sum(x['origin']=='H' for x in g),L=sum(x['origin']=='L' for x in g),recordings=ls(rec(g)))
def diff(g):
 d=[[avg(z) for z in group(sub(g,'origin',h),'lexical_item_id').values()] for h in 'HL']
 return mean(d[0])-mean(d[1]) if all(d) else None
J={x['vowel_id']:x for x in I}
A=[a for a in D if a['construction'] in K]
assert len(J)==725 and len(A)==238 and len(E)==165 and len(group(E,'word_token_id','position'))==len(E)
for x in E:
 j=J[x['vowel_id']]
 assert j['control_screen']=='True' and j['tone_origin']==x['origin'] and j['lexical_item_id']==x['lexical_item_id']
 assert abs(float(x['central_ST'])-12*np.log2(float(x['central_f0_hz'])))<1e-6
assert not ids(E,'vowel_id')&ids(read('phase12C_validation/priority_vowel_manifest.csv'),'vowel_id')
assert all(len(ids(g,'origin'))==1 for g in group(E,'speaker_id','position','lexical_item_id').values())
cov=[];full=[];comp=[];shifts=[];sens=[];audit=[];counts=[]
for sp in sorted(ids(I,'speaker_id')):
 for k in K:
  g=[x for x in E if x['construction']==k and x['speaker_id']==sp]
  counts.append(dict(speaker=sp,condition=k,**summary(g),items_list=ls(ids(g))))
  for pos in ['S1','S2','S3','S4']:
   u=sub(g,'position',pos)
   full.append(dict(speaker=sp,position=pos,condition=k,**summary(u),H_items=len(ids(sub(u,'origin','H'))),L_items=len(ids(sub(u,'origin','L'))),H_minus_L=diff(u)))
for (sp,l,pos),g in group(I,'speaker_id','lexical_item_id','tbu_normalized').items():
 u=[x for x in A if x['vowel_id'] in ids(g,'vowel_id')]
 d=[x for x in u if x['eligible']=='True']
 for k in K:
  a=sub(u,'construction',k);z=sub(d,'construction',k)
  cov.append(dict(speaker=sp,item=l,position=pos.upper(),condition=k,available=len(a),available_ids=vids(a),available_tokens=len(ids(a,'word_token_id')),raw_origins=ls(ids(a,'origin')),available_recordings=ls(rec(a)),qc=ls(ids(a,'f0_qc_flags')),reasons=ls(ids(a,'existing_exclusion_reasons')-{''}),unresolved_labels=vids([x for x in a if x['control_status']!='rule_supported_control' or x['consistent_origin']!='True']),**summary(z),eligible_ids=vids(z),shared_recordings=ls(rec(z)&rec([x for x in d if x['construction']!=k])),conditions=ls(ids(d,'construction')),condition_count=len(ids(d,'construction'))))
save('construction_coverage',cov);save('full_contrasts',full);save('condition_totals',counts)
for x in A:
 j=J[x['vowel_id']];why=[]
 if x['eligible']!='True':why.append('outside inherited comparison screen or origin conflict')
 if x['vowel_id']=='v00706':why.append('influential numeral two sand: check long vs short cycles')
 if x['speaker_id']=='GAB' and x['position']=='S1' and x['construction'] in ['the','cit']:why.append('citation/article comparison: check boundaries, periodicity and phrase setting')
 if x['eligible']=='True':
  sib=[y for y in E if all(x[k]==y[k] for k in ['speaker_id','position','lexical_item_id','construction'])]
  if max(float(y['central_ST']) for y in sib)-min(float(y['central_ST']) for y in sib)>4:why.append('within-cell spread >4 ST: compare '+vids(sib))
 a={k:x[k] for k in 'vowel_id speaker_id lexical_item_id position origin construction word word_token_id recording_id vowel_start_s vowel_end_s central_f0_hz voiced_fraction_full voiced_fraction_central f0_qc_flags existing_exclusion_reasons control_status eligible original_wav original_textgrid'.split()}
 audit.append(dict(**a,**{k:j[k] for k in ['vowel_identity','phone_context','phrase_position','prosody','other_surface','lexical_form_variant_id']},following_segment='undocumented',review=' | '.join(why) or 'routine',manual_decision='',evidence=''))
save('acoustic_review_manifest',audit)
def paired(g,kk,mode):
 z=[x for x in g if x['construction'] in kk]
 if mode=='full':return z
 keys=['lexical_item_id','origin']+(['recording_id'] if mode=='record' else [])
 return [x for d in group(z,*keys).values() if ids(d,'construction')==set(kk) for x in d]
def delta(z,kk):
 v=[diff(sub(z,'construction',k)) for k in kk]
 return v[1]-v[0] if None not in v else None
def interval(h,l):
 a=stdev(h)**2/len(h);b=stdev(l)**2/len(l)
 df=(a+b)**2/(a*a/(len(h)-1)+b*b/(len(l)-1))
 nodes,w=np.polynomial.legendre.leggauss(128)
 def area(t):return t/2*np.dot(w,np.cos((nodes+1)*t/2)**(df-1))
 lo=0;hi=np.pi/2;goal=.95*area(hi)
 for _ in range(55):
  mid=(lo+hi)/2
  if area(mid)<goal:lo=mid
  else:hi=mid
 return df,np.sqrt(df*(a+b))*np.tan(mid)
for (sp,pos),g in group(E,'speaker_id','position').items():
 for kk in [*it.combinations(K,2),tuple(K)]:
  for mode in ['full','item','record']:
   z=paired(g,kk,mode)
   base=dict(speaker=sp,position=pos,comparison='/'.join(kk),scope=mode)
   row=dict(base)
   for k in kk:
    d=sub(z,'construction',k)
    row.update({k+'_'+key:v for key,v in dict(**summary(d),H_items=len(ids(sub(d,'origin','H'))),L_items=len(ids(sub(d,'origin','L'))),HL=diff(d),item_list=ls(ids(d))).items()})
   if len(kk)==2 and mode!='full':
    hs={'H':[],'L':[]}
    for (l,h),u in group(z,'lexical_item_id','origin').items():
     a,b=[sub(u,'construction',k) for k in kk];shift=avg(b)-avg(a);hs[h].append(shift)
     shifts.append(dict(**base,item=l,origin=h,first=kk[0],second=kk[1],first_ids=vids(a),second_ids=vids(b),first_n=len(a),second_n=len(b),first_recordings=ls(rec(a)),second_recordings=ls(rec(b)),overlap=ls(rec(a)&rec(b)),first_ST=avg(a),second_ST=avg(b),shift_ST=shift))
    for h,v in hs.items():
     if v:row.update({h+'_shift':mean(v),h+'_positive':sum(x>0 for x in v),h+'_negative':sum(x<0 for x in v)})
    val=delta(z,kk);row.update(interaction=val,rank_identifiable=val!=None)
    if min(map(len,hs.values()))>=3:
     df,half=interval(*hs.values());row.update(df=df,lower=val-half,upper=val+half,H_sd=stdev(hs['H']),L_sd=stdev(hs['L']))
    if val!=None:
     for field in ['lexical_item_id','recording_id','vowel_id']:
      dd=[]
      for q in sorted(ids(z,field)):
       rem=paired([x for x in z if x[field]!=q],kk,mode)
       est=delta(rem,kk)
       if est!=None:dd.append(est)
       sens.append(dict(**base,unit=field,omitted=q,interaction=est,**summary(rem)))
      if dd:row.update({field+'_min':min(dd),field+'_max':max(dd)})
   comp.append(row)
save('shared_lexical_comparisons',comp);save('item_level_construction_shifts',shifts);save('deletion_diagnostics',sens)

rank=[];itemsets=[];within=[]
for (sp,l),g in group(E,'speaker_id','lexical_item_id').items():
 itemsets.append(dict(speaker=sp,item=l,conditions=ls(ids(g,'construction')),n_conditions=len(ids(g,'construction')),**summary(g)))
save('item_sets',itemsets)
for (sp,pos),g in group(E,'speaker_id','position').items():
 labels=sorted(ids(g))
 B=np.array([[int(x['lexical_item_id']==l) for l in labels] for x in g])
 C=np.array([[int(x['construction']==k) for k in K[1:]] for x in g])
 Z=C*np.array([x['origin']=='H' for x in g])[:,None]
 base=np.c_[B,C];total=np.c_[base,Z]
 rank.append(dict(speaker=sp,position=pos,n=len(g),items=len(labels),base_rank=np.linalg.matrix_rank(base),full_columns=total.shape[1],rank=np.linalg.matrix_rank(total),interaction_rank_added=np.linalg.matrix_rank(total)-np.linalg.matrix_rank(base),nominal_interactions=3))
save('design_rank',rank);print(rank)
for mode in ['item','record']:
 d=[a for a in shifts if a['scope']==mode and a['comparison']=='cit/the' and a['position']=='S1']
 for a in d:
  vals=[x for x in E if x['vowel_id'] in a['second_ids'].split(';')]
  first=[x for x in E if x['vowel_id'] in a['first_ids'].split(';')][0]
  h=sub(d,'origin',a['origin'])
  within.append(dict(**a,centered_residual=a['shift_ST']-mean(x['shift_ST'] for x in h),seconds_after_citation=ls({str(round(float(x['vowel_start_s'])-float(first['vowel_start_s']),2)) for x in vals if x['recording_id']==first['recording_id']})))
save('article_diagnostics',within)
print([a['seconds_after_citation'] for a in within if a['scope']=='record'])
for r in comp:
 if r['comparison']=='cit/the/one/two' and r['scope']=='item' and r['speaker']=='GAB':print(r['position'],r['cit_H'],r['cit_L'])
 if r['comparison']=='cit/two' and r['position']=='S1' and r['scope']=='item' and r['speaker']=='GAB':print(r['cit_HL'],r['two_HL'])
print([a['item'] for a in itemsets if a['speaker']=='GAB' and a['n_conditions']==1])
colors={'H':'#126783','L':'#c35624'}
fig,ax=plt.subplots(1,2,figsize=(10.8,5),layout='constrained',sharex=True)
for a,m,title in zip(ax,['item','record'],['Shared items','Same items and recordings']):
 d=sorted(sub(within,'scope',m),key=lambda x:(x['origin'],-x['shift_ST']))
 a.axvline(0,color='#67717b',lw=1)
 for j,x in enumerate(d):
  v=x['shift_ST'];c=colors[x['origin']]
  a.plot([0,v],[j,j],lw=2,color=c);a.scatter(v,j,s=45,color=c)
  a.text(v+(.13 if v>=0 else -.13),j,f'{v:+.2f}',va='center',ha='left' if v>=0 else 'right',fontsize=9)
 a.set_yticks(range(len(d)),[x['origin']+'  '+x['item'].split('_')[-1] for x in d])
 a.invert_yaxis();a.set_title(title);a.set_xlim(-3.5,4);a.set_xlabel('Article minus citation (ST)')
 a.spines[['top','right','left']].set_visible(False)
fig.suptitle('GAB  /  S1     Within-noun changes by lexical origin',fontsize=15)
fig.savefig(p/'article_shifts.png',dpi=170);plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained',sharex=True)
for a,k,title in zip(axes.flat,K,['Citation','Definite article','One','Two']):
 for j,(pos,h) in enumerate(it.product(['S1','S2'],'HL')):
  g=[x for x in E if x['speaker_id']=='GAB' and x['construction']==k and x['position']==pos and x['origin']==h]
  vals=[avg(u) for u in group(g,'lexical_item_id').values()]
  if vals:
   a.scatter(vals,j+np.linspace(-.12,.12,len(vals)) if len(vals)>1 else [j],s=32,alpha=.7,color=colors[h])
   a.scatter(mean(vals),j,marker='|',s=250,color='black')
  else:a.text(81,j,'No items',color='gray')
 a.set_title(title,loc='left');a.set_yticks(range(4),['S1 H','S1 L','S2 H','S2 L']);a.set_ylim(3.5,-.5);a.grid(axis='x',alpha=.2);a.spines[['right','top']].set_visible(False)
fig.suptitle('GAB   /   Central pitch in ST re 1 Hz     |     Dots = lexical means, bars = equal-item means')
fig.savefig(p/'four_conditions.png',dpi=170);plt.close(fig)
