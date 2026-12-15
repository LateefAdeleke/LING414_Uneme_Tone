"""Predictor-only design audit; never accesses an F0 outcome for design selection."""
from pathlib import Path
import csv,json,hashlib,collections,itertools,sys,shutil,argparse
import numpy as np
import os
ROOT=Path(os.environ['UNEME_PROJECT']).resolve(strict=True)
SRC=Path(os.environ['UNEME_WORK']).resolve(strict=True)/'outputs/phase5_analysis_v5'
FIELDS=['vowel_id','speaker_id','recording_id','tone_origin','tbu_normalized','grammatical_family','trigger_normalized','lexical_item_id','word_token_id','primary_candidate','primary_reasons','linguistically_eligible_primary','overwriting_class','f0_qc_flags','linguistic_review_reasons']
def read(path):
 with path.open(encoding='utf-8-sig',newline='') as f:return [{k:r[k] for k in FIELDS} for r in csv.DictReader(f)]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(1048576),b''):h.update(x)
 return h.hexdigest()
def write(out,name,rows):
 if not rows:return
 with (out/name).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def group(rows,fields):
 g=collections.defaultdict(list)
 for r in rows:g[tuple(r[k] for k in fields)].append(r)
 return g
def counts(rows):return collections.Counter(r['tone_origin'] for r in rows)
def key(r,fields):return '|'.join(r[k] for k in fields)
def matrix(rows,terms):
 cols=[np.ones(len(rows))];names=['Intercept']
 for term in terms:
  if term=='origin':cols.append(np.array([r['tone_origin']=='L' for r in rows],dtype=float));names.append('origin_L')
  else:
   fields=term.split(':');values=[key(r,fields) for r in rows];levels=sorted(set(values))
   for lev in levels[1:]:cols.append(np.array([v==lev for v in values],dtype=float));names.append(term+'='+lev)
 return np.column_stack(cols),names
def diagnostics(rows,label,terms):
 X,names=matrix(rows,terms);u,s,vh=np.linalg.svd(X,full_matrices=False);tol=max(X.shape)*np.finfo(float).eps*s[0];rank=int((s>tol).sum())
 oi=names.index('origin_L');Z=np.delete(X,oi,axis=1);zrank=np.linalg.matrix_rank(Z);o=X[:,oi];res=o-Z@np.linalg.lstsq(Z,o,rcond=None)[0];ss=float(res@res);total=float(((o-o.mean())**2).sum());r2=1-ss/total if total else 1
 scaled=X.copy();sd=scaled[:,1:].std(axis=0);scaled[:,1:]=(scaled[:,1:]-scaled[:,1:].mean(axis=0))/sd
 sc=np.linalg.svd(scaled,compute_uv=False);condition=float(sc[0]/sc[-1]) if rank==X.shape[1] else None
 null=vh[rank:];aliases=[{'matrix':label,'relation':i+1,'column':names[j],'coefficient':float(v)} for i,vec in enumerate(null) for j,v in enumerate(vec) if abs(v)>.15]
 return {'matrix':label,'n':len(rows),'columns':X.shape[1],'rank':rank,'deficiency':X.shape[1]-rank,'origin_incremental_rank':rank-int(zrank),'origin_estimable_given_nuisance':ss>1e-10,'origin_residual_sum_squares':ss,'origin_explained_by_nuisance_R2':r2,'origin_VIF':1/(1-r2) if r2<1-1e-12 else None,'scaled_condition_number':condition,'condition_number_definition':'center and unit-SD scale non-intercept columns; intercept unchanged; infinite/undefined if rank deficient','formula_terms':' + '.join(terms)},aliases
def main(out):
 if out.exists():raise FileExistsError(out)
 hashes={str(p):sha(p) for p in ROOT.rglob('*') if p.is_file()};master=read(SRC/'analysis_master_725.csv');a=read(SRC/'primary_analysis_candidate.csv');assert len(a)==393
 cellfields=['speaker_id','tbu_normalized','grammatical_family'];cells=group(a,cellfields);supported={k for k,v in cells.items() if set(counts(v))=={'H','L'}}
 b=[r for r in a if r['tbu_normalized'] in ['s1','s2']];c=[r for r in a if tuple(r[f] for f in cellfields) in supported]
 designs={'A_all':a,'B_s1_s2':b,'C_matched':c};out.mkdir();cross=[];coverage=[];lexrows=[];tokenrows=[];assign=[]
 dims=[['speaker_id'],['tbu_normalized'],['grammatical_family'],['trigger_normalized'],['lexical_item_id'],['speaker_id','tbu_normalized'],cellfields,['speaker_id','tbu_normalized','trigger_normalized'],['lexical_item_id','tbu_normalized'],['speaker_id','lexical_item_id','tbu_normalized']]
 for name,rows in designs.items():
  cnt=counts(rows);lex=group(rows,['lexical_item_id']);tokens=group(rows,['word_token_id']);cs=group(rows,cellfields)
  coverage.append({'design':name,'n_vowels':len(rows),'H':cnt['H'],'L':cnt['L'],'n_lexical_keys':len(lex),'n_word_tokens':len(tokens),'tokens_with_multiple_candidate_vowels':sum(len(v)>1 for v in tokens.values()),'lexical_keys_with_repeated_word_tokens':sum(len({r['word_token_id'] for r in v})>1 for v in lex.values()),'repeat_word_tokens_beyond_first_per_key':sum(len({r['word_token_id'] for r in v})-1 for v in lex.values()),'n_recordings':len({r['recording_id'] for r in rows}),'n_speakers':len({r['speaker_id'] for r in rows}),'observed_speaker_position_modifier_cells':len(cs),'cells_with_both':sum(set(counts(v))=={'H','L'} for v in cs.values()),'vowels_in_both_cells':sum(len(v) for v in cs.values() if set(counts(v))=={'H','L'}),'cells_minority_below5':sum(min(counts(v).get('H',0),counts(v).get('L',0))<5 for v in cs.values())})
  for fields in dims:
   gg=group(rows,fields)
   # Show empty combinations for speaker/position/family, but avoid meaningless full lexical Cartesian products.
   keys=list(itertools.product(*[sorted({r[f] for r in a}) for f in fields])) if set(fields)<=set(cellfields) else sorted(gg)
   for k in keys:
    rr=gg.get(k,[]);n=counts(rr);h=n['H'];l=n['L'];cross.append({'design':name,'stratum':'+'.join(fields),'levels':'|'.join(k),'H':h,'L':l,'n':len(rr),'support':'empty' if not rr else 'one_origin_only' if not(h and l) else 'sparse_both_minority_lt5' if min(h,l)<5 else 'both_minority_ge5','unique_lexical_keys':len({r['lexical_item_id'] for r in rr}),'word_tokens':len({r['word_token_id'] for r in rr})})
  for (item,),rr in lex.items():lexrows.append({'design':name,'lexical_key':item,'H':counts(rr)['H'],'L':counts(rr)['L'],'n_vowels':len(rr),'word_tokens':len({r['word_token_id'] for r in rr}),'recordings':len({r['recording_id'] for r in rr}),'positions':';'.join(sorted({r['tbu_normalized'] for r in rr}))})
  for (token,),rr in tokens.items():tokenrows.append({'design':name,'word_token_id':token,'lexical_key':rr[0]['lexical_item_id'],'n_candidate_vowels':len(rr),'H':counts(rr)['H'],'L':counts(rr)['L']})
  assign.extend({'design':name,**r,'matched_stratum':key(r,cellfields)} for r in rows)
 matrices=[];aliases=[]
 for name,rows in designs.items():
  specs={'additive':['origin','speaker_id','tbu_normalized','grammatical_family'],'additive_lexical_FE':['origin','speaker_id','tbu_normalized','grammatical_family','lexical_item_id'],'matched_stratum_FE':['origin',':'.join(cellfields)],'matched_plus_lexical_FE':['origin',':'.join(cellfields),'lexical_item_id'],'lexical_position_FE':['origin','speaker_id','grammatical_family','lexical_item_id:tbu_normalized'],'speaker_and_recording_FE':['origin','speaker_id','recording_id','tbu_normalized','grammatical_family']}
  for spec,terms in specs.items():
   d,al=diagnostics(rows,name+'/'+spec,terms);matrices.append(d);aliases+=al
   X,names=matrix(rows,terms);write(out,name+'_'+spec+'_matrix.csv',[{'vowel_id':r['vowel_id'],**dict(zip(names,X[i]))} for i,r in enumerate(rows)])
 # Explicit full interaction matrix, including absent factor combinations, reveals non-estimable cells.
 # Equivalent cell-means parameterization, with separate H/L means per speaker-position-family cell.
 levels=list(itertools.product(*[sorted({r[f] for r in a}) for f in cellfields],['H','L']))
 interaction=[]
 for name,rows in designs.items():
  X=np.array([[tuple(r[f] for f in cellfields)+(r['tone_origin'],)==lev for lev in levels] for r in rows],dtype=float)
  interaction.append({'design':name,'matrix':'full_speaker_position_modifier_origin_cell_means','columns':len(levels),'rank':int(np.linalg.matrix_rank(X)),'zero_columns':int((X.sum(axis=0)==0).sum()),'deficiency':len(levels)-int(np.linalg.matrix_rank(X))})
 audits=[];reasons=[]
 for fields in [['speaker_id','tone_origin'],['speaker_id','tbu_normalized','tone_origin'],['speaker_id','tbu_normalized','grammatical_family','tone_origin'],['lexical_item_id','tone_origin']]:
  for k,rr in group(master,fields).items():
   eligible=[r for r in rr if r['linguistically_eligible_primary']=='True'];keep=[r for r in rr if r['primary_candidate']=='True']
   audits.append({'stratum':'+'.join(fields),'levels':'|'.join(k),'master_n':len(rr),'linguistically_eligible_n':len(eligible),'primary_n':len(keep),'eligible_excluded_n':len(eligible)-len(keep),'eligible_exclusion_pct':100*(len(eligible)-len(keep))/len(eligible) if eligible else '', 'review_flagged_master_n':sum(r['f0_qc_flags']!='no_automatic_flags_not_validation' for r in rr),'missing_point_flag_n':sum('missing_proportional_f0' in r['f0_qc_flags'] for r in rr),'octave_jump_flag_n':sum('octave_jump_10to14st' in r['f0_qc_flags'] for r in rr)})
   for field in ['f0_qc_flags','primary_reasons']:
    cnt=collections.Counter(v for r in rr for v in r[field].split(';'))
    reasons.extend({'stratum':'+'.join(fields),'levels':'|'.join(k),'type':field,'reason':reason,'n':n,'denominator_master':len(rr)} for reason,n in cnt.items())
 for file,rr in [('design_coverage.csv',coverage),('origin_cross_tabs.csv',cross),('lexical_replication.csv',lexrows),('word_token_replication.csv',tokenrows),('design_membership.csv',assign),('matrix_diagnostics.csv',matrices),('nullspace_aliases.csv',aliases),('full_interaction_rank.csv',interaction),('qc_exclusion_strata.csv',audits),('qc_exclusion_reasons.csv',reasons)]:write(out,file,rr)
 # Sparse-cell sensitivity screen is descriptive, not an unannounced new recommended sample.
 well={k for k,v in cells.items() if min(counts(v)['H'],counts(v)['L'])>=5}
 wellrows=[r for r in c if tuple(r[f] for f in cellfields) in well]
 summary={'designs':coverage,'matched_cell_count':len(supported),'matched_cells_minority_ge5':len(well),'matched_rows_minority_ge5':len(wellrows),'matched_ge5_speakers':dict(collections.Counter(r['speaker_id'] for r in wellrows)),'no_within_lexical_position_overlap':all(len(counts(v))==1 for v in group(a,['lexical_item_id','tbu_normalized']).values()),'all_primary_have_no_pending_QC':all(r['f0_qc_flags']=='no_automatic_flags_not_validation' for r in a),'checks':{'393_ids_unique':len({r['vowel_id'] for r in a})==393,'B_subset_A':{r['vowel_id'] for r in b}<={r['vowel_id'] for r in a},'C_exact_shared_cells':all(set(counts(v))=={'H','L'} for v in group(c,cellfields).values()),'no_outcome_columns_loaded':all(not any(k.startswith('mean_') or k in ['f0_hz','f0_20_hz'] for k in r) for r in a),'source_unchanged':all(sha(Path(p))==h for p,h in hashes.items())},'numpy':np.__version__,'predictor_allowlist':FIELDS,'sparse_definition':'minority origin count <5 is a descriptive warning, not a power threshold','outcome_models_fitted':False}
 assert all(summary['checks'].values())
 (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');(out/'protected_hashes.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8');shutil.copy2(__file__,out/'phase6_design.py')
 print(json.dumps(summary,indent=2));print(json.dumps(matrices,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);main(p.parse_args().output.resolve())
