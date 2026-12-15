"""Authorized full-corpus provisional extraction. No correction or inferential models."""
from pathlib import Path
import argparse,ast,csv,json,sys,subprocess,shutil,collections,random,datetime
import numpy as np
import parselmouth
from parselmouth.praat import call
import soundfile as sf
import os
PROJECT=Path(os.environ['UNEME_PROJECT']).resolve(strict=True)
WORKSPACE=Path(os.environ['UNEME_WORK']).resolve(strict=True)
PRAAT=Path(os.environ['PRAAT_EXE']).resolve(strict=True)
P3=PROJECT/'codex/uneme_phase3_v1'
P4=PROJECT/'codex/uneme_phase4_v1'
PRIOR=WORKSPACE/'outputs/uneme_phase2_v1'
import calibration as old

def quote(path):
    return '"'+str(path).replace('\\','/').replace('"','""')+'"'

def command(cfg):
    accurate='"yes"' if cfg['very_accurate'] else '"no"'
    first=[str(cfg['time_step']),str(cfg['floor']),str(cfg['top']),str(cfg['candidates']),accurate]
    if cfg['method']=='filtered': first.append(str(cfg['attenuation']))
    first.extend(str(cfg[k]) for k in ['silence','voicing','octave','jump','vu'])
    return f'To Pitch ({cfg["method"]} autocorrelation): '+', '.join(first)

def measure(pitch,offset,a,b):
    dur=b-a;times=pitch.xs()+offset;freq=pitch.selected_array['frequency'];voiced=(freq>0)&np.isfinite(freq)
    result={f'f0_{p}_hz':old.positive(pitch.get_value_at_time(a+p/100*dur-offset)) for p in old.POINTS}
    for name,left,right in [('full',a,b),('central',a+.2*dur,a+.8*dur)]:
        result[f'mean_{name}_hz']=old.positive(call(pitch,'Get mean',left-offset,right-offset,'Hertz'))
        mask=(times>=left)&(times<=right)
        result[f'n_frames_{name}']=int(mask.sum());result[f'n_voiced_{name}']=int((mask&voiced).sum())
        result[f'n_missing_{name}']=int((mask&~voiced).sum())
        result[f'voiced_fraction_{name}']=float(voiced[mask].mean()) if mask.any() else np.nan
    full=(times>=a)&(times<=b);vf=freq[full]
    with np.errstate(divide='ignore',invalid='ignore'): steps=abs(12*np.log2(vf[1:]/vf[:-1]))
    result['n_jumps_gt4st']=int(np.sum(np.isfinite(steps)&(steps>4)))
    result['n_octave_jumps_10to14st']=int(np.sum(np.isfinite(steps)&(steps>=10)&(steps<=14)))
    result['max_frame_step_st']=float(max(steps[np.isfinite(steps)])) if np.isfinite(steps).any() else np.nan
    result['missing_points']=sum(not np.isfinite(result[f'f0_{p}_hz']) for p in old.POINTS)
    result['central_minus_full_hz']=result['mean_central_hz']-result['mean_full_hz']
    result['central_vs_full_st']=old.difference(result['mean_full_hz'],result['mean_central_hz'])
    query=np.arange(a,b+1e-10,.005)
    common=np.array([old.positive(pitch.get_value_at_time(t-offset)) for t in query])
    frames=[{'absolute_time':float(t),'position_percent':100*(float(t)-a)/dur,'f0_hz':old.positive(f),
             'strength':float(s)} for t,f,s in zip(times[full],freq[full],pitch.selected_array['strength'][full])]
    return result,frames,common

CFG={}
for s,f,t,p in [('C_0',50,800,'filtered'),('AG',65,600,'legacy'),('GAB',50,600,'legacy')]:
 CFG[s]=dict(config=f'filtered_f{f}_t{t}_{p}',method='filtered',floor=f,top=t,profile=p,time_step=.005,candidates=15,very_accurate=True,attenuation=.03,jump=.35,vu=.14,silence=.09 if p=='filtered' else .03,voicing=.50 if p=='filtered' else .45,octave=.055 if p=='filtered' else .01)
POINTS=[20,35,50,65,80];FIELDS=[f'f0_{q}_hz' for q in POINTS]+['mean_full_hz','mean_central_hz']
METRICS={f:f for f in FIELDS[:5]};METRICS.update(mean_full_hz='mean_f0_full_hz',mean_central_hz='mean_f0_central_hz')
def read(p):return old.read_csv(p)
def n(x):return float(x) if x not in ['',None] else np.nan
def same(a,b,tol=1e-8):return bool(np.isclose(n(a),n(b),atol=tol,rtol=0,equal_nan=True))
def verify(out):
 wide=read(out/'vowel_f0_wide.csv');long=read(out/'vowel_f0_long.csv');registry=read(out/'annotation_registry.csv');idx={r['vowel_id']:r for r in registry}
 tests={}
 tests['725_unique_ids_exact_registry']=len(wide)==725 and len({r['vowel_id'] for r in wide})==725 and {r['vowel_id'] for r in wide}==set(idx)
 tests['all_registry_fields_preserved']=all(all(r[k]==v for k,v in idx[r['vowel_id']].items()) for r in wide)
 tests['3625_unique_long_keys']=len(long)==3625 and len({(r['vowel_id'],r['point_percent']) for r in long})==3625
 wi={r['vowel_id']:r for r in wide}
 tests['long_values_and_annotations_match']=all(same(r['f0_hz'],wi[r['vowel_id']][f'f0_{r["point_percent"]}_hz']) and all(r[k]==v for k,v in idx[r['vowel_id']].items()) for r in long)
 shuffled=list(wide);random.Random(123).shuffle(shuffled)
 tests['sorting_filtering_preserve_identity']=all(old.key(r)==old.key(idx[r['vowel_id']]) for r in shuffled[::3]) and {r['vowel_id']:old.key(r) for r in shuffled}=={r['vowel_id']:old.key(r) for r in wide}
 tests['speaker_settings_exact']=all(r['config']==CFG[r['speaker_id']]['config'] for r in wide)
 tests['tone_independent_setting_selection']=all(CFG[{**r,'underlying_tone':'X','surface_tone':'Y'}['speaker_id']]==CFG[r['speaker_id']] for r in wide)
 tests['point_missing_counts']=all(int(r['missing_points'])==sum(not r[f'f0_{q}_hz'] for q in POINTS) for r in wide)
 tests['frame_counts_and_coverage']=all(int(r[f'n_frames_{w}'])==int(r[f'n_voiced_{w}'])+int(r[f'n_missing_{w}']) and (not int(r[f'n_frames_{w}']) or same(r[f'voiced_fraction_{w}'],int(r[f'n_voiced_{w}'])/int(r[f'n_frames_{w}']))) for r in wide for w in ['full','central'])
 tests['unresolved_and_low_reference_retained']='unresolved_manual_reference' in wi['v00264']['f0_qc_flags'] and wi['v00264']['manual_validation_status']=='unresolved' and float(wi['v00267']['floor'])==50
 tests['all_provisional']=all(r['extraction_status']=='provisional_automatic' for r in wide)
 tests['native_means_match']=all(r['matches']=='True' for r in read(out/'native_mean_checks.csv'))
 tests['phase3_repeat_match']=all(r['matches']=='True' for r in read(out/'phase3_repeat_checks.csv'))
 oldq={r['vowel_id'] for r in read(P3/'results/acoustic_review_queue.csv')}
 tests['all_prior_queue_preserved']=oldq<={r['vowel_id'] for r in read(out/'review_queue.csv')}
 hashes=json.loads((out/'protected_hashes.json').read_text())
 changed=[p for p,h in hashes.items() if not Path(p).is_file() or old.sha(Path(p))!=h]
 tests['original_and_prior_files_unchanged']=not changed
 result={'tests':tests,'passed':sum(tests.values()),'total':len(tests),'changed_files':changed,'protected_files':len(hashes)}
 if not all(tests.values()):raise AssertionError(result)
 return result
def run(out,scratch):
 if out.exists() or scratch.exists():raise FileExistsError('Fresh output and scratch directories required')
 protected={str(p):old.sha(p) for base in [PROJECT,WORKSPACE/'outputs/uneme_audit_v1',PRIOR] for p in base.rglob('*') if p.is_file()}
 protected[str(PRAAT)]=old.sha(PRAAT)
 out.mkdir(parents=True);scratch.mkdir(parents=True)
 (out/'protected_hashes.json').write_text(json.dumps(protected,indent=2),encoding='utf-8')
 registry=read(P3/'results/annotation_registry.csv');historical=read(PROJECT/'f0_results_mean/vowel_f0_wide.csv');history={r['vowel_id']:r for r in historical}
 old.attach_ids(historical,registry)
 assert len(registry)==725 and len(history)==725
 priorq={r['vowel_id']:r for r in read(P3/'results/acoustic_review_queue.csv')};priority={r['vowel_id'] for r in read(P4/'manual_review_sheet.csv')}
 for name in ['annotation_registry.csv','annotation_change_log.csv','linguistic_review_queue.csv']:shutil.copy2(P3/'results'/name,out/name)
 shutil.copy2(PROJECT/'f0_results_mean/vowel_f0_wide.csv',out/'previous_vowel_f0_wide.csv')
 shutil.copy2(P3/'results/acoustic_review_queue.csv',out/'previous_review_queue.csv')
 shutil.copy2(P4/'manual_review_sheet.csv',out/'phase4_manual_review_pending.csv')
 meta={};lines=[];nativefile=scratch/'native_means.tsv'
 lines.append(f'writeFileLine: {quote(nativefile)}, "vowel_id", tab$, "mean_full_hz", tab$, "mean_central_hz"')
 for r in registry:
  vid=r['vowel_id'];a=float(r['vowel_start']);b=float(r['vowel_end']);cfg=CFG[r['speaker_id']]
  with sf.SoundFile(PROJECT/'audio'/f'{r["recording_id"]}.wav') as wav:x,offset,sr,lo,hi=old.crop(wav,a,b,.25)
  crop=scratch/f'{vid}.wav';sf.write(crop,x,sr,subtype='DOUBLE');meta[vid]=dict(offset=offset,sample_rate=sr,first_sample=lo,stop_sample=hi)
  lines += [f'Read from file: {quote(crop)}','sound = selected("Sound")',command(cfg),f'Save as text file: {quote(scratch/(vid+".Pitch"))}',f'mfull = Get mean: {a-offset:.17g}, {b-offset:.17g}, "Hertz"',f'mcentral = Get mean: {a+.2*(b-a)-offset:.17g}, {a+.8*(b-a)-offset:.17g}, "Hertz"',f'appendFileLine: {quote(nativefile)}, "{vid}", tab$, mfull, tab$, mcentral','Remove','selectObject: sound','Remove']
 job=scratch/'run_native.praat';job.write_text('\n'.join(lines)+'\n',encoding='utf-8')
 print('Extracting 725 vowels with one preassigned configuration each.',flush=True)
 proc=subprocess.run([str(PRAAT),'--utf8','--no-pref-files','--no-plugins','--run',str(job)],capture_output=True,encoding='utf-8',timeout=600,creationflags=subprocess.CREATE_NO_WINDOW)
 (out/'praat_stdout.txt').write_text(proc.stdout,encoding='utf-8');(out/'praat_stderr.txt').write_text(proc.stderr,encoding='utf-8')
 if proc.returncode:raise RuntimeError(proc.stdout+proc.stderr)
 with nativefile.open(encoding='utf-8-sig') as f:native={r['vowel_id']:r for r in csv.DictReader(f,delimiter='\t')}
 wide=[];long=[];frames=[];comparisons=[];nativechecks=[];repeats=[];review=[]
 p3={(r['vowel_id'],r['config']):r for r in read(P3/'results/candidate_measurements.csv')}
 for r in registry:
  vid=r['vowel_id'];a=float(r['vowel_start']);b=float(r['vowel_end']);cfg=CFG[r['speaker_id']];hist=history[vid]
  pitch=parselmouth.read(str(scratch/(vid+'.Pitch')));vals,ff,_=measure(pitch,meta[vid]['offset'],a,b)
  flags=[]
  if vals['missing_points']:flags.append('missing_proportional_f0')
  for window in ['full','central']:
   if not np.isfinite(vals[f'mean_{window}_hz']):flags.append(f'missing_{window}_mean')
   if vals[f'voiced_fraction_{window}']<.8:flags.append(f'{window}_coverage_below80pct')
  if vals['n_jumps_gt4st']:flags.append('abrupt_jump_gt4st')
  if vals['n_octave_jumps_10to14st']:flags.append('octave_jump_10to14st')
  if abs(vals['central_vs_full_st'])>3:flags.append('whole_central_difference_gt3st')
  if any(np.isfinite(f['f0_hz']) and f['f0_hz']<=cfg['floor']*1.1 for f in ff):flags.append('near_pitch_floor')
  if any(np.isfinite(f['f0_hz']) and f['f0_hz']>=cfg['top']*.93 for f in ff):flags.append('near_pitch_top')
  ds=[]
  for field,oldfield in METRICS.items():
   previous=n(hist[oldfield]);current=vals[field];delta=old.difference(previous,current);ds.append(delta)
   comparisons.append({'vowel_id':vid,'speaker_id':r['speaker_id'],'metric':field,'previous_hz':previous,'provisional_hz':current,'difference_hz':current-previous,'difference_semitones':delta,'previous_missing':not np.isfinite(previous),'provisional_missing':not np.isfinite(current),'octave_size_difference':bool(np.isfinite(delta) and 10<=abs(delta)<=14)})
  if any(np.isfinite(d) and 10<=abs(d)<=14 for d in ds):flags.append('octave_size_difference_from_previous')
  if any(np.isfinite(d) and abs(d)>3 for d in ds):flags.append('difference_from_previous_gt3st')
  if vid in priorq:flags.append('retained_prior_acoustic_review')
  if vid in priority:flags.append('phase4_manual_review_pending')
  if vid=='v00264':flags.append('unresolved_manual_reference')
  if vid=='v00636':flags.append('linguistic_label_correction_pending')
  base={**r,'age':hist.get('age',''),'sex':hist.get('sex',''),'previous_reported_vowel_duration_ms':hist['vowel_duration_ms'],'run_id':'provisional_full_v1','extraction_status':'provisional_automatic','manual_validation_status':'unresolved' if vid=='v00264' else 'not_validated_in_this_run','known_low_f0_reference':vid=='v00267','config':cfg['config'],**cfg,'padding_seconds':.25,**meta[vid]}
  row={**base,**vals,'mean_f0_full_hz':vals['mean_full_hz'],'mean_f0_central_hz':vals['mean_central_hz'],'n_valid_f0':5-vals['missing_points'],'f0_qc_flags':';'.join(flags) if flags else 'no_automatic_flags_not_validation','previous_f0_qc_flags':hist['f0_qc_flags'],'prior_review_reasons':priorq.get(vid,{}).get('review_reasons','')}
  wide.append(row)
  for q in POINTS:long.append({**base,'point_percent':q,'absolute_time_seconds':a+q/100*(b-a),'f0_hz':vals[f'f0_{q}_hz'],'point_missing':not np.isfinite(vals[f'f0_{q}_hz']),'mean_f0_full_hz':vals['mean_full_hz'],'mean_f0_central_hz':vals['mean_central_hz'],'voiced_fraction_full':vals['voiced_fraction_full'],'voiced_fraction_central':vals['voiced_fraction_central'],'f0_qc_flags':row['f0_qc_flags']})
  frames.extend({'vowel_id':vid,'speaker_id':r['speaker_id'],'config':cfg['config'],**f} for f in ff)
  for field in ['mean_full_hz','mean_central_hz']:
   nv=np.nan if native[vid][field]=='--undefined--' else float(native[vid][field]);nativechecks.append({'vowel_id':vid,'field':field,'native_hz':nv,'reader_hz':vals[field],'matches':same(nv,vals[field])})
  if (vid,cfg['config']) in p3:
   for field in FIELDS:repeats.append({'vowel_id':vid,'config':cfg['config'],'field':field,'phase3_hz':p3[(vid,cfg['config'])][field],'provisional_hz':vals[field],'matches':same(p3[(vid,cfg['config'])][field],vals[field])})
  if flags:review.append({**row,'review_priority':1 if vid in priority else (2 if 'octave_size_difference_from_previous' in flags or 'octave_jump_10to14st' in flags or vid in priorq else 3),'human_decision':'','human_notes':''})
 for name,rows in [('vowel_f0_wide.csv',wide),('vowel_f0_long.csv',long),('pitch_frames.csv',frames),('comparison_previous.csv',comparisons),('native_mean_checks.csv',nativechecks),('phase3_repeat_checks.csv',repeats),('review_queue.csv',sorted(review,key=lambda r:(r['review_priority'],r['vowel_id'])))]:old.write_csv(out/name,rows)
 summaries=[];flagcounts=[];comps=[]
 for speaker in ['ALL','C_0','AG','GAB']:
  rr=[r for r in wide if speaker=='ALL' or r['speaker_id']==speaker];cc=[r for r in comparisons if speaker=='ALL' or r['speaker_id']==speaker]
  summaries.append({'speaker_id':speaker,'n_vowels':len(rr),'n_points':len(rr)*5,'missing_points':sum(r['missing_points'] for r in rr),'missing_point_percent':100*sum(r['missing_points'] for r in rr)/(5*len(rr)),'missing_full_means':sum(not np.isfinite(r['mean_full_hz']) for r in rr),'missing_central_means':sum(not np.isfinite(r['mean_central_hz']) for r in rr),'full_frames':sum(r['n_frames_full'] for r in rr),'voiced_full_frames':sum(r['n_voiced_full'] for r in rr),'frame_weighted_full_coverage':sum(r['n_voiced_full'] for r in rr)/sum(r['n_frames_full'] for r in rr),'vowels_full_coverage_below80pct':sum(r['voiced_fraction_full']<.8 for r in rr),'vowels_abrupt_jump':sum(r['n_jumps_gt4st']>0 for r in rr),'vowels_octave_jump':sum(r['n_octave_jumps_10to14st']>0 for r in rr),'review_queue_count':sum(r['f0_qc_flags']!='no_automatic_flags_not_validation' for r in rr)})
  counts=collections.Counter(flag for r in rr for flag in r['f0_qc_flags'].split(';'))
  flagcounts.extend({'speaker_id':speaker,'flag':flag,'n_vowels':count} for flag,count in sorted(counts.items()))
  for field in FIELDS:
   group=[r for r in cc if r['metric']==field];delta=[abs(r['difference_hz']) for r in group if np.isfinite(r['difference_hz'])]
   comps.append({'speaker_id':speaker,'metric':field,'n':len(group),'previous_missing':sum(r['previous_missing'] for r in group),'provisional_missing':sum(r['provisional_missing'] for r in group),'newly_missing':sum(not r['previous_missing'] and r['provisional_missing'] for r in group),'newly_measured':sum(r['previous_missing'] and not r['provisional_missing'] for r in group),'paired_count':len(delta),'median_abs_difference_hz':np.median(delta) if delta else np.nan,'octave_size_difference_count':sum(r['octave_size_difference'] for r in group)})
 old.write_csv(out/'qc_summary.csv',summaries);old.write_csv(out/'qc_flag_counts.csv',flagcounts);old.write_csv(out/'comparison_summary.csv',comps)
 check=verify(out);(out/'test_results.json').write_text(json.dumps(check,indent=2),encoding='utf-8')
 manifest={'run_id':'provisional_full_v1','status':'completed_provisional_not_manually_validated','authorization':'User explicitly authorized full 725-vowel provisional automatic extraction with fixed speaker settings; supersedes prior no-go for running, not scientific validation.','utc_completed':datetime.datetime.now(datetime.timezone.utc).isoformat(),'n_vowels':725,'n_long_rows':3625,'speaker_settings':CFG,'praat_commands':{s:command(c) for s,c in CFG.items()},'context_seconds_each_side':.25,'points_percent':POINTS,'mean_windows':{'full':[0,1],'central':[.2,.8]},'means':'Praat arithmetic Hz mean over voiced frames only','point_interpolation':'Parselmouth Pitch.get_value_at_time linear Hertz interpolation','channels':'mean across original channels; no resampling','missing_values':'empty CSV cells; zero frequency converted to missing','qc_rules':{'low_voiced_coverage':'<0.80','abrupt_jump':'absolute adjacent voiced-frame difference >4 semitones; gaps not bridged','octave_jump':'10–14 semitones inclusive','near_floor':'any voiced frame <=1.10*floor','near_top':'any voiced frame >=0.93*top','whole_central':'absolute difference >3 semitones','previous_comparison':'any of five points or two means >3 st; octave-sized 10–14 st'},'original_sources_and_prior_outputs_unchanged':check['tests']['original_and_prior_files_unchanged'],'tests_passed':check['passed'],'native_praat':subprocess.check_output([str(PRAAT),'--utf8','--version']).decode().strip(),'praat_path':str(PRAAT),'praat_sha256':old.sha(PRAAT),'parselmouth':parselmouth.__version__,'embedded_reader_praat':parselmouth.PRAAT_VERSION,'numpy':np.__version__,'soundfile':sf.__version__,'python':sys.version,'script_sha256':old.sha(Path(__file__)),'integrated_extractor_sha256':old.sha(Path(__file__)),'phase2_utility_sha256':old.sha(Path(old.__file__)),'native_job_sha256':old.sha(job),'scratch_directory':str(scratch),'project_destination':str(PROJECT/'codex/provisional_full_v1'),'no_octave_correction':True,'no_tone_based_selection':True,'v00264_status':'unresolved_not_validated','inferential_models_fitted':False,'normalization_performed':False}
 (out/'run_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
 shutil.copy2(__file__,out/'extract_provisional_v1.py');shutil.copy2(job,out/'run_native.praat')
 def md(headers,rs):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rs])
 text='''# Provisional full-corpus automatic extraction v1

Completed under the user's explicit authorization. **These are provisional automatic measurements, not validated F0.** No octave repair, tone-based selection, normalization or inferential modeling was performed. v00264 remains unresolved. The prior Phase 4 manual-review task remains pending; running this extraction does not replace it.

All 725 stable IDs and all annotation-registry fields are present in the wide CSV; the long CSV has 3,625 rows (one per ID and proportional point), including missing measurements. Notes and contaminated v00636 are preserved exactly. The previous source CSV is copied byte-for-byte for provenance; age/sex metadata are retained. Registry vowel duration is retained, with the historical export's slightly different reported duration in a separate column. Earlier normalized semitone columns are not carried forward as if newly measured; they remain in previous_vowel_f0_wide.csv. No new speaker normalization was calculated.

## Exact fixed settings

| Speaker | Method | Floor | Top | Profile |
|---|---|---|---|---|
| C_0 | Filtered autocorrelation | 50 | 800 | Reference |
| AG | Filtered autocorrelation | 65 | 600 | Legacy |
| GAB | Filtered autocorrelation | 50 | 600 | Legacy |

Common: step .005 s; 15 requested candidates; very accurate on; attenuation at top .03; octave-jump cost .35; voiced/unvoiced cost .14; .25 s audio context on each side. Reference: silence .09, voicing .50, octave cost .055. Legacy: .03/.45/.01. Native Praat 6.4.31 performs tracking; the exact commands, versions and hashes are in run_manifest.json. No 75 Hz GAB floor was introduced. Values were not selected using any annotation or expected tonal category.

## Descriptive QC

'''+md(['Speaker','Vowels','Missing / points','Missing whole means','Missing central means','Octave-jump vowels','Review queue'],[[r['speaker_id'],r['n_vowels'],f"{r['missing_points']}/{r['n_points']}",r['missing_full_means'],r['missing_central_means'],r['vowels_octave_jump'],r['review_queue_count']] for r in summaries])+'''

The review queue combines new automatic flags, all 67 prior acoustic-review cases, the nine pending Phase 4 judgments and the unresolved linguistic label. A flag is a screening signal, not proof of an error; an unflagged observation is not validated. Smooth sustained octave errors may escape single-track QC. Near-floor warnings are not instructions to raise GAB's floor or discard genuine low F0. Five-point missingness and frame coverage have different denominators. Means include voiced support only and can hide gaps or mixed branches.

QC thresholds and per-speaker counts appear in qc_summary.csv and qc_flag_counts.csv. Point/whole/central comparisons with the original extraction appear in comparison_previous.csv and comparison_summary.csv. This historical comparison changes method, settings and context together; it cannot isolate the causal contribution of filtering. A change of 10–14 semitones does not establish which extraction is correct. Saved Phase 3 repeats provide the controlled reproducibility check.

## Files and reproducibility

* vowel_f0_wide.csv: annotations, exact configuration, five points, both means, voiced frame counts/fractions, QC, and provisional status.
* vowel_f0_long.csv: all annotations and five repeated point records per vowel; missing points are not dropped.
* pitch_frames.csv: saved selected frame contours, absolute times and strengths.
* review_queue.csv: no human decisions filled; prior reasons retained.
* annotation_registry.csv / annotation_change_log.csv / linguistic_review_queue.csv: exact preserved copies.
* test_results.json: identity, annotation, native-engine, Phase 3 repeat, metric and source-integrity checks.

Reproduction uses the existing work/phase2_deps packages, the recorded native Praat executable, and read-only Phase 2/3 utilities. Run extract_provisional_v1.py with --output and --scratch pointing to **new** directories; it refuses to overwrite an existing destination. Use --verify with --output to check a saved package without extracting pitch. Set PYTHONDONTWRITEBYTECODE=1 and PYTHONPATH to the existing dependency directory. Native Pitch objects and copied audio context remain in the recorded scratch directory. The original audio and annotations are never written.

**Stop point:** extraction and descriptive checks only. The data are ready for manual screening and further validation, not endorsed as error-free or ready for inferential modeling. No models were fitted.
'''
 (out/'REPORT.md').write_text(text,encoding='utf-8')
 (out/'AI_ASSISTANCE_LOG.md').write_text('# AI assistance log\n\nOpenAI Codex performed the explicitly authorized provisional 725-vowel extraction using fixed speaker-specific settings. Earlier no-go recommendations were not treated as a prohibition after the user authorized this provisional run. AI wrote the orchestrator, tables, QC logic and report; native Praat performed filtered autocorrelation. The exact Phase 3 measurement functions were reused via AST loading to avoid changed directory assumptions. No linguistic annotations selected results. No automatic octave corrections, imputation, normalization or inferential models were applied. Manual judgment remains pending, particularly v00264 and the nine Phase 4 cases. Protected original and prior files were SHA-256 verified unchanged. Full parameters, versions and checks are recorded in the manifest and test_results.json.\n',encoding='utf-8')
 print(json.dumps({'qc':summaries,'checks':check,'phase3_repeat_rows':len(repeats)},indent=2),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--scratch',type=Path);ap.add_argument('--verify',action='store_true');args=ap.parse_args()
 if args.verify:print(json.dumps(verify(args.output.resolve()),indent=2))
 else:
  if args.scratch is None:ap.error('--scratch is required for extraction')
  run(args.output.resolve(),args.scratch.resolve())
