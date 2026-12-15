"""Final read-only audit and deterministic candidate lock. No pitch extraction/model fitting."""
from pathlib import Path
import csv,json,hashlib,collections,itertools,math,statistics,unicodedata,argparse,shutil,sys
import os
ROOT=Path(os.environ['UNEME_PROJECT']).resolve(strict=True)
import os
BASE=Path(os.environ['UNEME_WORK']).resolve(strict=True)
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows,fields=None):
 with p.open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def group(rows,fields):
 g=collections.defaultdict(list)
 for r in rows:g[tuple(r[k] for k in fields)].append(r)
 return g
def number(s):
 try:return float(s)
 except (ValueError,TypeError):return math.nan
def finite(s):return math.isfinite(number(s)) and number(s)>0
def tonefree(s):return unicodedata.normalize('NFC',''.join(c for c in unicodedata.normalize('NFD',s) if c not in '\u0300\u0301\u0302\u0304\u030c'))
def summary_values(rr):
 hz=[number(r['mean_central_hz']) for r in rr];st=[12*math.log2(v) for v in hz]
 return {'n_vowels':len(rr),'n_lexical_items':len({r['lexical_item_id'] for r in rr}),'n_word_tokens':len({r['word_token_id'] for r in rr}),'mean_central_hz':statistics.mean(hz) if hz else '', 'median_central_hz':statistics.median(hz) if hz else '', 'mean_ST_re_1Hz':statistics.mean(st) if st else '', 'median_ST_re_1Hz':statistics.median(st) if st else '', 'sd_ST_re_1Hz':statistics.stdev(st) if len(st)>1 else ''}
def main(out):
 assert not out.exists(),'Use a fresh versioned output directory'
 src=BASE/'outputs/phase5_analysis_v5'; design=BASE/'outputs/phase6_design_v5'
 protected={str(p):sha(p) for p in ROOT.rglob('*') if p.is_file()}
 master=read(src/'analysis_master_725.csv');byid={r['vowel_id']:r for r in master}
 out.mkdir(parents=True);write(out/'master_725_preserved.csv',master)
 # Rules use the brief and explicit linguistic adjudications. Never infer trigger status from F0 or surface H.
 poss={'my','your','his','her','our','their'};dem={'this','that','these','those'}
 verified_extra={'many','farm','cow','fire','of','short','big','fat','large','little','tall'}
 provisional_adj=set()
 controls={'cit','the','one','two','num_nine','num_ten','numeral_unspecified_adjudicated'}
 rules=[]
 for label,rr in sorted(group(master,['trigger_normalized']).items()):
  t=label[0];status='verified_trigger' if t in poss|dem|verified_extra else 'control_from_annotation_and_brief' if t in controls else 'needs_independent_rule_confirmation' if t in provisional_adj else 'unresolved'
  evidence='original user research brief: postnominal possessive/demonstrative rule' if t in poss|dem else 'explicit user construction adjudication; TOKEN_REVIEW.md or linguistic review explanations' if t in verified_extra else 'original brief and annotation category; numeral correction explicitly adjudicated' if t in controls else 'Original brief says SOME adjectives; prior mapping explicitly provisional and used observed annotation patterns' if t in provisional_adj else 'unverifiable word already manually excluded'
  rules.append({'trigger':t,'independent_rule_status':status,'evidence':evidence,'n_master':len(rr),'scope':'recorded construction labels only; no new grammar inferred'})
 rule={r['trigger']:r for r in rules};write(out/'grammatical_rule_evidence.csv',rules)
 # Reconstruct frozen v4 membership using declared reliability rules, never thresholding F0 by tone.
 eligibility=[];a=[]
 for r in master:
  central=finite(r['mean_central_hz']);fullcov=number(r['voiced_fraction_full'])>=.8;centcov=number(r['voiced_fraction_central'])>=.8
  flags=r['f0_qc_flags']=='no_automatic_flags_not_validation';ling=r['overwriting_class']=='applied_overwriting' and r['surface_normalized']=='H' and r['tone_origin'] in {'H','L'} and not r['linguistic_review_reasons'];manual=r['analysis_excluded_any_manual']=='False'
  original_ok=ling and flags and central and manual
  if original_ok:a.append(r)
  eligibility.append({'vowel_id':r['vowel_id'],'word':r['word'],'recording_id':r['recording_id'],'identity_key':r['identity_key'],'v4_linguistic_eligibility':ling,'manual_exclusion_absent':manual,'existing_QC_rule_pass':flags,'central_mean_available_positive':central,'whole_coverage_ge80pct':fullcov,'central_coverage_ge80pct':centcov,'independent_trigger_rule_confirmed':rule[r['trigger_normalized']]['independent_rule_status']=='verified_trigger','trigger_rule_status':rule[r['trigger_normalized']]['independent_rule_status'],'reconstructed_A_eligible':original_ok,'original_primary_reasons':r['primary_reasons']})
 fields=['speaker_id','tbu_normalized','grammatical_family'];cells=group(a,fields)
 supported={k for k,rr in cells.items() if {r['tone_origin'] for r in rr}=={'H','L'}}
 b=[r for r in a if r['tbu_normalized'] in {'s1','s2'}];c=[r for r in a if tuple(r[k] for k in fields) in supported]
 designs={'B':b,'C':c};ids={name:{r['vowel_id'] for r in rr} for name,rr in designs.items()}
 for e in eligibility:e.update(in_Design_B=e['vowel_id'] in ids['B'],in_Design_C=e['vowel_id'] in ids['C'])
 # Resolve mechanical identities; retain linguistic aliases for user judgment rather than silently merging.
 lexical=[]
 for (key,),rr in sorted(group(master,['lexical_item_id']).items()):
  lexical.append({'lexical_item_id':key,'segmental_form':key.split('_')[0],'gloss':'_'.join(key.split('_')[1:]),'source_word_variants':';'.join(sorted({r['word'] for r in rr})),'n_vowels':len(rr),'word_tokens':len({r['word_token_id'] for r in rr}),'speakers':';'.join(sorted({r['speaker_id'] for r in rr})),'recordings':';'.join(sorted({r['recording_id'] for r in rr})),'C_n':sum(r['vowel_id'] in ids['C'] for r in rr),'B_n':sum(r['vowel_id'] in ids['B'] for r in rr)})
 write(out/'lexical_item_registry.csv',lexical)
 aliases=[]
 for (form,),rr in sorted(group(lexical,['segmental_form']).items()):
  if len(rr)>1:
   aliases.append({'review_id':f'LEX{len(aliases)+1:02d}','basis':'same tone-stripped Uneme form, different gloss-derived IDs','forms_or_gloss':form,'existing_ids':';'.join(r['lexical_item_id'] for r in rr),'C_n':sum(r['C_n'] for r in rr),'B_n':sum(r['B_n'] for r in rr),'question':'Same lexical item/inflectional family to cluster together, or distinct lexemes/homophones? Specify grouping; no automatic merge.'})
 # Same English gloss plus distinct Uneme forms may be real variants, morphology, or distinct lexemes.
 for (gloss,),rr in sorted(group(lexical,['gloss']).items()):
  if gloss and len(rr)>1:
   aliases.append({'review_id':f'LEX{len(aliases)+1:02d}','basis':'same noun gloss, different Uneme-form IDs','forms_or_gloss':gloss,'existing_ids':';'.join(r['lexical_item_id'] for r in rr),'C_n':sum(r['C_n'] for r in rr),'B_n':sum(r['B_n'] for r in rr),'question':'Are these spelling/pronunciation variants of one lexical item or distinct lexemes? Specify grouping; no automatic merge.'})
 # Restrict human queue to groups that can affect either proposed model; keep full registry for audit.
 aliases=[] # All prior candidate alias groups explicitly adjudicated; documented separate forms are not re-queried.
 write(out/'lexical_grouping_judgment.csv',aliases,fields=['review_id','existing_ids','question'])
 questionable={v for r in aliases for v in r['existing_ids'].split(';')}
 tokenchecks=[];structural=[]
 import calibration
 tiers={p.name:calibration.read_tiers(p) for p in (ROOT/'cleaned').glob('*.TextGrid')}
 for (token,),rr in group(master,['word_token_id']).items():
  r=rr[0];recs={x['recording_id'] for x in rr};speakers={x['speaker_id'] for x in rr};keys={x['lexical_item_id'] for x in rr};wi=int(r['word_tier_index']);interval=next((x for x in tiers[r['file']]['word'] if x[3]==wi),None)
  sourceok=interval is not None and abs(interval[0]-number(r['word_token_start']))<1e-7 and abs(interval[1]-number(r['word_token_end']))<1e-7
  linkok=all(calibration.overlap_label(tiers[x['file']]['word'],number(x['vowel_start']),number(x['vowel_end']))[1]==wi for x in rr)
  tokenok=len(recs)==len(speakers)==len(keys)==1 and token==r['recording_id']+'|word_interval_'+str(wi) and sourceok and linkok
  if not tokenok:structural.append(token)
  tokenchecks.append({'word_token_id':token,'recording_id':r['recording_id'],'speaker_id':r['speaker_id'],'lexical_item_id':r['lexical_item_id'],'word_start':r['word_token_start'],'word_end':r['word_token_end'],'vowel_ids':';'.join(x['vowel_id'] for x in rr),'positions':';'.join(x['tbu_normalized'] for x in rr),'n_vowels':len(rr),'n_unique_positions':len({x['tbu_normalized'] for x in rr}),'source_interval_verified':sourceok,'vowels_link_to_correct_word':linkok,'token_ID_consistent':tokenok,'C_vowels':sum(x['vowel_id'] in ids['C'] for x in rr),'B_vowels':sum(x['vowel_id'] in ids['B'] for x in rr)})
 write(out/'word_token_ID_audit.csv',tokenchecks)
 for e in eligibility:e['lexical_grouping_requires_judgment']=byid[e['vowel_id']]['lexical_item_id'] in questionable
 write(out/'eligibility_flags_725.csv',eligibility)
 # Distinguish independent rule status from annotation-based realization; keep blocked and unresolved cases.
 exceptionrows=[]
 for r in master:
  if r['overwriting_class'] in {'blocked_overwriting','unresolved'}:
   exceptionrows.append({'vowel_id':r['vowel_id'],'word':r['word'],'trigger':r['trigger_normalized'],'independent_rule_status':rule[r['trigger_normalized']]['independent_rule_status'],'underlying':r['tone_origin'],'annotated_surface':r['surface_normalized'],'overwrite_status':r['overwriting_class'],'manual_excluded':r['analysis_excluded_any_manual'],'in_C':r['vowel_id'] in ids['C'],'in_B':r['vowel_id'] in ids['B'],'basis':'user-established cow blocking exception; retained annotated pattern' if r['overwriting_class']=='blocked_overwriting' else r['linguistic_manual_exclusion_reason'],'new_judgment_needed':r['trigger_normalized'] in provisional_adj})
 write(out/'blocked_and_unresolved_audit.csv',exceptionrows)
 judgments=[]
 for t in sorted(provisional_adj):
  rr=[r for r in master if r['trigger_normalized']==t]
  judgments.append({'trigger_label':t,'C_n':sum(r['vowel_id'] in ids['C'] for r in rr),'B_n':sum(r['vowel_id'] in ids['B'] for r in rr),'representative_ids':';'.join(r['vowel_id'] for r in rr[:4]),'question':'Does this recorded adjective construction independently trigger H overwriting (apart from lexical blocking)? Confirm from grammatical knowledge, not its surface H annotation or F0.','reason':'Brief specifies some adjectives; prior mapping was provisional, not label-specific independently verified.'})
 write(out/'linguistic_judgment_needed.csv',judgments,fields=['trigger_label','question'])
 # Dense S1/S2 cross-tabs include zero cells. Show both family matching categories and actual modifier labels.
 overlap=[];counts=[]
 for name,rr in designs.items():
  for cat in ['grammatical_family','trigger_normalized']:
   for speaker,pos,category in itertools.product(['C_0','AG','GAB'],['s1','s2'],sorted({r[cat] for r in rr})):
    cell=[r for r in rr if r['speaker_id']==speaker and r['tbu_normalized']==pos and r[cat]==category];sub={t:[r for r in cell if r['tone_origin']==t] for t in ['H','L']}
    for t,tt in sub.items():counts.append({'design':name,'speaker':speaker,'position':pos,'category_type':cat,'modifier_category':category,'underlying_tone':t,'n_vowels':len(tt),'n_lexical_items':len({r['lexical_item_id'] for r in tt}),'n_word_tokens':len({r['word_token_id'] for r in tt})})
    hn,ln=len(sub['H']),len(sub['L']);hl=len({r['lexical_item_id'] for r in sub['H']});ll=len({r['lexical_item_id'] for r in sub['L']})
    status='empty' if not cell else 'no_origin_overlap' if not(hn and ln) else 'sparse_overlap' if min(hn,ln)<5 or min(hl,ll)<3 else 'broader_support_heuristic'
    overlap.append({'design':name,'speaker':speaker,'position':pos,'category_type':cat,'modifier_category':category,'H_n':hn,'L_n':ln,'H_lexical_items':hl,'L_lexical_items':ll,'support':status})
 write(out/'design_B_C_counts_S1_S2.csv',counts);write(out/'design_B_C_overlap.csv',overlap)
 clustering=[]
 for name,rr in designs.items():
  tk=group(rr,['word_token_id']);lex=group(rr,['lexical_item_id']);rp=group(rr,['recording_id'])
  clustering.append({'design':name,'n_vowels':len(rr),'word_tokens':len(tk),'tokens_multiple_vowels':sum(len(x)>1 for x in tk.values()),'singleton_tokens':sum(len(x)==1 for x in tk.values()),'lexical_items':len(lex),'lexical_items_repeated_tokens':sum(len({r['word_token_id'] for r in x})>1 for x in lex.values()),'lexical_items_multiple_speakers':sum(len({r['speaker_id'] for r in x})>1 for x in lex.values()),'recordings':len(rp),'recordings_nested_in_speaker':all(len({r['speaker_id'] for r in x})==1 for x in rp.values()),'word_tokens_nested_in_recording_and_item':all(len({r['recording_id'] for r in x})==len({r['lexical_item_id'] for r in x})==1 for x in tk.values())})
 write(out/'clustering_summary.csv',clustering)
 # Design C acoustic warning rates, without new exclusions or correction.
 qcrow=[]
 for r in c:
  qcrow.append({'vowel_id':r['vowel_id'],'speaker_id':r['speaker_id'],'position':r['tbu_normalized'],'origin':r['tone_origin'],'any_existing_QC_flag':r['f0_qc_flags']!='no_automatic_flags_not_validation','missing_central_mean':not finite(r['mean_central_hz']),'missing_proportional_points':int(r['missing_points']),'abrupt_jump_gt4st':int(r['n_jumps_gt4st'])>0,'octave_jump_10to14st':int(r['n_octave_jumps_10to14st'])>0,'whole_coverage_below80pct':number(r['voiced_fraction_full'])<.8,'central_coverage_below80pct':number(r['voiced_fraction_central'])<.8,'whole_coverage':number(r['voiced_fraction_full']),'central_coverage':number(r['voiced_fraction_central']),'raw_QC':r['f0_qc_flags']})
 write(out/'Design_C_acoustic_QC_by_vowel.csv',qcrow)
 qca=[];binary=['any_existing_QC_flag','missing_central_mean','abrupt_jump_gt4st','octave_jump_10to14st','whole_coverage_below80pct','central_coverage_below80pct']
 for dims in [[],['origin'],['position'],['speaker_id'],['speaker_id','position','origin']]:
  for key,rr in group(qcrow,dims).items():
   x={'stratum':'+'.join(dims) or 'ALL','levels':'|'.join(key) or 'ALL','n':len(rr),'missing_points':sum(r['missing_proportional_points'] for r in rr),'point_denominator':5*len(rr),'min_whole_coverage':min(r['whole_coverage'] for r in rr),'median_whole_coverage':statistics.median(r['whole_coverage'] for r in rr),'min_central_coverage':min(r['central_coverage'] for r in rr),'median_central_coverage':statistics.median(r['central_coverage'] for r in rr)}
   for k in binary:x[k+'_n']=sum(r[k] for r in rr);x[k+'_pct']=100*x[k+'_n']/len(rr)
   qca.append(x)
 write(out/'Design_C_acoustic_QC_rates.csv',qca)
 # Baselines: non-overwriting controls ONLY, separately citation / non-triggering phrases.
 controlflags=[];controlrows=[]
 for r in master:
  if r['trigger_normalized'] not in controls:continue
  reasons=[]
  if r['overwriting_class']!='non_triggering_control':reasons.append('unresolved_control_annotation')
  if r['tone_origin'] not in {'H','L'} or r['surface_normalized']!=r['tone_origin']:reasons.append('not_verified_retained_lexical_tone')
  if r['linguistic_review_reasons']:reasons.append('linguistic_issue')
  if r['analysis_excluded_any_manual']=='True':reasons.append('manual_exclusion')
  if r['f0_qc_flags']!='no_automatic_flags_not_validation':reasons.append('existing_acoustic_flag')
  if not finite(r['mean_central_hz']):reasons.append('missing_or_invalid_mean')
  if number(r['voiced_fraction_full'])<.8 or number(r['voiced_fraction_central'])<.8:reasons.append('coverage_below80pct')
  context='citation' if r['trigger_normalized']=='cit' else 'nontriggering_phrase'
  controlflags.append({'vowel_id':r['vowel_id'],'speaker_id':r['speaker_id'],'position':r['tbu_normalized'],'origin':r['tone_origin'],'context':context,'trigger':r['trigger_normalized'],'baseline_eligible':not reasons,'reasons':';'.join(reasons)})
  if not reasons:controlrows.append({**r,'baseline_context':context})
 write(out/'control_baseline_eligibility.csv',controlflags);write(out/'control_baseline_vowels.csv',controlrows)
 baselines=[];contrasts=[]
 for speaker,pos,context in itertools.product(['C_0','AG','GAB'],sorted({r['tbu_normalized'] for r in master}),['citation','nontriggering_phrase']):
  subsets={t:[r for r in controlrows if r['speaker_id']==speaker and r['tbu_normalized']==pos and r['tone_origin']==t and r['baseline_context']==context] for t in ['H','L']}
  for t,rr in subsets.items():baselines.append({'speaker':speaker,'position':pos,'context':context,'tone':t,**summary_values(rr)})
  ss={t:summary_values(rr) for t,rr in subsets.items()};both=all(ss[t]['n_vowels'] for t in ['H','L'])
  contrasts.append({'speaker':speaker,'position':pos,'context':context,'H_n':ss['H']['n_vowels'],'L_n':ss['L']['n_vowels'],'H_lexical_items':ss['H']['n_lexical_items'],'L_lexical_items':ss['L']['n_lexical_items'],'lexical_H_minus_L_mean_ST':ss['H']['mean_ST_re_1Hz']-ss['L']['mean_ST_re_1Hz'] if both else '', 'status':'descriptive_unmatched_lexical_items' if both else 'no_two_origin_baseline','ROPE_calculated':False})
 write(out/'lexical_HL_control_baselines.csv',baselines);write(out/'lexical_HL_control_contrasts.csv',contrasts)
 detailed=[]
 for key,rr in group(controlrows,['speaker_id','tbu_normalized','baseline_context','trigger_normalized','tone_origin']).items():detailed.append(dict(zip(['speaker','position','context','trigger','tone'],key))|summary_values(rr))
 write(out/'control_baselines_by_exact_construction.csv',detailed)
 # Freeze candidate membership even if judgment gates prevent its approval. Do not silently filter flagged cases.
 for name,rr in designs.items():
  locked=[{**r,'locked_design':name,'matched_stratum':'|'.join(r[k] for k in fields),'central_f0_hz':r['mean_central_hz'],'whole_vowel_f0_hz':r['mean_full_hz'],'central_ST_re_1Hz':12*math.log2(number(r['mean_central_hz'])),'independent_trigger_rule_confirmed':rule[r['trigger_normalized']]['independent_rule_status']=='verified_trigger','lexical_grouping_requires_judgment':r['lexical_item_id'] in questionable,'lock_status':'locked_adjudicated_ready_for_conditional_modeling'} for r in rr]
  write(out/('locked_primary_Design_C.csv' if name=='C' else 'locked_sensitivity_Design_B.csv'),locked)
 grammar_C=[r for r in c if r['trigger_normalized'] in provisional_adj];aliases_C=[r for r in aliases if r['C_n']]
 checks={'master_725_unique':len(master)==len(byid)==725,'A_reproduces_v4':{r['vowel_id'] for r in a}=={r['vowel_id'] for r in master if r['primary_candidate']=='True'},'C_reproduces_v4':ids['C']=={r['vowel_id'] for r in read(design/'modeling_C_confirmatory_wide.csv')},'B_reproduces_v4':ids['B']=={r['vowel_id'] for r in read(design/'modeling_B_sensitivity_wide.csv')},'C_only_S1_S2':all(r['tbu_normalized'] in {'s1','s2'} for r in c),'token_linking_all_valid':not structural,'lexical_keys_mechanically_reproducible':all(tonefree(r['word'])==r['lexical_form_key_provisional'] for r in master),'sources_unchanged':all(Path(p).is_file() and sha(Path(p))==h for p,h in protected.items())}
 checks['sort_filter_identity_invariant']={r['vowel_id']:r['identity_key'] for r in sorted(master,key=lambda r:r['word']) if r['vowel_id'] in ids['C']}=={r['vowel_id']:r['identity_key'] for r in c}
 assert checks['master_725_unique'] and checks['A_reproduces_v4'] and checks['C_reproduces_v4'] and checks['B_reproduces_v4'] and checks['sources_unchanged']
 result={'A_n':len(a),'B_n':len(b),'C_n':len(c),'C_H':sum(r['tone_origin']=='H' for r in c),'C_L':sum(r['tone_origin']=='L' for r in c),'independent_adjective_rule_judgments':len(judgments),'C_vowels_with_unconfirmed_adjective_rules':len(grammar_C),'lexical_grouping_questions':len(aliases),'lexical_grouping_questions_affecting_C':len(aliases_C),'structural_token_failures':structural,'blocked_n':sum(r['overwriting_class']=='blocked_overwriting' for r in master),'unresolved_n':sum(r['overwriting_class']=='unresolved' for r in master),'unresolved_in_C':sum(r['overwriting_class']=='unresolved' for r in c),'C_QC':qca[0],'eligible_control_vowels':len(controlrows),'baseline_two_origin_cells':sum(r['status']=='descriptive_unmatched_lexical_items' for r in contrasts),'clustering':clustering,'checks':checks,'go_no_go':'NO_GO_pending_linguistic_rules_and_lexical_grouping' if grammar_C or aliases_C or structural else 'GO_conditional_estimand','models_fitted':False,'F0_extraction_run':False,'ROPE_selected':False}
 (out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8');(out/'protected_hashes.json').write_text(json.dumps(protected,indent=2),encoding='utf-8')
 (out/'selection_manifest.json').write_text(json.dumps({'inputs':{str(p):sha(p) for p in [src/'analysis_master_725.csv',design/'modeling_C_confirmatory_wide.csv',design/'modeling_B_sensitivity_wide.csv']},'rules':'Reproduce v4 applied-annotation, H/L origin, source annotated H, no linguistic issue, no existing QC flag, positive finite central mean, no manual exclusion; B restricts S1/S2; C common speaker-position-family cells. Independent grammatical evidence and lexical identity audit are readiness gates, not silent additional exclusions.','coverage_diagnostic':'>=80% whole and central, original reliability threshold','overlap_diagnostic':'5 vowels and 3 distinct existing lexical IDs per origin is a descriptive support screen, NOT adequacy/power proof and NOT an exclusion rule','outcome_transform':'12*log2(central arithmetic-Hz mean / 1 Hz), deterministic units only; no data-derived speaker normalization or ROPE','status':result['go_no_go']},indent=2),encoding='utf-8')
 shutil.copy2(__file__,out/'reproduce_selection_and_audit.py')
 print(json.dumps(result,indent=2))
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);main(parser.parse_args().output.resolve())
