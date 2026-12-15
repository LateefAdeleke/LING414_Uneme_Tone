"""Versioned user grammar/lexical adjudications; no acoustic mutation or outcome modeling."""
from pathlib import Path
import csv,json,hashlib,shutil,collections,importlib.util
import os
BASE=Path(os.environ['UNEME_WORK']).resolve(strict=True)
ROOT=Path(os.environ['UNEME_PROJECT']).resolve(strict=True)
SRC=ROOT/'codex/phase5_analysis_v4';REV=ROOT/'codex/final_readiness_v1'
P=BASE/'outputs/phase5_analysis_v5';D=BASE/'outputs/phase6_design_v5';F=BASE/'outputs/final_readiness_v2'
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
def dump(p,x):p.write_text(json.dumps(x,indent=2),encoding='utf-8')
assert not any(p.exists() for p in [P,D,F])
baseline={str(p):sha(p) for p in ROOT.rglob('*') if p.is_file()}
old=read(SRC/'analysis_master_725.csv');grammar=read(REV/'GRAMMAR_REVIEW.csv');reviews=read(REV/'LEXICAL_REVIEW.csv')
assert len(grammar)==5 and all('independently trigger H overwriting' in r['your_decision'] for r in grammar)
assert len(reviews)==26 and all(r['coment'].strip() for r in reviews)
mapping={r['lexical_form_key_provisional']:r['lexical_form_key_provisional'] for r in old}
parent=dict(mapping)
def find(k):
 while parent[k]!=k:k=parent[k]
 return k
def union(keys):
 root=find(keys[0])
 for k in keys[1:]:parent[find(k)]=root
separate={'LEX18','LEX19','LEX29','LEX30'}
special={'LEX07':['erha_tree','erha_trees'],'LEX13':['urhomi_head','urhomi_heads']}
for r in reviews:
 if r['review_id'] in separate:continue
 union(special.get(r['review_id'],r['existing_ids'].split(';')))
# Canonical names are labels, not source transcription replacements. Honor explicit preferred spellings.
preferred=['agwa_dog','amɛ_water','ekworho_women','ekɛ_sand','ɔmɔrhe_man','eranmi_meat','erha_tree','erɔ_knife','eto_hair','obɔ_hand','owa_house','udegbe_town','urhomi_head','ɔhɔhɔ_chicken','ɔmɔ_child','ukhuahin_horn','uhuɔn_navel','irhue_noses','irino_root','orhɔmi_soup']
groups=collections.defaultdict(list)
for k in mapping:groups[find(k)].append(k)
for keys in groups.values():
 choices=[k for k in preferred if k in keys];assert len(choices)<=1,(keys,choices)
 canonical=choices[0] if choices else sorted(keys)[0]
 for k in keys:mapping[k]=canonical
assert mapping['erha_father']!=mapping['erha_tree']
assert mapping['urhomi_head']!=mapping['urhomi_soup']
for rid in separate:
 keys=next(r['existing_ids'].split(';') for r in reviews if r['review_id']==rid)
 assert len({mapping[k] for k in keys})==len(keys),(rid,keys)
P.mkdir();shutil.copy2(REV/'GRAMMAR_REVIEW.csv',P/'GRAMMAR_REVIEW_received.csv');shutil.copy2(REV/'LEXICAL_REVIEW.csv',P/'LEXICAL_REVIEW_received.csv')
(P/'USER_CLARIFICATION.md').write_text('User clarification in chat: For LEX18, LEX19, LEX29 and LEX30, keep separate lexical-item IDs for those forms. Every recorded word-token ID remains unchanged. Explicit same-lexeme pronunciation variants in LEX23/24/28 share lexical IDs while retaining separate form and token IDs.\n',encoding='utf-8')
maprows=[]
for before,after in sorted(mapping.items()):
 linked=[r for r in reviews if before in r['existing_ids'].split(';')]
 maprows.append({'original_lexical_form_key':before,'lexical_item_id':after,'form_variant_id':before,'mapping_status':'user_adjudicated' if linked else 'retained_uncontested','review_ids':';'.join(r['review_id'] for r in linked),'comments_verbatim':' || '.join(r['coment'] for r in linked),'separate_form_clarification':str(any(r['review_id'] in separate for r in linked))})
write(P/'lexical_ID_mapping.csv',maprows)
master=[];changes=[];adj={r['trigger_label'] for r in grammar}
for prev in old:
 r=dict(prev);key=r['lexical_form_key_provisional'];r['lexical_item_id']=mapping[key];r['lexical_item']=mapping[key];r['lexical_form_variant_id']=key
 r['lexical_grouping_status']='user_adjudicated' if any(key in x['existing_ids'].split(';') for x in reviews) else 'retained_uncontested'
 r['independent_trigger_adjudication']='user_verified_adjective_trigger' if r['trigger_normalized'] in adj else 'prior_grammatical_evidence_retained'
 if r['grammatical_family']=='adjective_provisional':r['grammatical_family']='adjective'
 # Explicit typo/word-label corrections remain derived; raw word and annotation hashes stay intact.
 r['analysis_lexical_label']=mapping[key]
 for k,v in r.items():
  if v!=prev.get(k,''):changes.append({'vowel_id':r['vowel_id'],'field':k,'before':prev.get(k,''),'after':v,'evidence':'user grammar/lexical reviews and four-form chat clarification'})
 master.append(r)
idx={r['vowel_id']:r for r in master};write(P/'analysis_master_725.csv',master);write(P/'adjudication_change_log.csv',changes)
newkeys=set(master[0])-set(old[0]);changedkeys={'grammatical_family'}
for name in ['analysis_master_long_3625.csv','primary_candidate_long.csv']:
 rr=read(SRC/name)
 for r in rr:
  for k in newkeys|changedkeys:r[k]=idx[r['vowel_id']][k]
 write(P/name,rr)
for name in ['primary_analysis_candidate.csv','primary_exclusions.csv','linguistic_manual_exclusions.csv','all_manual_exclusions.csv','acoustic_review_queue.csv','secondary_lexical_H_controls.csv','sensitivity_available_mean.csv','linguistic_review_queue.csv']:
 rr=[idx[r['vowel_id']] for r in read(SRC/name)];write(P/name,rr,list(master[0]))
for name in ['linguistic_adjudications_46.csv','review_received.csv','origin_by_speaker_position.csv']:
 shutil.copy2(SRC/name,P/name)
audit=read(SRC/'qc_stratified_audit.csv')
for r in audit:r['levels']=r['levels'].replace('adjective_provisional','adjective')
write(P/'qc_stratified_audit.csv',audit)
tokens=collections.defaultdict(list)
for r in master:tokens[r['word_token_id']].append(r)
write(P/'word_token_classifications.csv',[{'word_token_id':k,'lexical_item_id':rr[0]['lexical_item_id'],'lexical_form_variant_ids':';'.join(sorted({r['lexical_form_variant_id'] for r in rr})),'n_vowels':len(rr),'vowel_ids':';'.join(r['vowel_id'] for r in rr),'classification':rr[0]['overwriting_class']} for k,rr in tokens.items()])
assert all(len({r['lexical_item_id'] for r in rr})==1 for rr in tokens.values())
# Existing predictor-only audit, now using the adjudicated lexical item ID.
from design_checks import main as check_design
check_design(D)
membership=read(D/'design_membership.csv');long=read(P/'analysis_master_long_3625.csv')
for design,label in [('C_matched','C_confirmatory'),('B_s1_s2','B_sensitivity')]:
 mm={r['vowel_id']:r for r in membership if r['design']==design}
 write(D/f'modeling_{label}_wide.csv',[{**idx[v],'design':design,'matched_stratum':r['matched_stratum'],'central_f0_hz':idx[v]['mean_central_hz'],'whole_vowel_f0_hz':idx[v]['mean_full_hz'],'origin':idx[v]['tone_origin'],'position':idx[v]['tbu_normalized']} for v,r in mm.items()])
 write(D/f'modeling_{label}_long.csv',[{**r,'design':design,'matched_stratum':mm[r['vowel_id']]['matched_stratum']} for r in long if r['vowel_id'] in mm])
# Refresh the full readiness audit using updated source paths and confirmed decisions.
from select_sample import main as lock_sample
lock_sample(F)
# Primary membership must not change from lexical grouping or rule confirmation alone.
before=read(ROOT/'codex/phase6_design_v4/design_membership.csv');comparison=[]
for design in ['A_all','B_s1_s2','C_matched']:
 oldids={r['vowel_id'] for r in before if r['design']==design};newids={r['vowel_id'] for r in membership if r['design']==design}
 assert oldids==newids
 comparison.append({'design':design,'previous_n':len(oldids),'current_n':len(newids),'added':0,'removed':0,'previous_lexical_items':len({r['lexical_form_key_provisional'] for r in before if r['design']==design}),'adjudicated_lexical_items':len({r['lexical_item_id'] for r in membership if r['design']==design})})
write(D/'changes_from_v4.csv',comparison)
checks={'master_725_unique':len(master)==len(idx)==725,'all_existing_values_preserved_except_family_label':all(all(r[k]==p[k] for k in p if k!='grammatical_family') for r,p in zip(master,old)),'word_token_IDs_preserved':all(r['word_token_id']==p['word_token_id'] for r,p in zip(master,old)),'father_tree_separate':mapping['erha_father']!=mapping['erha_tree'],'head_soup_separate':mapping['urhomi_head']!=mapping['urhomi_soup'],'four_form_pairs_separate':all(len({mapping[k] for k in r['existing_ids'].split(';')})==len(r['existing_ids'].split(';')) for r in reviews if r['review_id'] in separate),'preferred_horn_spelling':mapping['uhuanhin_horn']=='ukhuahin_horn','house3_typo_derived_corrected':mapping['owa_house3']=='owa_house','all_membership_unchanged':all(r['added']==r['removed']==0 for r in comparison),'all_original_files_unchanged':all(Path(p).is_file() and sha(Path(p))==h for p,h in baseline.items())}
assert all(checks.values()),checks
for folder in [P,D,F]:
 dump(folder/'adjudication_validation_checks.json',checks)
 dump(folder/'adjudication_manifest.json',{'review_files':{str(REV/name):sha(REV/name) for name in ['GRAMMAR_REVIEW.csv','LEXICAL_REVIEW.csv']},'separate_form_decisions':['LEX18','LEX19','LEX29','LEX30'],'same_lexeme_pronunciation_variants_share_ID':['LEX23','LEX24','LEX28'],'word_token_IDs':'unchanged','source_annotations':'unchanged; corrections in derived IDs/labels','acoustic_source':'provisional_full_v1, unchanged','models_fitted':False,'extraction_run':False})
 shutil.copy2(P/'lexical_ID_mapping.csv',folder/'lexical_ID_mapping.csv') if folder!=P else None
 (folder/'AI_ASSISTANCE_LOG.md').write_text('AI applied user-provided grammatical and lexical adjudications, preserving raw forms and all token/vowel IDs. Four ambiguous different-form pairs were clarified by the user as separate lexical-item IDs. Same-lexeme pronunciation variants share lexical IDs but retain variant/token IDs. Recomputed predictor-only overlap, matrix rank, clustering and descriptive control counts. No acoustic changes, F0 extraction, outcome models or ROPE selection.\n',encoding='utf-8')
shutil.copy2(__file__,P/'apply_final_adjudications.py')
dump(P/'protected_hashes.json',baseline)
print('FINAL_COMPARISON '+json.dumps(comparison));print('CHECKS '+json.dumps(checks))
