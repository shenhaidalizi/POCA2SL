"""Deterministic, label-independent interpretation of archived prediction quantities."""
from __future__ import annotations
import copy
import math
from pathlib import Path
from ..common import sha, write_json
from ..evidence_to_claim.summary import make_summary

VERSION = 'CSKGSL_AGENT_PREDICTION_EXPLANATION_v1'
FOCUS_RULE = {'low_score_max':0.01,'high_score_min':0.99,'purpose':'report wording near sigmoid endpoints; never a classifier or uncertainty estimator'}


def sign(value):
    return 'unknown' if value is None else 'up' if value>0 else 'down' if value<0 else 'zero'


def relation(direction,focus,mapped=True):
    if not mapped or focus=='composition':return 'undetermined'
    if direction=='zero':return 'neutral'
    if direction=='unknown':return 'undetermined'
    return 'aligned' if (direction=='down')==(focus=='low') else 'opposed'


def source_contracts(adapter,bundle):
    """Read scientific source as text, authenticate saved hashes; never import it."""
    from ..adapter import B
    B=getattr(adapter,"B",B)
    root=adapter.root
    protocol=adapter.json(B/'phase2b_protocol.json')
    state=adapter.json(B/'_work'/bundle['case_id']/'main/status.json')
    specs=[('scripts/run_cskgsl_phase2b_main_v1.py',state['key'].get('code_sha256')),
           ('src/mymodel/paper_explainability_v2/archive_batch_adapter.py',protocol.get('adapter_sha256')),
           ('scripts/run_cskgsl_archive_batch_aligned_recompute_v1.py',None)]
    records=[];texts=[]
    for name,expected in specs:
        p=root/name;actual=sha(p);text=p.read_text();texts.append(text)
        record={'path':name,'sha256':actual,'size_bytes':p.stat().st_size,'historical_expected_sha256':expected,
                'historical_hash_match':actual==expected if expected else None}
        adapter.dependencies[name]={k:record[k] for k in ['path','sha256','size_bytes']}
        dest=adapter.out/'source_contract_snapshots'/p.name;dest.parent.mkdir(exist_ok=True);dest.write_text(text)
        record['snapshot_path']=str(dest.relative_to(adapter.out));records.append(record)
    known=all(r['historical_hash_match'] for r in records[:2]) and all(s in t for s,t in [
        ('torch.autograd.grad(0.5*(values[0]+values[1]), mask)',texts[0]),
        ('self.model.decoder(hidden).squeeze(-1)[self.position]',texts[1]),
        ('return self.adapter.forward_high_precision(a,b,self.static_branches)',texts[2])])
    result={'F_IG':{'scalar_target':'pair_logit' if known else None,'mapping_status':'semantic_target_supported' if known else 'unknown',
        'baseline':'all_zero_message_gate','partner_contexts':[0,1],'average':'arithmetic mean of context0/context1 attributions',
        'mapping_scope':'same semantic decoder logit target under F_IG, not a decomposition or numerical equality of F_native',
        'source_scope':'main and adapter authenticated by saved hashes; bridge implementation read and hashed now, no full historical environment reproduction',
        'source_records':records},'classification_search':{'paths':['prediction saved row','paper_model_registry_v2.json'],
        'policy':'only explicit class plus saved threshold/space/operator/source qualify; no default threshold'}}
    write_json(adapter.out/'target_contract_review.json',result)
    return result


def summarize(bundle,provenance):
    s=make_summary(bundle,provenance)
    for sh in s['shapley']:
        qs=s['quantities'];vals=[qs[q]['value'] for q in sh['contributions'].values()]
        if not all(isinstance(v,(int,float)) for v in vals):continue
        template=qs[next(iter(sh['contributions'].values()))]
        for name,value,ops in [('positive_sum',math.fsum(v for v in vals if v>0),[q for q in sh['contributions'].values() if qs[q]['value']>0]),
                               ('negative_sum',math.fsum(v for v in vals if v<0),[q for q in sh['contributions'].values() if qs[q]['value']<0]),
                               ('net_sum',math.fsum(vals),list(sh['contributions'].values()))]:
            qid=sh['evidence_id']+'.'+name
            if qid not in qs:qs[qid]={**copy.deepcopy(template),'quantity_id':qid,'value':value,'quantity_type':'within_game_sum',
                'data_kind':'derived_arithmetic','source_fields':[],'formula':'fsum(operands)','operands':ops}
            sh['quantities'][name]=qid
    s['schema_version']=VERSION
    return s


def build_context(bundle,summary,target_contracts=None,focus=None,focus_rule=None):
    """No dataset-label input is used in core or direction computation."""
    byid={e['evidence_id']:e for e in bundle['evidence']};qs=summary['quantities'];p=byid['prediction'];pv=p['values']
    rule=copy.deepcopy(focus_rule or FOCUS_RULE);score=pv.get('score');logit=pv.get('logit');definition=bundle.get('target_definition',{})
    mapped=definition.get('positive_class')=='explicit SL label' and definition.get('target_id')=='pair_logit'
    if focus is None:
        focus='low' if score is not None and score<=rule['low_score_max'] else 'high' if score is not None and score>=rule['high_score_min'] else 'composition'
    classification={'predicted_class':None,'threshold':None,'threshold_space':None,'operator':None,'source':None,'status':'not_provided'}
    saved=pv.get('classification_rule')
    if isinstance(saved,dict) and all(k in saved for k in ['threshold','space','operator','source']) and pv.get('predicted_class') is not None:
        classification={'predicted_class':pv['predicted_class'],'threshold':saved['threshold'],'threshold_space':saved['space'],
                        'operator':saved['operator'],'source':saved['source'],'status':'saved_rule_available'}
    core={'case_id':bundle['case_id'],'identity':bundle['identity'],
          'case':{k:v for k,v in bundle['case'].items() if k not in ['label_role','note']},
          'target':{'id':'pair_logit','scale':'logit','increasing_means':'SL model sigmoid score increases' if mapped else 'target increases; SL mapping unverified',
                    'mapping_status':'supported' if mapped else 'unknown','mapping_basis':definition,'score_calibrated':False},
          'output':{'logit':logit,'score':score,'quantity_ids':summary['prediction']},'classification':classification,
          'uncertainty':{'status':'not_provided','estimate':None,'note':'opposing signals, missing evidence or numerical proximity are not quantified uncertainty'},
          'explanation_question':{'focus':focus,'basis':'saved score and explicit report-focus rule, independent of dataset label','description_rule':rule},
          'sign_policy':'exact mathematical sign; no tie tolerance or label flip','facts':{},'shapley_reconstructions':[],
          'quality_binding_registry':{e['evidence_id']:{'raw_quality_status':e['quality_status'],
              'schema_quality_status_if_only_this_record':e['quality_status'] if e['quality_status'] in ['passed','failed','not_checked','unavailable'] else 'not_checked'} for e in bundle['evidence']}}
    facts=core['facts']
    def add(fid,qid,kind,subject,display,sl_map=mapped,direction=None,baseline=None):
        q=qs[qid];e=byid[q['evidence_id']];d=direction or sign(q['value'])
        facts[fid]={'fact_id':fid,'quantity_id':qid,'evidence_id':q['evidence_id'],'source_refs':e.get('source_refs',[]),
            'source_fields':q['source_fields'],'quantity_type':q['quantity_type'],'value':q['value'],'unit':q['target_scale'],
            'kind':kind,'subject':subject,'display_subject':display,'target_id':q['target_id'],'numerical_function':q['numerical_function'],
            'baseline':baseline or q['baseline'],'set_id':q['intervention_set_id'],'endpoint':q['context']['endpoint'],
            'partner_context':q['context']['partner_context'],'effect_direction':d,'sl_direction':d if sl_map else 'unknown',
            'sl_mapping_status':'supported_for_this_target_only' if sl_map else 'unknown',
            'mapping_basis':'fixed pair-logit target and monotone sigmoid' if sl_map else 'target/function mapping unverified',
            'explanation_relation':relation(d,focus,sl_map),'claim_support_status':'supported' if q['value'] is not None else 'insufficient',
            'original_quality_status':e['quality_status']}
    for sh in summary['shapley']:
        e=byid[sh['evidence_id']];valid_mapping=mapped and e['target_id']=='pair_logit' and e['numerical_function']=='F_native'
        for module,qid in sh['contributions'].items():add(qid,qid,'shapley',module,module,valid_mapping)
        net=sh['quantities'].get('net_sum')
        if net:add(net,net,'net_contribution','净贡献','同一基线内的净贡献',valid_mapping)
        base=qs[sh['quantities']['base_logit']]['value']
        core['shapley_reconstructions'].append({**sh,'saved_baseline_available':base is not None,
            'baseline_origin':'saved_value' if base is not None else 'missing; never reconstructed as observed',
            'absolute_output_independent_of_net_sign':True})
    for item in summary['interventions']:
        e=byid[item['evidence_id']];valid_mapping=mapped and e['target_id']=='pair_logit' and e['numerical_function']=='F_native'
        for name,kind,label in [('deletion_response','retained_set','在完整与删除后的比较中，保留集合'),
                                ('delete_output_delta','delete_operation','删除集合'),('insertion_response','insert_operation','相对对应 empty，插入集合')]:
            qid=item['quantities'][name];add(qid,qid,kind,item['set_id'],label+' '+item['set_id'],valid_mapping)
    ig=(target_contracts or {}).get('F_IG',{})
    for g in summary['important_graph_records']:
        qid=g['quantity_id'];q=qs[qid];valid_mapping=mapped and q['target_id']=='pair_logit' and q['numerical_function']=='F_IG' and ig.get('mapping_status')=='semantic_target_supported'
        add(qid,qid,'message_IG',g['binding_group_id'],'该消息的 IG',valid_mapping)
        facts[qid]['endpoint']=g['endpoint'];facts[qid]['partner_context']='average_of_0_and_1'
        facts[qid]['mapping_basis']=ig if valid_mapping else 'original IG scalar target/mapping not established for this quantity'
    core['quality_records']=copy.deepcopy(summary['quality']);core['IG_target_contract']=ig
    core['evidence_views']={r:[fid for fid,f in facts.items() if f['explanation_relation']==r] for r in ['aligned','opposed','neutral','undetermined']}
    label={'value':pv.get('label'),'role':pv.get('label_role',bundle['case'].get('label_role')),
           'source':{k:pv.get(k) for k in ['source_datasets','source_ids','negative_source','source_dataset_version']},
           'source_refs':p.get('source_refs',[]),'usage':'comparison only; excluded from core direction and prediction reasons'}
    return {'schema_version':VERSION,'core':core,'label_comparison':label}


def direction_text(fact):
    direction={'up':'向上','down':'向下','zero':'为零','unknown':'无法判定'}[fact['effect_direction']]
    role={'aligned':'与当前解释方向同向','opposed':'与当前解释方向相反','neutral':'没有方向贡献','undetermined':'相对当前解释方向无法判断','not_applicable':'不适用'}[fact['explanation_relation']]
    if fact['sl_direction']=='unknown':return f"{fact['display_subject']}对原标量目标的方向{direction}，到 SL 分数的方向映射尚未确认"
    verb='的贡献' if fact['kind'] in ['shapley','net_contribution','message_IG'] else '的局部作用'
    return f"{fact['display_subject']}{verb}{direction}，{role}"


def context_view(context,summary):
    core=copy.deepcopy(context['core']);primary=[s for s in core['shapley_reconstructions'] if s['baseline']=='TRAIN_MEAN_EMBEDDING']
    selected={q for s in primary for q in [*s['contributions'].values(),*s['quantities'].values()]}
    from ..evidence_to_claim.summary import packet
    compact=packet(summary,'overview')
    for item in compact['interventions']:
        selected.update(item['quantities'].values())
    core['facts']={k:v for k,v in core['facts'].items() if v['quantity_id'] in selected}
    core['shapley_reconstructions']=primary
    core['quality_records']=[x for x in core['quality_records'] if x['game_id'] in ['message_IG','endpoint_IG']]
    core['evidence_views']={r:[k for k in ids if k in core['facts']] for r,ids in core['evidence_views'].items()}
    core['target']['mapping_basis']={k:v for k,v in core['target']['mapping_basis'].items() if k not in ['label_encoding_rows']}
    core['quantities']={k:{'value':v['value'],'quantity_type':v['quantity_type'],'evidence_id':v['evidence_id']} for k,v in summary['quantities'].items() if k in selected or k in summary['prediction'].values()}
    core['interventions']=compact['interventions'];core['important_graph_records']=compact['important_graph_records'];core['gaps']=summary['gaps']
    relevant={'prediction'}|{q['evidence_id'] for q in core['quantities'].values()}|{q['evidence_id'] for q in core['quality_records']}
    core['quality_binding_registry']={k:v for k,v in core['quality_binding_registry'].items() if k in relevant}
    required_numbers=list(summary['prediction'].values())
    required_directions=[]
    for s in primary:
        required_numbers += [s['quantities'][k] for k in ['base_logit','positive_sum','negative_sum','net_sum'] if k in s['quantities'] and summary['quantities'][s['quantities'][k]]['value'] is not None]
        for role in ['aligned','opposed']:
            choices=[core['facts'][qid] for qid in s['contributions'].values() if core['facts'][qid]['explanation_relation']==role]
            if choices:required_directions.append(max(choices,key=lambda f:abs(f['value']))['fact_id'])
    core['report_requirements']={'summary_required_q_placeholders':['{{q:'+q+'}}' for q in required_numbers],
        'summary_required_d_placeholders':['{{d:'+q+'}}' for q in required_directions],
        'summary_also_requires_any_one_local_intervention_d_placeholder':['{{d:'+i['quantities']['deletion_response']+'}}' for i in compact['interventions']],
        'whole_report_must_include_all_modality_d_placeholders':['{{d:'+q+'}}' for s in primary for q in s['contributions'].values()],
        'meaning':'These exact placeholders must occur in report paragraph TEXT, not just claims or refs. Bind each to that paragraph claim_ids. All model numbers use q; no freely typed rounded duplicates.',
        'quality_rule':'No quality_evidence_ids => not_checked. Reference-pool status is not a passed/failed quality check; use registry. Mixed only if bound check statuses actually differ.'}
    return core
