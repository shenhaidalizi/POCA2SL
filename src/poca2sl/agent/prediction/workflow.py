"""Prediction-first extension using the existing frozen adapter and native tool client."""
import copy
import json
import shutil
import sys
from pathlib import Path
from ..adapter import Adapter
from ..record_workflow import seal
from ..evidence_to_claim.claims import assessment_records, decision_events, normalize_references, reconcile, semantic_review_materials
from .claims import render, validate_document
from ..common import code_fingerprints, AgentError, Budget, Trace, dumps, now, read_json, sha, within, write_json
from ..contracts import validate_schema
from .contracts import FINISH, SYSTEM, TOOLS
from ..evidence_to_claim.summary import packet
from ..literature.raw_cache import RawLiterature
from ..llm import LLM
from .context import VERSION, build_context, context_view, source_contracts, summarize
from .release import Attempts, verify_release
from ..validation import validate_evidence
from ..evidence_to_claim.workflow import Host as EvidenceHost, append_events, markdown_check, replay as replay_claims


def sanitize_model_input(value):
    """Explicitly exclude dataset-label metadata from all model-evidence tool views."""
    excluded={'label','label_role','source_datasets','source_ids','negative_source','source_dataset_version','note'}
    if isinstance(value,dict):return {k:sanitize_model_input(v) for k,v in value.items() if k not in excluded}
    if isinstance(value,list):return [sanitize_model_input(v) for v in value]
    return value


class Host(EvidenceHost):
    def __init__(self,*args,context,strict_semantics=False,**kwargs):
        super().__init__(*args,**kwargs);self.context=context;self.strict_semantics=strict_semantics
    def dispatch(self,name,args):
        if name not in ['load_case','get_prediction_context','get_evidence','validate_claims']:
            return super().dispatch(name,args)
        event={'action_id':len(self.actions),'actor':'llm','tool_name':name,'arguments':args,'started_at':now(),'status':'failed'}
        try:
            validate_schema(args,TOOLS[name])
            if name in ['load_case','get_prediction_context']:result=context_view(self.context,self.summary)
            elif name=='get_evidence':
                if not args.get('evidence_id') and args['topic'] in ['overview','shapley','quality']:
                    view=context_view(self.context,self.summary)
                    if args['topic']=='overview':result=view
                    elif args['topic']=='shapley':result={'shapley':view['shapley_reconstructions'],'quantities':view['quantities'],
                        'direction_facts':{k:v for k,v in view['facts'].items() if v['kind'] in ['shapley','net_contribution']},
                        'other_baselines_available_by_evidence_id':[s['evidence_id'] for s in self.summary['shapley'] if s['baseline']!='TRAIN_MEAN_EMBEDDING']}
                    else:result={'quality':view['quality_records'],'quality_binding_registry':view['quality_binding_registry']}
                else:result=sanitize_model_input(packet(self.summary,**args))
                qids=set(result.get('quantity_values',{}))
                if args['topic']=='quantity' and args.get('evidence_id'):qids.add(args['evidence_id'])
                result.setdefault('direction_facts',{}).update({q:self.context['core']['facts'][q] for q in qids if q in self.context['core']['facts']})
            else:
                doc,events=normalize_references(args,self.summary,list(self.literature.cards.values()))
                result=validate_document(doc,self.summary,self.bundle,list(self.literature.cards.values()),self.out,self.context,strict_semantics=self.strict_semantics,fetch_events=self.literature.fetch_events)
                append_events(self.out/'claim_decisions.jsonl',events)
            event['status']='completed'
        except (AgentError,ValueError,KeyError) as e:result={'status':'failed','error':str(e),'tool_name':name}
        path=self.out/'observations'/f'{len(self.actions):03d}.json';write_json(path,result)
        event.update(observation_path=str(path.relative_to(self.out)),observation_sha256=sha(path),finished_at=now())
        self.actions.append(event);self.trace.add('tool_action_observation',**event);return result


def loop(llm,host,budget,trace):
    overview=sanitize_model_input(context_view(host.context,host.summary))
    initial={'prediction_explanation':overview,'raw_cache_index':[{'publication_id':c['publication_id'],'title':c['title'],
              'access_level':c['access_level']} for c in host.literature.cards.values()],
             'instruction':'从当前冻结证据独立解释实际输出。raw_cache_index仅是可访问内容目录，不表示已读原文。未fetch前没有文献支持主张；也不能把目录只列题录说成缓存只有题录。没有旧报告或旧判断。取证足够请finish。'}
    write_json(host.out/'initial_observation.json',initial)
    write_json(host.out/'input_isolation.json',{'start':'case_id','old_reports_injected':False,'old_claims_injected':False,
        'old_assessments_injected':False,'old_review_dialogue_injected':False,'dataset_label_in_core':False,
        'raw_cache_policy':'authenticated whitelist fields only','initial_observation_sha256':sha(host.out/'initial_observation.json')})
    messages=[{'role':'system','content':SYSTEM},{'role':'user','content':dumps(initial)}]
    previous={};revision=0;decisions=0;repair=None
    while True:
        # Reserve three finish calls (initial + at most two corrections), not additional evidence rounds.
        remaining=budget.config['max_llm_calls']-budget.counts['llm_calls']
        token_reserve=3*((llm.previous_prompt_tokens or 18000)+budget.config['max_output_tokens_per_call'])+50000
        force=repair is not None or decisions>=min(5,budget.config['max_tool_decisions']) or remaining<=3 or budget.config['max_tokens']-budget.counts['tokens']<token_reserve
        if force and repair is None:messages.append({'role':'user','content':'已保留终稿预算，请现在finish；综合已取得事实并明确限制，不再追加取证。'})
        action,assistant,tool_id=llm.call(messages,finish_only=force)
        messages.append(assistant);trace.add('llm_action',action=action)
        if action['action']=='finish':
            submitted={k:v for k,v in action.items() if k!='action'};write_json(host.out/f'claims_draft_{revision}.json',submitted)
            doc,events=normalize_references(submitted,host.summary,list(host.literature.cards.values()))
            append_events(host.out/'claim_decisions.jsonl',events)
            doc['claims'],events=reconcile(previous,doc['claims'],doc['withdrawals']);append_events(host.out/'claim_decisions.jsonl',events)
            check=validate_document(doc,host.summary,host.bundle,list(host.literature.cards.values()),host.out,host.context,strict_semantics=host.strict_semantics,fetch_events=host.literature.fetch_events)
            append_events(host.out/'claim_decisions.jsonl',decision_events(previous,doc,check,revision))
            trace.add('claims_validation',revision=revision,result=check)
            if check['passed'] or revision>=budget.config['max_revisions'] or budget.counts['llm_calls']>=budget.config['max_llm_calls']:return doc,check
            previous={c['claim_id']:c for c in doc['claims'] if c['claim_id'] in check['accepted_claim_ids']}
            budget.take('revisions');revision+=1
            repair={'errors':check['errors'],'repair_guidance':check['repair_guidance'],'rejected_claims':check['rejected_claims'],'instruction':'只修复这些明确问题，重新提交完整document。已通过主张默认保留，撤回需理由；不要更换解释目标。',
                'exact_citation_review':semantic_review_materials(doc,list(host.literature.cards.values()),host.literature.queries)}
            write_json(host.out/f'repair_input_{revision}.json',repair)
            messages.append({'role':'tool','tool_call_id':tool_id,'content':dumps(repair)})
            continue
        if force:raise AgentError('tool_requested_after_final_reservation')
        budget.take('tool_decisions');decisions+=1
        parts=action['calls'] if action['action']=='native_batch' else [{'action':action,'tool_call_id':tool_id}]
        for part in parts:
            a=part['action'];result=host.dispatch(a['tool_name'],a['arguments'])
            messages.append({'role':'tool','tool_call_id':part['tool_call_id'],'content':dumps(result)})
        messages.append({'role':'user','content':dumps({'remaining_llm_calls':budget.config['max_llm_calls']-budget.counts['llm_calls'],
            'remaining_tokens':budget.config['max_tokens']-budget.counts['tokens'],'instruction':'已经有充分模型解释证据；仅明确需要时追加取证，优先finish。'})})


def execute(config,out,case_id,command,evidence_only=False):
    out=Path(out);budget=Budget(config['budgets']);trace=Trace(out);attempt=None;ledger=Attempts(config['project_root']);release=None
    status={'schema_version':VERSION,'mode':'build_evidence' if evidence_only else 'live','implementation_status':'complete','evidence_status':'unavailable',
        'retrieval_status':'not_run','llm_status':'not_run','report_status':'not_generated','model_explanation_status':'not_formed',
        'biological_support_status':'not_assessed','execution_status':'running','end_to_end_real_case_passed':False,
        'started_at':now(),'blockers':[],'new_neural_forward_backward':0}
    adapter=Adapter(config['project_root'],out);bundle=summary=context=lit=llm=host=doc=None;provenance={}
    check={'passed':False,'errors':['document_not_generated'],'accepted_claim_ids':[],'rejected_claims':{}}
    ev={'passed':False,'errors':['evidence_not_built']};md={'passed':False};(out/'claim_decisions.jsonl').touch()
    try:
        if config.get('revise_report_from'):raise AgentError('old_report_input_forbidden_in_prediction_workflow')
        if not evidence_only:release=verify_release(config,case_id)
        trace.add('run_started',case_id=case_id,command=command,release=release)
        bundle,provenance=adapter.build(case_id)
        targets=source_contracts(adapter,bundle);bundle['dependencies']=list(adapter.dependencies.values());write_json(out/'evidence.json',bundle)
        ev=validate_evidence(bundle,out,provenance)
        if not ev['passed']:raise AgentError('frozen_evidence_validation_failed:'+dumps(ev['errors']))
        summary=summarize(bundle,provenance);context=build_context(bundle,summary,targets,focus_rule=config.get('report_focus_rule'))
        write_json(out/'evidence_summary.json',summary);write_json(out/'prediction_context.json',context)
        if not summary['summary_checks']['passed']:raise AgentError('derived_summary_validation_failed')
        status['evidence_status']='partial' if bundle['gaps'] or ev['scientific_quality_failures'] else 'available'
        if not evidence_only:
            llm=LLM(config['llm'],out,budget,trace,protocol=(TOOLS,FINISH))
            if not llm.configured():raise AgentError('llm_not_configured')
            attempt=ledger.start(case_id,out,release,config['budgets']);write_json(out/'attempt_registration.json',attempt)
            lit=RawLiterature(out,config['literature'],budget,trace,provenance)
            source=config.get('raw_cache_by_case',{}).get(case_id)
            if config.get('reuse_literature_from'):source=config['reuse_literature_from']
            if source:lit.import_raw_cache(within(config['project_root'],source))
            host=Host(bundle,provenance,summary,lit,out,trace,context=context,strict_semantics=config.get('semantic_checks_v2',False))
            status['llm_status']='running';doc,check=loop(llm,host,budget,trace);status['llm_status']='completed'
            status['model_explanation_status']=check['model_explanation_status'];status['biological_support_status']=check['biological_support_status']
        status['execution_status']='completed' if evidence_only or check['passed'] else 'validation_failed'
    except Exception as e:
        error=str(e) if isinstance(e,(AgentError,ValueError)) else type(e).__name__
        status['blockers'].append(error);trace.add('run_error',error=error);status['execution_status']='failed'
        if status['llm_status']=='running':status['llm_status']='failed'
    finally:
        cards=list(lit.cards.values()) if lit else [];queries=lit.queries if lit else []
        status['retrieval_status']=lit.status() if lit else 'not_run'
        if doc:
            write_json(out/'report_document.json',doc);write_json(out/'claims.json',{'schema_version':VERSION,'claims':doc['claims'],'authorship':'actual_LLM; deterministic quantities/directions rendered separately'})
            write_json(out/'literature_assessments.json',assessment_records(doc['assessments'],cards))
            if check['passed']:
                report,appendix=render(summary,doc,cards,queries,status,context)
                (out/'report.md').write_text(report);(out/'evidence_appendix.md').write_text(appendix);status['report_status']='generated'
            else:status['report_status']='blocked_by_validation';status['blockers'].append('document_validation_failed')
        status['finished_at']=now()
        validation={'schema_version':VERSION,'evidence':ev,'summary':summary['summary_checks'] if summary else {},'claims_and_report':check,
            'model_explanation_status':status['model_explanation_status'],'biological_support_status':status['biological_support_status'],
            'semantic_review_status':'actual_LLM_self_review; independent_domain_review_pending','biological_mechanism_verified':False}
        write_json(out/'validation.json',validation)
        manifest={'schema_version':VERSION,'run_id':out.name,'case_id':case_id,'config':config,'command':command,'python':sys.executable,'release':release,
            'code_sha256':code_fingerprints(),'direct_asset_fingerprints':list(adapter.dependencies.values()),
            'counts':budget.counts,'budget':budget.config,'llm':llm.manifest() if llm else {'calls':0,'status':'not_run'},
            'scientific_calls':{'forward':0,'backward':0,'training':0},'forbidden_modules_loaded':[m for m in ['torch','torch_geometric','mymodel'] if m in sys.modules],
            'started_at':status['started_at'],'finished_at':status['finished_at'],
            'cache_hits':sum(e['cache_hit'] for e in lit.fetch_events) if lit else 0}
        write_json(out/'run_manifest.json',manifest)
        if (out/'report.md').exists():
            appendix_md=markdown_check((out/'evidence_appendix.md').read_text(),out)
            if (out/'report.preview.html').exists():(out/'report.preview.html').rename(out/'evidence_appendix.preview.html')
            md=markdown_check((out/'report.md').read_text(),out)
            md['appendix']=appendix_md;md['passed']=md['passed'] and appendix_md['passed']
        status['end_to_end_real_case_passed']=bool(ev['passed'] and check['passed'] and md['passed'] and llm and llm.capability_verified and llm.usage_complete and not status['blockers'])
        if not evidence_only and not status['end_to_end_real_case_passed']:status['execution_status']='failed'
        validation.update(markdown=md,passed=status['end_to_end_real_case_passed']);write_json(out/'validation.json',validation)
        write_json(out/'execution_status.json',status)
        if attempt:write_json(out/'attempt_final.json',ledger.finish(attempt,budget.counts,llm.usage_complete,status['end_to_end_real_case_passed']))
        trace.add('run_finished',status=status);seal(out)
    return status


def replay(source,out,command):
    source,out=Path(source).resolve(),Path(out).resolve();manifest=read_json(source/'run_manifest.json')
    if manifest.get('schema_version')!=VERSION:return replay_claims(source,out,command)
    if out==source or out.is_relative_to(source):raise AgentError('replay_output_must_be_independent')
    hashes=read_json(source/'artifact_hashes.json')
    for name,digest in hashes.items():
        if sha(within(source,name))!=digest:raise AgentError('replay_cache_hash_mismatch:'+name)
    for name in hashes:
        target=within(out,name);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(within(source,name),target)
    bundle=read_json(out/'evidence.json');provenance=read_json(out/'provenance.json');summary=summarize(bundle,provenance)
    context=build_context(bundle,summary,read_json(out/'target_contract_review.json'),focus_rule=manifest['config'].get('report_focus_rule'))
    cards=read_json(out/'literature/publications.json');doc=read_json(out/'report_document.json');old_status=read_json(out/'execution_status.json')
    ev=validate_evidence(bundle,out,provenance);check=validate_document(doc,summary,bundle,cards,out,context,strict_semantics=manifest['config'].get('semantic_checks_v2',False),fetch_events=read_json(out/'literature/fetch_events.json'))
    report,appendix=render(summary,doc,cards,read_json(out/'literature/queries.json'),old_status,context)
    submissions=[]
    for p in sorted((out/'llm').glob('response_*.json')):
        for choice in read_json(p).get('choices',[]):
            for call in choice['message'].get('tool_calls',[]):
                if call['function']['name']=='finish':submissions.append(json.loads(call['function']['arguments']))
    normalized=[normalize_references(d,summary,cards)[0] for d in submissions]
    authorship=bool(submissions and doc['report']==submissions[-1]['report'] and doc['semantic_self_review']==submissions[-1]['semantic_self_review'] and
        doc['assessments']==submissions[-1]['assessments'] and all(any(c in s['claims'] for s in normalized) for c in doc['claims']))
    checks={'same_summary':summary==read_json(out/'evidence_summary.json'),'same_context':context==read_json(out/'prediction_context.json'),
        'same_report':report==(out/'report.md').read_text(),'same_appendix':appendix==(out/'evidence_appendix.md').read_text(),
        'same_assessments':assessment_records(doc['assessments'],cards)==read_json(out/'literature_assessments.json'),
        'authorship':authorship,'evidence_passed':ev['passed'],'document_passed':check['passed']}
    result={'schema_version':VERSION,'replay_passed':all(checks.values()),'checks':checks,'new_http_requests':0,'new_llm_calls':0,'new_tokens':0,'document_validation':check}
    write_json(out/'replay_validation.json',result);write_json(out/'original_execution_status.json',old_status);write_json(out/'original_run_manifest.json',manifest)
    write_json(out/'execution_status.json',{'mode':'offline_replay','replay_passed':result['replay_passed'],'original_live_passed':old_status['end_to_end_real_case_passed']})
    write_json(out/'run_manifest.json',{'schema_version':VERSION,'mode':'offline_replay','run_id':out.name,'source_run':str(source),'command':command,
        'new_http_requests':0,'new_llm_calls':0,'new_tokens':0,'code_sha256':code_fingerprints()})
    seal(out);return result
