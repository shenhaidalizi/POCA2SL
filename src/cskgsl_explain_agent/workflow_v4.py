"""Structure-first human interpretation on the existing frozen adapter and LLM transport."""
import copy,json,shutil,sys
from pathlib import Path
from .adapter import Adapter
from .agent import seal,code_fingerprints
from .common import AgentError,Budget,Trace,read_json,write_json,sha,dumps,now,within
from .contracts import validate_schema
from .contracts_v4 import FINISH,TOOLS,SYSTEM
from .claims_v4 import validate_document,render,diagram
from .interpretation_context import VERSION,build_structure,validate_structure,reader_input
from .prediction_context import summarize,build_context,source_contracts
from .release_v4 import Attempts,verify,check_limits
from .validation import validate_evidence
from .literature_v3 import RawLiterature
from .literature_v2 import validate_publications
from .llm import LLM
from .workflow_v3 import replay as previous_replay
from .workflow_v2 import markdown_check
from .reader_theory import configured_profile


def load_terms(config,out,structure):
    root=Path(config['project_root']);source=within(root,config['knowledge_file']);data=read_json(source)
    selected={n['term_id'] for n in structure['nodes'].values()};terms={k:v for k,v in data['terms'].items() if k in selected}
    folder=Path(out)/'knowledge';folder.mkdir(exist_ok=True)
    for t in terms.values():
        raw=within(root,t['raw_path'])
        if sha(raw)!=t['raw_sha256']:raise AgentError('terminology_raw_hash_changed')
        payload=read_json(raw)
        if t['term_id'].startswith('GO:'):
            original=next(x for x in payload['results'] if x['id']==t['term_id']);definition=original.get('definition',{}).get('text');name=original['name']
        else:definition='\n'.join(s.get('text','') for s in payload.get('summation',[]));name=payload.get('displayName')
        if definition!=t['definition'] or name!=t['name']:raise AgentError('term_definition_not_in_raw_primary_source')
        target=folder/raw.name
        if not target.exists():shutil.copyfile(raw,target)
        t['run_raw_path']=str(target.relative_to(out))
    receipt={'shared_source_path':str(source),'shared_source_sha256':sha(source),'pre_generation_request_ids':data['case_request_ids'][structure['case_id']],
        'unique_pre_generation_HTTP_for_whole_task':data['unique_new_HTTP'],'note':'Shared ontology request charged toward both case limits, counted once in actual total. Definitions are background, not original KG provenance.'}
    if config.get('hypothesis_refinement') and not config.get('knowledge_acquired_in_current_task'):
        receipt.update(inherited_request_ids=receipt['pre_generation_request_ids'],pre_generation_request_ids=[],
            unique_pre_generation_HTTP_for_whole_task=0,note='Hash-verified reuse of previously acquired definitions; no new knowledge HTTP requests in this task.')
    write_json(folder/'terms.json',terms);write_json(folder/'acquisition_receipt.json',receipt)
    return terms,receipt


class Host:
    def __init__(self,bundle,structure,summary,terms,literature,out,trace,profile=None,revision=None):
        self.revision=revision
        self.profile=profile;self.tools=profile.TOOLS if profile else TOOLS
        self.check_document=profile.validate_document if profile else validate_document
        self.bundle,self.structure,self.summary,self.terms,self.literature=bundle,structure,summary,terms,literature
        self.out,self.trace=Path(out),trace;self.actions=[];(self.out/'observations').mkdir(exist_ok=True)
    def dispatch(self,name,args):
        event={'action_id':len(self.actions),'tool_name':name,'arguments':args,'started_at':now(),'status':'failed'}
        try:
            if name not in self.tools:raise AgentError('tool_not_allowlisted')
            validate_schema(args,self.tools[name])
            if name=='get_structure':
                es=args.get('edge_ids',[]);ps=args.get('path_ids',[])
                if not es and not ps:result={'already_in_initial_input':True,'selection':self.structure['selection'],'available_edge_ids':list(self.structure['edges']),'available_path_ids':[p['path_id'] for p in self.structure['derived_paths']]}
                else:
                    if len(es)>12 or len(ps)>6:raise AgentError('request_bounded_structure_subset')
                    if any(e not in self.structure['edges'] for e in es) or any(p not in {x['path_id'] for x in self.structure['derived_paths']} for p in ps):raise AgentError('unknown_structure_reference')
                    result={'edges':[self.profile.edge_record(self.structure['edges'][e]) if self.profile else self.structure['edges'][e] for e in es],'paths':[self.profile.path_record(p) if self.profile else p for p in self.structure['derived_paths'] if p['path_id'] in ps]}
            elif name=='get_term':
                tid=args['term_id'];result=self.terms.get(tid,{'term_id':tid,'status':'definition_not_acquired','note':'Original label/type remain available; do not invent a specific definition.'})
            elif name=='get_model_evidence':
                fid=args['reference_id'];result=self.structure['model_facts'].get(fid)
                if result is None:raise AgentError('unknown_model_fact')
                if self.profile:result=self.profile.fact_record(result)
            elif name=='search_literature':
                if any(e not in {e['evidence_id'] for e in self.bundle['evidence']} for e in args['evidence_ids']):raise AgentError('unknown_evidence')
                result=self.literature.search(**args)
            elif name=='fetch_publication':result=self.literature.fetch(**args)
            else:result=self.check_document(args,self.structure,self.summary,list(self.literature.cards.values()),self.literature.fetch_events,self.terms)
            event['status']='completed'
        except (AgentError,KeyError,ValueError) as e:result={'status':'failed','error':str(e)}
        p=self.out/'observations'/f'{len(self.actions):03d}.json';write_json(p,result)
        event.update(finished_at=now(),observation_path=str(p.relative_to(self.out)),observation_sha256=sha(p));self.actions.append(event);self.trace.add('tool_action',**event);return result


def loop(llm,host,budget,trace):
    initial=host.profile.reader_input(host.structure,host.terms,host.summary) if host.profile else reader_input(host.structure,host.terms)
    if host.revision:initial['revision_draft']=host.revision
    write_json(host.out/'initial_observation.json',initial)
    messages=[{'role':'system','content':host.profile.SYSTEM if host.profile else SYSTEM},{'role':'user','content':dumps(initial)}]
    revision=0;decisions=0;reviewed=False;repair=None
    while True:
        remaining=budget.config['max_llm_calls']-budget.counts['llm_calls']
        reserve=3*((llm.previous_prompt_tokens or 20000)+budget.config['max_output_tokens_per_call'])+30000
        force=repair is not None or decisions>=budget.config['max_tool_decisions'] or remaining<=3 or budget.config['max_tokens']-budget.counts['tokens']<reserve
        if force and repair is None:messages.append({'role':'user','content':'请用已有结构与知识完成finish，保留读回/修订预算；不要求补足论文或机制数量。'})
        action,assistant,tool_id=llm.call(messages,finish_only=force);messages.append(assistant);trace.add('llm_action',action=action)
        if action['action']=='finish':
            doc={k:v for k,v in action.items() if k!='action'};write_json(host.out/f'interpretation_draft_{revision}.json',doc)
            check=host.check_document(doc,host.structure,host.summary,list(host.literature.cards.values()),host.literature.fetch_events,host.terms)
            lit_errors,_=validate_publications(list(host.literature.cards.values()),host.out)
            check['errors']+=lit_errors;check['passed']=not check['errors']
            trace.add('interpretation_validation',revision=revision,result=check)
            if (check['passed'] and reviewed) or revision>=budget.config['max_revisions'] or remaining<=1:return doc,check,reviewed
            budget.take('revisions');revision+=1
            repair={'errors':check['errors'],'reader_review':{'task':'请读回整份自然段，再提交完整units/report。检查观察是否是真实图边，是否解释了术语与功能主题，联想是否有额外假设，是否把图外联系当事实，模型作用是否越过集合/路径范围。修复含糊或机械句子，不机械增加机制，不因无配对论文删掉有依据的联想。',
                'actual_structure_already_available':True,'scope':'This is actual LLM readback, not independent human/domain validation.'}}
            if host.profile:repair={'errors':check['errors'],'reader_review':{'task':host.profile.REVIEW,'scope':'explanation coherence and record references'}}
            write_json(host.out/f'review_input_{revision}.json',repair);reviewed=True
            messages.append({'role':'tool','tool_call_id':tool_id,'content':dumps(repair)});continue
        if force:raise AgentError('tool_after_final_budget_reservation')
        budget.take('tool_decisions');decisions+=1
        calls=action['calls'] if action['action']=='native_batch' else [{'action':action,'tool_call_id':tool_id}]
        for part in calls:
            a=part['action'];result=host.dispatch(a['tool_name'],a['arguments']);messages.append({'role':'tool','tool_call_id':part['tool_call_id'],'content':dumps(result)})


def execute(config,out,case_id,command,evidence_only=False,*,prepared=None):
    profile=configured_profile(config)
    out=Path(out);budget=Budget(config['budgets']);trace=Trace(out);adapter=Adapter(config['project_root'],out,evidence_root=config.get('evidence_root')) if prepared is None else None;ledger=Attempts(config['project_root'],config.get('task_id'),independent=prepared is not None)
    dependencies={}
    status={'schema_version':VERSION,'mode':'build_evidence' if evidence_only else 'live','started_at':now(),'blockers':[],'evidence_status':'unavailable',
        'llm_status':'not_run','report_status':'not_generated','end_to_end_real_case_passed':False,'new_neural_calls':0}
    attempt=release=bundle=summary=context=structure=lit=llm=doc=revision=None;terms={};receipt={};reviewed=False
    ev={'passed':False};sc={'passed':False};check={'passed':False,'errors':['not_generated']};md={'passed':False}
    try:
        check_limits(config)
        if prepared is None:
            if not evidence_only:release=verify(config,case_id)
            bundle,prov=adapter.build(case_id);targets=source_contracts(adapter,bundle);dependencies=adapter.dependencies
        else:
            bundle,prov,targets,release=prepared.copy_evidence(out)
            if case_id!=bundle['case_id']:raise AgentError('prepared_case_mismatch')
            dependencies={r['path']:r for r in bundle['dependencies']}
        bundle['dependencies']=list(dependencies.values());write_json(out/'evidence.json',bundle)
        ev=validate_evidence(bundle,out,prov)
        if not ev['passed']:raise AgentError('frozen_evidence_invalid')
        summary=summarize(bundle,prov);context=build_context(bundle,summary,targets,focus_rule=config.get('report_focus_rule'))
        structure=build_structure(bundle,prov,summary,context);sc=validate_structure(structure,bundle,prov)
        if not sc['passed'] or not summary['summary_checks']['passed']:raise AgentError('structure_or_arithmetic_invalid')
        write_json(out/'evidence_summary.json',summary);write_json(out/'prediction_context.json',context);write_json(out/'interpretation_structure.json',structure)
        terms,receipt=load_terms(config,out,structure) if prepared is None else prepared.copy_terms(out,structure)
        if config.get('hypothesis_refinement'):
            source=config.get('revision_sources',{}).get(case_id)
            if source:
                folder=within(config['project_root'],source['path']);hashes=read_json(folder/'artifact_hashes.json')
                for name in ['report.md','interpretation_document.json','interpretation_structure.json','run_manifest.json']:
                    if sha(folder/name)!=hashes.get(name):raise AgentError('revision_source_hash_changed:'+name)
                if sha(folder/'report.md')!=source['report_sha256'] or read_json(folder/'interpretation_structure.json')!=structure:raise AgentError('revision_case_or_structure_mismatch')
                revision={'revision_of':str(folder),'report_sha256':source['report_sha256'],
                    'role':'editorial draft to revise; expression reference only, never scientific evidence',
                    'text':(folder/'report.md').read_text()}
                write_json(out/'revision_of.json',revision)
        status['evidence_status']='partial' if bundle['gaps'] else 'available'
        if not evidence_only:
            llm=LLM(config['llm'],out,budget,trace,protocol=(profile.TOOLS,profile.FINISH) if profile else (TOOLS,FINISH))
            if not llm.configured():raise AgentError('llm_not_configured')
            attempt=ledger.start(case_id,out,release,config['budgets']);write_json(out/'attempt_registration.json',attempt)
            budget.take('http_requests',len(receipt['pre_generation_request_ids']))
            lit=RawLiterature(out,config['literature'],budget,trace,prov)
            host=Host(bundle,structure,summary,terms,lit,out,trace,profile,revision);status['llm_status']='running'
            doc,check,reviewed=loop(llm,host,budget,trace);status['llm_status']='completed'
    except Exception as e:
        message=str(e) if isinstance(e,(AgentError,ValueError)) else type(e).__name__;status['blockers'].append(message);trace.add('run_error',error=message)
        if status['llm_status']=='running':status['llm_status']='failed'
    finally:
        if doc:
            write_json(out/'interpretation_document.json',doc);write_json(out/'interpretation_units.json',doc['units'])
            if check['passed']:
                report,appendix=(profile.render if profile else render)(doc,structure,summary,terms,list(lit.cards.values()));(out/'report.md').write_text(report);(out/'technical_appendix.md').write_text(appendix)
                (out/'structure_diagram.md').write_text(diagram(doc,structure));status['report_status']='generated'
            else:status['report_status']='blocked_by_validation';status['blockers'].append('interpretation_validation_failed')
        status['finished_at']=now();status['LLM_readback_completed']=reviewed
        validation={'schema_version':VERSION,'evidence':ev,'structure':sc,'interpretation':check,'LLM_readback_completed':reviewed,
            **({'reader_goal':'findings_to_theory'} if profile else {
                'readability_validation':'actual paragraphs delivered for reader judgement; automatic checks and LLM readback are aids, not proof',
                'biological_mechanism_verified':False})}
        write_json(out/'validation.json',validation)
        manifest={'schema_version':VERSION,'run_id':out.name,'case_id':case_id,'config':config,'release':release,'command':command,
            'code_sha256':code_fingerprints(Path(config['project_root'])) if prepared is None else prepared.code_fingerprints(),'direct_asset_fingerprints':list((adapter.dependencies if adapter is not None else dependencies).values()),'counts':budget.counts,'budget':budget.config,
            'llm':llm.manifest() if llm else {'calls':0,'status':'not_run'},'new_runtime_literature_HTTP':len(lit.requests) if lit else 0,
            'knowledge_budget_charged':len(receipt.get('pre_generation_request_ids',[])),'knowledge_receipt':receipt,
            'scientific_calls':{'forward':0,'backward':0,'training':0},'forbidden_modules_loaded':[m for m in ['torch','torch_geometric','mymodel'] if m in sys.modules],
            'started_at':status['started_at'],'finished_at':status['finished_at'],
            'task_id':config.get('task_id'), 'revision_of':{k:v for k,v in revision.items() if k!='text'} if revision else None,
            'input_policy':'saved structure and verified definitions; explicitly separated editorial draft as revision object only' if revision else 'fresh case_id; raw saved structure and verified term definitions only; no prior report/claims/review conversation'}
        write_json(out/'run_manifest.json',manifest)
        if (out/'report.md').exists():
            # The old table requirement applies only to the technical appendix, not the reader report.
            md=markdown_check((out/'technical_appendix.md').read_text(),out)
            if (out/'report.preview.html').exists():(out/'report.preview.html').rename(out/'technical_appendix.preview.html')
            import markdown_it
            preview=markdown_it.MarkdownIt('commonmark').render((out/'report.md').read_text());(out/'report.preview.html').write_text('<meta charset="utf-8">'+preview)
            md['reader_preview_generated']=True
        status['end_to_end_real_case_passed']=bool(check['passed'] and sc['passed'] and ev['passed'] and reviewed and md['passed'] and llm and llm.capability_verified and llm.usage_complete and not status['blockers'])
        status['reader_semantics_status']=('explanation_readback_completed' if profile else 'LLM_readback_completed_independent_reader_judgement_pending') if reviewed else 'not_reviewed'
        validation.update(markdown=md,program_passed=status['end_to_end_real_case_passed']);write_json(out/'validation.json',validation);write_json(out/'execution_status.json',status)
        if attempt:write_json(out/'attempt_final.json',ledger.finish(attempt,budget.counts,llm.usage_complete,status['end_to_end_real_case_passed']))
        trace.add('run_finished',status=status);seal(out)
    return status


def replay(source,out,command):
    source,out=Path(source).resolve(),Path(out).resolve();manifest=read_json(source/'run_manifest.json')
    if manifest.get('schema_version')!=VERSION:return previous_replay(source,out,command)
    profile=configured_profile(manifest['config'])
    if out==source or out.is_relative_to(source):raise AgentError('independent_replay_output_required')
    hashes=read_json(source/'artifact_hashes.json')
    for n,h in hashes.items():
        if sha(source/n)!=h:raise AgentError('replay_hash_mismatch:'+n)
        p=out/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/n,p)
    b=read_json(out/'evidence.json');prov=read_json(out/'provenance.json');s=summarize(b,prov)
    c=build_context(b,s,read_json(out/'target_contract_review.json'),focus_rule=manifest['config'].get('report_focus_rule'))
    st=build_structure(b,prov,s,c);doc=read_json(out/'interpretation_document.json');terms=read_json(out/'knowledge/terms.json')
    cards=read_json(out/'literature/publications.json');fetch=read_json(out/'literature/fetch_events.json')
    check=(profile.validate_document if profile else validate_document)(doc,st,s,cards,fetch,terms)
    lit_errors,_=validate_publications(cards,out);check['errors']+=lit_errors;check['passed']=not check['errors']
    sc=validate_structure(st,b,prov);ev=validate_evidence(b,out,prov)
    original_status=read_json(out/'execution_status.json')
    published=(out/'report.md').exists()
    report,appendix=(profile.render if profile else render)(doc,st,s,terms,cards) if published else (None,None)
    finishes=[]
    for p in sorted((out/'llm').glob('response_*.json')):
        raw=read_json(p)
        for item in raw.get('output',[]):
            if item.get('type')=='function_call' and item.get('name')=='finish':finishes.append(json.loads(item['arguments']))
        for choice in raw.get('choices',[]):
            for call in choice['message'].get('tool_calls',[]):
                if call['function']['name']=='finish':finishes.append(json.loads(call['function']['arguments']))
    checks={'same_summary':s==read_json(out/'evidence_summary.json'),'same_structure':st==read_json(out/'interpretation_structure.json'),
        'same_document_as_actual_LLM':bool(finishes and finishes[-1]==doc),
        'same_report':report==(out/'report.md').read_text() if published else not (source/'report.md').exists(),
        'same_appendix':appendix==(out/'technical_appendix.md').read_text() if published else not (out/'technical_appendix.md').exists(),
        'same_diagram':diagram(doc,st)==(out/'structure_diagram.md').read_text() if published else not (out/'structure_diagram.md').exists(),
        'structure_valid':sc['passed'],'evidence_valid':ev['passed'],
        'same_document_validation':check==read_json(out/'validation.json')['interpretation'],
        'publication_state_consistent':bool(check['passed'])==published}
    result={'schema_version':VERSION,'replay_passed':all(checks.values()),'checks':checks,
        'original_report_accepted':bool(original_status['end_to_end_real_case_passed']),
        'restored_validation_errors':check['errors'],'new_http_requests':0,'new_llm_calls':0,'new_tokens':0}
    write_json(out/'original_run_manifest.json',manifest);write_json(out/'original_execution_status.json',read_json(out/'execution_status.json'))
    write_json(out/'run_manifest.json',{'schema_version':VERSION,'mode':'offline_replay','source_run':str(source),'command':command,'new_http_requests':0,'new_llm_calls':0,'new_tokens':0})
    write_json(out/'execution_status.json',{'mode':'offline_replay','replay_passed':result['replay_passed']});write_json(out/'replay_validation.json',result);seal(out);return result
