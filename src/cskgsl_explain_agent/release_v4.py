"""New user-authorized goal: isolated ledger, one complete execution per fixed case."""
import shutil
from pathlib import Path
from .common import AgentError,read_json,write_json,now,sha,within
from .release_v3 import Attempts as PreviousAttempts, verify_release
from .interpretation_context import VERSION
from .contracts_v4 import SYSTEM,FINISH,TOOLS
from .reader_theory import configured_profile
TASK_ROOT='artifacts/cskgsl_agent_human_readable_interpretation_v1'
REFINEMENT_TASK='CSKGSL_AGENT_HYPOTHESIS_REFINEMENT_v1'
REFINEMENT_ROOT='artifacts/cskgsl_agent_hypothesis_refinement_v1'
CLINICAL_TASK='CSKGSL_CLINICAL_SEVEN_AGENT_v1'
CLINICAL_ROOT='artifacts/cskgsl_clinical_seven_agent_v1'
LIMITS={'attempts_per_case':1,'total_attempts':2,'llm_calls_per_attempt':8,'tokens_per_attempt':350000,'total_llm_calls':16,'total_tokens':700000,'revisions_per_attempt':2,'knowledge_literature_HTTP_per_case':6}
CLINICAL_LIMITS={**LIMITS,'total_attempts':7,'total_llm_calls':56,'total_tokens':2450000,'knowledge_literature_HTTP_per_case':16}

def task_limits(task_id):
    return CLINICAL_LIMITS if task_id==CLINICAL_TASK else LIMITS

def check_limits(config):
    b=config['budgets']
    limit=task_limits(config.get('task_id'))
    if b['max_llm_calls']>8 or b['max_tokens']>350000 or b['max_revisions']>2 or b['max_http_requests']>limit['knowledge_literature_HTTP_per_case']:raise AgentError('human_interpretation_task_budget_may_not_be_raised')
    if config.get('revise_report_from') or config.get('reuse_literature_from'):raise AgentError('legacy_generation_inputs_forbidden; use only declared raw knowledge')
    if config['llm']['mode']!='native_tools':raise AgentError('native_tools_required')
    if config.get('task_id') not in [None,REFINEMENT_TASK,CLINICAL_TASK]:raise AgentError('unknown_interpretation_task')
    if config.get('hypothesis_refinement') and config.get('task_id') not in [REFINEMENT_TASK,CLINICAL_TASK]:raise AgentError('refinement_requires_explicit_new_task')
    if config.get('task_id')==REFINEMENT_TASK and config['output_root']!=REFINEMENT_ROOT:raise AgentError('refinement_output_root_mismatch')
    if config.get('task_id')==CLINICAL_TASK:
        if config['output_root']!=CLINICAL_ROOT or config.get('evidence_root')!=CLINICAL_ROOT+'/science':raise AgentError('clinical_evidence_or_output_root_mismatch')
    elif config.get('evidence_root'):raise AgentError('custom_evidence_requires_clinical_task')

def freeze(config,selection_path,release):
    check_limits(config);profile=configured_profile(config);root=Path(config['project_root']);out=within(root,release);out.mkdir(parents=True,exist_ok=False)
    sources=[*sorted((root/'src/cskgsl_explain_agent').glob('*.py')),*sorted((root/'src/cskgsl_explain_agent/schemas').glob('*.json')),
        root/'configs/cskgsl_explain_agent.example.yaml',root/'src/cskgsl_explain_agent/README.md',
        *sorted((root/'tests').glob('test_*explain*.py')),root/'tests/test_prediction_explanation_v1.py',root/'tests/test_evidence_to_claim_v1.py',root/'tests/test_human_readable_interpretation_v1.py',root/'tests/test_reader_explanation_profile.py',
        *sorted((root/TASK_ROOT/'knowledge').glob('*.json'))]
    records=[]
    sources += [within(root,p) for p in config.get('additional_frozen_inputs',[])]
    for revision in config.get('revision_sources',{}).values():
        folder=within(root,revision['path'])
        sources += [folder/name for name in ['report.md','interpretation_document.json','interpretation_structure.json','run_manifest.json','artifact_hashes.json']]
    for p in sorted(set(sources)):
        name=str(p.relative_to(root));dest=out/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
        records.append({'path':name,'sha256':sha(p),'snapshot':str(dest.relative_to(out))})
    selection=read_json(selection_path);shutil.copyfile(selection_path,out/'case_selection.json')
    write_json(out/'config.json',config);write_json(out/'schemas.json',{'tools':profile.TOOLS if profile else TOOLS,'finish':profile.FINISH if profile else FINISH});(out/'system_prompt.txt').write_text(profile.SYSTEM if profile else SYSTEM)
    write_json(out/'budgets.json',{'task_limits':task_limits(config.get('task_id')),'run_budgets':config['budgets']})
    m={'version':VERSION,'frozen_at':now(),'source_files':records,'frozen_files':{n:sha(out/n) for n in ['config.json','schemas.json','system_prompt.txt','budgets.json','case_selection.json']},'selected_case_ids':selection['case_ids']}
    write_json(out/'release_manifest.json',m);return m

def verify(config,case_id):
    check_limits(config)
    # Same immutable-source verifier; only the old budget gate is inapplicable to this new goal.
    from . import release_v3
    root=Path(config['project_root']);p=within(root,config['release_directory']);m=read_json(p/'release_manifest.json')
    if case_id not in m['selected_case_ids'] or config!=read_json(p/'config.json'):raise AgentError('case_or_config_not_frozen')
    for n,h in m['frozen_files'].items():
        if sha(p/n)!=h:raise AgentError('frozen_file_changed:'+n)
    for r in m['source_files']:
        if sha(root/r['path'])!=r['sha256'] or sha(p/r['snapshot'])!=r['sha256']:raise AgentError('frozen_source_changed:'+r['path'])
    return {'path':str(p),'manifest_sha256':sha(p/'release_manifest.json'),'frozen_at':m['frozen_at']}

class Attempts(PreviousAttempts):
    def __init__(self,root,task_id=None,*,independent=False):
        if task_id not in [None,REFINEMENT_TASK,CLINICAL_TASK]:raise AgentError('unknown_interpretation_task')
        self.task_id=task_id
        self.limits=task_limits(task_id)
        self.folder=Path(root)/(CLINICAL_ROOT if task_id==CLINICAL_TASK else REFINEMENT_ROOT if task_id==REFINEMENT_TASK else TASK_ROOT);self.folder.mkdir(parents=True,exist_ok=True);self.path=self.folder/'case_attempt_ledger.json';self.lock=self.folder/'case_attempt_ledger.lock'
        self.previous=None if independent else Path(root)/(REFINEMENT_ROOT+'/case_attempt_ledger.json' if task_id==CLINICAL_TASK else TASK_ROOT+'/case_attempt_ledger.json' if task_id==REFINEMENT_TASK else 'artifacts/cskgsl_agent_prediction_explanation_v1/case_attempt_ledger.json')
    def start(self,case_id,out,release,budgets):
        def op(data):
            source = {'policy': 'independent public workspace'} if self.previous is None else {'path':str(self.previous.parent),'ledger_sha256_before':sha(self.previous),'policy':'new user-authorized goal; historical attempts unchanged'}
            data.update(version=VERSION,limits=self.limits,historical_task=source)
            if self.task_id:data['task_id']=self.task_id
            previous=data['attempts']
            if any(a['case_id']==case_id for a in previous):raise AgentError('one_real_execution_per_case_limit_reached')
            if len(previous)>=self.limits['total_attempts']:raise AgentError('seven_execution_total_limit_reached' if self.task_id==CLINICAL_TASK else 'two_execution_total_limit_reached')
            calls=sum(a.get('charged_llm_calls',a['reserved_llm_calls']) for a in previous)
            tokens=sum(a.get('charged_tokens',a['reserved_tokens']) for a in previous)
            if calls+budgets['max_llm_calls']>self.limits['total_llm_calls'] or tokens+budgets['max_tokens']>self.limits['total_tokens']:raise AgentError('task_cumulative_budget_reached')
            a={'case_id':case_id,'run_id':Path(out).name,'out':str(out),'attempt':1,'release':release,'started_at':now(),'state':'running',
               'reserved_llm_calls':budgets['max_llm_calls'],'reserved_tokens':budgets['max_tokens']}
            previous.append(a);return a
        return self.transaction(op)
