"""Immutable pre-generation release binding and per-case cumulative attempt limits."""
import fcntl
import os
import shutil
from pathlib import Path
from .common import AgentError, now, read_json, sha, write_json, within
from .contracts_v3 import FINISH, SYSTEM, TOOLS
from .prediction_context import VERSION

TASK_ROOT='artifacts/cskgsl_agent_prediction_explanation_v1'
LIMITS={'attempts_per_case':2,'llm_calls_per_attempt':8,'revisions_per_attempt':2,'tokens_per_attempt':350000,
        'llm_calls_per_case':16,'tokens_per_case':700000}

def check_limits(config):
    b=config['budgets']
    if b['max_llm_calls']>8 or b['max_revisions']>2 or b['max_tokens']>350000:raise AgentError('task_budget_may_not_be_raised')
    if config.get('revise_report_from'):raise AgentError('old_report_input_forbidden_in_prediction_workflow')
    if config['llm']['mode']!='native_tools':raise AgentError('prediction_workflow_requires_native_tools')


def freeze(config,selection_path,release):
    check_limits(config);root=Path(config['project_root']);out=within(root,release)
    out.mkdir(parents=True,exist_ok=False)
    sources=sorted((root/'src/cskgsl_explain_agent').glob('*.py'))+sorted((root/'src/cskgsl_explain_agent/schemas').glob('*.json'))
    sources+=[root/'configs/cskgsl_explain_agent.example.yaml',root/'src/cskgsl_explain_agent/README.md']
    sources+=[root/'tests/test_prediction_explanation_v1.py']
    helper=root/TASK_ROOT/'development/cpu_revalidate.py'
    if helper.exists():sources.append(helper)
    sources+=sorted((root/'tests').glob('test_*explain*.py'))+sorted((root/'tests').glob('test_*claim*.py'))
    records=[]
    for p in sorted(set(sources)):
        name=str(p.relative_to(root));dest=out/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
        records.append({'path':name,'sha256':sha(p),'snapshot':str(dest.relative_to(out))})
    selection=read_json(selection_path);shutil.copyfile(selection_path,out/'case_selection.json')
    write_json(out/'config.json',config);write_json(out/'schemas.json',{'tools':TOOLS,'finish':FINISH})
    (out/'system_prompt.txt').write_text(SYSTEM)
    write_json(out/'budgets.json',{'task_limits':LIMITS,'run_budgets':config['budgets']})
    manifest={'version':VERSION,'frozen_at':now(),'source_files':records,
        'frozen_files':{n:sha(out/n) for n in ['case_selection.json','config.json','schemas.json','system_prompt.txt','budgets.json']},
        'selected_case_ids':[selection['primary_case_id'],selection['high_selected']['case_id']]}
    write_json(out/'release_manifest.json',manifest);return manifest


def verify_release(config,case_id):
    check_limits(config);root=Path(config['project_root']);release=within(root,config['release_directory'])
    m=read_json(release/'release_manifest.json')
    if case_id not in m['selected_case_ids']:raise AgentError('case_not_in_preselected_manifest')
    if config!=read_json(release/'config.json'):raise AgentError('runtime_config_not_frozen')
    for name,digest in m['frozen_files'].items():
        if sha(release/name)!=digest:raise AgentError('release_frozen_file_changed:'+name)
    for rec in m['source_files']:
        if sha(root/rec['path'])!=rec['sha256'] or sha(release/rec['snapshot'])!=rec['sha256']:raise AgentError('release_source_changed:'+rec['path'])
    return {'path':str(release),'manifest_sha256':sha(release/'release_manifest.json'),'frozen_at':m['frozen_at']}


class Attempts:
    def __init__(self,root):
        self.folder=Path(root)/TASK_ROOT;self.folder.mkdir(parents=True,exist_ok=True)
        self.path=self.folder/'case_attempt_ledger.json';self.lock=self.folder/'case_attempt_ledger.lock'
    def transaction(self,fn):
        with self.lock.open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            data=read_json(self.path) if self.path.exists() else {'version':VERSION,'limits':LIMITS,'attempts':[]}
            result=fn(data)
            tmp=self.path.with_suffix('.tmp');write_json(tmp,data)
            with tmp.open('r') as r:os.fsync(r.fileno())
            os.replace(tmp,self.path)
            return result
    def start(self,case_id,out,release,budgets):
        def op(data):
            previous=[a for a in data['attempts'] if a['case_id']==case_id]
            if any(a['state']=='running' for a in previous):raise AgentError('prior_case_attempt_unresolved_no_budget_reset')
            if any(a.get('success') for a in previous):raise AgentError('case_already_succeeded_do_not_repeat')
            if len(previous)>=2:raise AgentError('case_attempt_limit_reached')
            if sum(a['charged_llm_calls'] for a in previous)+budgets['max_llm_calls']>16 or sum(a['charged_tokens'] for a in previous)+budgets['max_tokens']>700000:raise AgentError('case_cumulative_budget_reached')
            item={'case_id':case_id,'run_id':Path(out).name,'out':str(out),'attempt':len(previous)+1,'release':release,
                'started_at':now(),'state':'running','reserved_llm_calls':budgets['max_llm_calls'],'reserved_tokens':budgets['max_tokens']}
            data['attempts'].append(item);return item
        return self.transaction(op)
    def finish(self,attempt,counts,usage_complete,success):
        def op(data):
            a=next(a for a in data['attempts'] if a['run_id']==attempt['run_id'] and a['case_id']==attempt['case_id'])
            a.update(state='finished',finished_at=now(),counts=counts,usage_complete=usage_complete,success=success,
                charged_llm_calls=counts['llm_calls'],charged_tokens=counts['tokens'] if usage_complete else a['reserved_tokens'])
            return a
        return self.transaction(op)
