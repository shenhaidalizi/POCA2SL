"""Evidence-to-claim orchestration on the existing adapter, LLM and bounded tool loop."""
from __future__ import annotations

import copy
import importlib.metadata
import json
import shutil
import sys
from pathlib import Path

from .adapter import Adapter
from .agent import code_fingerprints, seal, replay as legacy_replay
from .claims_v2 import assessment_records, decision_events, normalize_references, reconcile, render, semantic_review_materials, validate_document
from .literature_v2 import table_column_view
from .common import AgentError, Budget, Trace, dumps, now, read_json, sha, text_sha, within, write_json
from .contracts import validate_schema
from .contracts_v2 import FINISH, SYSTEM, TOOLS
from .evidence_v2 import VERSION, make_summary, packet
from .literature_v2 import LiteratureV2
from .llm import LLM
from .validation import validate_evidence


def append_events(path,events):
    with Path(path).open("a",encoding="utf-8") as f:
        for event in events:
            f.write(dumps(event)+"\n")


class Host:
    def __init__(self,bundle,provenance,summary,literature,out,trace):
        self.bundle,self.provenance,self.summary,self.literature=bundle,provenance,summary,literature
        self.out,self.trace=Path(out),trace
        self.actions=[]
        (self.out/"observations").mkdir(exist_ok=True)

    def dispatch(self,name,args):
        event={"action_id":len(self.actions),"actor":"llm","tool_name":name,"arguments":args,"started_at":now(),"status":"failed"}
        try:
            if name not in TOOLS:
                raise AgentError("tool_not_allowlisted")
            validate_schema(args,TOOLS[name])
            if name=="load_case":
                result={"case_id":self.summary["case_id"],"case":self.summary["case"],
                        "initial_evidence_already_provided":True,"note":"Use initial_evidence or request a specific evidence topic; do not duplicate initial context."}
            elif name=="get_evidence":
                result=packet(self.summary,**args)
            elif name=="get_source_provenance":
                gid=args["binding_group_id"]
                groups=[g for g in self.provenance["binding_groups"] if g["binding_group_id"]==gid]
                if not groups:raise AgentError("unknown_binding_group")
                rows=[m for m in self.provenance["messages"] if m["binding_group_id"]==gid]
                result={"binding_groups":groups,"messages":rows,"canonical_edges":{str(m["canonical_edge_row_id"]):self.provenance["canonical_edges"][str(m["canonical_edge_row_id"])] for m in rows},
                        "breaks":self.provenance["breaks"],"source_role":"original_kg_source"}
            elif name=="search_literature":
                ids={x["evidence_id"] for x in self.bundle["evidence"]}
                if any(x not in ids for x in args["evidence_ids"]):raise AgentError("search_unknown_model_evidence")
                result=self.literature.search(**args)
            elif name=="fetch_publication":
                result=self.literature.fetch(**args)
            else:
                candidate,normalizations=normalize_references(args,self.summary,list(self.literature.cards.values()))
                result=validate_document(candidate,self.summary,self.bundle,list(self.literature.cards.values()),self.out)
                result["reference_normalizations"]=normalizations
                append_events(self.out/"claim_decisions.jsonl",normalizations+decision_events({},candidate,result,"tool_draft"))
            event["status"]="completed"
        except (AgentError,ValueError,KeyError) as e:
            result={"status":"failed","error":str(e),"tool_name":name}
        path=self.out/"observations"/f"{len(self.actions):03d}.json"
        write_json(path,result)
        event.update(observation_path=str(path.relative_to(self.out)),observation_sha256=sha(path),finished_at=now())
        self.actions.append(event);self.trace.add("tool_action_observation",**event)
        return result


def loop(llm,host,budget,trace,hints,seed=None):
    overview=packet(host.summary,"overview")
    write_json(host.out/"initial_observation.json",overview)
    previous={}; revision=0; decisions=0; repair=None
    initial={"initial_evidence":overview,"user_supplied_retrieval_hints":hints,
             "instruction":"先完成三类实际文献检索；已有初始模型摘要无需重复获取，必要时读取具体记录。"}
    initial["verified_cached_publications"]=[{"publication_id":c["publication_id"],"title":c["title"],"access_level":c["access_level"],"cache_lineage":c.get("cache_lineage")} for c in host.literature.cards.values()]
    initial["cache_instruction"]="可fetch这些已核验论文缓存；仍须由你发起实际新查询，完成三类检索目的。缓存不冒充新请求。"
    if seed:
        initial["prior_actual_LLM_draft"]=seed
        initial["revision_instruction"]="这是之前真实LLM生成的草稿，不是人工答案。请先完成三类新查询，按诊断修订主张及综合正文，保留有效内容。已有片段已核验缓存，可直接引用seed的片段，但须保留assessment。无需重复读取初始摘要。"
    system=SYSTEM
    if llm.mode=="json_actions":
        system+="\n严格JSON action协议，不加Markdown。tool_call={action,tool_name,arguments}；finish={action,...finish内容}。Tools="+dumps(TOOLS)+" Finish="+dumps(FINISH)
    messages=[{"role":"system","content":system},{"role":"user","content":dumps(initial)}]
    while True:
        reserve_per_final=(llm.previous_prompt_tokens or 0)+budget.config["max_output_tokens_per_call"]
        reserve_final_rounds=1+max(0,budget.config["max_revisions"]-revision)
        # The first review appends the assistant's structured report and exact citation material.
        # Reserve their byte-based preflight cost before spending another tool round.
        review_append_reserve=(4*budget.config["max_output_tokens_per_call"]+30000) if revision==0 else 0
        protect_final_budget=budget.config["max_tokens"]-budget.counts["tokens"] < reserve_per_final*reserve_final_rounds+review_append_reserve
        force=decisions>=budget.config["max_tool_decisions"] or repair is not None or protect_final_budget
        # Append each bounded observation once, preserving an exact prefix for measured-token reservation/cache.
        # Full evidence, full XML and per-reference operand arrays never enter the conversation.
        if force and repair is None:
            messages.append({"role":"user","content":"取证预算结束，调用finish提交已有证据支持的报告；明确未解决的范围。"})
        action,assistant,tool_id=llm.call(messages,finish_only=force)
        trace.add("llm_action",action=action)
        messages.append(assistant)
        if action["action"]=="finish":
            submitted={k:v for k,v in action.items() if k!="action"}
            write_json(host.out/f"claims_draft_{revision}.json",submitted)
            document,normalizations=normalize_references(submitted,host.summary,list(host.literature.cards.values()))
            append_events(host.out/"claim_decisions.jsonl",normalizations)
            document["claims"],events=reconcile(previous,document["claims"],document["withdrawals"])
            append_events(host.out/"claim_decisions.jsonl",events)
            check=validate_document(document,host.summary,host.bundle,list(host.literature.cards.values()),host.out)
            categories={q.get("category") for q in host.literature.queries}
            if categories!={"direct_pair","single_gene_background","model_relation"}:
                check["coverage_gaps"]=["search_purpose_not_attempted:"+x for x in sorted({"direct_pair","single_gene_background","model_relation"}-categories)]
            else:check["coverage_gaps"]=[]
            append_events(host.out/"claim_decisions.jsonl",decision_events(previous,document,check,revision))
            trace.add("claims_validation",revision=revision,result=check)
            check["semantic_synthesis_review"]="LLM_second_submission_with_exact_passages; human_pending" if revision else "not_yet_performed"
            if (check["passed"] and revision>0) or revision>=budget.config["max_revisions"]:
                return document,check
            previous={c["claim_id"]:c for c in document["claims"] if c["claim_id"] in check["accepted_claim_ids"]}
            budget.take("revisions");revision+=1
            repair={"errors":check["errors"],"rejected_claims":check["rejected_claims"],"instruction":"修订这些项，重新提交完整report/claims/assessments。已通过主张默认保留，撤回需理由。"}
            if revision==1:
                repair["citation_and_synthesis_review"]=semantic_review_materials(document,list(host.literature.cards.values()),host.literature.queries)
                repair["instruction"]+="即使程序检查已通过，也须使用所附实际片段完成一次明确的引用语义与综合读回，修正不被片段支持的主体/读出/表格角色/检索数量。"
                write_json(host.out/"semantic_review_input.json",repair["citation_and_synthesis_review"])
            if tool_id:messages.append({"role":"tool","tool_call_id":tool_id,"content":dumps(repair)})
            else:messages.append({"role":"user","content":dumps(repair)})
            continue
        if force:raise AgentError("tool_requested_after_budget_or_during_final_revision")
        budget.take("tool_decisions");decisions+=1
        calls=action["calls"] if action["action"]=="native_batch" else [{"action":action,"tool_call_id":tool_id}]
        for part in calls:
            a=part["action"];result=host.dispatch(a["tool_name"],a["arguments"])
            if llm.mode=="native_tools":
                messages.append({"role":"tool","tool_call_id":part["tool_call_id"],"content":dumps(result)})
            else:messages.append({"role":"user","content":"工具观察："+dumps(result)})
        missing={"direct_pair","single_gene_background","model_relation"}-{q.get("category") for q in host.literature.queries}
        messages.append({"role":"user","content":dumps({"remaining_tool_decisions":budget.config["max_tool_decisions"]-decisions,
                                                           "missing_search_purposes":sorted(missing),"note":"缺少类别时优先补查；无原来源映射时使用supplementary_literature。"})})


def markdown_check(report,root):
    """Actual CommonMark rendering when an installed parser is available; verify local links."""
    import re
    errors=[]
    for target in re.findall(r"\]\(([^)]+)\)",report):
        if target.startswith(("https://","http://","#")):continue
        if not within(root,target.split("#")[0]).is_file():errors.append("broken_local_link:"+target)
    html=None;engine="unavailable"
    try:
        import markdown_it
        html=markdown_it.MarkdownIt("commonmark").enable("table").render(report);engine="markdown_it_commonmark"
    except ImportError:
        try:
            import mistune
            html=mistune.create_markdown(plugins=["table"])(report);engine="mistune"
        except ImportError:pass
    if html is not None:
        (Path(root)/"report.preview.html").write_text('<meta charset="utf-8">\n'+html)
        if "<table>" not in html or "{{q:" in html or "{{cmp:" in html:errors.append("rendered_table_or_placeholder_error")
        for anchor in re.findall(r"\]\(#([^)]+)\)",report):
            if 'id="'+anchor+'"' not in html:errors.append("broken_rendered_anchor:"+anchor)
    return {"passed":not errors and html is not None,"errors":errors,"renderer":engine,"html_generated":html is not None}


def execute(config,out,case_id,command,evidence_only=False):
    out=Path(out);budget=Budget(config["budgets"]);trace=Trace(out)
    status={"schema_version":VERSION,"implementation_status":"complete","evidence_status":"unavailable","retrieval_status":"not_run",
            "llm_status":"not_run","report_status":"not_generated","mode":"live","end_to_end_real_case_passed":False,
            "started_at":now(),"blockers":[],"new_neural_forward_backward":0}
    if evidence_only:status["mode"]="build_evidence"
    adapter=Adapter(config["project_root"],out);bundle=summary=lit=llm=host=document=None;provenance={}
    check={"passed":False,"errors":["document_not_generated"],"accepted_claim_ids":[]}
    ev={"passed":False,"errors":["evidence_not_built"]};md={"passed":False,"errors":["not_rendered"]}
    (out/"claim_decisions.jsonl").touch()
    try:
        trace.add("run_started",schema_version=VERSION,case_id=case_id,command=command)
        bundle,provenance=adapter.build(case_id)
        ev=validate_evidence(bundle,out,provenance)
        if not ev["passed"]:raise AgentError("frozen_evidence_validation_failed:"+dumps(ev["errors"]))
        summary=make_summary(bundle,provenance);write_json(out/"evidence_summary.json",summary)
        if not summary["summary_checks"]["passed"]:raise AgentError("derived_summary_validation_failed")
        status["evidence_status"]="partial" if bundle["gaps"] or ev["scientific_quality_failures"] else "available"
        if not evidence_only:
            lit=LiteratureV2(out,config["literature"],budget,trace,provenance)
            if config.get("reuse_literature_from"):
                parent=within(config["project_root"],config["reuse_literature_from"])
                if not any(parent.is_relative_to(Path(config["project_root"])/x) for x in ["artifacts/cskgsl_agent_evidence_to_claim_v1","artifacts/cskgsl_explanation_agent_mvp_v1"]):
                    raise AgentError("parent_cache_outside_agent_artifacts")
                if read_json(parent/"evidence.json")["identity"]!=bundle["identity"]:raise AgentError("parent_cache_case_identity_mismatch")
                lit.import_cache(parent)
            host=Host(bundle,provenance,summary,lit,out,trace)
            seed=None
            if config.get("revise_report_from"):
                parent=within(config["project_root"],config["revise_report_from"])
                inventory=read_json(parent/"artifact_hashes.json")
                for name in ["report_document.json","evidence.json"]:
                    if sha(parent/name)!=inventory[name]:raise AgentError("seed_report_hash_mismatch")
                if read_json(parent/"evidence.json")["identity"]!=bundle["identity"]:raise AgentError("seed_report_identity_mismatch")
                old=read_json(parent/"report_document.json")
                seed={"source_run":str(parent),"source_sha256":inventory["report_document.json"],"document":old,
                      "current_validation":validate_document(old,summary,bundle,list(lit.cards.values()),out)}
                used={a["passage_id"] for a in old["assessments"]}
                seed["table_column_review"]={p["passage_id"]:table_column_view(p) for c in lit.cards.values() for p in c["passages"]
                                             if p["passage_id"] in used and p.get("content_kind")=="table_row"}
                write_json(out/"seed_report.json",seed)
            llm=LLM(config["llm"],out,budget,trace,protocol=(TOOLS,FINISH))
            if not llm.configured():
                status["llm_status"]="not_configured"
                raise AgentError("llm_not_configured: use authorized provider environment; no alternate credentials searched")
            status["llm_status"]="running"
            document,check=loop(llm,host,budget,trace,config.get("retrieval_hints",{}).get(case_id,[]),seed)
            status["llm_status"]="completed"
    except Exception as e:
        error=str(e) if isinstance(e,(AgentError,ValueError)) else type(e).__name__
        status["blockers"].append(error);trace.add("run_error",error=error)
        if status["llm_status"]=="running":status["llm_status"]="failed"
    finally:
        cards=list(lit.cards.values()) if lit else []
        queries=lit.queries if lit else []
        status["retrieval_status"]=lit.status() if lit else "not_run"
        if document:
            write_json(out/"claims.json",{"schema_version":VERSION,"claims":document["claims"],"authorship":"actual_LLM_with_explicit_preservation"})
            write_json(out/"report_document.json",document)
            write_json(out/"literature_assessments.json",assessment_records(document["assessments"],cards))
            if check["passed"]:
                report=render(summary,document,cards,queries,status)
                (out/"report.md").write_text(report,encoding="utf-8")
                # Links to validation/manifest are checked after those artifacts exist below.
                status["report_status"]="generated"
            else:
                status["report_status"]="blocked_by_validation"
                status["blockers"].append("document_validation_failed")
        status["finished_at"]=now()
        validation={"schema_version":VERSION,"evidence":ev,"summary":summary["summary_checks"] if summary else {},"claims_and_report":check,
            "explanation_coverage":{"status":"complete" if check.get("passed") and not check.get("coverage_gaps") else "partial",
                                    "gaps":check.get("coverage_gaps",[])},
            "semantic_review_status":"LLM_passage_review_recorded; independent_domain_review_pending",
            "biological_mechanism_verified":False}
        write_json(out/"validation.json",validation)
        manifest={"schema_version":VERSION,"run_id":out.name,"case_id":case_id,"config":config,"command":command,"python":sys.executable,
            "code_sha256":code_fingerprints(Path(config["project_root"])),"direct_asset_fingerprints":list(adapter.dependencies.values()),
            "counts":budget.counts,"budget":budget.config,"llm":llm.manifest() if llm else {"status":"not_run","calls":0},
            "scientific_calls":{"forward":0,"backward":0,"training":0},"forbidden_modules_loaded":[m for m in ["torch","torch_geometric","mymodel"] if m in sys.modules],
            "started_at":status["started_at"],"finished_at":status["finished_at"],"cache_hits":sum(bool(e["cache_hit"]) for e in lit.fetch_events) if lit else 0}
        write_json(out/"run_manifest.json",manifest)
        if (out/"report.md").exists():md=markdown_check((out/"report.md").read_text(),out)
        actual_search=bool(host and any(a["tool_name"]=="search_literature" and a["status"]=="completed" for a in host.actions))
        status["end_to_end_real_case_passed"]=bool(ev["passed"] and check["passed"] and md["passed"] and
            actual_search and status["llm_status"]=="completed" and llm.capability_verified and llm.usage_complete and not status["blockers"] and not check.get("coverage_gaps"))
        validation.update(markdown=md,passed=status["end_to_end_real_case_passed"])
        write_json(out/"validation.json",validation);write_json(out/"execution_status.json",status)
        trace.add("run_finished",status=status)
        seal(out)
    return status


def replay(source,out,command):
    source,out=Path(source).resolve(),Path(out).resolve()
    manifest=read_json(source/"run_manifest.json")
    if manifest.get("schema_version")!=VERSION:
        return legacy_replay(source,out,command)
    if out==source or out.is_relative_to(source):raise AgentError("replay_output_must_be_independent")
    hashes=read_json(source/"artifact_hashes.json")
    for name,digest in hashes.items():
        if sha(within(source,name))!=digest:raise AgentError("replay_cache_hash_mismatch:"+name)
    for name in hashes:
        target=within(out,name);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(within(source,name),target)
    bundle,provenance=read_json(out/"evidence.json"),read_json(out/"provenance.json")
    summary=make_summary(bundle,provenance)
    same_summary=summary==read_json(out/"evidence_summary.json")
    cards=read_json(out/"literature/publications.json");document=read_json(out/"report_document.json")
    ev=validate_evidence(bundle,out,provenance);check=validate_document(document,summary,bundle,cards,out)
    old_status=read_json(out/"execution_status.json")
    report=render(summary,document,cards,read_json(out/"literature/queries.json"),old_status)
    same_report=report==(out/"report.md").read_text()
    submissions=[]
    for path in sorted((out/"llm").glob("response_*.json")):
        for choice in read_json(path).get("choices",[]):
            msg=choice.get("message",{})
            for call in msg.get("tool_calls",[]):
                if call["function"]["name"]=="finish":submissions.append(json.loads(call["function"]["arguments"]))
            if msg.get("content"):
                try:
                    a=json.loads(msg["content"])
                    if a.get("action")=="finish":submissions.append({k:v for k,v in a.items() if k!="action"})
                except ValueError:pass
    normalized_submissions=[normalize_references(s,summary,cards)[0] for s in submissions]
    authorship=bool(submissions and document["report"]==submissions[-1]["report"] and document["assessments"]==submissions[-1]["assessments"] and
        all(any(c in s["claims"] for s in normalized_submissions) for c in document["claims"]))
    same_assessments=assessment_records(document["assessments"],cards)==read_json(out/"literature_assessments.json")
    result={"schema_version":VERSION,"replay_passed":ev["passed"] and check["passed"] and same_summary and same_report and authorship and same_assessments,
        "same_frozen_evidence":sha(out/"evidence.json")==hashes["evidence.json"],"same_derived_summary":same_summary,
        "same_claims":sha(out/"claims.json")==hashes["claims.json"],"same_assessments":same_assessments,"same_report":same_report,
        "actual_LLM_authorship_verified":authorship,"same_literature":all(sha(within(out,n))==h for n,h in hashes.items() if n.startswith("literature/")),
        "new_http_requests":0,"new_llm_calls":0,"new_tokens":0,"evidence_validation":ev,"document_validation":check}
    write_json(out/"replay_validation.json",result);write_json(out/"original_execution_status.json",old_status);write_json(out/"original_run_manifest.json",manifest)
    write_json(out/"execution_status.json",{"schema_version":VERSION,"mode":"offline_replay","end_to_end_real_case_passed":False,"replay_passed":result["replay_passed"],"original_live_passed":old_status["end_to_end_real_case_passed"]})
    write_json(out/"run_manifest.json",{"schema_version":VERSION,"mode":"offline_replay","run_id":out.name,"source_run":str(source),"command":command,
        "new_http_requests":0,"new_llm_calls":0,"new_tokens":0,"code_sha256":code_fingerprints(Path(__file__).resolve().parents[2])})
    seal(out)
    return result
