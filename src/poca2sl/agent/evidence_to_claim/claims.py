"""Versioned claims, typed number checks, assessment provenance and report synthesis."""
from __future__ import annotations

import copy
import re

from ..common import AgentError, dumps, now, text_sha
from ..contracts import validate_schema
from .contracts import FINISH, SECTIONS
from ..literature.full_text import table_column_view, validate_publications

TOKEN = re.compile(r"\{\{(?:q|cmp):([A-Za-z0-9_.:-]+)\}\}")


def semantic_review_materials(document, cards, queries):
    """Bounded exact passages for a separate LLM citation/synthesis review, not an oracle."""
    used={pid for c in document["claims"] for pid in c["passage_ids"]}
    papers=[]
    for card in cards:
        if not any(p["passage_id"] in used for p in card["passages"]):continue
        passages=[]
        for p in card["passages"]:
            # Short abstract neighbours expose intervention/readout context omitted by lexical retrieval.
            if p["passage_id"] not in used and p["access_level"]!="abstract":continue
            entry={k:p[k] for k in ["passage_id","text","access_level","content_kind"]}
            entry["currently_cited"]=p["passage_id"] in used
            if p.get("content_kind")=="table_row":entry["column_reading"]=table_column_view(p)
            passages.append(entry)
        papers.append({"publication_id":card["publication_id"],"passages":passages})
    return {"papers":papers,"actual_current_queries":[{k:q[k] for k in ["query_id","query","category","status","hit_count","result_publication_ids"] if k in q} for q in queries],
            "review_instruction":"逐句核对主张、正文和所引片段：扰动哪个基因、读出什么、是否支持所写的救援或因果；不能把一种基因缺失的结果改写为另一基因缺失。需要邻句支持时必须显式加入对应passage_id与assessment，不能只靠论文标题。核对实际本轮query的命中数量与范围，不沿用父报告旧查询结论。geneB侧清单不等于TF/E3/最终交集成员。检查cmp占位符前重复主语并删除重复。可删减无依据的句子，不强制保留更强结论。只有明确支持的限定事实才保留supported；记录简短理由，领域人工复核仍待完成。"}


def normalize_references(document,summary,cards):
    """Resolve exact typed registry aliases only; never alter scientific prose/numbers/status."""
    document=copy.deepcopy(document);changes=[]
    passages={p["passage_id"] for c in cards for p in c["passages"]}
    for c in document["claims"]:
        before=list(c["evidence_ids"]);sources=[]
        # An explicit assessment -> claim link is a source citation, even if the LLM omitted it from the parallel list.
        assessed=[a["passage_id"] for a in document["assessments"] if c["claim_id"] in a["claim_ids"] and a["passage_id"] in passages]
        missing=[pid for pid in assessed if pid not in c["passage_ids"]]
        if missing:
            c["passage_ids"].extend(missing)
            changes.append({"claim_id":c["claim_id"],"decision":"revised","reason_category":"explicit_assessment_citation_normalization",
                            "added_passage_ids":missing,"scientific_text_changed":False})
        for eid in before:
            if eid in summary["quantities"]:sources.append(summary["quantities"][eid]["evidence_id"])
            elif eid in passages:
                if eid not in c["passage_ids"]:c["passage_ids"].append(eid)
            else:sources.append(eid)
        for ref in c["numeric_refs"]:
            if ref["quantity_id"] in summary["quantities"]:sources.append(summary["quantities"][ref["quantity_id"]]["evidence_id"])
        c["evidence_ids"]=list(dict.fromkeys(sources))
        if c["evidence_ids"]!=before:
            changes.append({"claim_id":c["claim_id"],"decision":"revised","reason_category":"exact_registry_reference_normalization",
                            "before_evidence_ids":before,"after_evidence_ids":c["evidence_ids"],"scientific_text_changed":False})
    return document,changes


def fill(text, summary):
    def replace(match):
        val = summary["quantities"][match.group(1)]["value"]
        if match.group().startswith("{{cmp:"):
            if not match.group(1).endswith("_abs_main_minus_mean_abs") or val is None:
                raise AgentError("invalid_comparison_placeholder")
            direction="大于" if val>0 else "小于" if val<0 else "等于"
            return "主响应绝对值"+direction+"随机响应绝对值的均值（差值为 "+format(val,".10g")+"）"
        return "unavailable" if val is None else format(val, ".10g")
    return TOKEN.sub(replace, text)


def numeric_errors(text, summary, permitted, label, allowed_identifiers=()):
    errors = []
    if any(q.endswith("_abs_main_minus_mean_abs") or q.endswith("_mean_abs") for q in TOKEN.findall(text)) and re.search(r"(?:随机|参照)(?:响应)?均值(?:的)?绝对值",text):
        errors.append(label+":mean_abs_is_not_abs_mean:use_random_response_absolute_values_mean")
    for qid in TOKEN.findall(text):
        if qid not in permitted or qid not in summary["quantities"]:
            errors.append(label + ":unbound_numeric_reference:" + qid)
        if qid.endswith("_abs_main_minus_mean_abs") and qid in summary["quantities"]:
            val=summary["quantities"][qid]["value"]
            if val is not None:
                wrong="大于|高于|更大|更强" if val<0 else "小于|低于|更小|更弱" if val>0 else "大于|小于|高于|低于"
                if re.search(r"(?:主响应|其|主集|绝对值|绝对幅度)[^。；\n]{0,12}(?:"+wrong+r")[^。；\n]{0,8}随机",text):
                    errors.append(label+":random_comparison_direction_error:use_{{cmp:"+qid+"}}")
        if "{{cmp:"+qid+"}}" in text and not qid.endswith("_abs_main_minus_mean_abs"):
            errors.append(label+":invalid_comparison_quantity")
    stripped = TOKEN.sub("",text)
    # Identity labels are checked against the case, not exempted as arbitrary numbers.
    for match in re.finditer(r"fold[_\s]+(\d+)", stripped, re.I):
        if int(match.group(1)) != summary["case"]["fold"]:
            errors.append(label + ":fold_identity_mismatch")
    stripped = re.sub(r"fold[_\s]+\d+", "", stripped, flags=re.I)
    names = [summary["case_id"], *[str(v) for v in summary["identity"].values() if isinstance(v,str)],
             summary["case"]["gene_a"],summary["case"]["gene_b"]]
    names += list(allowed_identifiers)
    names += list({q["evidence_id"] for q in summary["quantities"].values()})
    for context in {str(x["partner_context"]) for x in summary["quality"] if x["partner_context"] in [0,1]}:
        names += ["context-"+context,"context "+context,"context_"+context]
    names += [x["set_id"] for x in summary["interventions"]]
    for x in summary["important_graph_records"]:
        names += [str(v) for v in x["canonical"].values() if isinstance(v,str)]
    for name in sorted(names,key=len,reverse=True):
        stripped=stripped.replace(name,"")
    stripped=re.sub(r"(?:PMID|PMCID|PMC|GO|REACT):?\s*\d+", "", stripped)
    stripped=re.sub(r"(?<!\w)[A-Za-z][A-Za-z0-9_α-ωΑ-Ωβ-]*[0-9][A-Za-z0-9_α-ωΑ-Ωβ-]*(?!\w)", "", stripped) # named genes/execution IDs; literals still checked
    stripped=re.sub(r"\b[cC]\d+\b", "", stripped)
    if re.search(r"\d",stripped):
        errors.append(label+":unreferenced_scientific_number:"+dumps(re.findall(r"\S*\d\S*",stripped)))
    return errors


def reconcile(previous, submitted, withdrawals):
    """Preserve valid claims by default; explicit retractions remain reviewable."""
    reasons={x["claim_id"]:x["reason"] for x in withdrawals if x["reason"].strip()}
    ids={c["claim_id"] for c in submitted}
    kept=[copy.deepcopy(c) for c in submitted]
    events=[]
    for cid,claim in previous.items():
        if cid not in ids:
            if cid in reasons:
                events.append({"claim_id":cid,"decision":"rejected","reason_category":"explicit_withdrawal","reason":reasons[cid]})
            else:
                kept.append(copy.deepcopy(claim))
                events.append({"claim_id":cid,"decision":"accepted","reason_category":"preserved_previous_valid_claim",
                               "reason":"omitted from replacement submission; preserved with original authorship"})
    return kept,events


def validate_document(document, summary, bundle, cards, root):
    errors=[]
    try:
        validate_schema(document, FINISH)
    except ValueError as e:
        return {"passed":False,"errors":["schema:"+str(e)],"accepted_claim_ids":[],"rejected_claims":{}}
    lit_errors, passages=validate_publications(cards,root)
    errors.extend(lit_errors)
    byid={e["evidence_id"]:e for e in bundle["evidence"]}
    qs=summary["quantities"]
    literature_identifiers={p["section"] for p,c in passages.values() if p.get("content_kind")=="table_row"}
    literature_identifiers.update(p["passage_id"] for p,c in passages.values())
    sets={x["evidence_id"]:x for x in summary["interventions"]}
    assessments={a["passage_id"]:a for a in document["assessments"]}
    if len(assessments)!=len(document["assessments"]):
        errors.append("duplicate_passage_assessment")
    claim_ids={c["claim_id"] for c in document["claims"]}
    for pid,a in assessments.items():
        if pid not in passages:
            errors.append("assessment_nonexistent_passage:"+pid); continue
        p,card=passages[pid]
        if any(x not in byid for x in a["evidence_ids"]):
            errors.append("assessment_unknown_evidence:"+pid)
        canonical={x["canonical_edge_id"] for x in summary["important_graph_records"]}
        # Other canonical rows may be explicitly obtained from the original source evidence.
        canonical.update(str(x.get("canonical_edge_row_id")) for x in byid.get("message_scores",{}).get("values",{}).get("rows",[]))
        if any(x not in canonical for x in a["canonical_edge_ids"]):
            errors.append("assessment_unknown_canonical_edge:"+pid)
        if a["source_role"] == "original_kg_source" and not any(x["origin"]=="original_kg_source" and x.get("source_record_id") for x in card["origins"]):
            errors.append("supplementary_cannot_be_original_source:"+pid)
        if a["evidence_role"]=="pair_experiment" and (p["content_kind"] in ["reference_list","supplementary_link_only"] or
             any(a["context_match"][x].strip().lower() in ["unknown","unavailable","未知","未提供",""] for x in ["perturbation","readout"])):
            errors.append("pair_experiment_missing_actual_context:"+pid)
        if not a["reason"].strip() or any(cid not in claim_ids for cid in a["claim_ids"]):
            errors.append("assessment_missing_reason_or_claim:"+pid)
    rejected,accepted,seen={},[],set()
    for c in document["claims"]:
        cid=c["claim_id"]; issues=[]
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}",cid) or cid in seen:
            issues.append("invalid_or_duplicate_claim_id")
        seen.add(cid)
        if any(eid not in byid for eid in c["evidence_ids"]+c["quality_evidence_ids"]):
            issues.append("identity_or_evidence_missing")
        permitted={r["quantity_id"] for r in c["numeric_refs"]}
        for ref in c["numeric_refs"]:
            q=qs.get(ref["quantity_id"])
            if q is None or q["evidence_id"] not in c["evidence_ids"]:
                issues.append("unbound_numeric_reference");continue
            if q["quantity_type"]!=ref["quantity_type"]:
                issues.append("quantity_semantic_type_mismatch")
            if q["value"] is None:
                issues.append("unavailable_number_cannot_be_asserted")
        narrative="\n".join([c["text"],c["scope"],c["rationale"],*c["limitations"]])
        issues += [x.removeprefix(cid+":") for x in numeric_errors(narrative,summary,permitted,cid,literature_identifiers)]
        asserted={}
        for a in c["intervention_assertions"]:
            s=sets.get(a["evidence_id"])
            if s is None or s["set_id"]!=a["set_id"] or a["evidence_id"] not in c["evidence_ids"]:
                issues.append("intervention_set_binding_mismatch");continue
            op=a["operation"]
            if a["baseline"]!=("full_logit" if op=="delete" else "empty_logit"):
                issues.append("intervention_baseline_mismatch")
            if a["output_direction"]!=s["delete_output_direction" if op=="delete" else "insert_output_direction"]:
                issues.append("intervention_direction_error")
            contrary={"升高":"降低|下降|降至","降低":"升高|上升|升至","不变":"升高|上升|降低|下降"}[s["delete_output_direction" if op=="delete" else "insert_output_direction"]]
            # Atomic set prose must agree with the typed assertion. Multi-set prose still requires semantic review.
            if len({a["set_id"] for a in c["intervention_assertions"]})==1 and re.search(("删除" if op=="delete" else "插入")+r"(?:后|使|让|令|输出|\s|logit){0,5}(?:"+contrary+r")",narrative,re.I):
                issues.append("intervention_prose_direction_contradicts_record")
            asserted[(a["evidence_id"],op)]=a
        for qid in permitted:
            q=qs.get(qid,{})
            if q.get("game_id")=="Game_D" and q.get("operation") in ["delete","insert"] and (q["evidence_id"],q["operation"]) not in asserted:
                issues.append("missing_per_set_operation_binding")
        # Explicit text misuse supplements typed references; semantic review remains separate.
        for qid in TOKEN.findall(c["text"]):
            q=qs.get(qid,{})
            escaped=re.escape("{{q:"+qid+"}}")
            if q.get("quantity_type") in ["deletion_response","insertion_response","delete_output_delta"] and re.search(r"(?:绝对\s*logit|(?:删除|插入)后(?:的)?(?:\s*logit)?\s*(?:为|是))\s*"+escaped,c["text"],re.I):
                issues.append("response_difference_misrepresented_as_absolute_output")
            if qid.endswith("_abs_main_minus_mean_abs") and re.search(r"(?:响应|效应)绝对值\s*"+escaped,c["text"]):
                issues.append("difference_of_magnitudes_misrepresented_as_main_magnitude")
        if any(q.endswith("_less_than_main") for q in permitted) and re.search(r"不同侧|异号|相反方向",c["text"]):
            issues.append("reference_less_than_count_is_not_opposite_sign_count")
        if re.search(r"K\s*\d+[^。；]{0,8}(?:条生物边|条真实边)|(?:预算|K)[^。；]*等于[^。；]*生物边",narrative):
            issues.append("K_is_not_biological_edge_count")
        qstates={byid[e]["quality_status"] for e in c["quality_evidence_ids"] if e in byid}
        normalized=qstates & {"passed","failed","not_checked","unavailable"}
        expected="mixed" if len(normalized)>1 else next(iter(normalized),"not_checked")
        if c["explanation_quality_status"]!=expected:
            issues.append("quality_status_not_bound_to_exact_records")
        if "failed" in normalized and not c["limitations"]:
            issues.append("quality_failure_not_disclosed")
        if c["claim_support_status"]=="conflicting" and not re.search(r"不一致|相互矛盾|冲突|不符",c["rationale"]):
            issues.append("conflicting_requires_evidence_inconsistency_not_quality_failure")
        if c["claim_type"]=="model_observation" and not c["evidence_ids"]:
            issues.append("model_observation_without_evidence")
        if c["claim_type"] in ["literature_fact","mechanism_hypothesis"] and not c["passage_ids"]:
            issues.append("literature_claim_without_passage")
        for pid in c["passage_ids"]:
            if pid not in passages:
                issues.append("nonexistent_passage");continue
            if pid not in assessments or cid not in assessments[pid]["claim_ids"]:
                issues.append("passage_without_claim_assessment")
            elif assessments[pid]["disposition"]=="rejected" and c["claim_support_status"] not in ["insufficient","conflicting"] and not re.search(r"不足|不能支持|未提供|不能据此",c["text"]):
                issues.append("rejected_passage_promoted_to_support")
        if c["claim_type"]=="mechanism_hypothesis" and (c["claim_support_status"]!="hypothesis" or not c["evidence_ids"] or not c["limitations"]):
            issues.append("hypothesis_missing_support_or_limits")
        if re.search(r"显著优于随机|显著更忠实|已证明不存在SL|已证实.*SL机制|真实SL发生概率",narrative,re.I):
            issues.append("unsupported_scientific_inference")
        if re.search(r"(?:跨游戏|跨基线).*(?:相加|总贡献)|IG.*(?:正号表示激活|负号表示抑制)",narrative):
            issues.append("cross_game_or_biological_sign_error")
        if issues:
            rejected[cid]=sorted(set(issues)); errors.extend(cid+":"+x for x in rejected[cid])
        else:
            accepted.append(cid)
    report_sections={p["section"] for p in document["report"]}
    if report_sections!=set(SECTIONS):
        errors.append("report_missing_required_sections")
    byclaim={c["claim_id"]:c for c in document["claims"]}
    for paragraph in document["report"]:
        if not paragraph["text"].strip() or not paragraph["claim_ids"] or any(cid not in byclaim for cid in paragraph["claim_ids"]):
            errors.append("report_unlinked_paragraph:"+paragraph["section"]);continue
        refs={r["quantity_id"] for cid in paragraph["claim_ids"] for r in byclaim[cid]["numeric_refs"]}
        errors+=numeric_errors(paragraph["text"],summary,refs,"report_"+paragraph["section"],literature_identifiers)
        if "本节没有通过检查" in paragraph["text"]:
            errors.append("empty_report_placeholder")
    # Retrieval counts belong to the actual query ledger, not to transferable scientific claims.
    for label,text in [(c["claim_id"],c["text"]) for c in document["claims"]]+[("report_"+p["section"],p["text"]) for p in document["report"]]:
        if re.search(r"(?:配对|基因对)[^。；\n]{0,40}(?:仅[^。；\n]{0,3}命中|命中[^。；\n]{0,3}[一二两三四五\d]|[一二两三四五\d][^。；\n]{0,3}命中)",text):
            errors.append(label+":retrieval_count_or_origin_in_scientific_prose:describe_acquired_content;actual_queries_are_rendered_from_ledger")
    for c in document["claims"]:
        if c["claim_type"] not in ["literature_fact","mechanism_hypothesis"]:continue
        # A rescue statement needs an explicitly cited result sentence, not only a neighbouring background sentence.
        if re.search(r"(?:缺失|敲除|耗竭|抑制|deplet)[^。；]{0,25}(?:纠正|挽救|恢复|救援)",c["text"],re.I):
            source=" ".join(passages[pid][0]["text"] for pid in c["passage_ids"] if pid in passages)
            if not re.search(r"\b(?:rescu\w*|restor\w*|revers\w*|normaliz\w*|correct\w*)\b|挽救|纠正|恢复|救援",source,re.I):
                errors.append(c["claim_id"]+":rescue_result_not_in_cited_passages:reference_actual_result_sentence_and_assessment_or_remove_rescue_claim")
    for cid in claim_ids:
        late=[e[len(cid)+1:] for e in errors if e.startswith(cid+":")]
        if late:
            rejected[cid]=sorted(set(rejected.get(cid,[])+late))
            if cid in accepted:accepted.remove(cid)
    return {"passed":not errors,"errors":sorted(set(errors)),"accepted_claim_ids":accepted,"rejected_claims":rejected,
            "semantic_review_status":"LLM_explicit_passage_assessments; independent_domain_review_pending",
            "summary_length":sum(len(fill(p["text"],summary)) for p in document["report"] if p["section"]=="summary")}


def assessment_records(assessments,cards):
    passages={p["passage_id"]:(p,c) for c in cards for p in c["passages"]}
    records=[]
    for a in assessments:
        if a["passage_id"] not in passages:
            continue
        p,c=passages[a["passage_id"]]
        records.append({**a,"publication_id":c["publication_id"],"URL":p["source_url"],"retrieved_at":p["retrieved_at"],
            "access_level":p["access_level"],"text_sha256":p["text_sha256"],"text_path":p["text_path"],
            "locator":p.get("locator",{"section":p["section"]}),"char_start":p["char_start"],"char_end":p["char_end"],
            "semantic_review_status":"LLM_reviewed_human_pending","review_method":"actual_LLM_explicit_structured_assessment"})
    return records


def decision_events(previous,document,check,revision):
    events=[]
    for c in document["claims"]:
        cid=c["claim_id"]; issues=check["rejected_claims"].get(cid,[])
        if issues: decision="rejected"
        elif cid in previous and previous[cid]!=c:
            decision="downgraded" if c["claim_support_status"] in ["insufficient","conflicting"] and previous[cid]["claim_support_status"]=="supported" else "revised"
        else: decision="accepted"
        events.append({"time":now(),"revision":revision,"claim_id":cid,"decision":decision,"reasons":issues or ["typed_program_checks_passed; semantic_review_separate"],
            "candidate_hash":text_sha(dumps(c)),"candidate":c,"previous_hash":text_sha(dumps(previous[cid])) if cid in previous else None})
    for kind in ["model_observation","literature_fact","mechanism_hypothesis"]:
        if not any(c["claim_type"]==kind for c in document["claims"]):
            events.append({"time":now(),"revision":revision,"claim_type":kind,"decision":"not_proposed","reason":"no candidate of this type in this submission; not a rejection"})
    return events


def render(summary,document,cards,queries,status):
    def val(q):
        v=summary["quantities"][q]["value"]
        return "unavailable" if v is None else format(v,".10g")
    def esc(x): return str(x).replace("|","\\|").replace("\n"," ")
    case=summary["case"]
    lines=[f"# {case['gene_a']}–{case['gene_b']} 解释报告", "",
           f"案例 `{summary['case_id']}`；模型 `{summary['identity']['model']}`；{case['CV']} / fold {case['fold']}。", "",
           "正文由真实 LLM 根据本次工具证据生成；数值填充、描述统计和表格由程序完成。", ""]
    titles=["综合摘要","模型为什么给出这个分数","局部消息干预说明什么","文献取证结论","机制解释或当前边界","主要限制与后续核实问题"]
    for section,title in zip(SECTIONS,titles):
        lines += ["## "+title,""]
        for p in document["report"]:
            if p["section"]==section:
                links=" ".join(f"[{cid}](#{cid.lower()})" for cid in p["claim_ids"])
                lines += [fill(p["text"],summary)+" "+links,""]
        if section=="model":
            for s in summary["shapley"]:
                if s["baseline"]!="TRAIN_MEAN_EMBEDDING": continue
                lines += [f"下表来自 [{s['evidence_id']}](evidence.json)，基线 `{s['baseline']}`，函数 `{s['numerical_function']}`，单位 logit。", "",
                          "| 项目 | 数值 |", "|---|---:|"]
                lines.append("| 基线输出 | "+val(s["quantities"]["base_logit"])+" |")
                lines.extend(f"| {k} 贡献 | {val(q)} |" for k,q in s["contributions"].items())
                for key,label in [("positive_sum","正贡献合计"),("negative_sum","负贡献合计"),("prediction_logit_replayed","完整输出"),("recomputed_residual","本轮加和残差")]:
                    lines.append(f"| {label} | {val(s['quantities'][key]) if key in s['quantities'] else 'unavailable'} |")
                lines += ["",f"历史质量：{s['historical_quality_status']}；本轮同游戏算术复核：{s['recheck_status']}。",""]
        if section=="interventions":
            lines += ["D = full_logit − deleted_logit；删除后输出变化 = −D。I = inserted_logit − empty_logit。插入与删除使用各自基线。", "",
                      "| 实际集合 | full | deleted | D | 删除方向 | empty | inserted | I | 插入方向 |", "|---|---:|---:|---:|---|---:|---:|---:|---|"]
            for s in summary["interventions"]:
                q=s["quantities"]
                lines.append(f"| [{esc(s['set_id'])}](evidence.json) | {val(q['full_logit'])} | {val(q['deleted_logit'])} | {val(q['deletion_response'])} | {s['delete_output_direction']} | {val(q['empty_logit'])} | {val(q['inserted_logit'])} | {val(q['insertion_response'])} | {s['insert_output_direction']} |")
            lines += ["", "| 集合 | 原始 K | 绑定组数 | 有向消息数 | 匹配参照数 | D 随机均值 [最小, 最大] | I 随机均值 [最小, 最大] | 参照池 |", "|---|---:|---:|---:|---:|---|---|---|"]
            for s in summary["interventions"]:
                q=s["quantities"]
                stats=[]
                for name in ["deletion_response","insertion_response"]:
                    sr=s["random_statistics"][name]["quantity_ids"]
                    stats.append(f"{val(sr['mean'])} [{val(sr['min'])}, {val(sr['max'])}]" if sr else "unavailable")
                lines.append(f"| {esc(s['set_id'])} | {val(q['K'])} | {val(q['bound_groups'])} | {val(q['bound_messages'])} | {val(q['random_count'])} | {stats[0]} | {stats[1]} | {s['matching_status']} |")
            lines += ["","K 为绑定前的原始消息预算；绑定组与有向消息均不是生物边数量。随机统计仅用通过原联合结构匹配的保存集合，均值为算术平均，不作显著性检验或方法总体排名。逐参照值、匹配字段、主集合位置及操作数见 [evidence_summary.json](evidence_summary.json)。",""]
        if section=="literature":
            records=assessment_records(document["assessments"],cards)
            lines += ["| 文献片段 | 内容层级 / 证据作用 | 判定与理由 |", "|---|---|---|"]
            for a in records:
                lines.append(f"| [{a['publication_id']} · {a['passage_id']}]({a['URL']}) | {a['access_level']} / {a['evidence_role']} | {a['support_relation']}；{a['disposition']}：{esc(a['reason'])} |")
            lines += ["", "片段定位、表头行列、条件差异及原来源/补充文献身份见 [literature_assessments.json](literature_assessments.json)。同论文多个片段不计为独立研究。",""]
    lines += ["## 附录：主张与证据索引",""]
    passage_links={p["passage_id"]:p["source_url"] for card in cards for p in card["passages"]}
    for c in document["claims"]:
        lines += [f"<a id=\"{c['claim_id'].lower()}\"></a>",f"### {c['claim_id']}","",fill(c["text"],summary),"",
                  f"类型：{c['claim_type']}；主张支持：{c['claim_support_status']}；解释质量：{c['explanation_quality_status']}；语义审阅：{c['semantic_review_status']}。", "",
                  "依据："+fill(c["rationale"],summary)+"；适用范围："+fill(c["scope"],summary),"",
                  "证据："+"、".join(f"[{e}](evidence.json)" for e in c["evidence_ids"])+"；数值字段见 [量值登记](evidence_summary.json)。",""]
        if c["passage_ids"]:
            lines += ["文献片段："+"、".join(f"[{pid}]({passage_links[pid]})" for pid in c["passage_ids"]),""]
        if c["limitations"]:
            lines += ["局部限制："+fill("；".join(c["limitations"]),summary),""]
    lines += ["### 逐记录质量", "", "| 记录 | 端点 / partner context | 函数 / 基线 | 原质量状态 |", "|---|---|---|---|"]
    for q in summary["quality"]:
        lines.append(f"| {q['evidence_id']} | {q['endpoint']} / {q['partner_context']} | {q['numerical_function']} / {q['baseline']} | {q['quality_status']} |")
    lines += ["", "### 查询与执行", "", "| 类别 | 查询 | 状态 | 命中数 |", "|---|---|---|---:|"]
    for q in queries:
        lines.append(f"| {q.get('category','unavailable')} | {esc(q['query'])} | {q['status']} | {q.get('hit_count','unavailable')} |")
    lines += ["", "停止理由："+document["stop_reason"],"",
              "执行与数值检查、解释覆盖、领域语义审阅分别记录于 [validation.json](validation.json)。本轮没有新增神经计算。",
              "", "[结构化主张](claims.json) · [主张决策](claim_decisions.jsonl) · [来源](provenance.json) · [实际调用与用量](run_manifest.json)",""]
    return "\n".join(lines)
