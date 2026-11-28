"""Deterministic provenance, game, arithmetic and citation checks (not biology proof)."""
from __future__ import annotations

import html
import math
import re
from collections import Counter
from pathlib import Path

from .common import dumps, pointer, read_json, sha, text_sha, within
from .contracts import CLAIMS_SCHEMA, ENCODER, MODEL, TOOLKIT, validate_schema


def numeric_value(record, field):
    # Two documented, unambiguous pointer roots; never fuzzy-match field names.
    return pointer(record, field) if field.startswith("/values/") else pointer(record["values"], field)


def validate_evidence(bundle, root, provenance):
    errors, quality = [], []
    identity = bundle.get("identity", {})
    portable = bundle.get("data_kind") == "portable_inference"
    if bundle.get("data_kind") not in ("real_saved_case", "portable_inference") or bundle.get("fixture") or bundle.get("case_id", "").startswith("FIXTURE"):
        errors.append("not_a_real_case")
    if portable:
        if (identity.get("cohort") != "PAN" or identity.get("model") != "POCA2SL PAN"
                or not all(re.fullmatch(r"[0-9a-f]{64}", identity.get(key, "")) for key in
                           ("head_sha256", "head_config_sha256", "encoder_sha256", "kg_sha256", "index_sha256"))):
            errors.append("portable_identity_missing")
    elif (identity.get("model"), identity.get("encoder"), identity.get("encoder_lineage"), identity.get("toolkit")) != (MODEL, ENCODER, "E80", TOOLKIT):
        errors.append("identity_mismatch")
    if not bundle.get("identity_checks") or not all(x.get("passed") for x in bundle["identity_checks"]):
        errors.append("identity_checks_missing_or_failed")
    snapshots = {}
    for sid, source in bundle.get("snapshots", {}).items():
        try:
            path = within(root, source["path"])
            if sha(path) != source["sha256"]:
                errors.append("snapshot_hash_mismatch:" + sid)
            snapshots[sid] = read_json(path)
            if snapshots[sid]["source"] != source["original"]:
                errors.append("snapshot_source_identity_mismatch:" + sid)
        except (OSError, ValueError, KeyError):
            errors.append("snapshot_missing:" + sid)
    items = bundle.get("evidence", [])
    byid = {r["evidence_id"]: r for r in items}
    if len(byid) != len(items):
        errors.append("duplicate_evidence_id")
    if "prediction" not in byid or "case_manifest" not in byid:
        errors.append("missing_core_evidence")
    messages = byid.get("message_scores", {}).get("values", {}).get("rows", [])
    key_messages = {(r["endpoint_role"], r["mask_index"]): r for r in messages}
    for item in items:
        eid = item["evidence_id"]
        required = ["case_id", "game_id", "target_id", "target_expression", "unit", "baseline", "endpoint", "partner_context", "quality_status", "source_refs", "identity", "values", "applicability", "data_kind"]
        if any(k not in item for k in required):
            errors.append("missing_evidence_fields:" + eid)
            continue
        if item["identity"] != identity or item["case_id"] != bundle["case_id"]:
            errors.append("evidence_identity_mismatch:" + eid)
        if item["data_kind"] not in ["actual_saved_forward", "attribution_estimate", "derived_arithmetic", "unavailable"]:
            errors.append("invalid_evidence_kind:" + eid)
        if item["data_kind"] != "unavailable" and not item["source_refs"]:
            errors.append("source_missing:" + eid)
        if item["quality_status"] == "failed":
            quality.append({"evidence_id": eid, "status": "failed", "reason": "saved numerical completeness fails original threshold; retained, not repaired"})
        for ref in item["source_refs"]:
            try:
                source = snapshots[ref["source_id"]]
                rows = source["rows"]
                expected = [r["record"] for r in rows] if ref["snapshot_index"] == "all" else rows[ref["snapshot_index"]]["record"]
                actual = pointer(item["values"], ref["values_pointer"]) if ref["values_pointer"] else item["values"]
                if actual != expected:
                    errors.append("source_value_mismatch:" + eid)
            except (KeyError, IndexError, TypeError, ValueError):
                errors.append("source_unresolvable:" + eid)
        v = item["values"]
        try:
            if item["game_id"] == "provenance" and "relation_counts" in v:
                if dict(Counter(r["relation"] for r in v["rows"])) != v["relation_counts"] or len(v["rows"]) != v["canonical_edge_count"]:
                    errors.append("full_relation_counts_mismatch:" + eid)
            if item["game_id"] == "modality_Exact_Group_Shapley":
                residual = math.fsum(v["shap_" + k] for k in ["KG", "TCGA_stats", "TCGA_PoE", "DepMap", "PPI", "Pathway"]) - (v["prediction_logit_replayed"] - v["base_logit"])
                if abs(residual) > 1e-7 or abs(abs(residual) - abs(v["completeness_error"])) > 1e-7:
                    errors.append("shapley_sum_mismatch:" + eid)
            if item["game_id"] == "message_IG" and "integral" in v:
                delta = v["F_IG_full"] - v["F_IG_baseline"]
                residual = v["integral"] - delta
                col = "ig_context" + str(v["partner_context"])
                total = math.fsum(r[col] for r in messages if r["endpoint_role"] == v["endpoint_role"])
                if abs(total - v["integral"]) > 1e-8 or abs(residual - v["signed_residual"]) > 1e-10 or abs(delta - v["topology_delta"]) > 1e-10:
                    errors.append("IG_arithmetic_mismatch:" + eid)
                if (abs(residual) <= 0.002) != v["pass_2e_minus_3"]:
                    errors.append("IG_quality_flag_mismatch:" + eid)
            if item["game_id"] == "endpoint_IG":
                residual = v["mean_integral"] - v["mean_topology_delta"]
                if abs(residual - v["mean_signed_residual"]) > 1e-10 or (abs(residual) <= 0.002) != v["mean_pass_2e_minus_3"]:
                    errors.append("endpoint_arithmetic_mismatch:" + eid)
            if item["game_id"] == "F_feature" and "signed_sum" in v:
                residual = v["signed_sum"] - (v["F_feature_full"] - v["F_feature_baseline"])
                attrs = byid.get("feature_values", {}).get("values", {}).get("rows", [])
                total = math.fsum(r["attribution_logit"] for r in attrs if r["source"] == v["source"] and r["baseline"] == v["baseline"])
                if abs(total - v["signed_sum"]) > 1e-8 or abs(residual - v["completeness_residual"]) > 1e-10 or (abs(residual) <= 0.002) != v["completeness_pass_2e_minus_3"]:
                    errors.append("feature_arithmetic_mismatch:" + eid)
            if item["game_id"] == "Game_D":
                r, s = v["response"], v["set"]
                for key in ["target_id", "method", "K", "control_id", "matching_status"]:
                    if r[key] != s[key]:
                        errors.append("intervention_set_response_mismatch:" + eid)
                import json
                bound = json.loads(s["bound_indexes_json"])
                if sum(len(x) for x in bound.values()) != r["actual_deleted_directed_messages"]:
                    errors.append("bound_message_count_mismatch:" + eid)
                if portable and (r["control_id"] != -1 or r["matching_status"] != "not_run"
                                 or s["n_layers"] * r["actual_deleted_directed_messages"] != r["K"]):
                    errors.append("portable_budget_or_control_mismatch:" + eid)
                for role, indices in bound.items():
                    if any((role, i) not in key_messages for i in indices):
                        errors.append("intervention_unknown_message:" + eid)
                    # An existing reverse member of an included binding group must be included as well.
                    groups = {key_messages[(role, i)]["forward_reverse_pair_id"] for i in indices}
                    required = {m["mask_index"] for m in messages if m["endpoint_role"] == role and m["forward_reverse_pair_id"] in groups}
                    if required != set(indices):
                        errors.append("incomplete_binding_group:" + eid)
                if abs((r["full_logit"] - r["deleted_logit"]) - r["D_delete_signed"]) > 1e-10 or abs((r["inserted_logit"] - r["empty_logit"]) - r["D_insert_signed"]) > 1e-10:
                    errors.append("intervention_arithmetic_mismatch:" + eid)
                if abs(r["full_logit"] - byid["prediction"]["values"]["logit"]) > 1e-7:
                    errors.append("intervention_native_target_mismatch:" + eid)
        except (KeyError, TypeError, ValueError):
            errors.append("uncheckable_game_record:" + eid)
    try:
        if provenance["case_id"] != bundle["case_id"]:
            errors.append("provenance_case_mismatch")
        pm = {r["message_id"]: r for r in provenance["messages"]}
        for group in provenance["binding_groups"]:
            expected = {k for k, m in pm.items() if m["binding_group_id"] == group["binding_group_id"]}
            if expected != set(group["complete_members"]):
                errors.append("provenance_binding_members_mismatch")
        for r in messages:
            m = pm[f"{r['endpoint_role']}:{r['mask_index']}"]
            c = provenance["canonical_edges"][str(r["canonical_edge_row_id"])]
            if m["canonical_edge_row_id"] != r["canonical_edge_row_id"] or c["relation"] != r["relation"]:
                errors.append("provenance_canonical_mismatch")
    except (KeyError, TypeError):
        errors.append("provenance_missing")
    return {"passed": not errors, "errors": sorted(set(errors)), "scientific_quality_failures": quality,
            "semantic_review_status": "not_proven_by_program; human_review_required",
            "checks": ["frozen_source_values", "case_model_head_input_graph_identity", "within_game_arithmetic",
                       "saved_intervention_sets_and_binding", "original_threshold_flags", "canonical_source_chain"]}


def validate_literature(cards, root):
    errors, passages, identities = [], {}, set()
    for card in cards:
        try:
            identity = card["publication_id"]
            if identity in identities:
                errors.append("duplicate_publication:" + identity)
            identities.add(identity)
            path = within(root, card["text_path"])
            text = path.read_text(encoding="utf-8")
            if text_sha(text) != card["text_sha256"]:
                errors.append("publication_text_hash_mismatch:" + identity)
            raw = within(root, card["content_cache_path"])
            if sha(raw) != card["content_sha256"]:
                errors.append("publication_HTTP_cache_mismatch:" + identity)
            rows = read_json(raw)["resultList"]["result"]
            original = [r for r in rows if r["source"] == card["identifiers"]["source"] and r["id"] == card["identifiers"]["id"]]
            if len(original) != 1:
                errors.append("publication_not_in_HTTP_response:" + identity)
            else:
                actual = html.unescape(re.sub(r"<[^>]+>", "", original[0].get("abstractText", "")))
                if actual != text or original[0].get("title") != card["title"]:
                    errors.append("abstract_not_actual_response:" + identity)
                for field in ["pmid", "doi", "pmcid"]:
                    if card["identifiers"].get(field) != original[0].get(field):
                        errors.append("publication_identifier_mismatch:" + identity)
            if card["access_level"] not in ["abstract", "metadata_only"] or card.get("full_text_fetched"):
                errors.append("false_fulltext_access:" + identity)
            for p in card["passages"]:
                pid = p["passage_id"]
                if pid in passages or p["publication_id"] != identity:
                    errors.append("duplicate_or_wrong_passage:" + pid)
                passages[pid] = (p, card)
                if p["text"] != text[p["char_start"]:p["char_end"]] or p["text_sha256"] != text_sha(text) or p["access_level"] != card["access_level"]:
                    errors.append("passage_mismatch:" + pid)
        except (KeyError, OSError, ValueError, TypeError):
            errors.append("publication_unresolvable")
    return errors, passages


def validate_claims(claims, bundle, cards, root):
    errors = []
    try:
        validate_schema({"claims": claims}, CLAIMS_SCHEMA)
    except ValueError as e:
        return {"passed": False, "errors": [str(e)], "accepted_claim_ids": [], "semantic_review_status": "not_reviewed"}
    lit_errors, passages = validate_literature(cards, root)
    errors.extend(lit_errors)
    byid = {e["evidence_id"]: e for e in bundle["evidence"]}
    accepted, seen, rejected, repair_details = [], set(), {}, {}
    for c in claims:
        issues = []
        cid = c["claim_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", cid) or cid in seen:
            issues.append("invalid_or_duplicate_claim_id")
        seen.add(cid)
        records = [byid[e] for e in c["evidence_ids"] if e in byid]
        if len(records) != len(c["evidence_ids"]):
            issues.append("unknown_evidence_id")
        if c["scope"]["case_id"] != bundle["case_id"] or c["scope"]["model"] != bundle["identity"]["model"]:
            issues.append("claim_identity_mismatch")
        games = {r["game_id"] for r in records}
        targets = {r["target_id"] for r in records}
        if set(c["scope"]["game_ids"]) != games or set(c["scope"]["target_ids"]) != targets:
            issues.append("game_or_target_scope_mismatch")
        signatures = {(r["game_id"], r["target_id"], r["numerical_function"], dumps(r["baseline"]), r["unit"], r["endpoint"], dumps(r["partner_context"])) for r in records}
        if c["aggregation"] != "none" and len(signatures) != 1:
            issues.append("cross_game_or_baseline_aggregation")
        if len(games) > 1 and re.search(r"总贡献|联合排名|归一化.*百分比|贡献.*合计|跨.*相加", c["text"]):
            issues.append("cross_game_narrative_aggregation")
        if any(r["quality_status"] == "failed" for r in records) and not c["gaps_or_conflicts"]:
            issues.append("failed_quality_not_disclosed")
        if any(r["data_kind"] == "unavailable" for r in records) and c["support_status"] not in ["insufficient", "conflicting"]:
            issues.append("missing_evidence_promoted_to_support")
        if c["claim_type"] == "model_observation" and not records:
            issues.append("model_observation_without_evidence")
        if c["claim_type"] == "literature_fact" and not c["literature_passage_ids"]:
            issues.append("literature_fact_without_passage")
        narrative = "\n".join([c["text"], c["brief_evidence_rationale"], *c["gaps_or_conflicts"]])
        if re.search(r"(?:原图|KG)[^。；\n]{0,30}(?:来源|标签)[^。；\n]*(?:ELISL|SLKB)", narrative):
            issues.append("pair_label_sources_are_not_KG_edge_sources")
        if re.search(r"原图|来源链|canonical(?:_|\s|边)", narrative) and "source_provenance" not in c["evidence_ids"]:
            issues.append("provenance_statement_requires_source_provenance_evidence")
        if c["claim_type"] == "literature_fact" and re.search(r"命中|zero_hits|返回.*(?:篇|条)|检索.*(?:一次|两次|三次|零|一篇)", narrative, re.I):
            issues.append("retrieval_outcomes_are_rendered_from_query_logs; literature_fact_must_describe_fetched_content_only")
        if "source_provenance" in c["evidence_ids"] and re.search(r"多为|主要是|大部分|多数|mostly|predominant", narrative, re.I):
            issues.append("paged_prefix_cannot_establish_majority; report_exact_full_relation_counts_with_numeric_refs")
        if c["claim_type"] == "mechanism_hypothesis":
            if not records or not c["literature_passage_ids"] or c["support_status"] != "hypothesis" or not c["gaps_or_conflicts"]:
                issues.append("hypothesis_missing_dual_support_or_limits")
            if not re.search(r"假说|可能|推测|待验证", c["text"]):
                issues.append("hypothesis_not_conditional")
        if any(pid not in passages for pid in c["literature_passage_ids"]):
            issues.append("nonexistent_literature_passage")
        if c["literature_passage_ids"] and re.search(r"全文(?:显示|证明|报告)|阅读.*全文", c["text"]):
            issues.append("abstract_claimed_as_fulltext")
        if re.search(r"(?:IG|归因).*?(?:正号表示激活|负号表示抑制)|attention.*(?:等于贡献|就是贡献)|真实SL发生概率|已证实.*SL机制", c["text"], re.I):
            issues.append("prohibited_scientific_inference")
        if c["intervention_set_id"] is not None:
            matched = [r for r in records if r["intervention_set_id"] == c["intervention_set_id"] and r["game_id"] == "Game_D"]
            if len(matched) != 1:
                issues.append("intervention_set_not_saved_for_claim")
        if "Game_D" in games and re.search(r"不(?:重新归一化|重归一化|重整|经过重整)", "\n".join([c["text"], *c["gaps_or_conflicts"]])):
            issues.append("Game_D_must_recompute_attention; do_not_apply_Game_G_gate_semantics")
        if c["section"] == "interventions" and any(r["game_id"] == "Game_D" for r in records) and c["intervention_set_id"] is None:
            issues.append("intervention_set_id_required")
        refs = {r["name"]: r for r in c["numeric_refs"]}
        rendered_fields = [c["text"], c["brief_evidence_rationale"], c["scope"]["conditions"], *c["gaps_or_conflicts"]]
        placeholders = set(re.findall(r"\{\{ref:([A-Za-z0-9_]+)\}\}", "\n".join(rendered_fields)))
        if set(refs) != placeholders or len(refs) != len(c["numeric_refs"]):
            issues.append("numeric_placeholder_mismatch")
        for ref in refs.values():
            try:
                if ref["evidence_id"] not in c["evidence_ids"]:
                    raise ValueError("uncited numeric evidence")
                val = numeric_value(byid[ref["evidence_id"]], ref["field"])
                if isinstance(val, bool) or not isinstance(val, (float, int)) or not math.isfinite(val):
                    raise ValueError("numeric field missing or invalid")
            except (KeyError, ValueError, TypeError, IndexError):
                issues.append("invalid_numeric_reference")
        if c["claim_type"] != "literature_fact" or c["evidence_ids"]:
            stripped = re.sub(r"\{\{ref:[A-Za-z0-9_]+\}\}", "", "\n".join(rendered_fields))
            identifiers = [bundle["case"]["gene_a"], bundle["case"]["gene_b"], bundle["case_id"], MODEL, ENCODER, "E80", "F_native", "F_IG", "F_feature", *c["evidence_ids"]]
            identifiers += [bundle["case"]["CV"], "fold " + str(bundle["case"]["fold"])]
            identifiers += ["FP32", "FP64", "TF32"] # exact execution labels in the frozen numerical contract
            identifiers += [r["intervention_set_id"] for r in records if r["intervention_set_id"]]
            for word in sorted(identifiers, key=len, reverse=True):
                stripped = stripped.replace(word, "")
            if re.search(r"\d", stripped):
                issues.append("free_model_number_requires_numeric_ref")
                repair_details[cid] = {"uncontrolled_numeric_tokens": re.findall(r"\S*\d\S*", stripped),
                                      "instruction": "replace model quantities in all rendered fields with numeric_refs placeholders, or remove them; do not restate unreferenced other-set quantities"}
        if issues:
            rejected[cid] = sorted(set(issues))
            errors.extend(cid + ":" + e for e in sorted(set(issues)))
        else:
            accepted.append(cid)
    return {"passed": not errors, "errors": errors, "accepted_claim_ids": accepted, "rejected_claims": rejected,
            "repair_details": repair_details,
            "semantic_review_status": "LLM_authored_claims; independent_semantic_review_not_run; human_review_required",
            "semantic_pending": ["whether each passage actually entails the biological claim", "condition/species match", "causality and independent corroboration"],
            "numeric_policy": "model numbers rendered only from resolved frozen fields; semantic numerical paraphrases still require human review"}


def render_report(bundle, claims, cards, status, evidence_check, queries=()):
    """Only validated LLM claims are inserted. Fixed text is clearly labelled metadata."""
    byid = {e["evidence_id"]: e for e in bundle["evidence"]}
    passages = {p["passage_id"]: (p, card) for card in cards for p in card["passages"]}
    case = bundle["case"]
    lines = [f"# {case['gene_a']}–{case['gene_b']} 解释报告", "",
             f"案例 `{bundle['case_id']}`；模型 `{MODEL}`；encoder `{ENCODER}`，E80；{case['CV']} / fold {case['fold']}。", "",
             "以下‘模型综合’段落来自实际 LLM 结构化主张；元数据、数值填充、检查与缺口由程序生成。程序检查不能证明生物语义或因果。", ""]
    sections = [("prediction", "基因对与预测"), ("model_evidence", "模型依据与解释目标"), ("interventions", "已保存干预与随机参照"),
                ("literature", "图来源与补充文献"), ("hypothesis", "带条件的机制假说"), ("limitations", "证据缺口与后续验证")]
    for section, title in sections:
        lines.extend(["## " + title, ""])
        selected = [c for c in claims if c["section"] == section]
        if not selected:
            lines.extend(["本节没有通过检查的 LLM 主张；不以模板补写分析。", ""])
        for c in selected:
            def fill(text):
                for ref in c["numeric_refs"]:
                    value = numeric_value(byid[ref["evidence_id"]], ref["field"])
                    text = text.replace("{{ref:" + ref["name"] + "}}", format(value, ".12g"))
                return text
            text = fill(c["text"])
            links = [f"[{eid}](evidence.json)" for eid in c["evidence_ids"]]
            links.extend(f"[{pid}]({passages[pid][1]['source_url']})" for pid in c["literature_passage_ids"])
            lines.extend([f"**{c['claim_id']} · {c['claim_type']} · {c['support_status']}**：{text} " + "；".join(links), "",
                          "简短依据：" + fill(c["brief_evidence_rationale"]), "",
                          "适用条件：" + fill(c["scope"]["conditions"]), ""])
            if c["intervention_set_id"]:
                lines.extend(["实际干预集合：`" + c["intervention_set_id"] + "`。", ""])
            if c["gaps_or_conflicts"]:
                lines.extend(["限制：" + fill("；".join(c["gaps_or_conflicts"])), ""])
        if section == "prediction":
            p = byid["prediction"]["values"]
            lines.extend([f"程序核验的历史记录：logit={p['logit']:.12g}；未校准 sigmoid score={p['score']:.12g}，不代表真实人群 SL 发生概率。[prediction](evidence.json)", ""])
        if section == "interventions":
            selected_sets = [r for r in bundle["evidence"] if r["game_id"] == "Game_D" and r["values"]["response"]["control_id"] == -1]
            lines.extend([f"保存了 {len(selected_sets)} 个方法/K 主集合，各自随机参照和原始响应保存在 evidence.json；展示集与路径不能借用这些响应。", "",
                          "|证据|实际集合|删除响应（logit）|匹配状态|", "|---|---|---:|---|"])
            for r in selected_sets:
                v = r["values"]["response"]
                lines.append(f"|[{r['evidence_id']}](evidence.json)|`{r['intervention_set_id']}`|{v['D_delete_signed']:.12g}|{v['matching_status']}|")
            lines.append("")
        if section == "literature":
            lines.extend(["原图来源链止于 canonical edge 的数据库标签，缺少原始 source record/PMID/DOI；补充论文不能回填原来源。[provenance](provenance.json)", ""])
            if queries:
                lines.extend(["以下为程序从真实请求日志填入的查询结果，命中数不代表支持论文数：", "",
                              "|查询ID|实际查询|状态|命中数|", "|---|---|---|---:|"])
                for query in queries:
                    q = query["query"].replace("|", "\\|").replace("\n", " ")
                    count = query.get("hit_count")
                    lines.append(f"|{query['query_id']}|{q}|{query['status']}|{count if count is not None else 'unavailable'}|")
                lines.append("")
            for card in cards:
                lines.append(f"已取得 [{card['publication_id']}: {card['title']}]({card['source_url']})，访问层级 `{card['access_level']}`；仅取得内容不等于支持本基因对。")
            if cards:
                lines.append("")
        if section == "hypothesis" and not selected:
            lines.extend(["当前没有经检查的机制假说，暂不能形成可靠机制解释。", ""])
        if section == "limitations":
            lines.extend("- " + gap for gap in bundle["gaps"])
            lines.append("")
            for q in evidence_check["scientific_quality_failures"]:
                lines.append(f"- 已保留数值检查失败：[{q['evidence_id']}](evidence.json)，不能称完整性通过。")
            lines.extend(["", "待复核：论文是否支持所述论点、物种与实验条件是否匹配、是否有独立双扰动证据；需要领域专家核对。", ""])
    lines.extend(["## 执行状态", "", f"retrieval_status={status['retrieval_status']}；llm_status={status['llm_status']}；end_to_end_real_case_passed={str(status['end_to_end_real_case_passed']).lower()}。", "",
                  "本报告为保存模型输出的解释研究记录。", ""])
    return "\n".join(lines)
