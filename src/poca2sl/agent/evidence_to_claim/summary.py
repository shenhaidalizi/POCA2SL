"""Typed, reproducible summaries of frozen evidence. Standard-library arithmetic only."""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict

from ..common import AgentError, dumps

VERSION = "CSKGSL_AGENT_EVIDENCE_TO_CLAIM_v1"
BRANCH_FIELDS = ["KG", "TCGA_stats", "TCGA_PoE", "DepMap", "PPI", "Pathway"]


def output_direction(value):
    return "升高" if value > 0 else "降低" if value < 0 else "不变"


def make_summary(bundle, provenance):
    byid = {e["evidence_id"]: e for e in bundle["evidence"]}
    quantities, derived, issues = {}, [], []

    def quantity(e, name, value, kind, source_fields=(), formula=None, operands=None,
                 operation=None, baseline=None, unit=None, set_id=None):
        qid = e["evidence_id"] + "." + name
        quantities[qid] = {
            "quantity_id": qid, "value": value, "quantity_type": kind,
            "data_kind": "derived_arithmetic" if formula else "saved_value",
            "evidence_id": e["evidence_id"], "case_id": bundle["case_id"],
            "target_id": e["target_id"], "target_scale": unit or e["unit"],
            "game_id": e["game_id"], "numerical_function": e["numerical_function"],
            "operation": operation, "intervention_set_id": set_id or e["intervention_set_id"],
            "context": {"identity": bundle["identity"], "endpoint": e["endpoint"], "partner_context": e["partner_context"]},
            "baseline": baseline if baseline is not None else e["baseline"],
            "source_fields": [{"evidence_id": e["evidence_id"], "field": x} for x in source_fields],
            "formula": formula, "operands": operands or [], "quality_status": e["quality_status"],
        }
        if formula:
            derived.append(qid)
        return qid

    p = byid["prediction"]
    prediction = {k: quantity(p, k, p["values"].get(k), "absolute_output", ["/values/" + k],
                              unit="logit" if k == "logit" else "uncalibrated_sigmoid_score") for k in ["logit", "score"]}
    shapley = []
    for e in byid.values():
        if e["game_id"] != "modality_Exact_Group_Shapley":
            continue
        v = e["values"]
        refs = {k: quantity(e, k, v.get(k), "absolute_output" if k in ["base_logit", "prediction_logit_replayed"] else "completeness_residual", ["/values/" + k])
                for k in ["base_logit", "prediction_logit_replayed", "completeness_error"]}
        contributions = {k: quantity(e, "shap_" + k, v.get("shap_" + k), "shapley_contribution", ["/values/shap_" + k]) for k in BRANCH_FIELDS}
        valid = all(isinstance(v.get("shap_" + k), (int, float)) for k in BRANCH_FIELDS)
        valid = valid and all(isinstance(v.get(k), (int, float)) for k in ["base_logit", "prediction_logit_replayed"])
        status = "not_checked"
        if valid:
            vals = [v["shap_" + k] for k in BRANCH_FIELDS]
            for name, sign in [("positive_sum", 1), ("negative_sum", -1)]:
                operands = [contributions[k] for k in BRANCH_FIELDS if v["shap_" + k] * sign > 0]
                refs[name] = quantity(e, name, math.fsum(quantities[x]["value"] for x in operands), "within_game_sum", formula="fsum(operands)", operands=operands)
            residual = v["base_logit"] + math.fsum(vals) - v["prediction_logit_replayed"]
            refs["recomputed_residual"] = quantity(e, "recomputed_residual", residual, "completeness_residual",
                formula="baseline + fsum(six contributions) - full", operands=[refs["base_logit"], *contributions.values(), refs["prediction_logit_replayed"]])
            status = "passed" if abs(residual) <= 1e-7 else "failed"
        shapley.append({"evidence_id": e["evidence_id"], "baseline": e["baseline"], "numerical_function": e["numerical_function"],
                        "historical_quality_status": e["quality_status"], "recheck_status": status, "quantities": refs, "contributions": contributions})

    messages = byid.get("message_scores", {}).get("values", {}).get("rows", [])
    message_map = {(m["endpoint_role"], m["mask_index"]): m for m in messages}
    group_members = defaultdict(list)
    for m in messages:
        group_members[(m["endpoint_role"], m["forward_reverse_pair_id"])].append(m["mask_index"])

    def members(e):
        bound = json.loads(e["values"]["set"]["bound_indexes_json"])
        return bound, {(role, message_map[(role, i)]["forward_reverse_pair_id"]) for role, ids in bound.items() for i in ids}

    def match_vector(e):
        counts = Counter()
        s = e["values"]["set"]
        if "B_occurrences" in s:
            bound, groups = members(e)
            for role, gid in sorted(groups):
                rows = [message_map[(role,i)] for i in group_members[(role,gid)]]
                if not set(group_members[(role,gid)]).issubset(bound[role]):
                    raise AgentError("partial_Final_binding_group")
                types = []
                for m in rows:
                    c = provenance["canonical_edges"][str(m["canonical_edge_row_id"])]
                    a,b = (c["head_type"],c["tail_type"]) if m["direction"]=="forward" else (c["tail_type"],c["head_type"])
                    types.extend([(m["relation_group"],int(m["hop_to_endpoint"]),int(m["degree_match_bucket"]),a,b)]*s["n_layers"])
                counts[json.dumps([role,len(rows)*s["n_layers"],sorted(types)],sort_keys=True,separators=(',',':'),ensure_ascii=False)] += 1
            return counts
        for ix in json.loads(e["values"]["set"]["raw_indexes_json"]):
            m = messages[ix]
            c = provenance["canonical_edges"][str(m["canonical_edge_row_id"])]
            a, b = (c["head_type"], c["tail_type"]) if m["direction"] == "forward" else (c["tail_type"], c["head_type"])
            counts[(m["endpoint_role"], m["relation_group"], m["hop_to_endpoint"], m["degree_match_bucket"], a, b,
                    len(group_members[(m["endpoint_role"], m["forward_reverse_pair_id"])]))] += 1
        return counts

    interventions = []
    all_d = [e for e in byid.values() if e["game_id"] == "Game_D"]
    for e in all_d:
        r, s = e["values"]["response"], e["values"]["set"]
        if r["control_id"] != -1:
            continue
        eid = e["evidence_id"]
        q = {}
        for field in ["full_logit", "deleted_logit", "empty_logit", "inserted_logit"]:
            q[field] = quantity(e, field, r.get(field), "absolute_output", ["/values/response/" + field],
                               operation=field.removesuffix("_logit"), baseline="absolute_output", unit="logit")
        for name, field, operation, baseline in [("deletion_response", "D_delete_signed", "delete", "full_logit"),
                                                 ("insertion_response", "D_insert_signed", "insert", "empty_logit")]:
            q[name] = quantity(e, name, r.get(field), name, ["/values/response/" + field], operation=operation, baseline=q[baseline], unit="logit")
        q["delete_output_delta"] = quantity(e, "delete_output_delta", r["deleted_logit"] - r["full_logit"], "delete_output_delta",
            formula="deleted_logit - full_logit", operands=[q["deleted_logit"], q["full_logit"]], operation="delete", baseline=q["full_logit"], unit="logit")
        bound, groups = members(e)
        final_budget = "B_occurrences" in s
        q["K"] = quantity(e, "K", r["K"], "layer_expanded_occurrence_budget" if final_budget else "raw_message_budget", ["/values/response/K"], unit="layer_expanded_directed_message_occurrences" if final_budget else "raw_directed_message_occurrences_before_binding")
        q["bound_groups"] = quantity(e, "bound_groups", len(groups), "binding_group_count", ["/values/set/bound_indexes_json"],
                                      formula="count(unique(endpoint, forward_reverse_pair_id) of bound members)", unit="endpoint_specific_binding_groups")
        q["bound_messages"] = quantity(e, "bound_messages", r["actual_deleted_directed_messages"], "bound_message_count",
                                        ["/values/response/actual_deleted_directed_messages"], unit="directed_message_occurrences")
        accepted, excluded = [], []
        no_controls = bundle.get("data_kind") == "portable_inference"
        expected = None if no_controls else match_vector(e)
        stored_vector = None if no_controls else Counter(json.loads(s["selected_profile_counts_json"])) if final_budget else Counter({tuple(x[k] for k in bundle["contracts"]["random_controls"]["matching_vector"]): x["n_raw"]
                                 for x in json.loads(s["selected_match_vector_json"])})
        if expected != stored_vector:
            issues.append(eid + ":selected_match_vector_mismatch")
        for control in all_d:
            cr, cs = control["values"]["response"], control["values"]["set"]
            if cr["control_id"] < 0 or cr["method"] != r["method"] or cr["K"] != r["K"]:
                continue
            reasons = []
            if any(control[k] != e[k] for k in ["identity", "case_id", "target_id", "game_id", "numerical_function", "baseline"]):
                reasons.append("target_context_contract_mismatch")
            if any(cr[k] != r[k] for k in ["target_id", "full_logit", "empty_logit", "matching_status"]):
                reasons.append("response_context_mismatch")
            if match_vector(control) != expected or expected != stored_vector:
                reasons.append("strict_joint_structural_match_failed")
            if members(control)[0] == bound:
                reasons.append("identical_to_primary")
            if reasons:
                excluded.append({"evidence_id": control["evidence_id"], "reasons": reasons})
            else:
                accepted.append(control)
        control_refs = [x["evidence_id"] for x in accepted]
        q["random_count"] = quantity(e, "random_count", len(accepted), "matched_reference_count", formula="len(matched_reference_ids)", operands=control_refs, unit="distinct_saved_sets")
        stats = {}
        for name, field in [("deletion_response", "D_delete_signed"), ("insertion_response", "D_insert_signed")]:
            vals = [x["values"]["response"][field] for x in accepted]
            refs = [{"evidence_id": x["evidence_id"], "field": "/values/response/" + field} for x in accepted]
            stat = {"reference_values": vals, "reference_fields": refs, "quantity_ids": {}}
            if vals:
                functions = {"min": min(vals), "max": max(vals), "mean": math.fsum(vals) / len(vals),
                             "mean_abs": math.fsum(abs(x) for x in vals) / len(vals),
                             "less_than_main": sum(x < r[field] for x in vals), "equal_to_main": sum(x == r[field] for x in vals),
                             "abs_main_minus_mean_abs": abs(r[field]) - math.fsum(abs(x) for x in vals) / len(vals)}
                for key, val in functions.items():
                    stat["quantity_ids"][key] = quantity(e, "random_" + name + "_" + key, val, "random_descriptive_statistic",
                        formula=key + " over frozen strictly matched references; exact ties; no p value", operands=refs,
                        operation="delete" if name == "deletion_response" else "insert", baseline=q["full_logit" if name == "deletion_response" else "empty_logit"],
                        unit="count" if key in ["less_than_main", "equal_to_main"] else "logit")
            stats[name] = stat
        interventions.append({"evidence_id": eid, "set_id": e["intervention_set_id"], "method": r["method"], "quantities": q,
            "delete_output_direction": output_direction(r["deleted_logit"] - r["full_logit"]),
            "insert_output_direction": output_direction(r["inserted_logit"] - r["empty_logit"]),
            "matching_status": r["matching_status"], "matching_definition": {"status": "not_run"} if no_controls else {"unit":"bound-group structural profiles with layer-expanded occurrences", "sampling":"uniform without replacement from exact profile space, excluding selected set; up to 100"} if final_budget else bundle["contracts"]["random_controls"],
            "matched_reference_ids": control_refs, "excluded_references": excluded, "random_statistics": stats,
            "bound_members": bound, "binding_group_ids": [f"{a}:{b}" for a,b in sorted(groups)],
            "member_locator": {"evidence_id": eid, "field": "/values/set/bound_indexes_json"},
            "K_definition": s["budget_semantics"] if final_budget else bundle["contracts"]["ranking_binding"]["budget"],
            "random_scope": "conditional saved structural reference pool; not independent biology, not method ranking"})

    quality = []
    for e in byid.values():
        if e["game_id"] not in ["message_IG", "endpoint_IG", "F_feature"] or "rows" in e["values"]:
            continue
        if "completeness" not in e["evidence_id"]:
            continue
        refs = {}
        for key, val in e["values"].items():
            if ("residual" in key or key in ["integral", "mean_integral", "topology_delta", "mean_topology_delta"]) and isinstance(val, (int, float)) and not isinstance(val, bool):
                refs[key] = quantity(e, key, val, "quality_measure", ["/values/" + key])
        quality.append({k:e[k] for k in ["evidence_id", "target_id", "game_id", "endpoint", "partner_context", "baseline", "numerical_function", "quality_status"]} | {"quantities": refs})

    graph = []
    for role in sorted({m["endpoint_role"] for m in messages}):
        for direction in [1, -1]:
            candidates = [(i,m) for i,m in enumerate(messages) if m["endpoint_role"] == role and m["ig_average"] * direction > 0]
            for i,m in sorted(candidates, key=lambda im: (-abs(im[1]["ig_average"]), im[1]["mask_index"]))[:3]:
                c = provenance["canonical_edges"][str(m["canonical_edge_row_id"])]
                qid = quantity(byid["message_scores"], "row_"+str(i)+"_ig_average", m["ig_average"], "message_IG",
                               [f"/values/rows/{i}/ig_average"])
                quantities[qid]["context"].update(endpoint=role,partner_context="average_of_0_and_1")
                graph.append({"evidence_id": "message_scores", "row_index": i, "endpoint": role,
                    "binding_group_id": f"{role}:{m['forward_reverse_pair_id']}", "canonical_edge_id": str(m["canonical_edge_row_id"]),
                    "canonical": c, "model_message_direction": m["direction"], "directed_relation": m["directed_relation"],
                    "quantity_id": qid, "quality_record_ids": [x["evidence_id"] for x in quality if x["endpoint"] == role and x["game_id"] in ["message_IG", "endpoint_IG"]],
                    "original_record_id": None, "publication_id": None})
    feature_groups = defaultdict(list)
    for i,row in enumerate(byid.get("feature_values", {}).get("values", {}).get("rows", [])):
        feature_groups[(row["source"], row["baseline"], row["endpoint_role"])].append((i,row))
    features = []
    for group, rows in sorted(feature_groups.items()):
        for i,row in sorted(rows, key=lambda ir: (-abs(ir[1]["attribution_logit"]), ir[0]))[:2]:
            qid = quantity(byid["feature_values"], "row_"+str(i), row["attribution_logit"], "feature_attribution", [f"/values/rows/{i}/attribution_logit"])
            quantities[qid]["context"].update(endpoint=group[2],partner_context=None)
            quantities[qid]["baseline"] = group[1]
            features.append({"row_index": i, "source": group[0], "baseline": group[1], "endpoint": group[2], "field": row["field"], "quantity_id": qid})
    return {"schema_version": VERSION, "case_id": bundle["case_id"], "case": bundle["case"], "identity": bundle["identity"],
            "prediction": prediction, "target_definition": bundle.get("target_definition", {"status": "unavailable", "sign_policy": "original target and signs preserved for every label"}),
            "shapley": shapley, "interventions": interventions, "quality": quality, "important_graph_records": graph,
            "feature_records": features, "quantities": quantities, "derived_quantity_ids": derived,
            "unavailable": [{"evidence_id":e["evidence_id"], "reason":e["values"]} for e in byid.values() if e["data_kind"] == "unavailable"],
            "gaps": bundle["gaps"], "summary_checks": {"passed": not issues, "errors": issues}}


def packet(summary, topic, evidence_id=None):
    """Small self-contained observations; full operand lists stay on disk and queryable."""
    if topic == "overview":
        content = {k:summary[k] for k in ["case_id", "case", "identity", "prediction", "target_definition", "shapley", "quality", "important_graph_records", "unavailable", "gaps"]}
        content["interventions"] = [{k:x[k] for k in ["evidence_id", "set_id", "method", "quantities", "delete_output_direction", "insert_output_direction", "matching_status"]} |
            {"random_statistics": {n: y["quantity_ids"] for n,y in x["random_statistics"].items()}} for x in summary["interventions"]]
        content["shapley_index"] = [{"evidence_id":x["evidence_id"],"baseline":x["baseline"]} for x in content["shapley"]]
        content["shapley"] = [x for x in content["shapley"] if x["baseline"]=="TRAIN_MEAN_EMBEDDING"]
        content["quality"] = [x for x in content["quality"] if x["game_id"] in ["message_IG","endpoint_IG"]]
        content["feature_records_available"] = len(summary["feature_records"])
        content["intervention_index"] = [{"evidence_id":x["evidence_id"],"set_id":x["set_id"]} for x in content["interventions"]]
        by_method = {}
        for x in content["interventions"]:
            old = by_method.get(x["method"])
            if old is None or summary["quantities"][x["quantities"]["K"]]["value"] > summary["quantities"][old["quantities"]["K"]]["value"]:
                by_method[x["method"]] = x
        content["interventions"] = list(by_method.values())
        content["overview_selection"] = "largest saved K per selection method; important messages: greatest absolute positive and negative per endpoint; full records queryable; no outcome-based case selection"
        selected_graph = {}
        for g in content["important_graph_records"]:
            value = summary["quantities"][g["quantity_id"]]["value"]
            selected_graph.setdefault((g["endpoint"],value>0),g)
        content["important_graph_records"] = list(selected_graph.values())
    elif topic in ["shapley", "quality", "important_graph_records", "feature_records"]:
        content = {topic:[x for x in summary[topic] if evidence_id is None or x.get("evidence_id")==evidence_id]}
    elif topic == "interventions":
        items = [x for x in summary["interventions"] if evidence_id is None or x["evidence_id"] == evidence_id]
        if not items:
            raise AgentError("unknown_intervention")
        if evidence_id is None:
            return {"intervention_index":[{"evidence_id":x["evidence_id"],"set_id":x["set_id"],
                         "matching_status":x["matching_status"],"matched_reference_count":len(x["matched_reference_ids"]),
                         "deletion_direction":x["delete_output_direction"],"insertion_direction":x["insert_output_direction"]} for x in items],
                    "note":"Largest saved K per method already in initial_evidence with exact D/I and random statistics. Request one evidence_id for complete set detail. Full numerical operand lists stay in evidence_summary.json."}
        content = {"interventions": [{k:v for k,v in x.items() if k not in ["random_statistics","matching_definition","matched_reference_ids"]} |
            {"random_statistics":{n:{"quantity_ids":y["quantity_ids"],
                                      "operand_locator":"evidence_summary.json#/interventions; reference_fields and matched_reference_ids"}
                                  for n,y in x["random_statistics"].items()},
             "matching_definition":x["matching_definition"]["matching_vector"]} for x in items]}
    elif topic == "quantity":
        if evidence_id not in summary["quantities"]:
            raise AgentError("unknown_quantity")
        return summary["quantities"][evidence_id]
    else:
        raise AgentError("unknown_summary_topic")
    serialized = dumps(content)
    content["quantity_values"] = {k:{"value":v["value"], "quantity_type":v["quantity_type"], "unit":v["target_scale"],"evidence_id":v["evidence_id"]} |
                                  ({"definition":"|main response| - mean(|random response|); NOT the main magnitude or abs(mean(random)); signed difference"} if k.endswith("_abs_main_minus_mean_abs") else {}) |
                                  ({"definition":"count(random response < main response); NOT count of opposite signs"} if k.endswith("_less_than_main") else {})
                                  for k,v in summary["quantities"].items() if '"'+k+'"' in serialized}
    return content
