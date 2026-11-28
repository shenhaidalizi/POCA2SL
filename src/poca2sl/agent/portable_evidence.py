"""Translate new PAN explanation output to the unchanged report workflow."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

from .record_workflow import seal
from .common import AgentError, dumps, read_json, sha, within, write_json
from .interpretation.context import VERSION, term_id
from .interpretation.reader_theory import PROFILE
from .validation import validate_evidence


def _projection(data):
    if data["schema"] != "poca2sl-explanation-v1" or data["method"] != "Final-D-local":
        raise AgentError("Expected a POCA2SL Final-D-local explanation")
    gene_a, gene_b = data["genes"]
    identity = data["identity"]
    if set(identity["graph_inputs_sha256"]) != {gene_a, gene_b}:
        raise AgentError("Graph input identity does not match the two genes")
    roles = ("A", "B")
    canonical, messages, groups, endpoints = {}, {}, {}, {}
    for row in data["messages"]:
        role, index = row["endpoint"], row["index"]
        mid = f"{role}:{index}"
        binding = int(row["binding_id"])
        cid = str(binding)
        if role not in roles or row["id"] != mid or mid in messages or row["direction"] not in ("forward", "reverse"):
            raise AgentError("Invalid or duplicate graph message: " + mid)
        edge = {"head_id": row["source_id"], "head_name": row["source"],
                "head_type": row["source_type"], "tail_id": row["target_id"],
                "tail_name": row["target"], "tail_type": row["target_type"],
                "relation": row["relation"], "display_relation": row["relation"],
                "source": row.get("source_database")}
        if canonical.setdefault(cid, edge) != edge:
            raise AgentError("Conflicting canonical records for binding " + cid)
        for side in ("head", "tail"):
            if edge[f"{side}_type"] == "Gene":
                name, nid = edge[f"{side}_name"], edge[f"{side}_id"]
                if name in data["genes"]:
                    if endpoints.setdefault(name, nid) != nid:
                        raise AgentError("Ambiguous endpoint ID for " + name)
        gid = f"{role}:{binding}"
        groups.setdefault(gid, []).append(mid)
        messages[mid] = {**row, "endpoint_role": role, "mask_index": index,
                         "canonical_edge_row_id": binding, "forward_reverse_pair_id": binding}
    candidates = {row["id"]: row for row in data["candidates"]}
    picked = data["selected_groups"]
    if len(set(picked)) != len(picked) or data["layers"] != 2:
        raise AgentError("Invalid selected groups or encoder layer count")
    bound = {role: [] for role in roles}
    for cid in picked:
        group = candidates[cid]
        mid = group["message_ids"][0]
        row = messages[mid]
        role = row["endpoint_role"]
        if (set(group["message_ids"]) != set(groups[f"{role}:{row['binding_id']}"])
                or group["cost"] != data["layers"] * len(group["message_ids"])):
            raise AgentError("Selected candidate does not match a complete binding group")
        bound[role].extend(messages[mid]["mask_index"] for mid in group["message_ids"])
    count = sum(map(len, bound.values()))
    if any(len(ids) != len(set(ids)) for ids in bound.values()) or count * data["layers"] != data["budget"]:
        raise AgentError("Selected groups do not match the stated message budget")
    return canonical, messages, groups, endpoints, bound, count


def pack(explanation: Path, output: Path, assets: Path | None = None):
    raw_hash = sha(explanation)
    data = read_json(explanation)
    canonical, messages, groups, endpoints, bound, count = _projection(data)
    case_id = "PAN_" + raw_hash[:20]
    identity = {**data["identity"], "model": "POCA2SL PAN", "toolkit": "poca2sl-explain"}
    case = dict(zip(("gene_a", "gene_b"), data["genes"]))
    case.update(CV=identity["CV"], fold=identity["fold"], context="pan-cancer",
                canonical_gene_ids={gene: endpoints.get(gene) for gene in data["genes"]})
    provenance = {
        "case_id": case_id, "canonical_edges": canonical,
        "messages": [{"message_id": mid, "binding_group_id": f"{row['endpoint_role']}:{row['binding_id']}",
                      "canonical_edge_row_id": row["canonical_edge_row_id"]}
                     for mid, row in messages.items()],
        "binding_groups": [{"binding_group_id": key, "complete_members": members}
                           for key, members in groups.items()],
        "breaks": ["Only canonical edge records provided by the graph asset are available."],
    }
    gaps = ["Matched controls and field- or pair-operator-level attributions were not run for this input."]
    prediction = data["prediction"]
    logit = prediction["full_logit"]
    sigmoid = math.exp(-abs(logit))
    score = 1 / (1 + sigmoid) if logit >= 0 else sigmoid / (1 + sigmoid)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(explanation, output / "source_explanation.json")
    source = {"path": "source_explanation.json", "sha256": raw_hash, "size_bytes": explanation.stat().st_size}
    snapshots, evidence = {}, []

    def add(eid, game, values, *, baseline=None, role=None, function="F_native",
            quality="not_checked", set_id=None, data_kind="actual_saved_forward"):
        rel = f"raw_snapshots/{eid}.json"
        write_json(output / rel, {"source": source, "rows": [{"row_index": 0, "record": values}]})
        snapshots[eid] = {"path": rel, "sha256": sha(output / rel), "original": source}
        evidence.append({"evidence_id": eid, "case_id": case_id, "game_id": game,
                         "target_id": "pair_logit", "target_expression": "PAN SL predictor logit",
                         "numerical_function": function, "unit": "logit", "baseline": baseline,
                         "endpoint": role, "partner_context": "average_of_0_and_1" if role else None,
                         "quality_status": quality, "intervention_set_id": set_id, "identity": identity,
                         "applicability": "this_case_only", "data_kind": data_kind, "values": values,
                         "source_refs": [{"source_id": eid, "snapshot_index": 0, "values_pointer": None}]})

    add("case_manifest", "metadata", case, data_kind="derived_arithmetic")
    add("prediction", "prediction", {"logit": logit, "score": score})
    add("message_scores", "message_IG", {"rows": list(messages.values())}, function="F_IG",
        baseline="all_zero_message_gate", data_kind="attribution_estimate")
    for role in ("A", "B"):
        topology = data["endpoint_topology"]["signed_contribution"][role]
        integral = math.fsum(row["ig_average"] for row in messages.values() if row["endpoint_role"] == role)
        residual = integral - topology
        if not math.isclose(residual, data["ig_completeness_residual"][role], abs_tol=1e-10):
            raise AgentError("Endpoint IG sum differs from the explanation")
        passed = abs(residual) <= 0.002
        add(f"endpoint_{role}_completeness", "endpoint_IG",
            {"mean_integral": integral, "mean_topology_delta": topology,
             "mean_signed_residual": residual, "mean_pass_2e_minus_3": passed},
            role=role, function="F_IG", baseline="all_zero_message_gate",
            quality="passed" if passed else "failed", data_kind="attribution_estimate")
    modality = data["modality_attribution"]
    if modality is not None:
        names = {"kg": "KG", "tcga": "TCGA_stats", "poe": "TCGA_PoE",
                 "depmap": "DepMap", "ppi": "PPI", "pathway": "Pathway"}
        values = {"shap_" + name: modality["signed_shapley"][key] for key, name in names.items()}
        values["base_logit"], values["prediction_logit_replayed"] = modality["base_logit"], modality["full_logit"]
        values["completeness_error"] = abs(math.fsum(modality["signed_shapley"].values())
                                           - (modality["full_logit"] - modality["base_logit"]))
        add("modality_shapley", "modality_Exact_Group_Shapley", values, baseline="TRAIN_MEAN_EMBEDDING")
    else:
        gaps.append("No modality reference was available for the selected head.")
    budget = data["budget"]
    same = {"method": "Final-D-local", "target_id": "pair_logit", "K": budget,
            "control_id": -1, "matching_status": "not_run"}
    add("deletion", "Game_D", {
        "set": {**same, "B_occurrences": budget, "n_layers": data["layers"],
                "budget_semantics": data["budget_unit"], "bound_indexes_json": dumps(bound)},
        "response": {**same, "actual_deleted_directed_messages": count, "full_logit": logit,
                     "deleted_logit": prediction["deleted_logit"], "empty_logit": prediction["empty_logit"],
                     "inserted_logit": prediction["kept_logit"], "D_delete_signed": prediction["deletion_signed"],
                     "D_insert_signed": prediction["kept_logit"] - prediction["empty_logit"]},
    }, set_id=f"Final-D-local-B{budget}", baseline="physical_graph_intervention")
    bundle = {"case_id": case_id, "identity": identity, "case": case, "data_kind": "portable_inference",
              "identity_checks": [{"check": "graph_message_and_budget_contract", "passed": True}],
              "dependencies": [source], "evidence": evidence, "snapshots": snapshots, "gaps": gaps,
              "contracts": {}, "target_definition": {"positive_class": "explicit SL label", "target_id": "pair_logit"}}
    checked = validate_evidence(bundle, output, provenance)
    if not checked["passed"]:
        raise AgentError("Invalid portable evidence: " + ", ".join(checked["errors"]))
    write_json(output / "evidence.json", bundle)
    write_json(output / "provenance.json", provenance)
    write_json(output / "target_contract_review.json", {"F_IG": {
        "mapping_status": "semantic_target_supported", "scalar_target": "pair_logit",
        "mapping_scope": "gated pair logit; not numerical equivalence to physical deletion",
        "source_records": [],
    }})
    terms = {}
    if assets is not None and (assets / "knowledge/terms.json").is_file():
        available = read_json(assets / "knowledge/terms.json")
        ids = {term_id(c[key]) for c in canonical.values() for key in ("head_id", "tail_id")}
        for tid in sorted(ids & available.keys()):
            row = available[tid]
            relative = Path("knowledge/raw") / Path(row["raw_path"]).name
            source_path = within(assets, row["raw_path"])
            if sha(source_path) != row["raw_sha256"]:
                raise AgentError("Ontology record checksum mismatch: " + tid)
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and sha(target) != row["raw_sha256"]:
                raise AgentError("Duplicate ontology file name for different records")
            shutil.copyfile(source_path, target)
            terms[tid] = {**row, "run_raw_path": str(relative)}
    write_json(output / "knowledge/terms.json", terms)
    write_json(output / "run_manifest.json", {"schema_version": VERSION, "case_id": case_id,
               "mode": "portable_sealed_evidence", "config": default_config()})
    seal(output)


def default_config():
    return {
        "workflow_version": VERSION, "reader_profile": PROFILE, "hypothesis_refinement": True,
        "report_focus_rule": {"low_score_max": 0.01, "high_score_min": 0.99},
        "llm": {"api": "responses", "mode": "native_tools", "max_tokens_parameter": "max_completion_tokens",
                "http_timeout_seconds": 180, "reasoning_effort": "medium"},
        "literature": {"provider": "europe_pmc", "page_size": 5, "min_interval_seconds": 1.0,
                       "http_timeout_seconds": 25, "retries": 1, "max_fulltext_bytes": 10000000},
        "budgets": {"max_tool_decisions": 4, "max_queries": 6, "max_publications": 8,
                    "max_http_requests": 16, "max_revisions": 2, "max_llm_calls": 8,
                    "max_output_tokens_per_call": 16000, "max_input_tokens_per_call": 140000,
                    "max_tokens": 350000, "timeout_seconds": 1800},
    }
