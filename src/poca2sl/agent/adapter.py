"""Read-only Phase2B/2C adapter. Never imports scientific model/runtime modules."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from .common import AgentError, IdentityError, clean, read_json, sha, within, write_json
from .contracts import BRANCHES, ENCODER, MODEL, RULES, TOOLKIT

B = Path("artifacts/cskgsl_phase2b_explanation_coverage_baseline_validation_v1")
C = Path("artifacts/cskgsl_phase2c_publication_visualization_metrics_v1")
F = Path("artifacts/cskgsl_paper_main_model_finalization_v1")


class Adapter:
    def __init__(self, root, out=None, evidence_root=None):
        self.root = Path(root).resolve()
        self.B = self.C = Path(evidence_root) if evidence_root else None
        if evidence_root:
            resolved = within(self.root, evidence_root)
            if not resolved.is_relative_to(self.root / "artifacts/cskgsl_clinical_seven_agent_v1/science"):
                raise AgentError("unapproved_explanation_evidence_root")
            self.B = self.C = resolved.relative_to(self.root)
        else:
            self.B, self.C = B, C
        self.out = Path(out) if out else None
        self.dependencies = {}
        self.snapshots = {}
        self.items = []
        self.identity_checks = []

    def path(self, path):
        p = within(self.root, path)
        if not any(p.is_relative_to(self.root / x) for x in ("artifacts", "data", "configs")):
            raise AgentError("unapproved_asset")
        return p

    def track(self, path, expected=None):
        p = self.path(path)
        key = str(p.relative_to(self.root))
        if key not in self.dependencies:
            self.dependencies[key] = {"path": key, "sha256": sha(p), "size_bytes": p.stat().st_size}
        if expected and self.dependencies[key]["sha256"] != expected:
            raise IdentityError("hash_mismatch:" + key)
        return self.dependencies[key]

    def check(self, name, condition):
        self.identity_checks.append({"check": name, "passed": bool(condition)})
        if not condition:
            raise IdentityError(name)

    def json(self, path, expected=None):
        self.track(path, expected)
        return read_json(self.path(path))

    def table(self, path, expected=None):
        self.track(path, expected)
        p = self.path(path)
        return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, sep="\t" if p.suffix == ".tsv" else ",", float_precision="round_trip")

    def freeze(self, name, path, frame):
        """Freeze selected source rows, keeping positional source indices and all fields."""
        if name in self.snapshots:
            return name
        dep = self.track(path)
        data = {"source": dep, "rows": [{"row_index": int(i), "record": clean(r.to_dict())} for i, r in frame.iterrows()]}
        relative = "raw_snapshots/" + name + ".json"
        write_json(self.out / relative, data)
        self.snapshots[name] = {"path": relative, "sha256": sha(self.out / relative), "original": dep}
        return name

    def item(self, eid, kind, game, values, source_id=None, source_index=None, *,
             baseline=None, endpoint=None, partner=None, quality="not_checked", function=None,
             target="pair_logit", unit="logit", set_id=None, extra_refs=None):
        refs = []
        if source_id:
            refs.append({"source_id": source_id, "snapshot_index": source_index,
                         "values_pointer": "", "field_locator": "record (all original fields retained)"})
        refs.extend(extra_refs or [])
        record = {"evidence_id": eid, "case_id": self.target["target_id"], "data_kind": kind,
                  "game_id": game, "target_id": target, "target_expression": target,
                  "unit": unit, "baseline": baseline, "endpoint": endpoint, "partner_context": partner,
                  "numerical_function": function, "quality_status": quality, "intervention_set_id": set_id,
                  "identity": self.identity, "applicability": "frozen PAN fold-specific test pair; no biological causality claim",
                  "source_refs": refs, "values": clean(values)}
        self.items.append(record)
        return record

    def inspect(self):
        protocol = self.json(self.B / "phase2b_protocol.json")
        release = self.json(self.B / "tool_release_manifest.json")
        reg = self.json(F / "paper_model_registry_v2.json")
        self.check("target_registry_identity", reg["proposed_model"] == MODEL and reg["kg_encoder"] == ENCODER and reg["selected_encoder_lineage"] == "E80")
        self.check("toolkit_identity", release["toolkit"] == TOOLKIT and release["paper_model"] == MODEL and release["kg_encoder"] == ENCODER)
        cohort = self.table(self.B / "cohort_manifest.tsv", protocol["cohort_manifest_sha256"])
        rows = []
        for pos, row in cohort.iterrows():
            w = self.path(self.B / "_work" / row.target_id)
            rows.append({"manifest_position": int(pos), "case_id": row.target_id, "gene_a": row.gene_a, "gene_b": row.gene_b,
                         "prediction_exists": self.path(row.archive_prediction_path).exists(),
                         "saved_explanation_exists": (w / "main/status.json").exists(),
                         "identity_alignment": "requires build-evidence hash and row checks"})
        return {"case_order": "physical cohort_manifest.tsv row order; no score/literature selection",
                "model": MODEL, "encoder": ENCODER, "toolkit": TOOLKIT, "cases": rows,
                "workspace_git": "no .git metadata at project root", "identity_checks": self.identity_checks}

    def build(self, case_id):
        if not self.out:
            raise AgentError("output_directory_required")
        self.out.mkdir(parents=True, exist_ok=True)
        reg = self.json(F / "paper_model_registry_v2.json")
        protocol = self.json(self.B / "phase2b_protocol.json")
        release = self.json(self.B / "tool_release_manifest.json")
        assets = self.json(self.C / "asset_resolution.json")
        cohort = self.table(self.B / "cohort_manifest.tsv", protocol["cohort_manifest_sha256"])
        selected = cohort[cohort.target_id.eq(case_id)]
        if len(selected) != 1:
            raise AgentError("case_not_in_real_frozen_manifest:" + case_id)
        self.target = clean(selected.iloc[0].to_dict())
        t = self.target
        self.check("model_encoder_lineage", (reg["proposed_model"], reg["kg_encoder"], reg["selected_encoder_lineage"]) == (MODEL, ENCODER, "E80"))
        self.check("toolkit_identity", (release["toolkit"], release["paper_model"], release["kg_encoder"]) == (TOOLKIT, MODEL, ENCODER))
        self.track(self.B / "phase2b_protocol.json", release["phase2b_protocol_sha256"])
        self.track(F / "paper_checkpoint_manifest.tsv", protocol["checkpoint_manifest_sha256"])
        head = F / "paper_full_runs" / MODEL / t["CV"] / f"fold_{t['fold']}" / "best_checkpoint.pt"
        self.track(head, protocol["fold_head_sha256"][str(head)])
        self.track(reg["kg_checkpoint"], reg["kg_checkpoint_sha256"])
        checkpoint_rows = self.table(F / "paper_checkpoint_manifest.tsv")
        encoder_row = checkpoint_rows[checkpoint_rows.target.eq(reg["kg_checkpoint"])]
        self.check("encoder_manifest_to_registry", len(encoder_row) == 1 and encoder_row.iloc[0].sha256 == reg["kg_checkpoint_sha256"])
        for key in ["canonical_edges", "canonical_nodes", "feature_manifest"]:
            self.track(assets[key]["path"], assets[key]["sha256"])
        self.identity = {"model": MODEL, "encoder": ENCODER, "encoder_lineage": "E80", "toolkit": TOOLKIT,
                         "CV": t["CV"], "fold": t["fold"], "head_sha256": self.track(head)["sha256"],
                         "encoder_file_sha256": reg["kg_checkpoint_sha256"],
                         "checkpoint_manifest_sha256": protocol["checkpoint_manifest_sha256"],
                         "graph_sha256": assets["canonical_edges"]["sha256"],
                         "input_manifest_sha256": assets["feature_manifest"]["sha256"],
                         "prediction_sha256": t["archive_prediction_sha256"],
                         "archive_row_id": t["archive_row_id"], "batch_start": t["archive_batch_start"],
                         "batch_length": t["archive_batch_length"], "batch_position": t["archive_target_position"]}
        sid = self.freeze("case_manifest", self.B / "cohort_manifest.tsv", selected)
        self.item("case_manifest", "actual_saved_forward", "identity", t, sid, 0, unit="metadata", quality="passed", target="case_identity")
        pred = self.table(t["archive_prediction_path"], t["archive_prediction_sha256"])
        pred = pred.iloc[[int(t["archive_row_id"])]]
        pr = clean(pred.iloc[0].to_dict())
        self.check("prediction_case_head_context", all(pr[k] == t[k] for k in ["gene_a", "gene_b", "CV", "fold", "pair_key"]) and pr["method"] == MODEL and pr["row_id"] == t["archive_row_id"])
        self.check("prediction_logit", abs(pr["logit"] - t["archive_logit"]) <= 1e-7)
        sid = self.freeze("prediction", t["archive_prediction_path"], pred)
        self.item("prediction", "actual_saved_forward", "prediction", pr, sid, 0, function="F_native", quality="passed", unit="logit and uncalibrated sigmoid score")
        w = self.B / "_work" / case_id
        status = self.json(w / "main/status.json")
        k = status["key"]
        self.check("main_saved_identity", status["status"] == "finished" and k["target_id"] == case_id and
                   k["head_sha256"] == self.identity["head_sha256"] and k["encoder_sha256"] == protocol["checkpoint_manifest_sha256"] and
                   k["archive_prediction_sha256"] == t["archive_prediction_sha256"] and k["protocol_sha256"] == self.track(self.B / "phase2b_protocol.json")["sha256"] and
                   (k["batch_start"], k["batch_length"], k["batch_position"]) == (t["archive_batch_start"], t["archive_batch_length"], t["archive_target_position"]))
        for name, digest in status["outputs"].items():
            self.track(w / "main" / name, digest)
        numerical = self.json(self.B / "numerical_contract.json", protocol["numerical_contract_sha256_local"])
        ranking = self.json(self.B / "ranking_and_binding_contract.json", protocol["ranking_contract_sha256"])
        random_contract = self.json(self.B / "random_control_contract.json", protocol["random_control_contract_sha256"])
        for name, game, function in [("archive_replay.csv", "native_replay", "F_native"),
                                     ("ig_context_completeness.csv", "message_IG", "F_IG"),
                                     ("ig_endpoint_completeness.csv", "endpoint_IG", "F_IG"),
                                     ("precision_bridge.csv", "precision_bridge", "F_native_vs_F_IG")]:
            data = self.table(w / "main" / name)
            sid = self.freeze(name[:-4], w / "main" / name, data)
            for j, (_, row) in enumerate(data.iterrows()):
                r = clean(row.to_dict())
                self.check("record_case:" + sid + str(j), r["target_id"] == case_id)
                flag = r.get("pass_2e_minus_3", r.get("mean_pass_2e_minus_3", r.get("identity_pass")))
                quality = "not_checked" if flag is None else "passed" if flag else "failed"
                self.item(f"{sid}_{j}", "attribution_estimate" if "IG" in game else "actual_saved_forward", game, r, sid, j,
                          function=function, endpoint=r.get("endpoint_role"), partner=r.get("partner_context", "average_of_0_and_1" if game == "endpoint_IG" else None),
                          quality=quality, baseline="all_zero_message_gate" if "IG" in game else None)
        shp = self.table(self.B / "cohort_modality_shapley.parquet", release["reused_modality_shapley_sha256"])
        shp = shp[shp.target_id.eq(case_id)]
        sid = self.freeze("shapley", self.B / "cohort_modality_shapley.parquet", shp)
        for j, (_, row) in enumerate(shp.iterrows()):
            r = clean(row.to_dict())
            self.check("shapley_identity_" + str(j), r["CV"] == t["CV"] and r["fold"] == t["fold"] and r["archive_row_id"] == t["archive_row_id"] and
                       r["gene_a_shapley"] == t["gene_a"] and r["gene_b_shapley"] == t["gene_b"] and abs(r["prediction_logit_replayed"] - pr["logit"]) <= 1e-7)
            self.item(f"shapley_{j}", "attribution_estimate", "modality_Exact_Group_Shapley", r, sid, j,
                      baseline=r["baseline_type"], function="F_native", quality="passed" if abs(r["completeness_error"]) <= 1e-7 else "failed")
        messages = self.table(w / "main/method_edge_scores.parquet")
        self.check("unique_message_keys", len(messages) == len(messages[["endpoint_role", "mask_index"]].drop_duplicates()))
        sid = self.freeze("message_scores", w / "main/method_edge_scores.parquet", messages)
        self.item("message_scores", "attribution_estimate", "message_IG", {"rows": clean(messages.to_dict("records"))},
                  baseline="zero gate", function="F_IG", partner="separate_context0_context1_and_average", quality="see_context_checks",
                  extra_refs=[{"source_id": sid, "snapshot_index": "all", "values_pointer": "/rows", "field_locator": "all rows"}])
        self.add_physical(w, k)
        if self.B != B:
            self.add_physical(w, k, directory="final_physical", prefix="final_")
        self.add_features(case_id, t)
        for name in ["target_evidence_matrix.csv", "repeatability_and_symmetry.csv", "parameter_randomization_results.csv"]:
            frame = self.table(self.B / name)
            frame = frame[frame.target_id.eq(case_id)]
            if frame.empty:
                self.item(name[:-4], "unavailable", "quality", {"reason": "no saved row for this case"}, target="quality_check", unit="metadata", quality="unavailable")
            else:
                sid = self.freeze(name[:-4], self.B / name, frame)
                self.item(name[:-4], "derived_arithmetic", "quality", {"rows": clean(frame.to_dict("records"))},
                          target="quality_check", unit="metadata", extra_refs=[{"source_id": sid, "snapshot_index": "all", "values_pointer": "/rows", "field_locator": "all rows"}])
        for name in ["operator", "endpoint_support_paths", "display_top_k", "Game_G_discrete_response", "ESM"]:
            self.item(name, "unavailable", name, {"reason": "no identity-aligned saved record for this Phase2B case in approved manifests; no recomputation"}, quality="unavailable", target="unavailable", unit=None)
        genes = self.table(F / "paper_gene_subgraph_registry.parquet")
        genes = genes[genes.gene_symbol.isin([t["gene_a"], t["gene_b"]])]
        self.freeze("gene_registry", F / "paper_gene_subgraph_registry.parquet", genes)
        provenance = self.provenance(messages, assets)
        self.item("source_provenance", "derived_arithmetic", "provenance", {
            "rows": list(provenance["canonical_edges"].values()), "chain": provenance["chain"], "breaks": provenance["breaks"],
            "canonical_edge_count": len(provenance["canonical_edges"]), "relation_counts": provenance["relation_counts"],
            "sampling_warning": "paged prefix is not representative; only relation_counts summarizes the entire saved canonical set"},
            target="graph_source_identity", unit="metadata", quality="partial",
            extra_refs=[{"source_id": "canonical_edges", "snapshot_index": "all", "values_pointer": "/rows", "field_locator": "all canonical rows; missing-column diagnosis is derived"}])
        bundle = {"schema_version": "CSKGSL_EXPLANATION_AGENT_MVP_v1", "case_id": case_id, "data_kind": "real_saved_case",
                  "selection": {"manifest": str(self.B / "cohort_manifest.tsv"), "manifest_position": int(selected.index[0]),
                                "reason": t.get("selection_reason", "explicit case_id; demonstration uses first manifest row, independent of score, quality and literature")},
                  "case": {"gene_a": t["gene_a"], "gene_b": t["gene_b"], "canonical_gene_ids": dict(zip(genes.gene_symbol, genes.canonical_node_id)),
                           "external_gene_ids": None, "species": None, "species_status": "not_explicit_in_case_manifest",
                           "context": "PAN", "cancer": None, "cell_line": None, "CV": t["CV"], "fold": t["fold"],
                           "label_role": t["label_role"], "note": "negative label source contains K562 token; not a context-specific prediction or inferred assay condition" if self.B == B else "PAN prediction; clinical screening metadata does not supply missing experimental conditions"},
                  "identity": self.identity, "identity_checks": self.identity_checks,
                  "contracts": {"rules": RULES, "branches": BRANCHES, "numerical": numerical, "ranking_binding": ranking,
                                "random_controls": random_contract, "F_feature": self.json(self.C / "feature_attribution_contract.json")},
                  "evidence": self.items, "snapshots": self.snapshots,
                  "dependencies": list(self.dependencies.values()),
                  "gaps": ["species/cancer/cell line and external gene IDs not explicitly supplied by case manifest",
                           "canonical source label lacks source-record/publication mapping; original KG publication chain is broken",
                           "per-layer/head IG is unavailable; saved mask scores share gates across layers and attention averages heads/layers",
                           "no named operator, endpoint path or display set for selected Phase2B target",
                           "historical encoder_sha256 field denotes checkpoint manifest, not encoder bytes",
                           "TCGA statistics and TCGA-PoE share raw TCGA sources; not independent biological evidence"]}
        # Read the frozen label encoding, never infer the target sign from this case's label.
        label_manifest = self.table(self.B / "cohort_manifest.tsv")
        positive_rows = label_manifest[label_manifest.label_role.eq("positive_explicit") | label_manifest.label_role.eq("explicit_positive")]
        positive_labels = sorted(set(int(x) for x in positive_rows.label))
        bundle["target_definition"] = {"target_id":"pair_logit", "scale":"logit", "score_transform":"sigmoid(logit); uncalibrated",
            "numerical_contract":numerical["F_native"], "positive_label":positive_labels[0] if len(positive_labels)==1 else None,
            "positive_class":"explicit SL label" if positive_labels==[1] else "unavailable",
            "label_encoding_source":self.track(self.B / "cohort_manifest.tsv"),
            "label_encoding_rows":[int(x) for x in positive_rows.index],
            "definition_scope":"saved model prediction target plus frozen dataset encoding; registry has no separate positive_class field",
            "sign_policy":"original pair logit and attribution/response signs preserved independent of case label"}
        write_json(self.out / "evidence.json", bundle)
        write_json(self.out / "provenance.json", provenance)
        return bundle, provenance

    def add_physical(self, w, main_key, directory="physical", prefix=""):
        folder = w / directory
        freeze = self.json(folder / "freeze_status.json")
        status = self.json(folder / "execution_status.json")
        self.check("physical_identity", status["status"] == "finished" and status["key"]["model"] == main_key)
        self.track(folder / "freeze_status.json", status["key"]["freeze_sha256"])
        if directory == "final_physical":
            self.track(folder / "candidate_freeze.json", freeze["candidate_sha256"])
            self.track(folder / "singleton_effects.csv", freeze["singleton_sha256"])
            self.check("final_independent_selection", freeze["independent_selection_passed"] is True)
        sets = self.table(folder / "interventions.tsv", freeze["manifest_sha256"])
        effects = self.table(folder / "effects.csv", status["effects_sha256"])
        si = self.freeze(prefix + "intervention_sets", folder / "interventions.tsv", sets)
        se = self.freeze(prefix + "intervention_effects", folder / "effects.csv", effects)
        columns = ["target_id", "method", "K", "control_id"]
        self.check("unique_intervention_keys", not sets.duplicated(columns).any() and not effects.duplicated(columns).any())
        for pos, (_, row) in enumerate(effects.iterrows()):
            r = clean(row.to_dict())
            match = sets
            for col in columns:
                match = match[match[col].eq(r[col])]
            self.check("intervention_join_" + str(pos), len(match) == 1)
            set_pos = sets.index.get_loc(match.index[0])
            budget_unit = "B" if directory == "final_physical" else "K"
            if directory == "final_physical":
                actual = clean(match.iloc[0].to_dict())
                self.check("final_occurrence_budget", r["B_occurrences"] == actual["B_occurrences"] == r["actual_deleted_directed_messages"] * actual["n_layers"] == 10)
            set_id = f"D:{r['method']}:{budget_unit}{r['K']}:control{r['control_id']}"
            self.item(f"{prefix}intervention_{pos}", "actual_saved_forward", "Game_D", {"response": r, "set": clean(match.iloc[0].to_dict())},
                      function="F_native", baseline="native_full_for_delete;physical_empty_for_insert", quality=r["matching_status"], set_id=set_id,
                      extra_refs=[{"source_id": se, "snapshot_index": pos, "values_pointer": "/response", "field_locator": "response row"},
                                  {"source_id": si, "snapshot_index": int(set_pos), "values_pointer": "/set", "field_locator": "actual bound set row"}])

    def add_features(self, case_id, target):
        folder = self.C / "_work" / case_id / "feature"
        if not self.path(folder / "status.json").exists():
            self.item("features", "unavailable", "F_feature", {"reason": "saved feature status missing"}, quality="unavailable")
            return
        status = self.json(folder / "status.json")
        self.check("feature_identity", status["state"] == "finished" and status["key"]["model"] == MODEL and status["key"]["target"] == case_id and
                   status["key"]["cv"] == target["CV"] and status["key"]["fold"] == target["fold"] and abs(status["native_logit"] - target["archive_logit"]) <= 1e-7)
        # Release SHA inventory authenticates the public feature tables, not a fabricated checkpoint hash.
        hashes = {}
        self.track(self.C / "SHA256SUMS")
        for line in self.path(self.C / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            hashes[name.lstrip("*")] = digest
        for name, prefix in [("feature_completeness.csv", "feature_completeness"), ("feature_attributions.parquet", "feature_values"),
                             ("feature_function_replay_audit.csv", "feature_replay")]:
            expected = hashes.get(name) or hashes.get(str(self.C / name))
            if expected is None:
                raise IdentityError("missing_feature_release_hash:" + name)
            frame = self.table(self.C / name, expected)
            frame = frame[frame.target_id.eq(case_id)]
            sid = self.freeze(prefix, self.C / name, frame)
            if prefix == "feature_values":
                self.item(prefix, "attribution_estimate", "F_feature", {"rows": clean(frame.to_dict("records"))},
                          function="F_feature", quality="see_feature_completeness", baseline="source_train_mean_or_median",
                          extra_refs=[{"source_id": sid, "snapshot_index": "all", "values_pointer": "/rows", "field_locator": "named fields by row"}])
            else:
                for j, (_, row) in enumerate(frame.iterrows()):
                    r = clean(row.to_dict())
                    flag = r.get("completeness_pass_2e_minus_3")
                    self.item(f"{prefix}_{j}", "attribution_estimate" if prefix == "feature_completeness" else "actual_saved_forward",
                              "F_feature", r, sid, j, function="F_feature", baseline=r.get("baseline"),
                              quality="not_checked" if flag is None else "passed" if flag else "failed")

    def provenance(self, messages, assets):
        # Read only needed row groups/rows from the canonical table. No graph deserialization.
        ids = set(int(x) for x in messages.canonical_edge_row_id)
        path = assets["canonical_edges"]["path"]
        parquet = pq.ParquetFile(self.path(path))
        offset, frames = 0, []
        for group in range(parquet.num_row_groups):
            count = parquet.metadata.row_group(group).num_rows
            needed = sorted(i - offset for i in ids if offset <= i < offset + count)
            if needed:
                data = parquet.read_row_group(group).to_pandas().iloc[needed].copy()
                data.index = [i + offset for i in needed]
                frames.append(data)
            offset += count
        canonical = pd.concat(frames) if frames else pd.DataFrame()
        self.check("canonical_row_coverage", set(canonical.index) == ids)
        self.freeze("canonical_edges", path, canonical)
        canonical_map = {str(i): clean(r.to_dict()) for i, r in canonical.iterrows()}
        members, groups = [], {}
        for _, row in messages.iterrows():
            r = clean(row.to_dict())
            gid = f"{r['endpoint_role']}:{r['forward_reverse_pair_id']}"
            mid = f"{r['endpoint_role']}:{r['mask_index']}"
            self.check_relation(r, canonical_map[str(r["canonical_edge_row_id"])])
            members.append({"message_id": mid, "binding_group_id": gid, "endpoint": r["endpoint_role"],
                            "mask_index": r["mask_index"], "global_edge_id": r["global_edge_id"],
                            "canonical_edge_row_id": r["canonical_edge_row_id"], "direction": r["direction"],
                            "directed_relation": r["directed_relation"], "layer": None, "head": None,
                            "layer_head_status": "unavailable; saved shared gate/averaged attention",
                            "evidence_id": "message_scores", "source_record_id": None})
            groups.setdefault(gid, []).append(mid)
        return {"case_id": self.target["target_id"], "origin": "original_kg_source", "messages": members,
                "binding_groups": [{"binding_group_id": k, "complete_members": v} for k, v in groups.items()],
                "canonical_edges": canonical_map, "canonical_source": self.track(path),
                "relation_counts": dict(Counter(r["relation"] for r in canonical_map.values())),
                "source_records": [], "publication_identifiers": [],
                "chain": "message -> endpoint-specific binding group -> canonical row -> source database label -> BREAK",
                "breaks": [{"at": "canonical_edge_to_source_record", "status": "unavailable",
                            "reason": "saved canonical schema has source label but no original record ID, PMID/DOI or record-level provenance; database labels are not paper citations"}],
                "biological_direction_warning": RULES["biological_direction"]}

    @staticmethod
    def check_relation(message, canonical):
        if message["relation"] != canonical["relation"]:
            raise IdentityError("message_canonical_relation_mismatch")
