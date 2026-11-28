"""Use the paper workflow with a sealed case and the reader's API credentials."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from .agent import seal
from .common import AgentError, dumps, read_json, safe_id, sha, within, write_json
from .interpretation_context import VERSION
from .portable_evidence import pack
from .release_v4 import CLINICAL_ROOT, CLINICAL_TASK
from .workflow_v4 import execute, replay


class SealedCase:
    def __init__(self, root):
        self.root = root.resolve()
        self.seal = sha(self.root / "artifact_hashes.json")
        self.hashes = read_json(self.root / "artifact_hashes.json")
        self.manifest = self.read("run_manifest.json")
        if self.manifest["schema_version"] != VERSION:
            raise AgentError("expected_a_workflow_v4_case")

    def path(self, name):
        path = within(self.root, name)
        if path == self.root or Path(name).is_absolute() or ".." in Path(name).parts:
            raise AgentError("invalid_sealed_case_path")
        if sha(path) != self.hashes.get(name):
            raise AgentError("sealed_case_hash_mismatch:" + name)
        return path

    def read(self, name):
        return read_json(self.path(name))

    def copy(self, name, out):
        source = self.path(name)
        target = within(out, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        return target

    def copy_evidence(self, out):
        bundle = self.read("evidence.json")
        provenance = read_json(self.copy("provenance.json", out))
        targets = read_json(self.copy("target_contract_review.json", out))
        for source in bundle["snapshots"].values():
            self.copy(source["path"], out)
        if bundle.get("data_kind") == "portable_inference":
            raw = self.copy("source_explanation.json", out)
            if sha(raw) != bundle["dependencies"][0]["sha256"]:
                raise AgentError("portable_explanation_hash_mismatch")
        for record in targets["F_IG"]["source_records"]:
            self.copy(record["snapshot_path"], out)
        return bundle, provenance, targets, {
            "mode": "sealed_case", "path": str(self.root), "manifest_sha256": self.seal,
        }

    def copy_terms(self, out, structure):
        selected = {node["term_id"] for node in structure["nodes"].values()}
        terms = {key: value for key, value in self.read("knowledge/terms.json").items()
                 if key in selected}
        for term in terms.values():
            raw = self.copy(term["run_raw_path"], out)
            if sha(raw) != term["raw_sha256"]:
                raise AgentError("terminology_raw_hash_changed")
            payload = read_json(raw)
            if term["term_id"].startswith("GO:"):
                match = next((item for item in payload["results"]
                              if item["id"] == term["term_id"]), {})
                definition = match.get("definition", {}).get("text")
                name = match.get("name")
            else:
                definition = "\n".join(item.get("text", "") for item in payload.get("summation", []))
                name = payload.get("displayName")
            if (definition, name) != (term["definition"], term["name"]):
                raise AgentError("term_definition_not_in_raw_primary_source")
        receipt = {"shared_source_path": str(self.root), "shared_source_sha256": self.seal,
                   "pre_generation_request_ids": [], "unique_pre_generation_HTTP_for_whole_task": 0,
                   "note": "Sealed ontology definitions reused without network requests."}
        (out / "knowledge").mkdir(exist_ok=True)
        write_json(out / "knowledge/terms.json", terms)
        write_json(out / "knowledge/acquisition_receipt.json", receipt)
        return terms, receipt

    @staticmethod
    def code_fingerprints():
        root = Path(__file__).parent
        return {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob("*"))
                if p.suffix in (".py", ".json")}

    def config(self, output, reasoning_effort):
        original = self.manifest["config"]
        config = {key: original[key] for key in (
            "workflow_version", "reader_profile", "hypothesis_refinement", "report_focus_rule",
            "literature", "budgets") if key in original}
        config.update(project_root=str(output), output_root=CLINICAL_ROOT,
                      evidence_root=CLINICAL_ROOT + "/science", task_id=CLINICAL_TASK)
        config["llm"] = {
            key: value for key, value in original["llm"].items() if key in {
                "api", "mode", "max_tokens_parameter", "http_timeout_seconds",
                "reasoning_effort", "thinking",
            }
        }
        config["llm"].update(api_key_env="POCA2SL_LLM_API_KEY",
                             base_url_env="POCA2SL_LLM_URL", model_env="POCA2SL_LLM_MODEL")
        if reasoning_effort is not None:
            if config["llm"].get("api") != "responses":
                raise AgentError("--reasoning-effort requires the Responses API")
            config["llm"]["reasoning_effort"] = reasoning_effort
        return config

    def export(self, out):
        bundle, _, _, _ = self.copy_evidence(out)
        terms = self.read("knowledge/terms.json")
        (out / "knowledge").mkdir(exist_ok=True)
        for term in terms.values():
            self.copy(term["run_raw_path"], out)
        write_json(out / "knowledge/terms.json", terms)
        write_json(out / "evidence.json", bundle)
        config = self.config(out, None)
        for key in ("project_root", "output_root", "evidence_root", "task_id"):
            config.pop(key)
        write_json(out / "run_manifest.json", {
            "schema_version": VERSION, "case_id": self.manifest["case_id"], "config": config,
            "source_manifest_sha256": self.seal, "mode": "portable_sealed_evidence",
        })
        seal(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("export-case", "build-evidence", "run", "replay"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--case", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
        if name == "run":
            cmd.add_argument("--reasoning-effort", choices=("low", "medium", "high"))
            cmd.add_argument("--api", choices=("responses", "chat_completions"),
                             help="Override the sealed case's model API protocol")
    cmd = sub.add_parser("pack-explanation")
    cmd.add_argument("--input", type=Path, required=True)
    cmd.add_argument("--assets", type=Path)
    cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "pack-explanation":
            pack(args.input, args.output, args.assets)
            print(args.output)
            return 0
        case = SealedCase(args.case)
        case_id = safe_id(case.manifest["case_id"])
        output = args.output.resolve()
        if output.is_relative_to(case.root):
            raise AgentError("Choose an output directory outside the input case")
        if args.command == "export-case":
            output.mkdir(parents=True, exist_ok=False)
            case.export(output)
            status, ok = {"case_id": case_id, "mode": "portable_sealed_evidence"}, True
        elif args.command == "replay":
            if case.manifest.get("mode") == "portable_sealed_evidence":
                raise AgentError("Offline replay requires the complete archived run")
            for name in case.hashes:
                target = Path(name)
                if not target.parts or target.is_absolute() or ".." in target.parts:
                    raise AgentError("invalid_sealed_case_path")
                within(case.root, name)
            output.mkdir(parents=True, exist_ok=False)
            status = replay(case.root, output, "poca2sl-agent replay")
            ok = status["replay_passed"]
        else:
            config = case.config(output, None)
            if args.command == "run":
                for env in ("POCA2SL_LLM_API_KEY", "POCA2SL_LLM_URL", "POCA2SL_LLM_MODEL"):
                    if not os.environ.get(env):
                        raise AgentError(f"Set {env} before running the Agent")
                if args.api:
                    config["llm"].update(api=args.api, max_tokens_parameter="max_completion_tokens")
                    config["llm"].pop("thinking", None)
                    if args.api == "responses":
                        config["llm"].setdefault("reasoning_effort", "medium")
                if args.reasoning_effort:
                    if config["llm"].get("api") != "responses":
                        raise AgentError("--reasoning-effort requires the Responses API")
                    config["llm"]["reasoning_effort"] = args.reasoning_effort
            output.mkdir(parents=True, exist_ok=False)
            status = execute(config, output, case_id, f"poca2sl-agent {args.command}",
                             evidence_only=args.command == "build-evidence", prepared=case)
            ok = (status["evidence_status"] in ("available", "partial")
                  if args.command == "build-evidence" else status["end_to_end_real_case_passed"])
        print(dumps({"output": str(output), "status": status}))
        return 0 if ok else 2
    except (AgentError, KeyError, OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
