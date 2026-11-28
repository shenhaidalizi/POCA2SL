from __future__ import annotations

import argparse
import sys
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from .adapter import Adapter
from .record_workflow import execute as execute_records
from .evidence_to_claim.workflow import execute
from .prediction.workflow import execute as prediction_execute
from .interpretation.workflow import execute as interpretation_execute, replay
from .interpretation.context import VERSION as INTERPRETATION_VERSION
from .interpretation.release import freeze as interpretation_freeze
from .prediction.release import freeze
from .prediction.context import VERSION as PREDICTION_VERSION
from .common import AgentError, dumps, safe_id, within, write_json


def load_config(path):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    allowed = {"api_key_env", "base_url_env", "model_env", "mode", "max_tokens_parameter", "thinking",
               "http_timeout_seconds", "allow_unauthenticated", "price_per_million_tokens", "api", "reasoning_effort"}
    if set(config["llm"]) - allowed:
        raise AgentError("unknown_LLM_config_fields; credentials allowed only via environment variable names")
    for field in ["api_key_env", "base_url_env", "model_env"]:
        import re
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", config["llm"][field]):
            raise AgentError("expected_environment_variable_name:" + field)
    if config["llm"]["mode"] not in ["json_actions", "native_tools"]:
        raise AgentError("invalid_LLM_mode")
    if config['llm'].get('api', 'chat_completions') not in ['chat_completions', 'responses']:
        raise AgentError('invalid_LLM_api')
    if config['llm'].get('api') == 'responses' and (config['llm'].get('reasoning_effort') not in ['low','medium','high','xhigh','max'] or config['llm'].get('thinking')):
        raise AgentError('responses_requires_supported_reasoning_effort_without_thinking')
    if config["llm"]["max_tokens_parameter"] not in ["max_tokens", "max_completion_tokens"]:
        raise AgentError("invalid_token_parameter")
    if config["literature"]["provider"] != "europe_pmc":
        raise AgentError("only_europe_pmc_is_implemented")
    if not 0 <= config["literature"]["retries"] <= 3 or config["literature"]["min_interval_seconds"] < 1:
        raise AgentError("literature_retry_or_rate_limit_invalid")
    if not 1 <= config["literature"]["page_size"] <= 25:
        raise AgentError("invalid_literature_page_size")
    if any(not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0 for v in config["budgets"].values()):
        raise AgentError("budgets_must_be_positive")
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description="POCA2SL explanation workflows for archived experimental records")
    parser.add_argument("--config", default="configs/cskgsl_explain_agent.example.yaml", help="Path to the archive workflow configuration")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--case-selection", required=True)
    p = sub.add_parser("inspect")
    p.add_argument("--limit", type=int, default=5)
    for name in ["build-evidence", "run"]:
        p = sub.add_parser(name)
        p.add_argument("--case-id", required=True)
        p.add_argument("--run-id")
        if name == "run":p.add_argument("--reuse-literature-from", help="Explicit hash-verified parent run cache; new live search still required")
        if name == "run":p.add_argument("--revise-report-from", help="Use a sealed actual-LLM report as an explicitly identified draft; fresh live queries still required")
    p = sub.add_parser("replay")
    p.add_argument("--source-run", required=True)
    p.add_argument("--run-id")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if getattr(args,"reuse_literature_from",None):
            config["reuse_literature_from"] = str(within(config["project_root"],args.reuse_literature_from))
        if getattr(args,"revise_report_from",None):
            config["revise_report_from"] = str(within(config["project_root"],args.revise_report_from))
            config.setdefault("reuse_literature_from",config["revise_report_from"])
        if args.command == "freeze":
            freezer = interpretation_freeze if config.get("workflow_version") == INTERPRETATION_VERSION else freeze
            result = freezer(config,args.case_selection,config["release_directory"])
            print(dumps(result));return 0
        if args.command == "inspect":
            result = Adapter(config["project_root"],evidence_root=config.get("evidence_root")).inspect()
            result["case_count"] = len(result["cases"])
            result["cases"] = result["cases"][:max(1, args.limit)]
            print(dumps(result))
            return 0
        run_id = args.run_id or datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
        safe_id(run_id)
        base = within(config["project_root"], config["output_root"])
        if not any(base.is_relative_to(Path(config["project_root"]).resolve() / x) for x in
                   ["artifacts/cskgsl_explanation_agent_mvp_v1", "artifacts/cskgsl_agent_evidence_to_claim_v1", "artifacts/cskgsl_agent_prediction_explanation_v1", "artifacts/cskgsl_agent_human_readable_interpretation_v1", "artifacts/cskgsl_agent_explanation_presentation_v2", "artifacts/cskgsl_agent_hypothesis_refinement_v1", "artifacts/cskgsl_clinical_seven_agent_v1"]):
            raise AgentError("output_must_be_in_independent_agent_artifact_tree")
        out = base / run_id
        out.mkdir(parents=True, exist_ok=False)
        command = " ".join([sys.executable, "-m", "poca2sl.agent.archive_cli", *(argv if argv is not None else sys.argv[1:])])
        if args.command == "replay":
            try:
                result = replay(args.source_run, out, command)
            except Exception as e:
                write_json(out / "execution_status.json", {"implementation_status": "complete", "mode": "offline_replay", "evidence_status": "unavailable",
                           "retrieval_status": "not_run", "llm_status": "not_run", "report_status": "not_generated", "end_to_end_real_case_passed": False,
                           "blockers": [str(e)], "commands": [command]})
                raise
            ok = result["replay_passed"]
        else:
            runner = interpretation_execute if config.get("workflow_version") == INTERPRETATION_VERSION else prediction_execute if config.get("workflow_version") == PREDICTION_VERSION else execute if config.get("workflow_version") == "CSKGSL_AGENT_EVIDENCE_TO_CLAIM_v1" else execute_records
            result = runner(config, out, safe_id(args.case_id), command, evidence_only=args.command == "build-evidence")
            ok = result["evidence_status"] in ["partial", "available"] if args.command == "build-evidence" else result["end_to_end_real_case_passed"]
        print(dumps({"output": str(out), "status": result}))
        return 0 if ok else 2
    except (AgentError, OSError, KeyError, ValueError) as e:
        print(dumps({"error": str(e)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
