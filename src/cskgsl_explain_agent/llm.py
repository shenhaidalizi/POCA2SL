"""Explicitly configured native API transport; never auto-switches providers."""
from __future__ import annotations

import json
import os
import copy
from pathlib import Path
from urllib.parse import urlsplit

import requests

from .common import AgentError, BudgetError, dumps, now, write_json
from .contracts import CLAIMS_SCHEMA, TOOL_SCHEMAS, validate_schema


def parse_action(value, tool_schemas=None, finish_schema=None):
    tool_schemas = TOOL_SCHEMAS if tool_schemas is None else tool_schemas
    finish_schema = CLAIMS_SCHEMA if finish_schema is None else finish_schema
    if not isinstance(value, dict):
        raise AgentError("action_must_be_object")
    if value.get("action") == "finish":
        validate_schema({k:v for k,v in value.items() if k != "action"}, finish_schema)
        return value
    if set(value) != {"action", "tool_name", "arguments"} or value.get("action") != "tool_call":
        raise AgentError("invalid_action_envelope")
    tool = value["tool_name"]
    if tool not in tool_schemas:
        raise AgentError("tool_not_allowlisted")
    validate_schema(value["arguments"], tool_schemas[tool])
    return value


def strict_json(text):
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise AgentError("duplicate_JSON_key")
            result[k] = v
        return result
    return json.loads(text, object_pairs_hook=pairs, parse_constant=lambda _: (_ for _ in ()).throw(AgentError("nonfinite_JSON")))


class LLM:
    def __init__(self, config, out, budget, trace, session=None, protocol=None):
        self.config, self.out, self.budget, self.trace = config, Path(out), budget, trace
        self.base = os.environ.get(config["base_url_env"], "").rstrip("/")
        self.key = os.environ.get(config["api_key_env"], "")
        self.model = os.environ.get(config["model_env"], "")
        self.mode = config["mode"]
        self.tool_schemas, self.finish_schema = protocol or (TOOL_SCHEMAS, CLAIMS_SCHEMA)
        self.session = session or requests.Session()
        self.calls, self.usages = [], []
        self.capability_verified = False
        self.usage_complete = True
        self.previous_payload = None
        self.previous_prompt_tokens = None
        self.folder = self.out / "llm"
        self.folder.mkdir(exist_ok=True)

    def configured(self):
        return bool(self.base and self.model and (self.key or self.config.get("allow_unauthenticated", False)))

    def manifest(self):
        return {"provider": "user_configured_" + self.config.get('api', 'chat_completions') + "_compatible", "base_url": self.base or None,
                "model": self.model or None, "mode": self.mode, "capability_verified": self.capability_verified,
                "api": self.config.get('api', 'chat_completions'), "reasoning_effort": self.config.get('reasoning_effort'),
                "calls": len(self.calls), "usage": self.usages, "usage_complete": self.usage_complete,
                "cost": self.cost(), "credentials": "environment_only; never logged"}

    def cost(self):
        prices = self.config.get("price_per_million_tokens")
        if not prices or not self.usage_complete:
            return {"status": "unknown", "amount": None}
        return {"status": "estimated_from_actual_usage", "currency": prices["currency"], "price_source": prices["source"],
                "amount": sum(u["prompt_tokens"] * prices["input"] + u["completion_tokens"] * prices["output"] for u in self.usages) / 1_000_000}

    def call(self, messages, finish_only=False):
        if not self.configured():
            raise AgentError("llm_not_configured: set " + ", ".join(self.config[k] for k in ["base_url_env", "model_env", "api_key_env"]))
        url = urlsplit(self.base)
        if url.scheme not in ["https", "http"] or url.username or url.password or url.query or url.fragment:
            raise AgentError("invalid_base_url; credentials must be in environment header only")
        if url.scheme == "http" and url.hostname not in ["localhost", "127.0.0.1", "::1"]:
            raise AgentError("remote_LLM_requires_HTTPS")
        if not self.usage_complete:
            raise BudgetError("previous_LLM_usage_missing; cannot safely enforce total token budget")
        payload = {"model": self.model, "messages": messages,
                   self.config["max_tokens_parameter"]: self.budget.config["max_output_tokens_per_call"]}
        if self.config.get("thinking"):
            payload["thinking"] = {"type": self.config["thinking"]}
        if self.mode == "native_tools":
            schemas = {**self.tool_schemas, "finish": self.finish_schema}
            payload["tools"] = [{"type": "function", "function": {"name": k, "description": "Return frozen evidence / retrieve literature / submit claims: " + k,
                                                                   "parameters": v}} for k, v in schemas.items()]
            payload["tool_choice"] = {"type": "function", "function": {"name": "finish"}} if finish_only else "required"
        responses = self.config.get('api') == 'responses'
        if responses:
            if self.mode != 'native_tools':
                raise AgentError('responses_requires_native_tools')
            inputs = []
            for message in messages:
                if message.get('_response_output') is not None:
                    inputs.extend(copy.deepcopy(message['_response_output']))
                elif message['role'] == 'tool':
                    inputs.append({'type': 'function_call_output', 'call_id': message['tool_call_id'], 'output': message['content']})
                else:
                    inputs.append({'role': message['role'], 'content': message['content']})
            payload = {'model': self.model, 'input': inputs, 'store': False,
                       'include': ['reasoning.encrypted_content'],
                       'max_output_tokens': self.budget.config['max_output_tokens_per_call'],
                       'reasoning': {'effort': self.config['reasoning_effort']},
                       'tools': [{'type': 'function', **t['function'], 'strict': False} for t in payload['tools']],
                       'tool_choice': {'type': 'function', 'name': 'finish'} if finish_only else 'required'}
        # Conservative UTF-8 byte upper bound, explicitly not reported as real token usage.
        input_upper = len(dumps(payload).encode("utf-8"))
        bound_method = "full_UTF8_byte_upper_bound"
        if self.previous_payload is not None:
            history_key = 'input' if responses else 'messages'
            current_messages = payload[history_key]
            previous_messages = self.previous_payload[history_key]
            old_static = {k: v for k, v in self.previous_payload.items() if k not in [history_key, "tool_choice"]}
            new_static = {k: v for k, v in payload.items() if k not in [history_key, "tool_choice"]}
            if old_static == new_static and current_messages[:len(previous_messages)] == previous_messages:
                added = current_messages[len(previous_messages):]
                incremental_bound = self.previous_prompt_tokens + len(dumps(added).encode("utf-8")) + 1024 + 256 * len(added)
                input_upper = min(input_upper, incremental_bound)
                bound_method = "previous_actual_prompt_plus_appended_UTF8_bytes_and_protocol_allowance"
        if input_upper > self.budget.config["max_input_tokens_per_call"]:
            raise BudgetError("input_conservative_byte_bound_exceeds_per_call_limit")
        reserve = input_upper + self.budget.config["max_output_tokens_per_call"]
        if self.budget.counts["tokens"] + reserve > self.budget.config["max_tokens"]:
            raise BudgetError("total_token_reservation_exceeded")
        self.budget.take("llm_calls")
        i = len(self.calls)
        record = {"call_id": i, "started_at": now(), "mode": self.mode, "model": self.model,
                  "input_token_reservation_upper_bound": input_upper, "reservation_method": bound_method,
                  "status": "failed", "http_status": None}
        write_json(self.folder / f"request_{i:03d}.json", payload)
        self.usage_complete = False  # Until this attempted request returns usable usage.
        try:
            headers = {"Content-Type": "application/json"}
            if self.key:
                headers["Authorization"] = "Bearer " + self.key
            response = self.session.post(self.base + ("/responses" if responses else "/chat/completions"), json=payload, headers=headers,
                                         timeout=min(self.config["http_timeout_seconds"], self.budget.remaining_seconds()))
            record["http_status"] = response.status_code
            if response.status_code != 200:
                # Retain the service error without leaking a proxy-echoed credential.
                error_text = response.text.replace(self.key, '[REDACTED]') if self.key else response.text
                write_json(self.folder / f"error_{i:03d}.json", {'http_status': response.status_code, 'body': error_text})
                self.usage_complete = False
                raise AgentError("LLM_HTTP_" + str(response.status_code))
            # Defensively redact any credential echoed by a proxy/provider.
            content = response.text.replace(self.key, "[REDACTED]") if self.key else response.text
            raw = strict_json(content)
            # Hidden provider reasoning is neither requested nor persisted in the action trace.
            for choice in raw.get("choices", []):
                choice.get("message", {}).pop("reasoning_content", None)
            if responses:
                # Keep opaque continuation items; never request or publish private reasoning text.
                for item in raw.get('output', []):
                    if item.get('type') == 'reasoning':
                        item.pop('content', None)
            write_json(self.folder / f"response_{i:03d}.json", raw)
            usage = raw.get("usage")
            if responses and usage:
                usage = {**usage, 'prompt_tokens': usage.get('input_tokens'), 'completion_tokens': usage.get('output_tokens')}
            if not usage or not all(isinstance(usage.get(k), int) and usage[k] >= 0 for k in ["prompt_tokens", "completion_tokens", "total_tokens"]):
                self.usage_complete = False
            else:
                self.usage_complete = True
                self.usages.append(usage)
                self.budget.counts["tokens"] += usage["total_tokens"]
                record["usage"] = usage
                self.previous_payload = copy.deepcopy(payload)
                self.previous_prompt_tokens = usage["prompt_tokens"]
                if usage["prompt_tokens"] > input_upper:
                    raise BudgetError("provider_input_usage_exceeded_preflight_bound")
                if self.budget.counts["tokens"] > self.budget.config["max_tokens"]:
                    raise BudgetError("provider_actual_usage_exceeded_budget")
            record['returned_model'] = raw.get('model')
            if responses:
                if raw.get('status') != 'completed':
                    raise AgentError('LLM_response_not_completed:' + str(raw.get('status')))
                calls = [{'id': x['call_id'], 'type': 'function', 'function': {'name': x['name'], 'arguments': x['arguments']}}
                         for x in raw.get('output', []) if x.get('type') == 'function_call']
                choice = {'finish_reason': 'tool_calls', 'message': {'content': None, 'tool_calls': calls}}
            else:
                choice = raw["choices"][0]
            if choice.get("finish_reason") == "length":
                raise AgentError("LLM_output_truncated")
            msg = choice["message"]
            if self.mode == "native_tools":
                calls = msg.get("tool_calls", [])
                if not calls or len(calls) > 8 or any(c.get("type") != "function" for c in calls):
                    raise AgentError("native_tools_capability_failed: expected one to eight function calls")
                parsed = []
                for call in calls:
                    function = call["function"]
                    arguments = strict_json(function["arguments"])
                    if function["name"] == "finish":
                        validate_schema(arguments, self.finish_schema)
                    part = {"action": "finish", **arguments} if function["name"] == "finish" else {"action": "tool_call", "tool_name": function["name"], "arguments": arguments}
                    parse_action(part, self.tool_schemas, self.finish_schema)
                    parsed.append({"action": part, "tool_call_id": call["id"]})
                if len(calls) > 1 and any(p["action"]["action"] == "finish" for p in parsed):
                    raise AgentError("finish_cannot_be_batched_with_other_tools")
                if len({c["id"] for c in calls}) != len(calls):
                    raise AgentError("duplicate_tool_call_id")
                action = parsed[0]["action"] if len(parsed) == 1 else {"action": "native_batch", "calls": parsed}
                tool_id = calls[0]["id"] if len(parsed) == 1 else None
                assistant_message = {"role": "assistant", "content": msg.get("content"), "tool_calls": calls}
                if responses:
                    assistant_message['_response_output'] = raw['output']
            else:
                action = strict_json(msg.get("content", ""))
                tool_id = None
                assistant_message = {"role": "assistant", "content": msg["content"]}
            if action["action"] != "native_batch":
                parse_action(action, self.tool_schemas, self.finish_schema)
            if finish_only and action["action"] != "finish":
                raise AgentError("provider_ignored_forced_finish")
            self.capability_verified = True
            record["status"] = "completed"
            return action, assistant_message, tool_id
        except (requests.RequestException, KeyError, IndexError, ValueError) as e:
            if isinstance(e, requests.RequestException):
                self.usage_complete = False
            record["error"] = type(e).__name__
            raise AgentError("LLM_protocol_or_transport_error:" + type(e).__name__) from e
        except AgentError as e:
            record["error"] = str(e)
            raise
        finally:
            record["finished_at"] = now()
            self.calls.append(record)
            write_json(self.folder / "calls.json", self.calls)
            self.trace.add("llm_call", **record)
