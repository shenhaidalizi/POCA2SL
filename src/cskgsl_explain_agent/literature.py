"""Europe PMC official REST adapter. Abstracts only, with byte caches and offsets."""
from __future__ import annotations

import html
import re
import time
from pathlib import Path

import requests

from .common import AgentError, BudgetError, now, read_json, sha, text_sha, write_json

BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
DOCUMENTATION = "https://dev.europepmc.org/RestfulWebService"


class Literature:
    def __init__(self, out, config, budget, trace, provenance, session=None):
        self.out = Path(out)
        self.folder = self.out / "literature"
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "cache").mkdir(exist_ok=True)
        self.config, self.budget, self.trace = config, budget, trace
        self.provenance = provenance
        self.session = session or requests.Session()
        self.queries, self.requests, self.cards = [], [], {}
        self.candidates, self.origins = {}, {}
        self.aliases = {}
        self.last_request = 0.0
        self.save()

    def save(self):
        write_json(self.folder / "queries.json", self.queries)
        write_json(self.folder / "http_requests.json", self.requests)
        write_json(self.folder / "publications.json", list(self.cards.values()))
        write_json(self.folder / "passages.json", [p for c in self.cards.values() for p in c["passages"]])

    def request(self, params):
        for attempt in range(self.config["retries"] + 1):
            self.budget.take("http_requests")
            remaining = self.budget.remaining_seconds()
            delay = max(0.0, self.config["min_interval_seconds"] - (time.monotonic() - self.last_request))
            if delay >= remaining:
                raise BudgetError("run_timeout_before_literature_request")
            if delay:
                time.sleep(delay)
            request_id = f"http_{len(self.requests):03d}"
            record = {"request_id": request_id, "parameters": params, "started_at": now(), "attempt": attempt,
                      "endpoint": BASE, "http_status": None, "final_url": None, "status": "failed"}
            retryable = False
            try:
                self.last_request = time.monotonic()
                response = self.session.get(BASE, params=params, timeout=min(self.config["http_timeout_seconds"], self.budget.remaining_seconds()),
                                            headers={"User-Agent": "CSKGSL-Explanation-Agent-MVP/1.0 (single-case research)"})
                record.update(http_status=response.status_code, final_url=response.url)
                raw = self.folder / "cache" / (request_id + ".body")
                raw.write_bytes(response.content)
                record.update(cache_path=str(raw.relative_to(self.out)), response_sha256=sha(raw))
                retryable = response.status_code == 429 or response.status_code >= 500
                response.raise_for_status()
                result = response.json()
                if "resultList" not in result or "errCode" in result:
                    raise AgentError("invalid_Europe_PMC_response")
                record["status"] = "completed"
                return result, record
            except (requests.RequestException, ValueError, AgentError) as e:
                record["error"] = type(e).__name__ + (":" + str(e) if isinstance(e, AgentError) else "")
                retryable = retryable or isinstance(e, (requests.Timeout, requests.ConnectionError))
                if attempt >= self.config["retries"] or not retryable:
                    raise AgentError("literature_request_failed:" + record["error"]) from e
                # Retry counts and time count toward the same budget; no long Retry-After sleep.
                if self.budget.remaining_seconds() < 1:
                    raise BudgetError("run_timeout")
                time.sleep(min(1.0 * (attempt + 1), 3.0))
            finally:
                record["finished_at"] = now()
                self.requests.append(record)
                self.trace.add("literature_http", **record)
                self.save()

    @staticmethod
    def canonical(record):
        if record.get("pmid"):
            return "PMID:" + record["pmid"]
        if record.get("doi"):
            return "DOI:" + record["doi"].lower()
        if record.get("pmcid"):
            return "PMCID:" + record["pmcid"]
        return record["source"] + ":" + record["id"]

    def search(self, query, origin, purpose, source_record_id=None):
        if len(query) > 1000 or not query.strip():
            raise AgentError("invalid_literature_query")
        if origin == "original_kg_source":
            records = {r["source_record_id"]: r for r in self.provenance["source_records"]}
            if source_record_id not in records:
                raise AgentError("original_KG_source_chain_unavailable; use supplementary_literature")
            identifiers = records[source_record_id].get("publication_identifiers", [])
            if not identifiers or not any(x in query for x in identifiers):
                raise AgentError("original_source_query_must_use_traced_identifier")
        elif source_record_id is not None:
            raise AgentError("supplementary_query_cannot_fill_original_source")
        self.budget.take("queries")
        q = {"query_id": f"query_{len(self.queries):03d}", "query": query, "origin": origin,
             "source_record_id": source_record_id, "purpose": purpose, "started_at": now(), "status": "failed"}
        self.queries.append(q)
        try:
            result, http = self.request({"query": query, "format": "json", "resultType": "core", "pageSize": self.config["page_size"]})
            rows = []
            for rec in result["resultList"].get("result", []):
                aliases = [self.canonical(rec)]
                if rec.get("doi"):
                    aliases.append("DOI:" + rec["doi"].lower())
                if rec.get("pmcid"):
                    aliases.append("PMCID:" + rec["pmcid"])
                pid = next((self.aliases[x] for x in aliases if x in self.aliases), aliases[0])
                for a in aliases:
                    self.aliases[a] = pid
                self.candidates[pid] = (rec, http)
                origin_record = {"origin": origin, "query_id": q["query_id"], "source_record_id": source_record_id}
                if origin_record not in self.origins.setdefault(pid, []):
                    self.origins[pid].append(origin_record)
                if pid in self.cards:
                    self.cards[pid]["origins"] = self.origins[pid]
                rows.append({"publication_id": pid, "title": rec.get("title"), "year": rec.get("pubYear"),
                             "has_abstract": bool(rec.get("abstractText")), "is_open_access": rec.get("isOpenAccess"),
                             "note": "fetch_publication required before citing; co-mention is not support"})
            q.update(status="completed", hit_count=result.get("hitCount"), request_id=http["request_id"],
                     result_publication_ids=[r["publication_id"] for r in rows],
                     outcome="zero_hits" if result.get("hitCount") == 0 else "candidates_not_semantically_reviewed")
            return {**q, "results": rows}
        except AgentError as e:
            q["error"] = str(e)
            raise
        finally:
            q["finished_at"] = now()
            self.save()

    def fetch(self, publication_id):
        pid = self.aliases.get(publication_id, publication_id)
        if pid in self.cards:
            return self.cards[pid]
        if pid not in self.candidates:
            raise AgentError("publication_not_in_actual_search_results")
        self.budget.take("publications")
        rec, cached_request = self.candidates[pid]
        # Official core search response already contains the publication abstract.
        # Extract it from the actual cached response, never from search snippets or model memory.
        text = html.unescape(re.sub(r"<[^>]+>", "", rec.get("abstractText", "")))
        stem = "pub_" + text_sha(pid)[:16]
        text_path = self.folder / (stem + ".txt")
        text_path.write_text(text, encoding="utf-8")
        passages = []
        # Sentence-sized source segments with exact character offsets into the frozen text.
        for n, match in enumerate(re.finditer(r"\S.*?(?:[.!?](?=\s|$)|$)", text, flags=re.S)):
            if not match.group().strip():
                continue
            passages.append({"passage_id": f"{stem}:p{n:03d}", "publication_id": pid,
                             "text": match.group(), "section": "abstract", "paragraph": 0,
                             "char_start": match.start(), "char_end": match.end(), "text_path": str(text_path.relative_to(self.out)),
                             "text_sha256": text_sha(text), "access_level": "abstract",
                             "conditions": {"species": None, "cancer": None, "cell_line": None, "perturbation": None, "readout": None},
                             "condition_extraction_status": "not_automatically_inferred; claims must state passage-specific scope",
                             "supports_or_opposes_claim_ids": [], "semantic_review_status": "not_reviewed"})
        card = {"publication_id": pid, "identifiers": {k: rec.get(k) for k in ["pmid", "pmcid", "doi", "source", "id"]},
                "title": rec.get("title"), "year": rec.get("pubYear"),
                "source_url": f"https://europepmc.org/article/{rec['source']}/{rec['id']}",
                "retrieved_at": cached_request["finished_at"] if "finished_at" in cached_request else now(),
                "access_level": "abstract" if text else "metadata_only", "text_sha256": text_sha(text),
                "text_path": str(text_path.relative_to(self.out)), "origins": self.origins[pid],
                "content_request_id": cached_request["request_id"], "content_cache_path": cached_request["cache_path"],
                "content_sha256": cached_request["response_sha256"], "passages": passages,
                "fetch_method": "extract_actual_abstract_from_official_core_response", "full_text_fetched": False,
                "support_status": "not_semantically_reviewed", "gaps": [] if text else ["no accessible abstract in response"]}
        self.cards[pid] = card
        self.save()
        return card

    def status(self):
        completed = sum(q["status"] == "completed" for q in self.queries)
        if not self.queries:
            return "not_run"
        if not completed:
            return "failed"
        return "partial" if any(q["status"] != "completed" for q in self.queries) else "completed"
