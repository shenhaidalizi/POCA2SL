"""Versioned Europe PMC abstract/full-text retrieval with exact JATS table locators."""
from __future__ import annotations

import re
import time
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

from ..common import AgentError, now, read_json, sha, text_sha, within, write_json
from .abstracts import Literature

FULLTEXT = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"


def flatten(node):
    return re.sub(r"\s+", " ", "".join(node.itertext())).strip() if node is not None else ""


def table_column_view(passage):
    """Expose exact simple-table column alignment without assigning biological roles."""
    loc=passage.get("locator",{})
    headers,cells=loc.get("headers",[]),loc.get("cells",[])
    attrs=loc.get("cell_attributes",[])
    if len(headers)!=1 or len(headers[0])!=len(cells) or any(
        str(a.get(k,"1"))!="1" for a in attrs for k in ["colspan","rowspan"]):
        return {"alignment_status":"unavailable_complex_header_or_span","locator":loc}
    return {"alignment_status":"exact_simple_header","nonempty_cells":[
        {"column_index":i,"header":headers[0][i],"text":value} for i,value in enumerate(cells) if value],
        "empty_column_headers":[headers[0][i] for i,value in enumerate(cells) if not value],
        "scope_rule":"Caption describes the whole table. Membership in one populated side-by-side list does not establish membership in another list or final intersection; empty cells provide no affirmative role evidence."}


def parse_jats(raw):
    if b"<!ENTITY" in raw.upper():
        raise AgentError("XML_entity_declarations_not_allowed")
    root = ET.fromstring(raw)
    ids = {x.attrib.get("pub-id-type"): flatten(x) for x in root.findall(".//article-meta/article-id")}
    units = []
    for section_no, sec in enumerate(root.findall(".//body//sec")):
        title = flatten(sec.find("title"))
        for paragraph_no, p in enumerate(sec.findall("p")):
            text = flatten(p)
            if text:
                units.append({"text": text, "section": title, "content_kind": "body_paragraph",
                              "locator": {"section_id": sec.attrib.get("id"), "section_index": section_no, "paragraph_index": paragraph_no}})
    for table_no, table in enumerate(root.findall(".//table-wrap")):
        caption = flatten(table.find("caption"))
        label = flatten(table.find("label"))
        headers = [[flatten(c) for c in tr] for tr in table.findall(".//thead/tr")]
        rows = table.findall(".//tbody/tr") or table.findall(".//table/tr")
        footnotes = flatten(table.find("table-wrap-foot"))
        for row_no, row in enumerate(rows):
            cells = [flatten(c) for c in row]
            text = f"{label}: {caption}\nHEADERS: " + " / ".join(" | ".join(h) for h in headers) + "\nROW: " + " | ".join(cells)
            if footnotes:
                text += "\nFOOTNOTES: " + footnotes
            units.append({"text": text, "section": label or "table", "content_kind": "table_row",
                          "locator": {"table_id": table.attrib.get("id"), "table_index": table_no, "row_index": row_no,
                                      "headers": headers, "cells": cells, "caption": caption, "footnotes": footnotes,
                                      "cell_attributes": [dict(c.attrib) for c in row]}})
    # Back matter is explicitly classified, never mistaken for experimental body text.
    for ref_no, node in enumerate(root.findall(".//ref-list/ref")):
        units.append({"text": flatten(node), "section": "references", "content_kind": "reference_list",
                      "locator": {"reference_index": ref_no, "reference_id": node.attrib.get("id")}})
    for n,node in enumerate(root.findall(".//supplementary-material")):
        units.append({"text": flatten(node), "section": "supplementary_link", "content_kind": "supplementary_link_only",
                      "locator": {"supplement_index": n, "id": node.attrib.get("id")}})
    return ids, units


def materialize_units(pid, stem, units, path, out, source_url, retrieved_at, raw_path, raw_hash):
    text = "\n\n".join(u["text"] for u in units)
    path.write_text(text, encoding="utf-8")
    passages, start = [], 0
    for i,u in enumerate(units):
        passages.append({**u, "passage_id": f"{stem}:f{i:04d}", "publication_id": pid,
            "char_start": start, "char_end": start+len(u["text"]), "text_path": str(path.relative_to(out)),
            "text_sha256": text_sha(text), "access_level": "full_text", "source_url": source_url,
            "retrieved_at": retrieved_at, "raw_cache_path": raw_path, "raw_sha256": raw_hash,
            "semantic_review_status": "not_reviewed", "supports_or_opposes_claim_ids": []})
        start += len(u["text"]) + 2
    return passages


class FullTextLiterature(Literature):
    def __init__(self, *args, **kwargs):
        self.fetch_events = []
        super().__init__(*args, **kwargs)

    def save(self):
        super().save()
        write_json(self.folder / "fetch_events.json", self.fetch_events)

    def import_cache(self, source):
        """Verified explicit parent cache; inherited requests never count as new HTTP."""
        source=Path(source).resolve()
        inventory=read_json(source/"artifact_hashes.json")
        prefix="literature/inherited/"+source.name+"/"
        for name,digest in inventory.items():
            if name.startswith("literature/"):
                path=within(source,name)
                if sha(path)!=digest:raise AgentError("parent_literature_hash_mismatch:"+name)
                dest=within(self.out,prefix+name[len("literature/"):])
                dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
        cards=read_json(source/"literature/publications.json")
        def remap(value):
            if isinstance(value,dict):return {k:remap(v) for k,v in value.items()}
            if isinstance(value,list):return [remap(v) for v in value]
            if isinstance(value,str) and value.startswith("literature/"):return prefix+value[len("literature/"):]
            return value
        for original in cards:
            card=remap(original);pid=card["publication_id"]
            card["cache_lineage"]={"source_run":str(source),"source_inventory_sha256":sha(source/"artifact_hashes.json"),"new_acquisition":False}
            self.cards[pid]=card;self.origins[pid]=card["origins"]
            for key in ["pmid","pmcid","doi"]:
                value=card["identifiers"].get(key)
                if value:self.aliases[{"pmid":"PMID:","pmcid":"PMCID:","doi":"DOI:"}[key]+value]=pid
            raw=read_json(within(self.out,card["content_cache_path"]))
            rec=next(r for r in raw["resultList"]["result"] if r["id"]==card["identifiers"]["id"] and r["source"]==card["identifiers"]["source"])
            self.candidates[pid]=(rec,{"cache_path":card["content_cache_path"],"request_id":card["content_request_id"],"response_sha256":card["content_sha256"]})
        self.budget.take("publications",len(cards))
        self.trace.add("verified_parent_literature_cache",source_run=str(source),unique_publications=len(cards),new_http_requests=0)
        self.save()

    def search(self, query, origin, purpose, source_record_id=None, category="direct_pair", evidence_ids=None):
        if category not in ["direct_pair", "single_gene_background", "model_relation"]:
            raise AgentError("invalid_search_category")
        try:
            result = super().search(query, origin, purpose, source_record_id)
            for row in result["results"]:
                rec = self.candidates[row["publication_id"]][0]
                row["pmcid"] = rec.get("pmcid")
            return {**result, "category": category, "related_evidence_ids": evidence_ids or []}
        finally:
            if self.queries:
                self.queries[-1].update(category=category, related_evidence_ids=evidence_ids or [])
                self.save()

    def fulltext(self, card):
        pmcid = card["identifiers"].get("pmcid")
        if not pmcid or not re.fullmatch(r"PMC\d+", pmcid):
            raise AgentError("full_text_unavailable_no_valid_PMCID")
        endpoint = FULLTEXT.format(pmcid=pmcid)
        for attempt in range(self.config["retries"] + 1):
            self.budget.take("http_requests")
            delay = max(0.0, self.config["min_interval_seconds"] - (time.monotonic()-self.last_request))
            if delay:
                time.sleep(min(delay, self.budget.remaining_seconds()))
            rid = f"http_{len(self.requests):03d}"
            record = {"request_id":rid, "endpoint":endpoint, "parameters":{}, "attempt":attempt,
                      "started_at":now(), "status":"failed", "http_status":None, "request_kind":"full_text_XML"}
            retry = False
            try:
                self.last_request = time.monotonic()
                response = self.session.get(endpoint, timeout=min(self.config["http_timeout_seconds"], self.budget.remaining_seconds()))
                record.update(http_status=response.status_code, final_url=response.url)
                raw = self.folder / "cache" / (rid + ".xml")
                raw.write_bytes(response.content)
                record.update(cache_path=str(raw.relative_to(self.out)), response_sha256=sha(raw))
                retry = response.status_code == 429 or response.status_code >= 500
                response.raise_for_status()
                if len(response.content) > self.config.get("max_fulltext_bytes", 10000000):
                    raise AgentError("full_text_exceeds_byte_limit")
                ids, units = parse_jats(response.content)
                if ids.get("pmid") != card["identifiers"].get("pmid") or str(ids.get("pmc", ids.get("pmcid", ""))).removeprefix("PMC") != pmcid[3:]:
                    raise AgentError("full_text_publication_identity_mismatch")
                if not units:
                    raise AgentError("full_text_no_readable_units")
                stem = "pub_" + text_sha(card["publication_id"])[:16]
                text_path = self.folder / (stem + ".fulltext.txt")
                passages = materialize_units(card["publication_id"], stem, units, text_path, self.out,
                    f"https://europepmc.org/articles/{pmcid}", now(), record["cache_path"], record["response_sha256"])
                card.update(content_version=2, full_text_fetched=True, access_level="full_text",
                            fulltext_cache_path=record["cache_path"], fulltext_sha256=record["response_sha256"],
                            fulltext_text_path=str(text_path.relative_to(self.out)), fulltext_text_sha256=sha(text_path))
                card["passages"].extend(passages)
                record["status"] = "completed"
                return
            except (requests.RequestException, ET.ParseError, AgentError) as e:
                record["error"] = str(e) if isinstance(e, AgentError) else type(e).__name__
                retry = retry or isinstance(e, (requests.Timeout, requests.ConnectionError))
                if not retry or attempt >= self.config["retries"]:
                    raise AgentError("full_text_fetch_failed:" + record["error"]) from e
            finally:
                record["finished_at"] = now()
                self.requests.append(record)
                self.trace.add("literature_http", **record)
                self.save()

    def fetch(self, publication_id, access="abstract", terms=None, reason="", limit=5):
        if access not in ["abstract", "full_text"] or not 1 <= limit <= 8:
            raise AgentError("invalid_fetch_access_or_limit")
        terms = terms or []
        if len(terms) > 8 or any(not t or len(t)>150 for t in terms):
            raise AgentError("invalid_excerpt_terms")
        pid = self.aliases.get(publication_id, publication_id)
        cached = pid in self.cards and (access == "abstract" or self.cards[pid].get("full_text_fetched"))
        event = {"publication_id":pid, "access_requested":access, "terms":terms, "reason":reason, "started_at":now(), "cache_hit":cached}
        try:
            card = super().fetch(pid)
            card["content_version"] = 2
            for p in card["passages"]:
                p.setdefault("source_url", card["source_url"])
                p.setdefault("retrieved_at", card["retrieved_at"])
                p.setdefault("content_kind", "abstract")
            if access == "full_text" and not card.get("full_text_fetched"):
                if not reason.strip():
                    raise AgentError("full_text_requires_reason")
                self.fulltext(card)
            candidates = [p for p in card["passages"] if p["access_level"] == access and not p.get("parent_passage_id")]
            def score(p):
                text = p["text"].casefold()
                return sum(bool(re.search(r"(?<!\w)"+re.escape(t.casefold())+r"(?!\w)", text)) for t in terms)
            ranked = sorted(candidates, key=lambda p:(-score(p), p["char_start"]))
            selected = [p for p in ranked if score(p)>0][:limit] if terms else ranked[:limit]
            # Return bounded exact windows while retaining table headers, full row in cache, and absolute offsets.
            excerpts = []
            for p in selected:
                if len(p["text"]) <= 2400:
                    excerpts.append(p)
                    continue
                starts = sorted({max(0, m.start()-300) for t in terms for m in re.finditer(re.escape(t), p["text"], re.I)}) or [0]
                for start in starts[:2]:
                    end = min(start+1800, len(p["text"]))
                    eid = p["passage_id"] + f":w{start}"
                    sub = {**p, "passage_id":eid, "parent_passage_id":p["passage_id"], "text":p["text"][start:end],
                           "char_start":p["char_start"]+start, "char_end":p["char_start"]+end,
                           "excerpt_note":"exact bounded window; table header/caption retained in locator; complete row in text cache"}
                    if not any(x["passage_id"]==eid for x in card["passages"]):
                        card["passages"].append(sub)
                    excerpts.append(sub)
            event.update(status="completed", outcome="relevant_content_candidates" if excerpts else "no_matching_content", returned_passage_ids=[p["passage_id"] for p in excerpts])
            return {"publication_id":pid, "title":card["title"], "identifiers":card["identifiers"], "source_url":card["source_url"],
                    "access_level":access, "full_text_fetched":card["full_text_fetched"], "cache_hit":cached,
                    "outcome":event["outcome"], "passages":[{**p,"column_reading":table_column_view(p)} if p.get("content_kind")=="table_row" else p for p in excerpts],
                    "note":"lexical relevance only; classify each used passage; tables/co-mention are not pair experiments"}
        except AgentError as e:
            event.update(status="failed", outcome="acquisition_failed", error=str(e))
            raise
        finally:
            event["finished_at"] = now()
            self.fetch_events.append(event)
            self.save()


def validate_publications(cards, root):
    """Authenticate metadata/abstract and regenerate full-text units from actual cached XML."""
    from ..validation import validate_literature
    import copy
    errors, passages = [], {}
    text_cache = {}
    for card in cards:
        legacy = copy.deepcopy(card)
        legacy["passages"] = [p for p in card["passages"] if p["access_level"] == "abstract"]
        legacy["full_text_fetched"] = False
        legacy["access_level"] = "abstract" if legacy["passages"] else "metadata_only"
        old_errors, _ = validate_literature([legacy], root)
        errors.extend(old_errors)
        full_units = {}
        if card.get("full_text_fetched"):
            try:
                raw = within(root, card["fulltext_cache_path"])
                if sha(raw) != card["fulltext_sha256"]:
                    errors.append("fulltext_raw_hash_mismatch")
                ids, units = parse_jats(raw.read_bytes())
                if ids.get("pmid") != card["identifiers"].get("pmid"):
                    errors.append("fulltext_identity_mismatch")
                text = "\n\n".join(u["text"] for u in units)
                if within(root, card["fulltext_text_path"]).read_text() != text or text_sha(text) != card["fulltext_text_sha256"]:
                    errors.append("fulltext_transform_mismatch")
                stem = "pub_" + text_sha(card["publication_id"])[:16]
                full_units = {f"{stem}:f{i:04d}":u for i,u in enumerate(units)}
            except (KeyError, OSError, ValueError, ET.ParseError, AgentError) as e:
                errors.append("fulltext_unverifiable:"+type(e).__name__)
        for p in card["passages"]:
            pid = p["passage_id"]
            try:
                if p["text_path"] not in text_cache:
                    body = within(root, p["text_path"]).read_text()
                    text_cache[p["text_path"]] = (body,text_sha(body))
                text,digest = text_cache[p["text_path"]]
                if digest!=p["text_sha256"] or text[p["char_start"]:p["char_end"]]!=p["text"]:
                    errors.append("passage_offset_or_hash:"+pid)
                if p["access_level"] == "full_text":
                    unit = full_units[p.get("parent_passage_id",pid)]
                    if p["locator"]!=unit["locator"] or p["content_kind"]!=unit["content_kind"]:
                        errors.append("fulltext_locator_mismatch:"+pid)
                if pid in passages:
                    errors.append("duplicate_passage:"+pid)
                passages[pid] = (p,card)
            except (OSError, KeyError, AgentError):
                errors.append("passage_unverifiable:"+pid)
    return errors, passages
