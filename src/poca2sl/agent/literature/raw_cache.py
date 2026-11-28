"""Whitelist-only raw literature reuse; never inherit old generated judgements."""
import copy
import shutil
from pathlib import Path
from ..common import AgentError, now, read_json, sha, within, write_json
from .full_text import FullTextLiterature, validate_publications

CARD_FIELDS={'publication_id','identifiers','title','year','source_url','retrieved_at','text_path','text_sha256','content_cache_path',
 'content_sha256','content_request_id','full_text_fetched','access_level','fulltext_cache_path','fulltext_sha256','fulltext_text_path','fulltext_text_sha256','content_version'}
PASSAGE_FIELDS={'passage_id','publication_id','text','section','paragraph','char_start','char_end','text_path','text_sha256','access_level',
 'source_url','retrieved_at','content_kind','locator','parent_passage_id','raw_cache_path','raw_sha256','excerpt_note'}
PATH_FIELDS={'text_path','content_cache_path','fulltext_cache_path','fulltext_text_path','raw_cache_path'}

class RawLiterature(FullTextLiterature):
    def import_raw_cache(self,source):
        source=Path(source).resolve();inventory=read_json(source/'artifact_hashes.json')
        original_file=source/'literature/publications.json'
        if sha(original_file)!=inventory['literature/publications.json']:raise AgentError('raw_cache_metadata_hash_mismatch')
        imported=[];mapping={}
        def remap_path(name):
            if name in mapping:return mapping[name]
            path=within(source,name)
            if name not in inventory or sha(path)!=inventory[name]:raise AgentError('raw_cache_file_hash_mismatch')
            dest=self.folder/'raw_cache'/(inventory[name]+path.suffix)
            dest.parent.mkdir(exist_ok=True);shutil.copyfile(path,dest)
            mapping[name]=str(dest.relative_to(self.out));return mapping[name]
        def sanitized(obj,allowed):
            out={k:copy.deepcopy(v) for k,v in obj.items() if k in allowed}
            for k in PATH_FIELDS & out.keys():out[k]=remap_path(out[k])
            return out
        for original in read_json(original_file):
            card=sanitized(original,CARD_FIELDS)
            card['passages']=[sanitized(p,PASSAGE_FIELDS) for p in original['passages']]
            card['origins']=[{'origin':'supplementary_literature','query_id':None,'source_record_id':None}]
            card['cache_lineage']={'source_run':str(source),'source_inventory_sha256':sha(source/'artifact_hashes.json'),
                'source_publications_sha256':sha(original_file),'imported_at':now(),'original_retrieved_at':original['retrieved_at'],
                'method':'whitelist raw text/metadata/locators only; no old query, claim, assessment or review','new_acquisition':False}
            imported.append(card)
        errors,_=validate_publications(imported,self.out)
        if errors:raise AgentError('raw_cache_authentication_failed:'+str(errors))
        self.budget.take('publications',len(imported))
        for card in imported:
            pid=card['publication_id'];self.cards[pid]=card;self.origins[pid]=card['origins']
            for key in ['pmid','pmcid','doi']:
                v=card['identifiers'].get(key)
                if v:self.aliases[{'pmid':'PMID:','pmcid':'PMCID:','doi':'DOI:'}[key]+v]=pid
            raw=read_json(within(self.out,card['content_cache_path']))
            rec=next(r for r in raw['resultList']['result'] if r['id']==card['identifiers']['id'] and r['source']==card['identifiers']['source'])
            self.candidates[pid]=(rec,{'cache_path':card['content_cache_path'],'request_id':card['content_request_id'],'response_sha256':card['content_sha256']})
        write_json(self.out/'raw_cache_import.json',{'source':str(source),'source_inventory_sha256':sha(source/'artifact_hashes.json'),
            'imported_at':now(),'file_mapping':mapping,'publications':len(imported),'card_allowlist':sorted(CARD_FIELDS),
            'passage_allowlist':sorted(PASSAGE_FIELDS),'new_http_requests':0,'old_generated_inputs_imported':False})
        self.trace.add('raw_cache_import',publications=len(imported),raw_files=len(mapping),new_http_requests=0)
        self.save()

    def status(self):
        if any(e.get('status')=='failed' for e in self.fetch_events):return 'partial'
        if self.queries:return super().status()
        return 'raw_cache_reused' if self.cards else 'not_requested'
