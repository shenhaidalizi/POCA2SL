"""Grounded units and paragraph rendering without injected sentence fragments."""
import copy,re,html
from .common import AgentError
from .contracts import validate_schema
from .contracts_v4 import FINISH
TOKEN=re.compile(r'\{\{(entity|direction|number):([^}]+)\}\}')


def fill(text,structure,summary):
    def one(m):
        kind,key=m.groups()
        if kind=='entity':return structure['nodes'][key]['name']
        if kind=='direction':
            f=structure['model_facts'][key];return {'up':'升高','down':'降低','zero':'不变','unknown':'未确定'}[f['sl_direction']]
        v=summary['quantities'][key]['value'];return '未提供' if v is None else format(v,'.12g')
    return TOKEN.sub(one,text)


def validate_document(doc,structure,summary,cards,fetch_events,terms):
    errors=[]
    try:validate_schema(doc,FINISH)
    except ValueError as e:return {'passed':False,'errors':['schema:'+str(e)],'semantic_validated':False}
    nodes=structure['nodes'];edges=structure['edges'];paths={p['path_id']:p for p in structure['derived_paths']};facts=structure['model_facts']
    passages={p['passage_id']:p for c in cards for p in c['passages']};seen={pid for e in fetch_events if e.get('status')=='completed' for pid in e.get('returned_passage_ids',[])}
    uids=set();edge_count=0;hypotheses=[]
    for u in doc['units']:
        uid=u['unit_id']
        if uid in uids or not re.fullmatch('[A-Za-z0-9_-]{1,60}',uid):errors.append('duplicate_or_invalid_unit_id:'+uid)
        uids.add(uid);refs=set()
        for a in u['observed_edges']:
            e=edges.get(a['edge_id']);refs.add(a['edge_id']);edge_count+=1
            if e is None or any(a[k]!=e[k] for k in ['source_id','relation','target_id']):errors.append(uid+':observed_edge_or_direction_not_in_frozen_structure:'+a['edge_id'])
        if any(n not in nodes for n in u['node_ids']):errors.append(uid+':invented_observed_node')
        if any(p not in paths for p in u['path_ids']):errors.append(uid+':invented_observed_path')
        for kid in u['knowledge_refs']:
            valid=kid in terms or kid.startswith('common:relation:') and kid[len('common:relation:'):] in structure['common_knowledge']['relations'] or kid.startswith('common:type:') and kid[len('common:type:'):] in structure['common_knowledge']['node_types']
            if not valid:errors.append(uid+':unknown_knowledge_reference:'+kid)
        for link in u['model_links']:
            fid=link['reference_id']
            if link['scope']=='derived_path':
                if fid not in paths or fid not in u['path_ids'] or link['direction']!='unknown':errors.append(uid+':unevaluated_path_cannot_borrow_response')
                continue
            fact=facts.get(fid)
            if not fact or link['scope']!=fact['scope'] or link['direction']!=fact['sl_direction']:errors.append(uid+':model_direction_or_scope_mismatch:'+fid);continue
            contrary='升高|抬高|提高' if fact['sl_direction']=='down' else '降低|压低|拉低' if fact['sl_direction']=='up' else None
            if contrary and re.search(r'(?:使|令|让)(?:模型)?(?:输出|分数|目标)(?:明显|略微)?(?:'+contrary+r')',link['interpretation']) and not re.search('不能|不应|并非',link['interpretation']):errors.append(uid+':model_prose_direction_contradiction')
            if fact['scope']=='edge_message' and fact['edge_id'] not in refs:errors.append(uid+':message_effect_not_bound_to_edge')
            if fact['scope']=='set' and not set(structure['actual_sets'][fact['set_id']]['edge_ids']).issubset(refs) and re.search('这条路径|该路径|单条边|该边',link['interpretation']):errors.append(uid+':set_response_assigned_to_subset')
            if fact['scope']=='modality' and re.search('路径.*(?:升高|降低)|这条边.*(?:升高|降低)',link['interpretation']):errors.append(uid+':modality_response_assigned_to_path')
        for h in u['hypotheses']:
            hypotheses.append(h)
            if not h['assumptions'] or not h['basis'].strip() or not (u['observed_edges'] or u['path_ids']):errors.append(uid+':hypothesis_needs_observation_and_extra_assumptions')
            if re.search(r'(?<!未)(?<!尚未)(?:已被证实|已经证明)|(?:实验已|实验证据已经)证明',h['proposal']):errors.append(uid+':unverified_hypothesis_presented_as_confirmed')
        for r in u['literature_refs']:
            pid=r['passage_id'];p=passages.get(pid)
            if not p or pid not in seen or not r['exact_quote'] or r['exact_quote'] not in p['text']:errors.append(uid+':unread_or_fabricated_literature')
            if r['supported_clause'] not in ' '.join([u['observation'],u['plain_meaning'],u['interpretation']]):errors.append(uid+':literature_clause_not_bound')
        body=' '.join([u['observation'],u['plain_meaning'],u['interpretation'],*u['limits']])
        if re.search('反向(?:消息|边)(?:直接|因此|从而|可以)?(?:证明|表明)[^。；]{0,15}(?:反向调控|激活|抑制)',body):errors.append(uid+':computational_reverse_not_biological_regulation')
        if re.search('共享[^。；]{0,12}(?:注释|定位)(?:可|可以|足以|因此|从而|就|能)?(?:证明|说明)(?:二者)?直接',body):errors.append(uid+':shared_annotation_not_direct_interaction')
    if not edge_count:errors.append('no_actual_graph_observation')
    sections={p['section'] for p in doc['report']}
    if not {'discovery','meaning','association','limits'}<=sections:errors.append('missing_reader_section')
    for p in doc['report']:
        if not p['unit_ids'] or any(u not in uids for u in p['unit_ids']):errors.append('paragraph_unbound_to_units:'+p['section'])
        if not p['text'].strip():errors.append('empty_reader_paragraph')
        if '{{d:' in p['text'] or re.search('使输出删除集合|净贡献的贡献|贡献向上，与当前',p['text']):errors.append('sentence_granularity_splice')
        if re.search('(?:已经|已被)(?:证实|证明)[^。；]{0,12}(?:SL机制|补偿机制)',p['text']):errors.append('hypothesis_overclaim_in_report')
        bound=[u for u in doc['units'] if u['unit_id'] in p['unit_ids']]
        if re.search('(?:文献|研究|论文)(?:已经|已|表明|证明|发现)',p['text']) and not any(u['literature_refs'] for u in bound):errors.append('unread_paper_claim_in_report')
        if re.search('(?:查不到论文|没有论文|未显示连接)[^。；]{0,20}(?:因此|所以)[^。；]{0,12}(?:不是SL|低分|不构成SL)',p['text']):errors.append('absence_as_non_SL_reason')
        for m in TOKEN.finditer(p['text']):
            kind,key=m.groups()
            if kind=='entity' and key not in nodes or kind=='direction' and key not in facts or kind=='number' and key not in summary['quantities']:errors.append('unknown_atomic_placeholder')
    if not all(doc['self_review'][k] for k in ['actual_structure_checked','hypotheses_separated','reader_understanding_checked']):errors.append('self_review_incomplete')
    return {'passed':not errors,'errors':sorted(set(errors)),'units':len(doc['units']),'grounded_edge_references':edge_count,'conditional_hypotheses':len(hypotheses),
        'metrics_required_in_main_report':False,'pair_publication_required':False,'semantic_validated':False,
        'review_scope':'Schema, actual graph identity, references and numerical direction checks; readability/biological meaning require readback, not automatic proof.'}


def render(doc,structure,summary,terms,cards):
    case=structure['case'];titles={'discovery':'这次解释中，最值得关注的是什么','meaning':'这些关系怎么理解','association':'把这些线索联系起来，可以想到什么','limits':'目前还不能确定什么'}
    lines=[f"# {case['gene_a']}–{case['gene_b']}：读懂这次解释",'']
    for section,title in titles.items():
        lines+=['## '+title,'']
        for p in doc['report']:
            if p['section']==section:
                links=' '.join(f"[线索{list(u['unit_id'] for u in doc['units']).index(uid)+1}](technical_appendix.md#{uid})" for uid in p['unit_ids'])
                lines+=[fill(p['text'],structure,summary)+' '+links,'']
    lines+=['[查看实际关系示意](structure_diagram.md) · [结构与数值附录](technical_appendix.md)','',
        '正文自然段来自本次真实 LLM；程序只排版、替换原子标签并添加来源链接。读者可据附录区分实际图关系、术语背景和进一步假设。','']
    appendix=[f"# {case['gene_a']}–{case['gene_b']} 技术附录",'',f"案例 `{structure['case_id']}`；模型 `{structure['identity']['model']}`。",'',
        '展示结构是 Agent 从已有解释记录整理的并集；路径为所选边上的 CPU 拓扑整理，没有独立归因或干预值。完整实际成员、消息方向和来源见 [结构输入](interpretation_structure.json)。','']
    for u in doc['units']:
        appendix +=[f'<a id="{u["unit_id"]}"></a>',f"## {u['title']}",'','实际观察：'+u['observation'],'','通俗含义：'+u['plain_meaning'],'','综合解读：'+u['interpretation'],'',
            '实际边：'+', '.join(a['edge_id'] for a in u['observed_edges'])+'；展示路径：'+', '.join(u['path_ids']),'']
        for kid in u['knowledge_refs']:
            if kid in terms:appendix +=[f"- 术语 [{terms[kid]['name']}]({terms[kid]['source_url']})：{terms[kid]['definition']}"]
            else:appendix +=['- 通用知识：`'+kid+'`（关系/类型含义，不冒充新读论文）。']
        for h in u['hypotheses']:appendix+=['','候选联想：'+h['proposal'],'','额外假设：'+'；'.join(h['assumptions']),'','推断依据：'+h['basis'],'','替代解释：'+h['alternative'],'','待核查：'+h['verification'],'']
        for m in u['model_links']:appendix+=['模型作用：`'+m['reference_id']+'` / '+m['scope']+' / '+m['direction']+'；'+m['interpretation'],'']
        if u['limits']:appendix+=['适用范围：'+'；'.join(u['limits']),'']
    appendix+=['## 后台数值与质量','','| 量值 | 保存或派生值 | 单位 |','|---|---:|---|']
    for qid,q in summary['quantities'].items():
        if qid.startswith('prediction.') or qid in structure['model_facts'] or any(qid in s['quantities'].values() for s in structure['actual_sets'].values()) or qid.startswith('shapley_0.'):
            appendix.append(f"| `{qid}` | {q['value']} | {q['target_scale']} |")
    appendix+=['','D=full−deleted；delete_delta=−D；I=inserted−empty。各自背景不能互换。原始量、来源与所有随机参照见 [evidence_summary.json](evidence_summary.json)。','',
        '| 质量记录 | endpoint/context | 原状态 |','|---|---|---|']
    for q in structure['quality_records']:appendix.append(f"| {q['evidence_id']} | {q['endpoint']} / {q['partner_context']} | {q['quality_status']} |")
    appendix+=['','[全部冻结证据](evidence.json) · [原图来源链](provenance.json) · [结构化解释单元](interpretation_document.json) · [检查与读回](validation.json) · [实际用量](run_manifest.json)','']
    return '\n'.join(lines),'\n'.join(appendix)


def diagram(doc,structure):
    used=sorted({a['edge_id'] for u in doc['units'] for a in u['observed_edges']})[:18]
    nodes=sorted({n for eid in used for n in [structure['edges'][eid]['source_id'],structure['edges'][eid]['target_id']]})
    aliases={n:'n'+str(i) for i,n in enumerate(nodes)}
    lines=['# 实际关系示意','','仅画正文引用的实际 canonical 边，最多十八条；箭头表示原关系，不是 HGT 消息方向。假说边没有混入。共享注释不是直接互作。','', '```mermaid','flowchart LR']
    for n in nodes:lines.append(f'  {aliases[n]}["{html.escape(structure["nodes"][n]["name"],quote=True)}"]')
    for eid in used:
        e=structure['edges'][eid];lines.append(f'  {aliases[e["source_id"]]} -->|"{html.escape(e["relation"])}"| {aliases[e["target_id"]]}')
    lines+=['```','','边的逐项身份：'+', '.join(used),'','完整成员及未画出的实际边见 [结构输入](interpretation_structure.json)。','']
    return '\n'.join(lines)
