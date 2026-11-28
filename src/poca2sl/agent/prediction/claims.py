"""Typed direction checks and prediction-focused rendering; historical validator retained."""
import copy
import re
from ..evidence_to_claim.claims import fill as fill_claim_values, validate_document as validate_claims_document, render as render_claims
from ..contracts import validate_schema
from .contracts import FINISH
from .context import direction_text

D_TOKEN=re.compile(r'\{\{d:([A-Za-z0-9_.:-]+)\}\}')


def fill_numbers(text,summary):
    # Preserve near-endpoint score precision; rounding a saved score to exactly one is misleading.
    for qid in summary['prediction'].values():
        value=summary['quantities'][qid]['value']
        text=text.replace('{{q:'+qid+'}}','未提供' if value is None else format(value,'.17g'))
    return fill_claim_values(text,summary)


def fill_directions(text,context):
    return D_TOKEN.sub(lambda m:direction_text(context['core']['facts'][m[1]]),text)


def project(document,context):
    """A lossless rendering projection; source LLM document never altered."""
    doc=copy.deepcopy(document);doc.pop('semantic_self_review',None)
    for c in doc['claims']:
        c.pop('direction_refs',None);c.pop('literature_bindings',None)
        for key in ['text','scope','rationale']:c[key]=fill_directions(c[key],context)
        c['limitations']=[fill_directions(t,context) for t in c['limitations']]
    for p in doc['report']:p['text']=fill_directions(p['text'],context)
    return doc


def validation_projection(document,context):
    """Normalize a Chinese fold identifier for the existing exact identity check only."""
    doc=project(document,context)
    def identity(text):return re.sub(r'第\s*(\d+)\s*折',lambda m:'fold_'+m[1],text)
    for c in doc['claims']:
        for key in ['text','scope','rationale']:c[key]=identity(c[key])
        c['limitations']=[identity(t) for t in c['limitations']]
    for p in doc['report']:p['text']=identity(p['text'])
    return doc


def prose_direction_errors(text,context,permitted):
    errors=[];facts=context['core']['facts']
    raw=D_TOKEN.sub('',text)
    raw=re.sub(r'\{\{(?:q|cmp):[^}]+\}\}','',raw)
    for fid in permitted:
        f=facts.get(fid)
        if not f:continue
        if f['kind']=='shapley':
            wrong={'up':'降低|压低|拉低|负向|向下|下拉|抑低','down':'提高|抬高|正向|向上|上推','zero':'提高|抬高|降低|压低'}[f['effect_direction']]
            # Explicit atomic subject -> predicate, including JSON-correct/prose-reversed regressions.
            pattern=re.escape(f['subject'])+r'(?:\s|的|贡献|归因|作用|则|是|为|表现为|对输出|使输出|使分数|相对基线|会|仍|主要|整体|呈现){0,10}(?:'+wrong+')'
            if re.search(pattern,raw):errors.append('prose_direction_contradiction:'+fid)
            if f['value']!=0 and re.search(re.escape(f['subject'])+r'(?:\s|的|贡献|归因|作用|是|为){0,8}(?:零|没有贡献)',raw):errors.append('nonzero_called_zero:'+fid)
        if f['kind'] in ['retained_set','delete_operation','insert_operation']:
            op={'retained_set':'保留','delete_operation':'删除','insert_operation':'插入'}[f['kind']]
            wrong='降低|压低|下降|向下' if f['effect_direction']=='up' else '升高|提高|抬高|向上|上升' if f['effect_direction']=='down' else '升高|降低'
            subject=re.escape(f['set_id'])
            if re.search(op+r'(?:集合|\s)*'+subject+r'[^。；，]{0,18}(?:'+wrong+')',raw) or re.search(subject+r'[^。；，]{0,8}'+op+r'[^。；，]{0,12}(?:'+wrong+')',raw):
                errors.append('prose_intervention_direction_contradiction:'+fid)
    if re.search(r'(?:因为|由于)[^。；]{0,25}(?:标签|查不到|未查到|未找到文献)[^。；]{0,25}(?:低分|高分|预测|判定)',raw):errors.append('label_or_retrieval_as_prediction_cause')
    if re.search(r'(?:全部|所有)\s*IG\s*(?:均|都)?(?:无效|失败)|A\s*(?:的)?(?:全部|所有)\s*(?:上下文|context)\s*(?:均|都)?失败',raw):errors.append('local_quality_overgeneralized')
    if re.search(r'(?:PPI|KG|Pathway)[^。；]{0,12}(?:负贡献|负向)[^。；]{0,10}(?:说明|表明|证明)[^。；]{0,12}(?:不存在|没有)(?:共同通路|PPI|联系|生物)',raw):errors.append('modality_sign_as_absent_biology')
    if context['core']['classification']['status']=='not_provided' and re.search(r'(?:正式阈值为|分类阈值为|正式预测类别为|判定为阳性|判定为阴性)',raw):errors.append('invented_classification')
    if re.search(r'(?:相反|冲突)[^。；]{0,15}(?:证明|表示|意味着)[^。；]{0,10}(?:不确定性高|置信度低)',raw):errors.append('invented_uncertainty')
    return errors


def semantic_scope_errors(document,cards,fetch_events):
    """Catch concrete acquisition/direction errors; not a general biological oracle."""
    errors=[];seen={p for e in (fetch_events or []) if e.get('status')=='completed' for p in e.get('returned_passage_ids',[])}
    literature_claims={c['claim_id'] for c in document['claims'] if c['claim_type'] in ['literature_fact','mechanism_hypothesis'] and c['passage_ids']}
    for c in document['claims']:
        if not set(c['passage_ids'])<=seen:errors.append(c['claim_id']+':literature_passage_not_observed_by_agent')
    for paragraph in document['report']:
        text=paragraph['text'];label='report_'+paragraph['section']
        if re.search(r'(?:向|朝)(?:另|相反的?)[一]?方向变化',text):errors.append(label+':ambiguous_relative_direction_use_explicit_bound_fact')
        if re.search(r'净贡献[^。；]{0,8}(?:符号|正负)[^。；]{0,8}不影响[^。；]{0,12}(?:绝对|最终)?输出',text):errors.append(label+':net_contribution_affects_output_but_does_not_alone_determine_it')
        if re.search(r'(?:文献|论文)[^。；]{0,12}(?:仅|只)?提供[^。；]{0,25}(?:背景|支持|功能|证据)',text) and not literature_claims.intersection(paragraph['claim_ids']):
            errors.append(label+':literature_support_statement_needs_observed_passage_and_linked_claim')
        if any(c.get('full_text_fetched') for c in cards) and re.search(r'缓存[^。；]{0,12}(?:只|仅)(?:含|有)[^。；]{0,15}(?:摘要|题录)',text):
            errors.append(label+':cache_access_level_misrepresented_full_text_is_available')
    return errors


def validate_document(document,summary,bundle,cards,root,context,require_coverage=True,strict_semantics=False,fetch_events=None):
    try:validate_schema(document,FINISH)
    except ValueError as e:return {'passed':False,'errors':['schema:'+str(e)],'accepted_claim_ids':[],'rejected_claims':{}}
    errors=semantic_scope_errors(document,cards,fetch_events) if strict_semantics else [];facts=context['core']['facts'];byclaim={c['claim_id']:c for c in document['claims']}
    passages={p['passage_id']:(p,card) for card in cards for p in card['passages']}
    for c in document['claims']:
        cid=c['claim_id'];allowed={r['fact_id'] for r in c['direction_refs']};qids={r['quantity_id'] for r in c['numeric_refs']}
        for r in c['direction_refs']:
            f=facts.get(r['fact_id'])
            if not f:errors.append(cid+':unknown_direction_fact');continue
            if any(r[k]!=f[k] for k in ['effect_direction','explanation_relation']):errors.append(cid+':direction_reference_mismatch')
            if f['evidence_id'] not in c['evidence_ids'] or f['quantity_id'] not in qids:errors.append(cid+':unbound_direction_evidence')
        # Correct per-operation JSON cannot excuse a prose assertion that merges opposite operations.
        for eid in {a['evidence_id'] for a in c['intervention_assertions']}:
            directions={a['operation']:a['output_direction'] for a in c['intervention_assertions'] if a['evidence_id']==eid}
            if set(directions)=={'delete','insert'} and directions['delete']!=directions['insert'] and re.search(r'(?:两操作|删除与插入|删除和插入)(?:的|方向|彼此|作用|却|均|都|是){0,8}(?:一致|相同)',c['text']):
                errors.append(cid+':delete_and_insert_are_opposite_operations_here_not_same_direction')
        texts=[c['text'],c['scope'],c['rationale'],*c['limitations']]
        for text in texts:
            if not set(D_TOKEN.findall(text))<=allowed:errors.append(cid+':unbound_direction_placeholder')
            errors.extend(cid+':'+e for e in prose_direction_errors(text,context,allowed))
        bound=set()
        for bind in c['literature_bindings']:
            pid=bind['passage_id'];bound.add(pid)
            if pid not in c['passage_ids'] or pid not in passages:errors.append(cid+':unbound_literal_passage');continue
            if not bind['exact_quote'] or bind['exact_quote'] not in passages[pid][0]['text']:errors.append(cid+':quote_not_in_exact_passage')
            if not bind['supported_clause'] or bind['supported_clause'] not in c['text']:errors.append(cid+':support_clause_not_in_claim')
        if c['claim_type'] in ['literature_fact','mechanism_hypothesis'] and set(c['passage_ids'])!=bound:errors.append(cid+':each_literature_passage_needs_exact_binding')
        if c['claim_type']=='literature_fact' and len({passages[p][1]['publication_id'] for p in c['passage_ids'] if p in passages})>1:errors.append(cid+':split_cross_paper_atomic_fact')
    for p in document['report']:
        allowed={r['fact_id'] for cid in p['claim_ids'] if cid in byclaim for r in byclaim[cid]['direction_refs']}
        if not set(D_TOKEN.findall(p['text']))<=allowed:errors.append('report_'+p['section']+':unbound_direction_placeholder')
        errors.extend('report_'+p['section']+':'+e for e in prose_direction_errors(p['text'],context,allowed))
    if errors and any('unknown_direction_fact' in x or 'unbound_direction_placeholder' in x for x in errors):
        check={'passed':False,'errors':[],'accepted_claim_ids':[],'rejected_claims':{}}
    else:
        check=validate_claims_document(validation_projection(document,context),summary,bundle,cards,root)
    if require_coverage:
        first=' '.join(p['text'] for p in document['report'] if p['section']=='summary')
        whole=' '.join(p['text'] for p in document['report'])
        required=set(summary['prediction'].values())
        primary=next((s for s in summary['shapley'] if s['baseline']=='TRAIN_MEAN_EMBEDDING'),None)
        if primary:
            required.update(primary['quantities'][k] for k in ['base_logit','positive_sum','negative_sum','net_sum'] if k in primary['quantities'] and summary['quantities'][primary['quantities'][k]]['value'] is not None)
            if not set(primary['contributions'].values())<=set(D_TOKEN.findall(whole)):errors.append('coverage:all_modality_directions_including_opposed_required')
            for role in ['aligned','opposed']:
                choices=[facts[q] for q in primary['contributions'].values() if facts[q]['explanation_relation']==role]
                if choices and max(choices,key=lambda f:abs(f['value']))['fact_id'] not in D_TOKEN.findall(first):errors.append('coverage:summary_missing_main_'+role)
            if summary['quantities'][primary['quantities']['base_logit']]['value'] is None and not re.search('基线[^。]{0,15}(?:缺失|未保存|未提供)',whole):errors.append('coverage:missing_baseline_not_disclosed')
        if not required<=set(re.findall(r'\{\{q:([^}]+)\}\}',first)):errors.append('coverage:summary_missing_output_or_baseline_sums')
        if summary['interventions'] and not any(facts.get(q,{}).get('kind') in ['retained_set','delete_operation','insert_operation'] for q in D_TOKEN.findall(first)):errors.append('coverage:summary_missing_local_intervention')
    review=document['semantic_self_review']
    if not review['directions_checked'] or not review['citations_checked']:errors.append('LLM_self_review_not_recorded')
    check['errors']=sorted(set(check['errors']+errors));check['passed']=not check['errors']
    byid={e['evidence_id']:e for e in bundle['evidence']}
    guidance=[]
    for c in document['claims']:
        normalized={byid[e]['quality_status'] for e in c['quality_evidence_ids'] if e in byid} & {'passed','failed','not_checked','unavailable'}
        expected='mixed' if len(normalized)>1 else next(iter(normalized),'not_checked')
        if c['explanation_quality_status']!=expected:guidance.append({'claim_id':c['claim_id'],'expected_explanation_quality_status':expected,
            'bound_original_states':{e:byid[e]['quality_status'] for e in c['quality_evidence_ids'] if e in byid},'reason':'reference pool quality is distinct from numerical check status'})
    from .context import context_view
    check['repair_guidance']={'quality':guidance,'report_requirements':context_view(context,summary)['report_requirements']}

    for cid in byclaim:
        local=[e[len(cid)+1:] for e in check['errors'] if e.startswith(cid+':')]
        if local:
            check['rejected_claims'][cid]=sorted(set(check['rejected_claims'].get(cid,[])+local))
            if cid in check['accepted_claim_ids']:check['accepted_claim_ids'].remove(cid)
    check['model_explanation_status']='formed_with_limits' if check['passed'] else 'validation_failed'
    check['biological_support_status']='conditional_hypotheses_unverified' if any(c['claim_type']=='mechanism_hypothesis' for c in document['claims']) else 'background_only' if any(c['claim_type']=='literature_fact' for c in document['claims']) else 'not_established'
    check['semantic_review_status']='actual_LLM_self_review; independent_domain_review_pending'
    return check


def render(summary,document,cards,queries,status,context):
    doc=project(document,context)
    appendix=render_claims(summary,doc,cards,queries,status)
    def val(q):return '未提供' if summary['quantities'][q]['value'] is None else format(summary['quantities'][q]['value'],'.12g')
    c=summary['case'];core=context['core']
    lines=[f"# {c['gene_a']}–{c['gene_b']}：模型为什么给出这个分数",'',
        f"`{summary['case_id']}`；`{summary['identity']['model']}`；{c['CV']} / fold {c['fold']}。",'',
        '以下综合段落由本次真实 LLM 生成；数值、方向短句及事实表由程序从冻结记录填入。','']
    titles={'summary':'判断摘要','model':'分数如何形成','interventions':'已保存局部干预','literature':'生物学来源支持','boundary':'目前能解释到哪里','limitations':'解释质量与后续核实'}
    for section,title in titles.items():
        lines+=['## '+title,'']
        for p in doc['report']:
            if p['section']==section:
                lines+=[fill_numbers(p['text'],summary)+' '+' '.join(f"[{cid}](evidence_appendix.md#{cid.lower()})" for cid in p['claim_ids']),'']
        if section=='model':
            for s in summary['shapley']:
                if s['baseline']!='TRAIN_MEAN_EMBEDDING':continue
                lines +=[f"程序事实表：`{s['baseline']}` / `{s['numerical_function']}`，单位 logit；[{s['evidence_id']}](evidence.json)。",'',
                    '| 项目 | 保存值或有来源的算术值 | 方向与解释角色 |','|---|---:|---|',f"| 保存的基线输出 | {val(s['quantities']['base_logit'])} | 基线缺失时不反推补值 |"]
                for name,q in s['contributions'].items():lines.append(f"| {name} | {val(q)} | {direction_text(core['facts'][q])} |")
                for key,label in [('positive_sum','正贡献合计'),('negative_sum','负贡献合计'),('net_sum','净贡献'),('prediction_logit_replayed','完整输出'),('recomputed_residual','本次加和残差')]:
                    lines.append(f"| {label} | {val(s['quantities'][key]) if key in s['quantities'] else '未提供'} | — |")
                lines+=['',f"原质量 `{s['historical_quality_status']}`；本次同目标/基线算术 `{s['recheck_status']}`。",'']
    label=context['label_comparison'];classification=core['classification']
    lines +=['## 标签对照与状态（程序生成）','',f"数据集标签 `{label['value']}`，角色 `{label['role']}`；仅作对照，不进入核心方向整理或预测原因。来源及行身份见 [预测上下文](prediction_context.json)。",'',
        f"保存的正式分类规则：`{classification['status']}`；预测类别：`{classification['predicted_class']}`；阈值：`{classification['threshold']}`；数值空间：`{classification['threshold_space']}`。未提供预测不确定性估计。",'',
        f"模型解释：`{status.get('model_explanation_status')}`；生物学支持：`{status.get('biological_support_status')}`；运行：`{status.get('execution_status')}`。",'',
        '未校准 score 不是人群 SL 概率。上述模型解释及文献语义审阅均未构成生物因果验证。','',
        '[完整证据与主张附录](evidence_appendix.md) · [质量核验](validation.json) · [实际调用与成本](run_manifest.json)','']
    return '\n'.join(lines),appendix
