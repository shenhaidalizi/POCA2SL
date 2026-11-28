"""Read-only graph organization for discovery, meaning and conditional interpretation."""
import copy
from collections import defaultdict
from ..common import sha,read_json,write_json,AgentError

VERSION='CSKGSL_AGENT_HUMAN_READABLE_INTERPRETATION_v1'
RELATIONS={
 'enables':('功能注释','基因产物被注释具有该分子功能；不是对另一基因的激活，也不是唯一功能。'),
 'involved_in':('过程参与','基因产物参与该生物过程；不独自说明过程由它启动或控制。'),
 'located_in':('定位注释','基因产物可位于这个细胞部位；不表示唯一定位或与同部位所有蛋白直接互作。'),
 'is_active_in':('作用位置注释','基因产物在该部位发挥某种功能；不是对该部位的激活。'),
 'Reactome':('通路参与','数据库把该基因产物纳入这个通路；此边不表示它控制整条通路。'),
 'GeP':('编码关系','基因与其编码蛋白的映射；不是两个独立的功能证据。'),
 'Regulate':('调控关联','按原图方向记录调控关系；原标签没有说明激活还是抑制时不能补上符号。'),
 'PPI':('蛋白互作关联','记录的互作关联不等于任意条件下的因果调控或双扰动效应。'),
 'is_a':('本体类别关系','前者是后者的一类；这是术语层级，不是信号传递。'),
 'part_of':('组成关系','前者是后者的一部分；不是激活或抑制。'),
 'negatively regulates':('过程负向调节','本体中一个过程对另一个过程的负向调节关系；不能直接转换为某基因抑制另一基因。'),
 'positively regulates':('过程正向调节','本体过程间的正向调节；不是任意基因对的激活结论。'),
 'regulates':('过程调节','本体过程间的调节，不补上正负符号。'),
 'ExpressIN':('组织表达关联','数据库记录表达相关组织；不是本案例的实验组织。'),
 'HighExpression':('组织表达关联','数据库记录较高表达的组织背景；不填入案例癌种或细胞系。'),
 'AssociatdeWith':('数据库关联','原数据库关联；不能只按箭头推断致病或因果方向。'),
}
TYPE_MEANINGS={'MolecularFunction':'分子功能描述能做什么，例如结合或催化；不自动指明具体合作对象。',
 'BiologicalProcess':'生物过程描述多个活动共同完成的工作；宽泛过程不等于具体机制。',
 'CellularComponent':'细胞组分描述在哪里或属于何种结构；共享位置不等于直接互作。',
 'Pathway':'通路是多步活动的组织化描述；参与同一通路也不直接确定双扰动结果。',
 'Protein':'蛋白实体，与基因表达/编码映射需区分。','Gene':'基因实体；图中功能关系通常描述其产物。',
 'Anatomy':'解剖或组织背景，不自动成为当前案例条件。'}
BROAD={'GO:0005515','GO:0008150','GO:0016020','GO:0005737','GO:0005634'}


def term_id(nid):
    if ':GO:' in nid:return 'GO:'+nid.split(':GO:',1)[1]
    if nid.startswith('Pathway:R-HSA-'):return nid.split(':',1)[1]
    return None


def derive_paths(nodes,edges,start,end,max_hops=3,max_paths=12):
    """Simple undirected display paths on selected real canonical edges only."""
    adjacency=defaultdict(list)
    for eid,e in sorted(edges.items()):
        adjacency[e['source_id']].append((e['target_id'],eid,'canonical'))
        adjacency[e['target_id']].append((e['source_id'],eid,'reverse_traversal'))
    found=[]
    def visit(node,ns,es,directions):
        if node==end:
            kinds=[nodes[n]['type'] for n in ns[1:-1]]
            found.append({'path_id':'path_'+str(len(found)),'node_ids':ns,'edge_ids':es,'traversal':directions,
                'origin':'Agent_CPU_derived_from_selected_saved_edges','display_only':True,'independent_response':None,'model_direction':'unknown',
                'interpretation_scope':'shared_annotation_not_direct_interaction' if len(es)==2 and kinds and kinds[0] in ['MolecularFunction','BiologicalProcess','CellularComponent','Pathway'] else 'undirected_topological_connection_not_causal_chain',
                'selection_sources':{eid:edges[eid]['selection_sources'] for eid in es}});return
        if len(es)>=max_hops or len(found)>=max_paths:return
        for other,eid,d in sorted(adjacency[node]):
            if other not in ns and len(found)<max_paths:visit(other,ns+[other],es+[eid],directions+[d])
    if start in nodes and end in nodes:visit(start,[start],[],[])
    return found


def build_structure(bundle,provenance,summary,prediction_context):
    byid={e['evidence_id']:e for e in bundle['evidence']};rows=byid['message_scores']['values']['rows']
    rowmap={(m['endpoint_role'],m['mask_index']):(i,m) for i,m in enumerate(rows)}
    selected=defaultdict(list)
    for g in summary['important_graph_records']:selected[g['row_index']].append('endpoint_signed_IG_extremes')
    mainsets={}
    for item in summary['interventions']:
        if item['method'] not in mainsets or summary['quantities'][item['quantities']['K']]['value']>summary['quantities'][mainsets[item['method']]['quantities']['K']]['value']:mainsets[item['method']]=item
    for item in mainsets.values():
        for role,indexes in item['bound_members'].items():
            for ix in indexes:selected[rowmap[(role,ix)][0]].append('actual_set:'+item['set_id'])
    nodes={};edges={};messages={};model_facts={};oldfacts=prediction_context['core']['facts']
    for index in sorted(selected):
        row=rows[index];cid=str(row['canonical_edge_row_id']);c=provenance['canonical_edges'][cid];eid='edge_'+cid
        for side in ['head','tail']:
            nid=c[side+'_id'];typ=c[side+'_type'];tid=term_id(nid)
            nodes[nid]={'node_id':nid,'name':c[side+'_name'],'type':typ,'term_id':tid,
                'specificity':'broad_annotation' if tid in BROAD else 'not_automatically_graded','type_meaning':TYPE_MEANINGS.get(typ,'按原节点类型解释，不自动补充生物方向。')}
        category,meaning=RELATIONS.get(c['relation'],('原始关系','未建立专门语义映射，保留原标签，不自动当作调控。'))
        edge=edges.setdefault(eid,{'edge_id':eid,'canonical_edge_id':cid,'source_id':c['head_id'],'target_id':c['tail_id'],
            'relation':c['relation'],'display_relation':c['display_relation'],'relation_category':category,'plain_relation_meaning':meaning,
            'source_database':c['source'],'source_record_id':None,'publication_id':None,'selection_sources':[],
            'message_ids':[],'provenance_pointer':'/canonical_edges/'+cid})
        edge['selection_sources']=sorted(set(edge['selection_sources']+selected[index]))
        mid=row['endpoint_role']+':'+str(row['mask_index']);forward=row['direction']=='forward'
        messages[mid]={'message_id':mid,'edge_id':eid,'endpoint':row['endpoint_role'],'row_index':index,
            'canonical_direction':'source_to_target','message_source_id':c['head_id'] if forward else c['tail_id'],
            'message_target_id':c['tail_id'] if forward else c['head_id'],'message_direction':row['direction'],
            'message_relation':row['directed_relation'],'binding_group_id':row['endpoint_role']+':'+str(row['forward_reverse_pair_id']),
            'evidence_id':'message_scores','source_pointer':'/values/rows/'+str(index),
            'ig_context0':row.get('ig_context0'),'ig_context1':row.get('ig_context1'),'ig_average':row.get('ig_average'),
            'message_direction_is_biological_regulation':False}
        edge['message_ids'].append(mid)
        qid='message_scores.row_'+str(index)+'_ig_average'
        if qid in oldfacts:model_facts[qid]={**copy.deepcopy(oldfacts[qid]),'scope':'edge_message','edge_id':eid,'message_id':mid,
            'limitation':'Only this endpoint/context-averaged message score; never a pathway intervention or biological activation/inhibition.'}
    sets={}
    for item in mainsets.values():
        mids=[role+':'+str(ix) for role,ixs in item['bound_members'].items() for ix in ixs]
        sets[item['set_id']]={'set_id':item['set_id'],'evidence_id':item['evidence_id'],'method':item['method'],
            'message_ids':mids,'edge_ids':sorted({messages[mid]['edge_id'] for mid in mids}),
            'matching_status':item['matching_status'],'quantities':item['quantities'],
            'scope':'actual_evaluated_set; response belongs only to the entire bound message set'}
        if item['method']=='Final-D-local':
            sets[item['set_id']]['budget_definition']=item['K_definition']
            sets[item['set_id']]['budget_occurrences']=summary['quantities'][item['quantities']['K']]['value']
            sets[item['set_id']]['matching_definition']=item['matching_definition']
        for k in ['deletion_response','delete_output_delta','insertion_response']:
            fid=item['quantities'][k];model_facts[fid]={**copy.deepcopy(oldfacts[fid]),'scope':'set'}
    primary=next((s for s in summary['shapley'] if s['baseline']=='TRAIN_MEAN_EMBEDDING'),None)
    if primary:
        for q in primary['contributions'].values():model_facts[q]={**copy.deepcopy(oldfacts[q]),'scope':'modality','limitation':'cannot assign this whole-modality effect to a named path or edge'}
    paths=derive_paths(nodes,edges,bundle['case']['canonical_gene_ids'][bundle['case']['gene_a']],bundle['case']['canonical_gene_ids'][bundle['case']['gene_b']])
    return {'schema_version':VERSION,'case_id':bundle['case_id'],'identity':bundle['identity'],
        'case':prediction_context['core']['case'],'prediction_focus':prediction_context['core']['explanation_question']['focus'],
        'selection':{'type':'Agent_display_union_of_saved_records','rules':['existing summary: per-endpoint three positive/three negative IG extremes','all bound messages of the largest saved K main set for each method'],
            'original_named_subgraph_or_path':'unavailable','total_saved_message_rows':len(rows),'selected_message_rows':len(selected),
            'selected_canonical_edges':len(edges),'union_has_independent_effect':False,'path_enumeration':{'max_hops':3,'max_paths':12,'direction':'undirected display traversal','edge_scope':'selected union only','rule':'sorted simple DFS; no repeated nodes; preserve canonical direction per edge'}},
        'nodes':nodes,'edges':edges,'messages':messages,'actual_sets':sets,'derived_paths':paths,'model_facts':model_facts,
        'quality_records':[q for q in summary['quality'] if q['game_id'] in ['message_IG','endpoint_IG']],
        'provenance_breaks':provenance['breaks'],'common_knowledge':{'origin':'declared stable general ontology/relation knowledge, not a newly read paper','relations':{k:{'category':v[0],'meaning':v[1]} for k,v in RELATIONS.items()},'node_types':TYPE_MEANINGS},
        'scope_notes':['Selected union is a display organization, not a newly evaluated scientific subgraph.','Shared annotation is not direct interaction. Missing connections in this selected display are not absence of biology.','Reverse HGT messages are computational traversals; canonical biological relation is unchanged.','No classification inferred from label; missing species/cancer/cell line stay missing.']}


def validate_structure(structure,bundle,provenance):
    errors=[];rows=next(e['values']['rows'] for e in bundle['evidence'] if e['evidence_id']=='message_scores')
    for eid,e in structure['edges'].items():
        c=provenance['canonical_edges'].get(e['canonical_edge_id'])
        if not c or (e['source_id'],e['relation'],e['target_id'])!=(c['head_id'],c['relation'],c['tail_id']):errors.append('canonical_edge_mismatch:'+eid)
        for nid in [e['source_id'],e['target_id']]:
            if nid not in structure['nodes']:errors.append('missing_node:'+nid)
    for mid,m in structure['messages'].items():
        row=rows[m['row_index']];e=structure['edges'][m['edge_id']]
        expected=(e['source_id'],e['target_id']) if row['direction']=='forward' else (e['target_id'],e['source_id'])
        if expected!=(m['message_source_id'],m['message_target_id']) or row['mask_index']!=int(mid.split(':')[1]) or row['endpoint_role']!=m['endpoint']:errors.append('message_mapping_mismatch:'+mid)
    for p in structure['derived_paths']:
        if len(p['node_ids'])!=len(p['edge_ids'])+1:errors.append('bad_path_length')
        for i,eid in enumerate(p['edge_ids']):
            e=structure['edges'].get(eid)
            if not e or set(p['node_ids'][i:i+2])!={e['source_id'],e['target_id']}:errors.append('invented_path_edge:'+p['path_id'])
        if p['independent_response'] is not None or p['model_direction']!='unknown':errors.append('unevaluated_path_given_response')
    return {'passed':not errors,'errors':errors,'selected_nodes':len(structure['nodes']),'selected_edges':len(structure['edges']),'derived_display_paths':len(structure['derived_paths'])}


def reader_input(structure,terms):
    x=copy.deepcopy(structure);x.pop('messages')
    x['edges']={k:{f:v for f,v in e.items() if f not in ['provenance_pointer','message_ids']} for k,e in x['edges'].items()}
    x['model_facts']={k:{f:v for f,v in fact.items() if f in ['scope','edge_id','message_id','set_id','kind','subject','effect_direction','sl_direction','explanation_relation','original_quality_status','limitation','numerical_function']} for k,fact in x['model_facts'].items()}
    x['terms']={k:{f:v for f,v in t.items() if f in ['term_id','name','definition','aspect','content_kind','origin','source_url','species_in_definition','original_graph_label']} for k,t in terms.items() if any(n['term_id']==k for n in x['nodes'].values())}
    x['terms_read_status']='Full definitions included below have been delivered to this Agent; publication titles alone are not content.'
    return x
