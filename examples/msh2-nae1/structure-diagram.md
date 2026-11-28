# 实际关系示意

仅画正文引用的实际 canonical 边，最多十八条；箭头表示原关系，不是 HGT 消息方向。假说边没有混入。共享注释不是直接互作。

```mermaid
flowchart LR
  n0["signal transduction"]
  n1["regulation of apoptotic process"]
  n2["nucleus"]
  n3["nucleoplasm"]
  n4["cytoplasm"]
  n5["cytosol"]
  n6["protein-containing complex"]
  n7["MSH2"]
  n8["NAE1"]
  n9["DNA binding"]
  n10["NEDD8 activating enzyme activity"]
  n11["mismatched DNA binding"]
  n12["dinucleotide repeat insertion binding"]
  n13["protein heterodimerization activity"]
  n14["Neddylation"]
  n7 -->|"contributes_to"| n11
  n8 -->|"part_of"| n6
  n8 -->|"Reactome"| n14
  n7 -->|"contributes_to"| n12
  n8 -->|"is_active_in"| n2
  n8 -->|"enables"| n13
  n7 -->|"located_in"| n3
  n8 -->|"is_active_in"| n4
  n8 -->|"involved_in"| n0
  n8 -->|"involved_in"| n1
  n7 -->|"enables"| n9
  n8 -->|"contributes_to"| n10
  n7 -->|"is_active_in"| n2
  n8 -->|"located_in"| n5
```

边的逐项身份：edge_10337913, edge_4544098, edge_4830205, edge_4920681, edge_5473613, edge_5568542, edge_5981967, edge_6190842, edge_6259494, edge_6876204, edge_7274317, edge_809470, edge_868069, edge_9996893

选中干预的消息组和模型响应见 [解释结果](explanation.md)。
