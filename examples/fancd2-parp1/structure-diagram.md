# 实际关系示意

仅画正文引用的实际 canonical 边，最多十八条；箭头表示原关系，不是 HGT 消息方向。假说边没有混入。共享注释不是直接互作。

```mermaid
flowchart LR
  n0["nucleus"]
  n1["nucleoplasm"]
  n2["DNA repair complex"]
  n3["FANCD2"]
  n4["PARP1"]
  n5["protein binding"]
  n6["NAD+-protein-serine ADP-ribosyltransferase activity"]
  n7["NAD+-protein-tyrosine ADP-ribosyltransferase activity"]
  n8["NAD+-protein-histidine ADP-ribosyltransferase activity"]
  n9["NAD+-histone H2BS6 serine ADP-ribosyltransferase activity"]
  n10["NAD+-protein ADP-ribosyltransferase activity"]
  n11["Formation of Incision Complex in GG-NER"]
  n12["Fanconi Anemia Pathway"]
  n7 -->|"is_a"| n10
  n3 -->|"is_active_in"| n0
  n3 -->|"Reactome"| n12
  n3 -->|"part_of"| n2
  n9 -->|"is_a"| n6
  n4 -->|"enables"| n7
  n3 -->|"located_in"| n1
  n4 -->|"enables"| n8
  n3 -->|"enables"| n5
  n4 -->|"is_active_in"| n0
  n4 -->|"enables"| n5
  n4 -->|"located_in"| n1
  n4 -->|"enables"| n9
  n4 -->|"Reactome"| n11
  n8 -->|"is_a"| n10
```

边的逐项身份：edge_10006584, edge_1003534, edge_10047865, edge_10135603, edge_2482926, edge_2804180, edge_3139749, edge_3202289, edge_4437421, edge_4670373, edge_4833826, edge_5884172, edge_6691949, edge_7442647, edge_9872110

选中干预的消息组和模型响应见 [解释结果](explanation.md)。
