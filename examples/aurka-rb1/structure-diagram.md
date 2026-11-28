# 实际关系示意

仅画正文引用的实际 canonical 边，最多十八条；箭头表示原关系，不是 HGT 消息方向。假说边没有混入。共享注释不是直接互作。

```mermaid
flowchart LR
  n0["peptidyl-serine phosphorylation"]
  n1["regulation of centromere complex assembly"]
  n2["nucleoplasm"]
  n3["cytosol"]
  n4["Rb-E2F complex"]
  n5["RNA polymerase II transcription regulator complex"]
  n6["AURKA"]
  n7["RB1"]
  n8["protein binding"]
  n9["Condensation of Prophase Chromosomes"]
  n10["AURKA Activation by TPX2"]
  n7 -->|"located_in"| n3
  n7 -->|"involved_in"| n1
  n6 -->|"enables"| n8
  n6 -->|"located_in"| n2
  n7 -->|"enables"| n8
  n4 -->|"is_a"| n5
  n6 -->|"located_in"| n3
  n6 -->|"Reactome"| n10
  n7 -->|"Reactome"| n9
  n6 -->|"involved_in"| n0
  n7 -->|"located_in"| n2
```

边的逐项身份：edge_2155934, edge_2255425, edge_3150488, edge_3367574, edge_3838541, edge_7654732, edge_7664126, edge_8231052, edge_851751, edge_8892516, edge_8995366

选中干预的消息组和模型响应见 [解释结果](explanation.md)。
