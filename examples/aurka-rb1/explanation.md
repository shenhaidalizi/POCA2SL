# AURKA–RB1: model explanation

[All examples](../README.md) · [Agent report (中文)](agent-report.zh-CN.md) · [Graph diagram](structure-diagram.md)

Saved pan-cancer case `CLIN_CV3_F3_000127` (CV3, fold 3). The SL prediction score is **0.9473** (sigmoid score; not a calibrated probability). Numerical values below are rounded.

## Modality contributions

Signed Shapley contributions in logit units, relative to mean projected embeddings from the training fold:

| Modality | Contribution |
| --- | ---: |
| DepMap | +2.3218 |
| TCGA statistics | +1.2490 |
| TCGA PoE | +0.3668 |
| PPI | +0.3158 |
| Pathway | −0.1399 |
| Knowledge graph | −0.7799 |

## Intervention responses

| Graph condition | Prediction logit |
| --- | ---: |
| Full graph input | 2.8897 |
| Delete the selected set | 3.9483 |
| Keep only the selected set | 3.5782 |
| Delete all intervenable messages | 3.4607 |

Deleting the selected set increased the output by **1.0585 logit units**, with the non-graph inputs unchanged. Thus some information can lower the output even when the overall prediction score is high.

## Selected graph relations

Final-D-local selected five groups at a budget of 10 layer-expanded message occurrences. The table shows original graph orientation. The measured response belongs to the **whole selected set**.

| Source | Graph relation | Target |
| --- | --- | --- |
| RB1 | `located_in` | cytosol |
| AURKA | `enables` | protein binding |
| RB1 | `enables` | protein binding |
| AURKA | `located_in` | cytosol |
| AURKA | `involved_in` | peptidyl-serine phosphorylation |

## Evidence links for the Agent report

### U1

AURKA is linked to [activation by TPX2](https://reactome.org/content/detail/R-HSA-8854518) and [peptidyl-serine phosphorylation](https://www.ebi.ac.uk/QuickGO/term/GO:0018105). The report used [literature on Aurora kinases](https://europepmc.org/article/MED/40533769) for spindle assembly background.

### U2

RB1 is linked to [condensation of prophase chromosomes](https://reactome.org/content/detail/R-HSA-2299718). The case graph also records a centromere-assembly annotation under [GO:0090230](https://www.ebi.ac.uk/QuickGO/term/GO:0090230), which is marked obsolete in the archived ontology evidence. [Mitotic literature](https://europepmc.org/article/MED/39996736) supplies additional background on the chromosome–spindle connection.

### U3

The broader graph includes the [Rb–E2F complex](https://www.ebi.ac.uk/QuickGO/term/GO:0035189) and a [Reactome entry on RB1 and the G1/S transition](https://reactome.org/content/detail/R-HSA-9659787).

### U4

The shared binding and localization annotations do not establish a direct interaction or a common binding partner.

### U5

The report hypothesizes that impaired chromosome preparation may increase dependence on AURKA-supported spindle function in cells that still enter mitosis. This is distinct from the measured model response.

### U6

See the five selected groups and their measured joint deletion response above.

### U7

See the signed modality contributions above. DepMap and the TCGA encodings contribute positively, whereas the graph contribution is negative.
