# FANCD2–PARP1: model explanation

[All examples](../README.md) · [Agent report (中文)](agent-report.zh-CN.md) · [Graph diagram](structure-diagram.md)

Saved pan-cancer case `CLIN_CV3_F3_000429` (CV3, fold 3). The SL prediction score is **0.9841** (sigmoid score; not a calibrated probability). Numerical values below are rounded.

## Modality contributions

Signed Shapley contributions in logit units, relative to mean projected embeddings from the training fold:

| Modality | Contribution |
| --- | ---: |
| DepMap | +1.9441 |
| Knowledge graph | +1.8372 |
| Pathway | +1.0203 |
| TCGA statistics | +0.3263 |
| PPI | −0.1184 |
| TCGA PoE | −0.4393 |

## Intervention responses

| Graph condition | Prediction logit |
| --- | ---: |
| Full graph input | 4.1262 |
| Delete the selected set | 4.5080 |
| Keep only the selected set | 4.1209 |
| Delete all intervenable messages | 3.1615 |

With the selected set removed, the logit **increased by 0.3818**. With all other intervenable messages removed, keeping the selected set left the logit **0.0053 below** the full prediction. These are different interventions; the non-graph model inputs are unchanged in both. The positive contribution of the full graph modality and the response to deleting one subset measure different effects.

## Selected graph relations

Final-D-local selected five groups at a budget of 10 layer-expanded message occurrences. The table shows the original graph orientation; the response belongs to the **whole selected set**, not to each listed relation.

| Source | Graph relation | Target |
| --- | --- | --- |
| FANCD2 | `is_active_in` | nucleus |
| FANCD2 | `AssociatdeWith` | hepatocellular carcinoma |
| FANCD2 | `enables` | protein binding |
| FANCD2 | `located_in` | cytosol |
| PARP1 | `located_in` | nucleoplasm |

The association row is a knowledge-graph record, not a claim that this pan-cancer prediction was made in hepatocellular carcinoma. The repair clues in the Agent report draw on the broader attributed neighborhood, not just these five groups.

## Evidence links for the Agent report

### U1

FANCD2 was linked to the [Fanconi anemia pathway](https://reactome.org/content/detail/R-HSA-6783310) and a DNA repair complex. [Schlacher et al.](https://europepmc.org/article/MED/22789542) provides background on FANCD2 and stalled replication-fork protection.

### U2

PARP1 was linked to [formation of the incision complex in global-genome nucleotide excision repair](https://reactome.org/content/detail/R-HSA-5696395).

### U3

The graph records several ADP-ribosyltransferase annotations for PARP1, including the [histone H2B serine-6 activity](https://www.ebi.ac.uk/QuickGO/term/GO:0140816).

### U4

The broader neighborhood includes nuclear activity, nucleoplasm localization, and protein-binding annotations for both genes. Their shared annotation does not establish direct binding between them.

### U5

The report proposes a conditional link between reduced damage clearance and increased dependence on fork protection. This is a hypothesis, not a model intervention result.

### U6

See the signed modality contributions and set-level responses above. Neither gives a measured effect for a single graph relation.
