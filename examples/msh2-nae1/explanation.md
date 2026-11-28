# MSH2–NAE1: model explanation

[All examples](../README.md) · [Agent report (中文)](agent-report.zh-CN.md) · [Graph diagram](structure-diagram.md)

Saved pan-cancer case `CLIN_CV1_F0_004311` (CV1, fold 0). The SL prediction score is **0.9999999999903** (rounded sigmoid score; not a calibrated probability).

## Modality contributions

Signed Shapley contributions in logit units, relative to mean projected embeddings from the training fold:

| Modality | Contribution |
| --- | ---: |
| DepMap | +9.2029 |
| PPI | +4.0763 |
| Pathway | +3.9268 |
| TCGA statistics | +3.3551 |
| Knowledge graph | +2.4803 |
| TCGA PoE | +0.0696 |

## Intervention responses

| Graph condition | Prediction logit |
| --- | ---: |
| Full graph input | 25.3568 |
| Delete the selected set | 24.5033 |
| Keep only the selected set | 23.1315 |
| Delete all intervenable messages | 24.8515 |

Deleting the selected set **decreased the logit by 0.8535** with the non-graph inputs unchanged. This is the opposite direction to the two other examples. Both the full and deletion scores round to 1.0000 at four decimal places, so the logit makes the change easier to see. Keeping only the same set also yielded a lower logit than deleting all intervenable messages; those operations use different graph contexts and do not give an independent effect for each edge.

## Selected graph relations

Final-D-local selected five groups at a budget of 10 layer-expanded message occurrences. The table shows the original graph orientation; the measured response belongs to the **whole selected set**.

| Source | Graph relation | Target |
| --- | --- | --- |
| NAE1 | `Reactome` | Neddylation |
| NAE1 | `is_active_in` | nucleus |
| NAE1 | `is_active_in` | cytoplasm |
| NAE1 | `involved_in` | signal transduction |
| MSH2 | `is_active_in` | nucleus |

The mismatch-binding clues in the Agent report come from the broader attributed neighborhood, not from these five groups alone.

## Evidence links for the Agent report

### U1

The graph links MSH2 to [mismatched DNA binding](https://www.ebi.ac.uk/QuickGO/term/GO:0030983) and [dinucleotide repeat insertion binding](https://www.ebi.ac.uk/QuickGO/term/GO:0032181).

### U2

NAE1 is associated with [NEDD8 activating enzyme activity](https://www.ebi.ac.uk/QuickGO/term/GO:0019781) and the [Reactome neddylation pathway](https://reactome.org/content/detail/R-HSA-8951664).

### U3

Both genes have nuclear activity annotations, and NAE1 has additional graph annotations for [signal transduction](https://www.ebi.ac.uk/QuickGO/term/GO:0007165) and [regulation of apoptosis](https://www.ebi.ac.uk/QuickGO/term/GO:0042981). These annotations do not specify a direct interaction or a direction of regulation.

### U4

The [review on cullin–RING E3 ligases](https://europepmc.org/article/MED/32983997) supplies background on CRL4–CDT2, turnover of replication licensing factors, and DNA re-replication. It does not establish the MSH2–NAE1 pair mechanism.

### U5

The report proposes a conditional hypothesis: when altered replication licensing increases the burden of errors that MSH2 normally recognizes, reduced mismatch recognition may leave more of those errors unresolved. This is not a measured model intervention or experimental result.

### U6

See the modality contributions and selected-set deletion response above. This response does not give an effect for any individual relation.
