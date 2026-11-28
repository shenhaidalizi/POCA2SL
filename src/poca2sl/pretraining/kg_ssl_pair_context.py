"""HGT encoder wrapper for gene-pair context KG-SSL pretraining."""

from __future__ import annotations

from torch import nn

from ..hgt import HGTKGEncoder, SymmetricPairDecoder
from .kg_ssl_pair_context_heads import PairContextMultiHead
from .kg_ssl_tasks import EdgeRecoveryHead


class HGTKGPairContextPretrainModel(nn.Module):
    def __init__(
        self,
        metadata,
        num_nodes_by_type: dict[str, int],
        *,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.2,
        use_node_id_embedding: bool = True,
        node_id_scale: float = 0.70,
        node_id_dropout: float = 0.0,
        head_num_classes: dict[str, int],
        edge_num_classes: int | None = None,
    ) -> None:
        super().__init__()
        self.encoder = HGTKGEncoder(
            metadata,
            num_nodes_by_type,
            in_channels=16,
            hidden_dim=int(hidden_dim),
            num_layers=int(num_layers),
            num_heads=int(num_heads),
            dropout=float(dropout),
            use_node_id_embedding=bool(use_node_id_embedding),
            node_id_dropout=float(node_id_dropout),
            node_id_scale=float(node_id_scale),
            use_degree_features=True,
            use_node_type_embedding=False,
            hgt_block_style="current",
            block_order="conv_res_norm_act_dropout",
            middle_activation="relu",
            middle_dropout=True,
            middle_residual=True,
            middle_layernorm=True,
            final_activation="none",
            final_dropout=False,
            final_dropout_rate=0.0,
            final_residual=True,
            final_layernorm=True,
            legacy_exact=False,
            compat_mode="v1_compat_plus_node_scale_refine",
            dropout_mode="shared",
            node_id_mode="scaled_dropout" if use_node_id_embedding else "none",
            activation_mode="relu_only",
        )
        self.pair_context_heads = PairContextMultiHead(
            input_dim=int(hidden_dim) * 3,
            head_num_classes=head_num_classes,
            hidden_dim=int(hidden_dim),
            dropout=float(dropout),
        )
        self.edge_head = EdgeRecoveryHead(hidden_dim, int(edge_num_classes), dropout=dropout) if edge_num_classes else None

    def encode(self, data):
        return self.encoder(data)

    def pair_features(self, h_a, h_b):
        return SymmetricPairDecoder.pair_features(h_a, h_b)
