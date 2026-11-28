import torch
import torch_geometric
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import HGTConv

class HGTKGEncoder(nn.Module):
    def __init__(
        self,
        metadata: tuple[list[str], list[tuple[str, str, str]]],
        num_nodes_by_type: dict[str, int],
        in_channels: int = 16,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.2,
        use_node_id_embedding: bool = True,
        node_id_dropout: float = 0.0,
        node_id_scale: float = 1.0,
        use_degree_features: bool = True,
        use_node_type_embedding: bool = False,
        hgt_block_style: str = "current",
        block_order: str = "conv_res_norm_act_dropout",
        middle_activation: str = "relu",
        middle_dropout: bool = True,
        middle_residual: bool = True,
        middle_layernorm: bool = True,
        final_activation: str = "none",
        final_dropout: bool = False,
        final_dropout_rate: float | None = None,
        final_residual: bool = True,
        final_layernorm: bool = True,
        legacy_exact: bool = False,
        compat_mode: str = "default",
        dropout_mode: str = "separate",
        node_id_mode: str = "scaled_dropout",
        activation_mode: str = "extended",
    ) -> None:
        super().__init__()
        # pyg-lib's grouped matmul path is not stable for this large heterogeneous
        # KG on the current torch/PyG build; keep pyg-lib for NeighborLoader only.
        torch_geometric.backend.use_segment_matmul = False
        node_types, _ = metadata
        self.node_types = list(node_types)
        self.hidden_dim = int(hidden_dim)
        self.use_node_id_embedding = bool(use_node_id_embedding)
        self.node_id_dropout_rate = float(node_id_dropout)
        self.node_id_scale = float(node_id_scale)
        self.use_degree_features = bool(use_degree_features)
        self.use_node_type_embedding = bool(use_node_type_embedding)
        self.hgt_block_style = str(hgt_block_style)
        self.block_order = str(block_order)
        self.middle_activation = str(middle_activation)
        self.middle_dropout = bool(middle_dropout)
        self.middle_residual = bool(middle_residual)
        self.middle_layernorm = bool(middle_layernorm)
        self.final_activation = str(final_activation)
        self.final_dropout = bool(final_dropout)
        self.final_dropout_rate = float(dropout if final_dropout_rate is None else final_dropout_rate)
        self.final_residual = bool(final_residual)
        self.final_layernorm = bool(final_layernorm)
        self.legacy_exact = bool(legacy_exact)
        self.compat_mode = str(compat_mode)
        self.dropout_mode = str(dropout_mode)
        self.node_id_mode = str(node_id_mode)
        self.activation_mode = str(activation_mode)
        allowed_compat_modes = {
            "default",
            "v1_compat",
            "bridge_factor",
            "v1_compat_plus_node_reg",
            "v1_compat_plus_node_scale_refine",
        }
        if self.compat_mode not in allowed_compat_modes:
            allowed_text = "/".join(sorted(allowed_compat_modes))
            raise ValueError(f"compat_mode must be one of {allowed_text}, got {self.compat_mode!r}")
        if self.compat_mode == "v1_compat":
            self.dropout_mode = "shared"
            self.node_id_mode = "plain"
            self.activation_mode = "relu_only"
        if self.dropout_mode not in {"separate", "shared"}:
            raise ValueError(f"dropout_mode must be one of separate/shared, got {self.dropout_mode!r}")
        if self.node_id_mode not in {"scaled_dropout", "plain", "none"}:
            raise ValueError(f"node_id_mode must be one of scaled_dropout/plain/none, got {self.node_id_mode!r}")
        if self.activation_mode not in {"extended", "relu_only"}:
            raise ValueError(f"activation_mode must be one of extended/relu_only, got {self.activation_mode!r}")
        if self.legacy_exact or self.hgt_block_style == "legacy_exact":
            self.block_order = "conv_res_norm_act_dropout"
            self.middle_activation = "relu"
            self.middle_dropout = True
            self.middle_residual = True
            self.middle_layernorm = True
            self.final_activation = "relu"
            self.final_dropout = True
            self.final_residual = True
            self.final_layernorm = True
        if self.hgt_block_style == "no_residual_no_norm_relu_dropout_all":
            self.block_order = "conv_act_dropout"
            self.middle_activation = "relu"
            self.middle_dropout = True
            self.middle_residual = False
            self.middle_layernorm = False
            self.final_activation = "relu"
            self.final_dropout = True
            self.final_residual = False
            self.final_layernorm = False
        allowed_activations = {"none", "relu"}
        if self.activation_mode == "extended":
            allowed_activations = {"none", "relu", "leakyrelu", "gelu", "silu"}
        for name, activation in {
            "middle_activation": self.middle_activation,
            "final_activation": self.final_activation,
        }.items():
            if activation not in allowed_activations:
                allowed_text = "/".join(sorted(allowed_activations))
                raise ValueError(
                    f"{name} must be one of {allowed_text}, got {activation!r}"
                )
        if self.block_order not in {"conv_res_norm_act_dropout", "conv_act_dropout"}:
            raise ValueError(
                "block_order must be one of conv_res_norm_act_dropout/conv_act_dropout, "
                f"got {self.block_order!r}"
            )
        self.input_proj = nn.ModuleDict(
            {node_type: nn.Linear(in_channels, hidden_dim) for node_type in self.node_types}
        )
        self.node_embeddings = nn.ModuleDict()
        if self.use_node_id_embedding:
            self.node_embeddings = nn.ModuleDict(
                {
                    node_type: nn.Embedding(int(num_nodes_by_type[node_type]), hidden_dim)
                    for node_type in self.node_types
                }
            )
        self.node_id_dropout = nn.Dropout(self.node_id_dropout_rate)
        self.node_type_embeddings = nn.ModuleDict()
        if self.use_node_type_embedding:
            self.node_type_embeddings = nn.ModuleDict(
                {node_type: nn.Embedding(1, hidden_dim) for node_type in self.node_types}
            )
        self.node_id_dropout_call_count = 0
        self.convs = nn.ModuleList(
            [
                HGTConv(hidden_dim, hidden_dim, metadata, heads=int(num_heads))
                for _ in range(int(num_layers))
            ]
        )
        self.norms = nn.ModuleDict(
            {
                f"{layer}_{node_type}": nn.LayerNorm(hidden_dim)
                for layer in range(int(num_layers))
                for node_type in self.node_types
            }
        )
        self.residual_projections = nn.ModuleDict(
            {node_type: nn.Linear(hidden_dim, hidden_dim, bias=False) for node_type in self.node_types}
        )
        if self.dropout_mode == "shared":
            self.dropout = nn.Dropout(float(dropout))
            self.middle_dropout_layer = self.dropout
            self.final_dropout_layer = self.dropout
        else:
            self.dropout = None
            self.middle_dropout_layer = nn.Dropout(float(dropout))
            self.final_dropout_layer = nn.Dropout(self.final_dropout_rate)

    def reset_trace_counters(self) -> None:
        self.node_id_dropout_call_count = 0

    def dropout_trace_info(self) -> dict[str, object]:
        middle_id = id(self.middle_dropout_layer)
        final_id = id(self.final_dropout_layer)
        return {
            "dropout_mode": self.dropout_mode,
            "middle_dropout_module_id": middle_id,
            "final_dropout_module_id": final_id,
            "middle_final_dropout_shared": middle_id == final_id,
            "dropout_module_count": sum(1 for module in self.modules() if isinstance(module, nn.Dropout)),
        }

    def _local_ids(self, data: HeteroData, node_type: str, device: torch.device) -> torch.Tensor:
        store = data[node_type]
        if "n_id" in store:
            return store.n_id.to(device)
        return torch.arange(store.x.size(0), device=device, dtype=torch.long)

    def forward(self, data: HeteroData) -> dict[str, torch.Tensor]:
        x_dict: dict[str, torch.Tensor] = {}
        for node_type, x in data.x_dict.items():
            x = x.float()
            if not self.use_degree_features:
                x = torch.zeros_like(x)
            value = self.input_proj[node_type](x)
            if self.use_node_id_embedding:
                node_ids = self._local_ids(data, node_type, x.device)
                node_id_embedding = self.node_embeddings[node_type](node_ids)
                if self.node_id_mode == "none":
                    node_id_embedding = torch.zeros_like(node_id_embedding)
                elif self.node_id_mode == "scaled_dropout":
                    node_id_embedding = node_id_embedding * self.node_id_scale
                    self.node_id_dropout_call_count += 1
                    node_id_embedding = self.node_id_dropout(node_id_embedding)
                value = value + node_id_embedding
            if self.use_node_type_embedding:
                type_ids = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
                value = value + self.node_type_embeddings[node_type](type_ids)
            x_dict[node_type] = value
        edge_index_dict = data.edge_index_dict
        for layer_idx, conv in enumerate(self.convs):
            out = conv(x_dict, edge_index_dict)
            next_x = {}
            is_final = layer_idx == len(self.convs) - 1
            for node_type, old_x in x_dict.items():
                value = out.get(node_type, old_x)
                residual = self.final_residual if is_final else self.middle_residual
                layernorm = self.final_layernorm if is_final else self.middle_layernorm
                activation = self.final_activation if is_final else self.middle_activation
                use_dropout = self.final_dropout if is_final else self.middle_dropout
                if residual:
                    if value.size(-1) != old_x.size(-1):
                        old_x = self.residual_projections[node_type](old_x)
                    if value.size(-1) != old_x.size(-1):
                        raise RuntimeError(
                            f"residual dimension mismatch for {node_type}: "
                            f"{value.size(-1)} vs {old_x.size(-1)}"
                        )
                    value = value + old_x
                if layernorm:
                    value = self.norms[f"{layer_idx}_{node_type}"](value)
                if activation == "relu":
                    value = torch.relu(value)
                elif self.activation_mode == "extended" and activation == "leakyrelu":
                    value = F.leaky_relu(value, negative_slope=0.01)
                elif self.activation_mode == "extended" and activation == "gelu":
                    value = F.gelu(value)
                elif self.activation_mode == "extended" and activation == "silu":
                    value = F.silu(value)
                if use_dropout:
                    value = self.final_dropout_layer(value) if is_final else self.middle_dropout_layer(value)
                next_x[node_type] = value
            x_dict = next_x
        return x_dict


class SymmetricPairDecoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        dropout: float = 0.2,
        decoder_hidden_dim: int | None = None,
        decoder_depth: int = 1,
    ) -> None:
        super().__init__()
        decoder_hidden_dim = int(decoder_hidden_dim or hidden_dim)
        decoder_depth = max(1, int(decoder_depth))
        layers: list[nn.Module] = []
        input_dim = hidden_dim * 3
        for _ in range(decoder_depth):
            layers.extend(
                [
                    nn.Linear(input_dim, decoder_hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(float(dropout)),
                ]
            )
            input_dim = decoder_hidden_dim
        layers.append(nn.Linear(input_dim, 1))
        self.net = nn.Sequential(*layers)

    @staticmethod
    def pair_features(h_a: torch.Tensor, h_b: torch.Tensor) -> torch.Tensor:
        return torch.cat([(h_a + h_b) * 0.5, torch.abs(h_a - h_b), h_a * h_b], dim=-1)

    def forward_features(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)

    def forward(self, h_a: torch.Tensor, h_b: torch.Tensor) -> torch.Tensor:
        return self.forward_features(self.pair_features(h_a, h_b))
