from types import MethodType
from typing import Mapping

import torch
from torch import Tensor
from torch.nn import functional as F

EdgeType = tuple[str, str, str]

def flat_mask_slices(data) -> tuple[int, dict[EdgeType, tuple[int, int]]]:
    offset = 0
    slices: dict[EdgeType, tuple[int, int]] = {}
    for edge_type, edge_index in data.edge_index_dict.items():
        count = int(edge_index.size(1))
        slices[edge_type] = (offset, offset + count)
        offset += count
    return offset, slices


def masked_encoder_forward_dtype(
    encoder,
    data,
    flat_mask: Tensor,
    relation_slices: Mapping[EdgeType, tuple[int, int]],
) -> dict[str, Tensor]:
    """Equivalent masked forward without forcing feature tensors to FP32."""

    dtype = next(encoder.parameters()).dtype
    x_dict: dict[str, Tensor] = {}
    for node_type, features in data.x_dict.items():
        features = features.to(dtype=dtype)
        if not encoder.use_degree_features:
            features = torch.zeros_like(features)
        value = encoder.input_proj[node_type](features)
        if encoder.use_node_id_embedding:
            node_ids = encoder._local_ids(data, node_type, features.device)
            node_embedding = encoder.node_embeddings[node_type](node_ids)
            if encoder.node_id_mode == "none":
                node_embedding = torch.zeros_like(node_embedding)
            elif encoder.node_id_mode == "scaled_dropout":
                node_embedding = encoder.node_id_dropout(node_embedding * encoder.node_id_scale)
            value = value + node_embedding
        if encoder.use_node_type_embedding:
            type_ids = torch.zeros(features.size(0), dtype=torch.long, device=features.device)
            value = value + encoder.node_type_embeddings[node_type](type_ids)
        x_dict[node_type] = value

    for layer_index, conv in enumerate(encoder.convs):
        ordered = [
            flat_mask[start:stop]
            for edge_type in data.edge_index_dict
            for start, stop in [relation_slices[edge_type]]
        ]
        message_mask = torch.cat(ordered).to(dtype=dtype)
        original_message = conv.message

        def masked_message(self, k_j, q_i, v_j, edge_attr, index, ptr, size_i):
            output = original_message(k_j, q_i, v_j, edge_attr, index, ptr, size_i)
            if output.size(0) != message_mask.numel():
                raise RuntimeError("edge mask and propagated message counts differ")
            return output * message_mask.view(-1, 1)

        conv.message = MethodType(masked_message, conv)
        try:
            output = conv(dict(x_dict), dict(data.edge_index_dict))
        finally:
            del conv.message
        next_x: dict[str, Tensor] = {}
        is_final = layer_index == len(encoder.convs) - 1
        for node_type, old_x in x_dict.items():
            value = output.get(node_type, old_x)
            if value is None:
                value = old_x
            residual = encoder.final_residual if is_final else encoder.middle_residual
            layernorm = encoder.final_layernorm if is_final else encoder.middle_layernorm
            activation = encoder.final_activation if is_final else encoder.middle_activation
            use_dropout = encoder.final_dropout if is_final else encoder.middle_dropout
            if residual:
                if value.size(-1) != old_x.size(-1):
                    old_x = encoder.residual_projections[node_type](old_x)
                value = value + old_x
            if layernorm:
                value = encoder.norms[f"{layer_index}_{node_type}"](value)
            if activation == "relu":
                value = torch.relu(value)
            elif encoder.activation_mode == "extended" and activation == "leakyrelu":
                value = F.leaky_relu(value, negative_slope=0.01)
            elif encoder.activation_mode == "extended" and activation == "gelu":
                value = F.gelu(value)
            elif encoder.activation_mode == "extended" and activation == "silu":
                value = F.silu(value)
            if use_dropout:
                value = encoder.final_dropout_layer(value) if is_final else encoder.middle_dropout_layer(value)
            next_x[node_type] = value
        x_dict = next_x
    return x_dict


def unmasked_encoder_forward_dtype(encoder, data) -> dict[str, Tensor]:
    """Independent dtype-preserving HGT forward with no edge-mask injection."""

    dtype = next(encoder.parameters()).dtype
    x_dict: dict[str, Tensor] = {}
    for node_type, features in data.x_dict.items():
        features = features.to(dtype=dtype)
        if not encoder.use_degree_features:
            features = torch.zeros_like(features)
        value = encoder.input_proj[node_type](features)
        if encoder.use_node_id_embedding:
            node_ids = encoder._local_ids(data, node_type, features.device)
            node_embedding = encoder.node_embeddings[node_type](node_ids)
            if encoder.node_id_mode == "none":
                node_embedding = torch.zeros_like(node_embedding)
            elif encoder.node_id_mode == "scaled_dropout":
                node_embedding = encoder.node_id_dropout(node_embedding * encoder.node_id_scale)
            value = value + node_embedding
        if encoder.use_node_type_embedding:
            type_ids = torch.zeros(features.size(0), dtype=torch.long, device=features.device)
            value = value + encoder.node_type_embeddings[node_type](type_ids)
        x_dict[node_type] = value

    for layer_index, conv in enumerate(encoder.convs):
        output = conv(dict(x_dict), dict(data.edge_index_dict))
        next_x: dict[str, Tensor] = {}
        is_final = layer_index == len(encoder.convs) - 1
        for node_type, old_x in x_dict.items():
            value = output.get(node_type, old_x)
            if value is None:
                value = old_x
            residual = encoder.final_residual if is_final else encoder.middle_residual
            layernorm = encoder.final_layernorm if is_final else encoder.middle_layernorm
            activation = encoder.final_activation if is_final else encoder.middle_activation
            use_dropout = encoder.final_dropout if is_final else encoder.middle_dropout
            if residual:
                if value.size(-1) != old_x.size(-1):
                    old_x = encoder.residual_projections[node_type](old_x)
                value = value + old_x
            if layernorm:
                value = encoder.norms[f"{layer_index}_{node_type}"](value)
            if activation == "relu":
                value = torch.relu(value)
            elif encoder.activation_mode == "extended" and activation == "leakyrelu":
                value = F.leaky_relu(value, negative_slope=0.01)
            elif encoder.activation_mode == "extended" and activation == "gelu":
                value = F.gelu(value)
            elif encoder.activation_mode == "extended" and activation == "silu":
                value = F.silu(value)
            if use_dropout:
                value = encoder.final_dropout_layer(value) if is_final else encoder.middle_dropout_layer(value)
            next_x[node_type] = value
        x_dict = next_x
    return x_dict
