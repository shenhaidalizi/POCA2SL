"""Preserve the archived pair batch with pair-local graph-derived KG inputs."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
import torch

from .pan import symmetric_pair


class ArchiveBatchReplayAdapter:
    """Decode one target in its original, ordered 2048-pair test batch."""

    def __init__(
        self,
        model: torch.nn.Module,
        features: Mapping[str, torch.Tensor],
        frame: pd.DataFrame,
        gene_to_row: Mapping[str, int],
        target_row_id: int,
        kg_scaler: Mapping,
        device: torch.device,
        *,
        batch_size: int = 2048,
    ) -> None:
        if model.training:
            raise ValueError("Archived inference requires model.eval()")
        if not 0 <= target_row_id < len(frame):
            raise IndexError(target_row_id)
        self.model = model
        self.features = features
        self.target_row_id = target_row_id
        self.start = target_row_id // batch_size * batch_size
        self.stop = min(self.start + batch_size, len(frame))
        self.position = target_row_id - self.start
        batch = frame.iloc[self.start:self.stop]
        self.gene_a = torch.as_tensor(batch.gene_a.map(gene_to_row).to_numpy(dtype=np.int64), device=device)
        self.gene_b = torch.as_tensor(batch.gene_b.map(gene_to_row).to_numpy(dtype=np.int64), device=device)
        self.target_gene_a = int(self.gene_a[self.position].item())
        self.target_gene_b = int(self.gene_b[self.position].item())
        dtype = features["kg"].dtype
        self.kg_mean = torch.as_tensor(kg_scaler["mean"], device=device, dtype=dtype)
        self.kg_scale = torch.as_tensor(kg_scaler["scale"], device=device, dtype=dtype)

    def forward(
        self,
        raw_a: torch.Tensor | None = None,
        raw_b: torch.Tensor | None = None,
        *,
        pair_input_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (raw_a is None) != (raw_b is None):
            raise ValueError("Both graph-derived endpoints must be supplied together")
        features = self.features
        if raw_a is not None:
            replacements = torch.stack([raw_a, raw_b]).to(device=self.kg_mean.device, dtype=self.kg_mean.dtype)
            if replacements.shape != (2, self.kg_mean.numel()):
                raise ValueError("Endpoint embedding shape does not match the frozen KG scaler")
            scaled = (replacements - self.kg_mean) / self.kg_scale
            if not torch.isfinite(scaled).all():
                raise ValueError("Non-finite graph-derived KG input")
            occurrence = 0

            def inject_target_input(_module, args):
                nonlocal occurrence
                if occurrence >= 2 or args[0].shape[0] != len(self.gene_a):
                    raise RuntimeError("Unexpected KG gene projection call contract")
                row = scaled[occurrence:occurrence + 1]
                occurrence += 1
                position = torch.tensor([self.position], device=args[0].device)
                return (args[0].index_copy(0, position, row), *args[1:])

            handle = self.model.kg.gene.register_forward_pre_hook(inject_target_input)
            try:
                result = self._decode(features, pair_input_override)
            finally:
                handle.remove()
            if occurrence != 2:
                raise RuntimeError("KG gene projection was not called twice")
            return result
        return self._decode(features, pair_input_override)

    def _decode(self, features, pair_input_override):
        if pair_input_override is None:
            return self.model(self.gene_a, self.gene_b, features)["logit"][self.position]
        replacement = pair_input_override.reshape(1, -1)
        if replacement.device != self.kg_mean.device or replacement.dtype != self.kg_mean.dtype:
            raise ValueError("Operator input must use the active head device and dtype")
        called = 0

        def inject_operator(_module, args):
            nonlocal called
            called += 1
            if called != 1 or args[0].shape[0] != len(self.gene_a) or args[0].shape[1] != replacement.shape[1]:
                raise RuntimeError("Unexpected KG pair projection call contract")
            position = torch.tensor([self.position], device=args[0].device)
            return (args[0].index_copy(0, position, replacement), *args[1:])

        handle = self.model.kg.pair.register_forward_pre_hook(inject_operator)
        try:
            result = self.model(self.gene_a, self.gene_b, features)["logit"][self.position]
        finally:
            handle.remove()
        if called != 1:
            raise RuntimeError("KG pair projection was not called once")
        return result

    def gene_hiddens(self, raw_a: torch.Tensor, raw_b: torch.Tensor):
        values = []

        def capture(_module, _args, output):
            values.append(output[self.position])

        handle = self.model.kg.gene.register_forward_hook(capture)
        try:
            self.forward(raw_a, raw_b)
        finally:
            handle.remove()
        if len(values) != 2:
            raise RuntimeError("KG gene projection did not produce both endpoint states")
        return values[0], values[1]

    def forward_high_precision(
        self,
        raw_a: torch.Tensor,
        raw_b: torch.Tensor,
        static_branches: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Full-batch FP64 KG/decoder with fixed FP32-projected non-KG branches."""
        if self.kg_mean.dtype != torch.float64 or next(self.model.parameters()).dtype != torch.float64:
            raise ValueError("High-precision execution requires a double model and KG scaler")
        raw = torch.stack([raw_a, raw_b]).to(device=self.kg_mean.device, dtype=torch.float64)
        if raw.shape != (2, self.kg_mean.numel()):
            raise ValueError("Raw KG endpoint shape mismatch")
        scaled = (raw-self.kg_mean)/self.kg_scale
        if not torch.isfinite(scaled).all():
            raise ValueError("Non-finite high-precision KG input")
        position = torch.tensor([self.position], device=self.kg_mean.device)
        base = self.features["kg"]
        left_input = base[self.gene_a].index_copy(0, position, scaled[0:1])
        right_input = base[self.gene_b].index_copy(0, position, scaled[1:2])
        left = self.model.kg.gene(left_input)
        right = self.model.kg.gene(right_input)
        kg = self.model.kg.pair(symmetric_pair(left, right))
        expected = (len(self.gene_a), kg.shape[1])
        for name in ("tcga", "poe", "ppi", "pathway", "depmap"):
            if static_branches[name].shape != expected or static_branches[name].dtype != torch.float64:
                raise ValueError(f"High-precision static branch contract mismatch: {name}")
        hidden = torch.cat([
            kg, static_branches["tcga"], static_branches["poe"], torch.zeros_like(kg),
            static_branches["ppi"], static_branches["pathway"], static_branches["depmap"],
        ], dim=-1)
        return self.model.decoder(hidden).squeeze(-1)[self.position]
