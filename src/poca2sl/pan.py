"""Paper PAN prediction head for prepared feature tensors."""

from __future__ import annotations


from collections.abc import Mapping, Sequence


import torch


from torch import nn


def symmetric_pair(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        [(left + right) * 0.5, torch.abs(left - right), left * right], dim=-1
    )


class GenePairBranch(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        self.gene = nn.Sequential(
            nn.Linear(int(input_dim), hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
        )
        self.pair = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
        )

    def forward(
        self,
        gene_a: torch.Tensor,
        gene_b: torch.Tensor,
        values: torch.Tensor,
    ) -> torch.Tensor:
        left = self.gene(values[gene_a].float())
        right = self.gene(values[gene_b].float())
        return self.pair(symmetric_pair(left, right))


class VectorPoE(nn.Module):
    """Product-of-experts over train-scaled per-gene TCGA source vectors."""

    def __init__(
        self,
        source_slices: Mapping[str, Sequence[int]],
        latent_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.source_names = tuple(source_slices)
        self.source_slices = {
            name: (int(bounds[0]), int(bounds[1]))
            for name, bounds in source_slices.items()
        }
        self.encoders = nn.ModuleDict()
        self.mu = nn.ModuleDict()
        self.logvar = nn.ModuleDict()
        for name in self.source_names:
            start, stop = self.source_slices[name]
            self.encoders[name] = nn.Sequential(
                nn.Linear(stop - start, 128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.LayerNorm(128),
            )
            self.mu[name] = nn.Linear(128, latent_dim)
            self.logvar[name] = nn.Linear(128, latent_dim)
        self.latent_dim = int(latent_dim)

    def encode(
        self,
        gene_indices: torch.Tensor,
        tcga: torch.Tensor,
        availability: torch.Tensor,
        *,
        sample: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        values = tcga[gene_indices].float()
        available = availability[gene_indices].bool()
        total_precision = torch.ones(
            len(gene_indices), self.latent_dim, device=values.device
        )
        weighted_mu = torch.zeros_like(total_precision)
        for source_index, name in enumerate(self.source_names):
            start, stop = self.source_slices[name]
            hidden = self.encoders[name](values[:, start:stop])
            mu = self.mu[name](hidden)
            logvar = self.logvar[name](hidden).clamp(-10.0, 10.0)
            mask = available[:, source_index].unsqueeze(-1).float()
            precision = torch.exp(-logvar) * mask
            total_precision = total_precision + precision
            weighted_mu = weighted_mu + mu * precision
        mean = weighted_mu / total_precision
        logvar = -torch.log(total_precision)
        latent = (
            mean + torch.randn_like(mean) * torch.exp(0.5 * logvar)
            if sample
            else mean
        )
        kl = 0.5 * torch.mean(
            torch.sum(torch.exp(logvar) + mean.square() - 1.0 - logvar, dim=-1)
        )
        return latent, kl, available.float().mean()


class PoEPairBranch(nn.Module):
    def __init__(self, source_slices: Mapping[str, Sequence[int]]) -> None:
        super().__init__()
        self.poe = VectorPoE(source_slices)
        self.pair = nn.Sequential(
            nn.Linear(64 * 3, 128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.LayerNorm(128),
        )

    def forward(
        self,
        gene_a: torch.Tensor,
        gene_b: torch.Tensor,
        features: Mapping[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        both = torch.cat([gene_a, gene_b], dim=0)
        latent, kl, available = self.poe.encode(
            both,
            features["tcga"],
            features["tcga_available"],
            sample=self.training,
        )
        left, right = latent.chunk(2, dim=0)
        return self.pair(symmetric_pair(left, right)), kl, available


class NaiveNoESMModel(nn.Module):
    """Matched seven-slot NaiveConcat model with an explicit zero ESM slot."""

    def __init__(self, dims: Mapping[str, int], source_slices) -> None:
        super().__init__()
        self.branch_order = ("kg", "tcga", "tcga_poe", "esm", "ppi", "pathway", "depmap")
        self.kg = GenePairBranch(dims["kg"])
        self.tcga = GenePairBranch(dims["tcga"])
        self.tcga_poe = PoEPairBranch(source_slices)
        self.ppi = GenePairBranch(dims["ppi"])
        self.pathway = GenePairBranch(dims["pathway"])
        self.depmap = GenePairBranch(dims["depmap"])
        self.decoder = nn.Sequential(
            nn.Linear(7 * 128, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, gene_a, gene_b, features):
        kg = self.kg(gene_a, gene_b, features["kg"])
        tcga = self.tcga(gene_a, gene_b, features["tcga"])
        poe, kl, availability = self.tcga_poe(gene_a, gene_b, features)
        ppi = self.ppi(gene_a, gene_b, features["ppi"])
        pathway = self.pathway(gene_a, gene_b, features["pathway"])
        depmap = self.depmap(gene_a, gene_b, features["depmap"])
        esm = torch.zeros_like(kg)
        hidden = [kg, tcga, poe, esm, ppi, pathway, depmap]
        representation = torch.cat(hidden, dim=-1)
        return {
            "logit": self.decoder(representation).squeeze(-1),
            "representation": torch.stack([kg, tcga, poe, ppi, pathway, depmap], dim=1).mean(dim=1),
            "kl": kl,
            "poe_availability": availability,
        }
