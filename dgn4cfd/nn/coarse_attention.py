"""One-hop attention on the physical level-three mesh."""

import math

import torch
from torch import nn
from torch_geometric.utils import add_remaining_self_loops, softmax


class CoarseMeshAttention(nn.Module):
    def __init__(
        self, width: int, mode: str, heads: int, wavelengths: list[float]
    ) -> None:
        super().__init__()
        if mode not in ("plain", "rope") or heads < 1 or width % (4 * heads):
            raise ValueError(
                "expected plain/rope attention with four channels per frequency and head"
            )
        self.mode = mode
        self.heads = heads
        self.head_width = width // heads
        scales = torch.tensor(wavelengths, dtype=torch.float32)
        if (
            scales.shape != (self.head_width // 4,)
            or not torch.isfinite(scales).all()
            or not (scales > 0).all()
            or not (scales[1:] > scales[:-1]).all()
        ):
            raise ValueError(
                "expected one positive, increasing physical wavelength per channel pair and axis"
            )
        self.register_buffer("wavelengths", scales)
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)

    def reset_parameters(self) -> None:
        self.norm.reset_parameters()
        self.qkv.reset_parameters()
        self.output.reset_parameters()

    def rotate(
        self, tensor: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor
    ) -> torch.Tensor:
        # [node, head, coordinate axis, frequency, real/imaginary component]
        pairs = tensor.reshape(tensor.size(0), self.heads, 2, -1, 2)
        real, imag = pairs.unbind(dim=-1)
        rotated = torch.stack(
            (real * cosine - imag * sine, real * sine + imag * cosine), dim=-1
        )
        return rotated.reshape_as(tensor)

    def forward(
        self, features: torch.Tensor, positions: torch.Tensor, edge_index: torch.Tensor
    ) -> torch.Tensor:
        nodes = features.size(0)
        if positions.shape != (nodes, 2):
            raise ValueError(
                "level-three physical coordinates must align with the coarse features"
            )
        query, key, value = (
            self.qkv(self.norm(features))
            .reshape(nodes, 3, self.heads, self.head_width)
            .unbind(dim=1)
        )
        if self.mode == "rope":
            phase = positions[:, None, :, None] * (2 * math.pi / self.wavelengths)
            cosine, sine = phase.cos(), phase.sin()
            query = self.rotate(query, cosine, sine)
            key = self.rotate(key, cosine, sine)
        edges, _ = add_remaining_self_loops(edge_index, num_nodes=nodes)
        sender, receiver = edges
        scores = (query[receiver] * key[sender]).sum(dim=-1) / math.sqrt(
            self.head_width
        )
        weights = softmax(scores, index=receiver, num_nodes=nodes)
        aggregate = torch.zeros_like(value).index_add_(
            0, receiver, weights.unsqueeze(-1) * value[sender]
        )
        return features + self.output(aggregate.flatten(1))
