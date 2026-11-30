"""Joint diffusion and its matched deterministic regression backbone."""

import torch

from dgn4cfd.nn.diffusion.models.graph_video_dit import GraphVideoDiT


class DeterministicTransformer(GraphVideoDiT):
    """Same trainable backbone, zero future queries and constant noise embedding."""

    model_type = "deterministic"

    def regress(
        self,
        initial: torch.Tensor,
        context: torch.Tensor,
        positions: torch.Tensor,
        hops: torch.Tensor,
    ) -> torch.Tensor:
        queries = initial.new_zeros(
            initial.size(0), self.future_frames, initial.size(2), self.latent_features
        )
        steps = torch.zeros(initial.size(0), dtype=torch.long, device=initial.device)
        return super().forward(
            initial, queries, steps, context, positions, graph_hops=hops
        )

    def training_loss(
        self,
        clean_z0_raw: torch.Tensor,
        clean_future_raw: torch.Tensor,
        node_context: torch.Tensor,
        positions: torch.Tensor,
        *,
        graph_hops: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        prediction = self.regress(
            self.normalise_latent(clean_z0_raw), node_context, positions, graph_hops
        )
        return torch.mean((prediction - self.normalise_latent(clean_future_raw)) ** 2)

    @torch.no_grad()
    def sample(
        self,
        clean_z0_raw: torch.Tensor,
        node_context: torch.Tensor,
        positions: torch.Tensor,
        *,
        graph_hops: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        sampling_steps: int = 6,
    ) -> torch.Tensor:
        return self.denormalise_latent(
            self.regress(
                self.normalise_latent(clean_z0_raw), node_context, positions, graph_hops
            )
        )


def build_model(config: dict) -> GraphVideoDiT:
    kind = config.get("model_type", "diffusion")
    if kind == "deterministic":
        return DeterministicTransformer(**config["model"])
    if kind == "diffusion":
        return GraphVideoDiT(**config["model"])
    raise ValueError(f"unknown dynamics model: {kind}")
