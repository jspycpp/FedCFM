"""Conditional flow generator with Euler sampling and (B, D, L) outputs.
"""

import torch
from .decoder import Decoder


class CFM(torch.nn.Module):
    def __init__(self, cond_dim, config):
        super().__init__()
        self.cond_dim = cond_dim
        self.sigma_min = config.get("sigma_min", 1e-6)
        self.estimator = Decoder(
            in_channels=1024 + cond_dim,
            out_channels=1024,
            channels=tuple(config.get("channels", [256, 256])),
            attention_head_dim=config.get("attention_head_dim", 64),
            dropout=config.get("dropout", 0.05),
            n_blocks=config.get("n_blocks", 1),
            num_mid_blocks=config.get("num_mid_blocks", 2),
            num_heads=config.get("num_heads", 16),
            act_fn=config.get("act_fn", "snakebeta"),
            cond_dim=cond_dim,
        )

    def solve_euler(self, noise, condition, steps=10):
        x = noise
        mask = torch.ones(x.shape[0], 1, x.shape[2], device=x.device, dtype=x.dtype)
        for step in range(steps):
            time = x.new_full((x.shape[0],), step / steps)
            velocity = self.estimator(x, mask, mu=None, t=time, cond=condition)
            x = x + velocity / steps
        return x

    @torch.no_grad()
    def forward(self, condition, length=201, steps=10, generator=None):
        noise = torch.randn(
            condition.shape[0],
            1024,
            length,
            device=condition.device,
            generator=generator,
        )
        return self.solve_euler(noise, condition, steps)
