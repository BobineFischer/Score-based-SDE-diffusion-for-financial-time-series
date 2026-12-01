import torch
import torch.nn as nn
import numpy as np

class SinusoidalTimeEmbedding(nn.Module):
    """
    Injects the concept of 'time' (noise level) into the neural network.
    The neural network architecture uses sinusoidal positional embeddings for conditioning on time steps (refer to Page 24).
    """
    def __init__(self, embed_dim=64):
        super().__init__()
        assert embed_dim % 2 == 0
        self.embed_dim = embed_dim

    def forward(self, t):
        half = self.embed_dim // 2
        freqs = torch.exp(
            -np.log(10000) * torch.arange(half, dtype=torch.float32, device=t.device) / half
        )
        args = t * freqs.unsqueeze(0)
        embedding = torch.cat([args.sin(), args.cos()], dim=-1)
        return embedding


class ScoreNet(nn.Module):
    """
    The neural network tasked with estimating the score function.
    The score is the time-dependent gradient field of the perturbed data distribution, defined on Page 1.
    By learning this score, the network understands how to separate true market signals from random noise.
    """
    def __init__(self, input_dim=1, hidden_dim=256, time_embed_dim=64):
        super().__init__()
        self.time_embed = SinusoidalTimeEmbedding(embed_dim=time_embed_dim)
        self.net = nn.Sequential(
            nn.Linear(input_dim + time_embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, input_dim)
        )

    def forward(self, x, t):
        t_emb = self.time_embed(t)
        xt = torch.cat([x, t_emb], dim=-1)
        return self.net(xt)