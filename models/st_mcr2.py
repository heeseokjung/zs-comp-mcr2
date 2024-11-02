import torch
import torch.nn as nn
import torch.nn.functional as f
from einops import rearrange
from models.slot_attention import SlotAttention
from models.crate import PreNorm, MSSA, ISTA
from models import get_video_extractor


class STMCR2(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg
        self.video_encoder = get_video_extractor()

        # spatiotemporal position embeddings
        self.temporal_pos = nn.Parameter(torch.randn(1, cfg.T, 1, cfg.d_model))
        self.spatial_pos = nn.Parameter(torch.randn(1, 1, cfg.N, cfg.d_model))

        # decoder blocks
        self.slot_attention = SlotAttention(
            d_model=cfg.d_model,
            num_heads=cfg.num_heads,
            num_slots=cfg.num_slots,
            num_iters=cfg.num_iters,
        )

        # crate
        self.crate = nn.ModuleList([
            nn.ModuleList(
                [
                    PreNorm(cfg.d_model, MSSA(dim=cfg.d_model, heads=cfg.num_heads, dim_head=cfg.d_model//cfg.num_heads)),
                    PreNorm(cfg.d_model, ISTA(dim=cfg.d_model)),
                ]
            ) for _ in range(cfg.num_layers)
        ])

    def forward(self, x):
        x = self.video_encoder(x) # (B, D, T', H', W')

        x = rearrange(x, "b d t h w -> b t (h w) d") # (B, T, N, D)
        x = x + self.temporal_pos
        x = x + self.spatial_pos
        x = rearrange(x, "b t n d -> b (t n) d") # (B, T*N, D)

        z = self.slot_attention(x) # (B, K, D)
        
        # disentangling
        for mssa, ista in self.crate:
            grad_z = mssa(z) + z
            z = ista(grad_z) + grad_z

        return z 