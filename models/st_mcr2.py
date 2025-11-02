import torch
import torch.nn as nn
import torch.nn.functional as f
from einops import rearrange
from models import get_video_extractor
from models.resampler import Resampler


class MLP(nn.Module):
    def __init__(self, in_features, out_features, nlayers, **kwargs):
        super().__init__()
        layers = [[nn.Linear(in_features, in_features),
                   nn.ReLU()] for _ in range(nlayers - 1)]
        # flatten out the pairs
        layers = [item for sublist in layers for item in sublist]
        layers.append(nn.Linear(in_features, out_features))
        self.cls = nn.Sequential(*layers)

    def forward(self, inp):
        return self.cls(inp)


class STMCR2(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg
        self.video_encoder = get_video_extractor()

        self.resampler = Resampler(
            dim=cfg.d_model,
            num_heads=cfg.num_heads,
            num_latents=cfg.num_slots, # 기존 코드와 호환을 위해 num_slots 이름 그대로 씀 / 나중에 안헷갈리게 cfg.num_latents 정도로 바꾸면 좋을 듯
            num_layers=cfg.num_layers,
            eta=0.1,
        )


    def forward(self, x):
        vid_feat = self.video_encoder(x) # (B, D, T', H', W') #D : 768
        latents = self.resampler(vid_feat) # (B, K, D)

        return latents