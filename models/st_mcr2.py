import torch
import torch.nn as nn
import torch.nn.functional as f
from einops import rearrange
from models.slot_attention import SlotAttention
from models.crate import PreNorm, MSSA, ISTA
from models import get_video_extractor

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

        # # aa_idx, obj, act prediction head
        # # TODO : composite label 맞추는 것도 만들기..
        # self.atomic_head = MLP(cfg.d_model, cfg.atomic_class, cfg.num_mlp_layers)
        # self.obj_head = MLP(cfg.d_model, cfg.object_class, cfg.num_mlp_layers)
        # self.act_head = MLP(cfg.d_model, cfg.action_class, cfg.num_mlp_layers)


    def forward(self, x):
        #[B, T, C, H, W]
        x = self.video_encoder(x) # (B, D, T', H', W')
        # [B, D, 4, 7, 7]???
        x = rearrange(x, "b d t h w -> b t (h w) d") # (B, T, N, D)
        # [B, 4, 49, D]
        x = x + self.temporal_pos #[1, 4, 1, 768]
        x = x + self.spatial_pos #[1, 1, 7, 768]
        x = rearrange(x, "b t n d -> b (t n) d") # (B, T*N, D)

        z = self.slot_attention(x) # (B, K, D)
        
        # disentangling
        for mssa, ista in self.crate:
            grad_z = mssa(z) + z
            z = ista(grad_z) + grad_z

        # #mean pooled feature
        # pooled_feat = z.mean(dim=1) #[B, D]

        # atomic_logit = self.atomic_head(pooled_feat) #[B, 14]
        # object_logit = self.obj_head(pooled_feat) #[B, 5]
        # action_logit = self.act_head(pooled_feat) #[B, 4]

        # result = {
        #     "crate_logit" : z, #[B, K, D]
        #     "atomic_logit" : atomic_logit,
        #     "object_logit" : object_logit,
        #     "action_logit" : action_logit,
        # }

        return z