import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class SlotAttention(nn.Module):
    def __init__(
        self,
        d_model,
        num_heads,
        num_slots,
        num_iters=3,
        eps=1e-8,
    ):
        super().__init__()

        self.num_heads = num_heads
        self.num_slots = num_slots
        self.num_iters = num_iters
        self.scale = (d_model // num_heads) ** -0.5
        self.eps = eps

        # initialize mean
        self.slots_mu = nn.Parameter(torch.randn(1, 1, d_model))
        nn.init.xavier_uniform_(self.slots_mu)

        # initialize covariance
        self.slots_logsigma = nn.Parameter(torch.randn(1, 1, d_model))
        nn.init.xavier_uniform_(self.slots_logsigma)

        # linear projections in cross-attention
        self.proj_q = nn.Linear(d_model, d_model, bias=False)
        self.proj_k = nn.Linear(d_model, d_model, bias=False)
        self.proj_v = nn.Linear(d_model, d_model, bias=False)

        # layer normalizations
        self.norm_inputs = nn.LayerNorm(d_model)
        self.norm_slots = nn.LayerNorm(d_model)
        self.norm_mlp = nn.LayerNorm(d_model)

        # for slot update
        self.gru = nn.GRUCell(d_model, d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )    

    def forward(self, x, num_slots=None):
        B, L, D = x.shape # (B, T*N, D)
        K = num_slots if num_slots else self.num_slots

        # sample slots
        slots = self.slots_mu + self.slots_logsigma.exp() * torch.randn(B, K, D, device=x.device)

        # inputs
        x = self.norm_inputs(x)
        k = rearrange(self.proj_k(x), "b n (h p) -> b h n p", h=self.num_heads) # (B, H, S*T, P)
        v = rearrange(self.proj_v(x), "b n (h p) -> b h n p", h=self.num_heads) # (B, H, S*T, P)

        for _ in range(self.num_iters):
            slots_prev = slots
            slots = self.norm_slots(slots)

            # cross-attention
            q = rearrange(self.proj_q(slots), "b k (h p) -> b h k p", h=self.num_heads) # (B, H, K, P)
            attn = torch.matmul(q, k.transpose(-1, -2)) * self.scale # (B, H, K, S*T)
            attn = F.softmax(attn, dim=-2) 
            attn = F.normalize(attn + self.eps, p=1, dim=-1)

            # weighted mean
            updates = torch.matmul(attn, v) # (B, H, K, P)
            updates = rearrange(updates, "b h k p -> b k (h p)", h=self.num_heads) # (B, K, D)

            slots = self.gru(updates.reshape(-1, D), slots_prev.reshape(-1, D)).reshape(B, -1, D) # (B, K, D)
            slots = slots + self.mlp(self.norm_mlp(slots)) # (B, K, D)

        return slots