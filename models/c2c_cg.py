"""
Modified C2C model from: https://github.com/RongchangLi/ZSCAR_C2C/blob/main/codes/models/vm_models/c2c.py
to CATER-CG dataset
"""


import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from models import get_video_extractor
import numpy as np

from models.st_mcr2 import STMCR2
from models.resampler import Resampler


class MLP_ST(nn.Module):
    '''
    Baseclass to create a simple MLP
    Inputs
        inp_dim: Int, Input dimension
        out-dim: Int, Output dimension
        num_layer: Number of hidden layers
        relu: Bool, Use non linear function at output
        bias: Bool, Use bias
    '''

    def __init__(self, inp_dim, out_dim, num_layers=1, relu=True, bias=True, dropout=False, norm=False, layers=[]):
        super(MLP_ST, self).__init__()
        mod = []
        incoming = inp_dim
        for layer_ind in range(num_layers - 1):
            if len(layers) == 0:
                outgoing = incoming
            else:
                outgoing = layers[layer_ind]
            # mod.append(nn.Linear(incoming, outgoing, bias=bias))
            mod.append(nn.Conv1d(incoming, outgoing, kernel_size=3, bias=bias, padding=1))

            incoming = outgoing
            if norm:
                mod.append(nn.LayerNorm(outgoing))
                # mod.append(nn.BatchNorm1d(outgoing))
            mod.append(nn.ReLU(inplace=True))
            # mod.append(nn.LeakyReLU(inplace=True, negative_slope=0.2))
            if dropout:
                mod.append(nn.Dropout(p=0.5))

        # mod.append(nn.Linear(incoming, out_dim, bias=bias))
        mod.append(nn.Conv1d(incoming, out_dim, kernel_size=3, bias=bias, padding=1))

        if relu:
            mod.append(nn.ReLU(inplace=True))
            # mod.append(nn.LeakyReLU(inplace=True, negative_slope=0.2))
        self.mod = nn.Sequential(*mod)

    def forward(self, x):
        for o in self.mod:
            if isinstance(o, nn.LayerNorm):
                x = x.transpose(1, 2)
                x = o(x)
                x = x.transpose(1, 2)
            else:
                x = o(x)
        return x


class MLP(nn.Module):
    '''
    Baseclass to create a simple MLP
    Inputs
        inp_dim: Int, Input dimension
        out-dim: Int, Output dimension
        num_layer: Number of hidden layers
        relu: Bool, Use non linear function at output
        bias: Bool, Use bias
    '''

    def __init__(self, inp_dim, out_dim, num_layers=1, relu=True, bias=True, dropout=False, norm=False, layers=[]):
        super(MLP, self).__init__()
        mod = []
        incoming = inp_dim
        for layer_ind in range(num_layers - 1):
            if len(layers) == 0:
                outgoing = incoming
            else:
                outgoing = layers[layer_ind]
            mod.append(nn.Linear(incoming, outgoing, bias=bias))

            incoming = outgoing
            if norm:
                mod.append(nn.LayerNorm(outgoing))
                # mod.append(nn.BatchNorm1d(outgoing))
            mod.append(nn.ReLU(inplace=True))
            # mod.append(nn.LeakyReLU(inplace=True, negative_slope=0.2))
            if dropout:
                mod.append(nn.Dropout(p=0.5))

        mod.append(nn.Linear(incoming, out_dim, bias=bias))

        if relu:
            mod.append(nn.ReLU(inplace=True))
            # mod.append(nn.LeakyReLU(inplace=True, negative_slope=0.2))
        self.mod = nn.Sequential(*mod)

    def forward(self, x):
        return self.mod(x)


class C2C_CG_AA(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg
        # self.video_encoder = get_video_extractor() # only support for swin-tiny
        self.feature_extractor = STMCR2(cfg)
        # self.feature_extractor = Resampler(cfg)

        edm_map = np.load(cfg.edm_map_path, allow_pickle=True).item()
        self.obj_map = edm_map["obj_map"] # obj_idx -> obj_class_name (#: 5)
        self.act_map = edm_map["act_map"] # act_idx -> act_class_name (#: 4)
        self.tr_map = edm_map["TR_map"] # tr_idx -> tr_class_name (temporal relation, #: 3)
        self.aa_map = edm_map["AA_map"] # aa_idx -> aa_class_name (atomic action, #: 14)
        self.ca_map = edm_map["CA_map"] # ca_idx -> ca_class_name (composite action, #: 301)
        self.obj_act_to_aaidx_index = torch.where(
            torch.tensor(edm_map["obj_act_to_aaidx_lookup"]).reshape(-1) != -1
            )[0] # (obj x act) -> atomic action  => [5,4] 짜리를 펼쳐서 (20,) 으로 만들고 -1이 아닌 index를 확보 (20,)
            # 아래에서 [B, 5, 4] 를  [B, 20] 으로 펼친다음, [:, index]처리해서  [B, 14] 로 만든다
        self.aa_aa_tr_to_caidx_lookup = torch.tensor(edm_map["aa_aa_tr_to_caidx_lookup"]) # (aa x aa x tr) -> composite action

        self.obj_embedder = nn.Embedding(len(self.obj_map), cfg.emb_dim)
        self.act_embedder = nn.Embedding(len(self.act_map), cfg.emb_dim)

        self.register_buffer("unique_objs", torch.arange(len(self.obj_map)))
        self.register_buffer("unique_acts", torch.arange(len(self.act_map)))



        self.obj_head = nn.Linear(cfg.emb_dim, cfg.emb_dim) #[D -> D]
        self.act_head = nn.Linear(cfg.emb_dim, cfg.emb_dim)


    def condition_module(self):
        ...

    def forward(self, x):
        # x는 [B, T, C, H, W] 여야함
        vid_feat = self.feature_extractor(x) # [B, T, C, H, W] =>  [B, K, D] (K는 128이네)
        B , _, _ = vid_feat.shape
        # if len(vid_feat.shape) == 5:
        #     vid_feat = vid_feat.mean(-1).mean(-2) # (B, D, T')


        #NOTE : vid_feature [B, K, D] -> [B, D] 로 만든 다음 o_feat (B, N_obj*D), v_feat (B, N_act*D)
        # OE1() layer가 하는일은 뭐지? 우리 세팅에 필요한건가? 그냥 mean때려서 바로 object 갈기면안됨?
        o_pred = self.obj_head(vid_feat.mean(dim=1)) # [B, D]
        # o_pred = rearrange(o_pred, "b (n d) -> b n d", d=self.cfg.emb_dim) #[B, N_obj, D]
        o_pred_normed = F.normalize(o_pred, dim=-1) #[B, D] #NOTE : 이게 필요한가? D-> D projection에서..

        v_pred = self.act_head(vid_feat.mean(dim=1)) # [B, D]
        # v_pred = rearrange(v_pred, "b (n d) -> b n d", d=self.cfg.emb_dim) #[B, N_act, D]
        v_pred_normed = F.normalize(v_pred, dim=-1)


        all_objs = self.obj_embedder(self.unique_objs) # (N_obj, D)
        all_acts = self.act_embedder(self.unique_acts) # (N_act, D)

        # #NOTE 이것도 필요한 과정인가? 그냥 nn.embedding자체가 learnable feature 라서 안해도 되는과정아닌가..
        # o_emb = self.o_projection1(all_objs)
        o_emb_normed = F.normalize(all_objs, dim=-1)
        # v_emb = self.v_projection1(all_acts)
        v_emb_normed = F.normalize(all_acts, dim=-1)

        # p_o = torch.matmul(o_pred_normed, all_objs.permute(1, 0)) * 0.5 + 0.5 # (B, N_obj, N_obj)
        # p_o, _ = p_o.max(dim=1) # (B, N_obj)
        # p_v = torch.matmul(v_pred_normed, all_acts.permute(1, 0)) * 0.5 + 0.5 # (B, N_act, N_act)
        # p_v, _ = p_v.max(dim=1) # (B, N_act)

        # [B, N_obj, 1] + [B, 1, N_act]
        p_o = torch.sigmoid(torch.matmul(o_pred_normed, o_emb_normed.permute(1, 0))) #[B, N_obj] 
        #NOTE : 여기 logit으로 가져가려는데 scaling이 꼭 필요한가..
        p_v = torch.sigmoid(torch.matmul(v_pred_normed, v_emb_normed.permute(1,0)))  #[B, N_act]

        p_com = p_o.unsqueeze(dim=2) * p_v.unsqueeze(dim=1) # (B, N_obj, N_act)
        # 여기서 14개에 해당하는 idx 를 뽑아내면 됨 -> [B, 14] logit 으로 만들면 됨 <-> loss 계산
        # com_obj_idx, com_act_idx = torch.where(self.obj_act_to_aaidx_lookup != -1)
        # pred = p_com[:, com_obj_idx, com_act_idx] # (B, N_aa) # task1
        # # aamap[com_obj_idx][com_act_idx] -> aa idx 

        atomic_prob = torch.sigmoid(p_com.reshape(B, -1)[:, self.obj_act_to_aaidx_index]) #[B, 14] -> aa logit 

        result = {
            "object_prob" : p_o, 
            "action_prob" : p_v,
            "atomic_prob" : atomic_prob
        }
        return result
