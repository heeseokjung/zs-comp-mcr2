"""
Modified C2C model from: https://github.com/RongchangLi/ZSCAR_C2C/blob/main/codes/models/vm_models/c2c.py
to CATER-CG dataset
"""


import torch
import torch.nn as nn
import torch.nn.functional as f
from einops import rearrange
from models import get_video_extractor

from models.st_mcr2 import STMCR2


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


class C2C(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg
        # self.video_encoder = get_video_extractor() # only support for swin-tiny
        self.feature_extractor = STMCR2(cfg)

        edm_map = np.load(cfg.edm_map_path, allow_pickle=True).item()
        self.obj_map = edm_map["obj_map"] # obj_idx -> obj_class_name (#: 6)
        self.act_map = edm_map["act_map"] # act_idx -> act_class_name (#: 5)
        self.tr_map = edm_map["TR_map"] # tr_idx -> tr_class_name (temporal relation, #: 3)
        self.aa_map = edm_map["AA_map"] # aa_idx -> aa_class_name (atomic action, #: 14)
        self.ca_map = edm_map["CA_map"] # ca_idx -> ca_class_name (composite action, #: 301)
        self.obj_act_to_aaidx_lookup = torch.tensor(edm_map["obj_act_to_aaidx_lookup"]) # (obj x act) -> atomic action
        self.aa_aa_tr_to_caidx_lookup = torch.tensor(edm_map["aa_aa_tr_to_caidx_lookup"]) # (aa x aa x tr) -> composite action

        self.obj_embedder = nn.Embedding(len(self.obj_map), cfg.emb_dim)
        self.act_embedder = nn.Embedding(len(self.act_map), cfg.emb_dim)

        self.register_buffer("unique_objs", torch.arange(len(self.obj_map)))
        self.register_buffer("unique_acts", torch.arange(len(self.act_map)))

        # Composition MLP
        self.o_projection1 = nn.Linear(cfg.emb_dim, cfg.emb_dim)
        self.v_projection1 = nn.Linear(cfg.emb_dim, cfg.emb_dim)

        self.OE1 = MLP(cfg.feat_dim, cfg.emb_dim, relu=cfg.relu, num_layers=cfg.nlayers,
                       dropout=False, norm=cfg.norm, layers=cfg.layers)
        self.OE2 = MLP(cfg.feat_dim, cfg.emb_dim, relu=cfg.relu, num_layers=cfg.nlayers,
                       dropout=False, norm=cfg.norm, layers=cfg.layers)

        self.VE1 = MLP_ST(cfg.feat_dim, cfg.emb_dim, relu=cfg.relu, num_layers=cfg.nlayers,
                          dropout=False, norm=cfg.norm, layers=cfg.layers)
        self.VE2 = MLP_ST(cfg.feat_dim, cfg.emb_dim, relu=cfg.relu, num_layers=cfg.nlayers,
                          dropout=False, norm=cfg.norm, layers=cfg.layers)

        self.obj_head = nn.Linear(cfg.emb_dim, (len(self.obj_map) - 1) * cfg.emb_dim) # obj_map에 포함된 None 제외
        self.act_head = nn.Linear(cfg.emb_dim, (len(self.act_map) - 1) * cfg.emb_dim) # act_map에 포함된 None 제외

        self.f_v_e_o_com = nn.Linear(2 * cfg.emb_dim, cfg.emb_dim, bias=True) 
        self.f_o_e_v_com = nn.Linear(2 * cfg.emb_dim, cfg.emb_dim, bias=True)  

        # self.edm = EDM_task1 or EDM_task2 TODO: 안진우

    def condition_module(self):
        ...

    def forward(self, x):
        vid_feat = self.feature_extractor(x) # (B, D, T', H', W') #[B, K, D]
        # if len(vid_feat.shape) == 5:
        #     vid_feat = vid_feat.mean(-1).mean(-2) # (B, D, T')
        
        o_feat = self.OE1(vid_feat.mean(dim=-1)) # (B, D)
        o_pred = self.obj_head(o_feat) # (B, N_obj * D)
        o_pred = rearrange(o_pred, "b (n d) -> b n d", d=self.cfg.emb_dim) # (B, N_obj, D)
        o_pred_normed = F.normalize(o_pred, dim=-1) # (B, N_obj, D)

        v_feat_t = self.VE1(vid_feat)  # (B, D, T')
        v_feat = v_feat_t.mean(dim=-1)  # (B, D)
        v_pred = self.act_head(v_feat) # (B, N_act * D)
        v_pred = rearrange(v_pred, "b (n d) -> b n d", d=self.cfg.emb_dim) # (B, N_act, D)
        v_pred_normed = F.normalize(v_pred, dim=-1) # (B, N_act, D)

        all_objs = self.obj_embedder(self.unique_objs) # (N_obj, D)
        all_acts = self.act_embedder(self.unique_acts) # (N_act, D)

        o_emb = self.o_projection1(all_objs)
        o_emb_normed = F.normalize(o_emb, dim=-1)
        v_emb = self.v_projection1(all_acts)
        v_emb_normed = F.normalize(v_emb, dim=-1)

        p_o = torch.matmul(o_pred_normed, o_emb_normed.permute(1, 0)) * 0.5 + 0.5 # (B, N_obj, N_obj)
        p_o, _ = p_o.max(dim=1) # (B, N_obj)
        p_v = torch.matmul(v_pred_normed, v_emb_normed.permute(1, 0)) * 0.5 + 0.5 # (B, N_act, N_act)
        p_v, _ = p_v.max(dim=1) # (B, N_act)

        p_com = p_o.unsqueeze(dim=2) + p_v.unsqueeze(dim=1) # (B, N_obj, N_act)
        com_obj_idx, com_act_idx = torch.where(self.obj_act_to_aaidx_lookup != -1)
        pred = p_com[:, com_obj_idx, com_act_idx] # (B, N_aa) # task1