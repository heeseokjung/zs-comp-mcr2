import torch
import torch.nn as nn
import torch.nn.functional as F
# from .word_embedding import load_word_embeddings
from itertools import product
# from models.vm_models.get_extractor import get_video_extractor
from models import get_video_extractor
import numpy as np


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


class C2CBASE(nn.Module):

    def __init__(self,cfg):
        super(C2CBASE, self).__init__()
        self.video_encoder = get_video_extractor()
        self.cfg = cfg
        # self.dset = dset

        # def get_all_ids(relevant_pairs):
        #     # Precompute validation pairs
        #     attrs, objs = zip(*relevant_pairs)
        #     attrs = [dset.attr2idx[attr] for attr in attrs]
        #     objs = [dset.obj2idx[obj] for obj in objs]
        #     pairs = [a for a in range(len(relevant_pairs))]
        #     attrs = torch.Tensor(attrs)
        #     objs = torch.Tensor(objs)
        #     pairs = torch.Tensor(pairs)
        #     return attrs, objs, pairs

        # # Validation
        # val_attrs, val_objs, val_pairs = get_all_ids(self.dset.pairs)
        # self.register_buffer('val_attrs', val_attrs)
        # self.register_buffer('val_objs', val_objs)
        # self.register_buffer('val_pairs', val_pairs)

        # # for indivual projections
        # uniq_attrs, uniq_objs = torch.arange(len(self.dset.attrs)), \
        #                         torch.arange(len(self.dset.objs))
        # self.register_buffer('uniq_attrs', uniq_attrs)
        # self.register_buffer('uniq_objs', uniq_objs)
        # self.factor = 2

        # self.scale = cfg.cosine_scale

        # self.train_forward = self.train_forward_closed

        # Precompute training compositions
        # if cfg.train_only:
        #     train_attrs, train_objs, train_pairs = get_all_ids(self.dset.train_pairs)
        # else:
        #     train_attrs, train_objs, train_pairs = val_attrs, val_objs, val_pairs

        # self.register_buffer('train_attrs', train_attrs)
        # self.register_buffer('train_objs', train_objs)
        # self.register_buffer('train_pairs', train_pairs)

        try:
            self.fc_emb = cfg.fc_emb.split(',')

        except:
            self.fc_emb = [cfg.fc_emb]
        layers = []
        for a in self.fc_emb:
            a = int(a)
            layers.append(a)

        # input_dim = cfg.emb_dim
        # self.attr_embedder = nn.Embedding(len(dset.attrs), input_dim)
        # self.obj_embedder = nn.Embedding(len(dset.objs), input_dim)

        # # init with word embeddings
        # if cfg.emb_init:
        #     pretrained_weight = load_word_embeddings(cfg.emb_init, dset.attrs)
        #     self.attr_embedder.weight.data.copy_(pretrained_weight)
        #     pretrained_weight = load_word_embeddings(cfg.emb_init, dset.objs)
        #     self.obj_embedder.weight.data.copy_(pretrained_weight)

        # # static inputs
        # if cfg.static_inp:
        #     for param in self.attr_embedder.parameters():
        #         param.requires_grad = False
        #     for param in self.obj_embedder.parameters():
        #         param.requires_grad = False


        ### CATER 이식 ### 기초적인 임플란트다...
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
        self.attr_embedder = nn.Embedding(len(self.act_map), cfg.emb_dim)

        self.register_buffer("uniq_objs", torch.arange(len(self.obj_map)))
        self.register_buffer("uniq_attrs", torch.arange(len(self.act_map)))



        #### 다시 C2C 코드
        # Composition MLP
        self.o_projection1 = nn.Linear(cfg.emb_dim, cfg.emb_dim)
        self.v_projection1 = nn.Linear(cfg.emb_dim, cfg.emb_dim)

        self.OE1 = MLP(cfg.emb_dim, int(cfg.emb_dim), relu=cfg.relu, num_layers=cfg.nlayers,
                       dropout=False,
                       norm=self.cfg.norm, layers=layers)

        self.OE2 = MLP(cfg.emb_dim, int(cfg.emb_dim), relu=cfg.relu, num_layers=cfg.nlayers,
                       dropout=False,
                       norm=self.cfg.norm, layers=layers)

        self.VE1 = MLP_ST(cfg.emb_dim, int(cfg.emb_dim), relu=cfg.relu, num_layers=cfg.nlayers,
                          dropout=False,
                          norm=self.cfg.norm, layers=layers)

        self.VE2 = MLP_ST(cfg.emb_dim, int(cfg.emb_dim), relu=cfg.relu, num_layers=cfg.nlayers,
                          dropout=False,
                          norm=self.cfg.norm, layers=layers)
        self.f_v_e_o_com = nn.Linear(2 * cfg.emb_dim, cfg.emb_dim, bias=True)  # TODO
        self.f_o_e_v_com = nn.Linear(2 * cfg.emb_dim, cfg.emb_dim, bias=True)  # TODO

    def freeze_representations(self):
        print('Freezing representations')
        for param in self.video_embedder.parameters():
            param.requires_grad = False
        for param in self.attr_embedder.parameters():
            param.requires_grad = False
        for param in self.obj_embedder.parameters():
            param.requires_grad = False

    def condition_module(self, v_feat_c, o_feat_c, v_emb, o_emb, n_o, b, c, n_v):
        v_emb_normed = F.normalize(v_emb, dim=1)
        o_emb_normed = F.normalize(o_emb, dim=1)

        f_v_e_o = self.f_v_e_o_com(
            torch.cat([v_feat_c.unsqueeze(1).repeat(1, n_o, 1), o_emb.unsqueeze(0).repeat(b, 1, 1)], dim=-1).view(-1,
                                                                                                                  c * 2))  # b,1,c+1,n,c -->b,n,c*2--->b,no,c
        f_v_e_o_norm = F.normalize(f_v_e_o, dim=-1)
        f_v_e_o_norm = f_v_e_o_norm.view(b, n_o, c)

        f_o_e_v = self.f_o_e_v_com(
            torch.cat([o_feat_c.unsqueeze(1).repeat(1, n_v, 1), v_emb.unsqueeze(0).repeat(b, 1, 1)], dim=-1).view(-1,
                                                                                                                  c * 2))  # b,1,c+1,n,c -->b,n,c*2--->b,nv,c
        f_o_e_v_norm = F.normalize(f_o_e_v, dim=-1)
        f_o_e_v_norm = f_o_e_v_norm.view(b, n_v, c)

        p_v_con_o = torch.einsum('bnc,mc->bnm', f_v_e_o_norm, v_emb_normed) * 0.5 + 0.5  # b,no,nv
        # p_v_con_o = p_v_con_o.permute(0, 2, 1)  # b,nv,no
        p_o_con_v = torch.einsum('bnc,mc->bnm', f_o_e_v_norm, o_emb_normed) * 0.5 + 0.5  # b,nv,no
        p_o_con_v = p_o_con_v.permute(0, 2, 1) # b, no, nv

        return p_v_con_o, p_o_con_v

    # # 얘네는 데이터를 다 부르고 seen/unseen에 따라 다르게 forward하는데 cater은 split을 애초에 나눠놔서 상관없음
    # def val_forward_closed(self, x, pairs, visual=False):
    #     vid_feat = self.video_encoder(x)  # (B, D_in, T, H, W)
    #     if len(vid_feat.shape) == 5: # Swin backbone일 경우 (우리는 이거만 해당된다고 보면 됨)
    #         vid_feat = vid_feat.mean(-1).mean(-1) # (B, D_in, T) -> H, W mean-pooling으로 죽임
    #     o_feat = self.OE1(vid_feat.mean(dim=-1)) # (B, D) -> temporal mean-pooling
    #     o_feat_normed = F.normalize(o_feat, dim=1) # (B, D)
    #     v_feat = self.VE1(vid_feat) # (B, D, T) -> 1D convolution하려고 D가 앞에 들어감
    #     v_feat = v_feat.mean(dim=-1)  # (B, D)
    #     v_feat_normed = F.normalize(v_feat, dim=1) # (B, D)

    #     all_verbs, all_objs = self.attr_embedder(self.uniq_attrs), self.obj_embedder(self.uniq_objs)

    #     v_emb = self.v_projection1(all_verbs) # (N_verb, D)
    #     v_emb_normed = F.normalize(v_emb, dim=1) # (N_verb, D)
    #     o_emb = self.o_projection1(all_objs)  # (N_obj, D)
    #     o_emb_normed = F.normalize(o_emb, dim=1) # (N_obj, D)

    #     p_v = torch.matmul(v_feat_normed, v_emb_normed.permute(1, 0)) * 0.5 + 0.5  # (B, N_verb)
    #     p_o = torch.matmul(o_feat_normed, o_emb_normed.permute(1, 0)) * 0.5 + 0.5  # (B, N_obj)

    #     # ===condition learning===
    #     b = v_feat.shape[0]
    #     c = self.cfg.emb_dim
    #     n_v = p_v.shape[-1] 
    #     n_o = p_o.shape[-1]

    #     # visual features -> 이건 그냥 composition 과정을 위해 다른 mlp 통과한 feature라고 생각하면 됨
    #     o_feat_c = self.OE2(vid_feat.mean(dim=-1)) # (B, D)
    #     v_feat_c = self.VE2(vid_feat) # (B, D, T)
    #     v_feat_c = v_feat_c.mean(dim=-1) # (B, D)

    #     # 여기 condition_module은 안에 고칠 필요 없이 그냥 feature 쑤셔박으면 됨
    #     p_v_con_o, p_o_con_v = self.condition_module(v_feat_c, o_feat_c, v_emb, o_emb, n_o, b, c, n_v) # 둘 다 (B, N_verb, N_obj)

    #     p_pair_1 = p_v_con_o * p_o.unsqueeze(1)  # (B, N_verb, N_obj)
    #     p_pair_2 = p_o_con_v * p_v.unsqueeze(-1)  # (B, N_verb, N_obj)

    #     verb_ids, obj_ids = pairs[:, 0], pairs[:, 1]
    #     pair_pred = p_pair_1[:, verb_ids, obj_ids] + p_pair_2[:, verb_ids, obj_ids]

    #     return pair_pred # (B, N_action)

    def forward(self, x):
        vid_feat = self.video_encoder(x)  # (B, D_in, T, H, W)
        B = vid_feat.shape[0]
        if len(vid_feat.shape) == 5: # Swin backbone일 경우 (우리는 이거만 해당된다고 보면 됨)
            vid_feat = vid_feat.mean(-1).mean(-1) # (B, D_in, T) -> H, W mean-pooling으로 죽임
        # independent learning
        o_feat = self.OE1(vid_feat.mean(dim=-1)) # (B, D) -> temporal mean-pooling
        o_feat_normed = F.normalize(o_feat, dim=1) # (B, D)
        v_feat_t = self.VE1(vid_feat) # (B, D, T) -> 1D convolution하려고 D가 앞에 들어감
        v_feat = v_feat_t.mean(dim=-1) # (B, D)
        v_feat_normed = F.normalize(v_feat, dim=1) # (B, D)

        all_verbs, all_objs = self.attr_embedder(self.uniq_attrs), self.obj_embedder(self.uniq_objs)

        v_emb = self.v_projection1(all_verbs) # (N_verb, D)
        v_emb_normed = F.normalize(v_emb, dim=1) # (N_verb, D)
        o_emb = self.o_projection1(all_objs)  # (N_obj, D)
        o_emb_normed = F.normalize(o_emb, dim=1) # (N_obj, D)

        # breakpoint()
        # p_v = torch.matmul(v_feat_normed, v_emb_normed.permute(1, 0)) * 0.5 + 0.5  # (B, N_verb)
        # p_o = torch.matmul(o_feat_normed, o_emb_normed.permute(1, 0)) * 0.5 + 0.5  # (B, N_obj)
        p_v = torch.sigmoid(torch.matmul(v_feat_normed, v_emb_normed.permute(1, 0))) #NOTE
        p_o = torch.sigmoid(torch.matmul(o_feat_normed, o_emb_normed.permute(1, 0))) #NOTE

        # ===condition learning===
        b = v_feat.shape[0]
        c = self.cfg.emb_dim
        n_v = p_v.shape[-1]
        n_o = p_o.shape[-1]

        # visual features
        o_feat_c = self.OE2(vid_feat.mean(dim=-1)) # (B, D)
        v_feat_c = self.VE2(vid_feat) # (B, D, T)
        v_feat_c = v_feat_c.mean(dim=-1) # (B, D)
        
        # 여기 condition_module은 안에 고칠 필요 없이 그냥 feature 쑤셔박으면 됨
        p_v_con_o, p_o_con_v = self.condition_module(v_feat_c, o_feat_c, v_emb, o_emb, n_o, b, c, n_v) # 둘 다 (B, N_obj, N_verb)
        p_pair_o = p_v_con_o * p_o.unsqueeze(-1)  # (B, N_obj, N_verb)
        p_pair_v = p_o_con_v * p_v.unsqueeze(1)  # (B, N_obj, N_verb)

        p_com = p_pair_o + p_pair_v # (B, N_obj, N_verb)

        atomic_prob = torch.sigmoid(p_com.reshape(B, -1)[:, self.obj_act_to_aaidx_index]) #[B, 14] -> aa logit  #NOTE

        result = {
            "object_prob" : p_o, 
            "action_prob" : p_v,
            "atomic_prob" : atomic_prob
        }
        return result


    # def forward(self, x, pair=None):
    #     if self.training:
    #         pred = self.train_forward_closed(x)
    #     else:
    #         pred = self.val_forward_closed(x, pair)
    #     return pred