"""
HiConSpot Model
Pointcept detached version

Author: Han Lin (hcl0jf26@gmail.com)
Please cite our work if the code is helpful to you.
"""
import os
import sys
import torch
import torch.nn as nn

from .FF import GatedFusion, MYGatedFusion
from .GCN import *
from .Vision_transformer_inCAD import get_vit
from .inputEmbed import InputEmbed

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "../", "../"))
sys.path.insert(0, os.path.join(BASE_DIR, "../"))

 
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as checkP
import pdb
import argparse
import pdb
from pdb import set_trace as st


class NodesFeats_MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.nodes_feats_layer = nn.Sequential(
            nn.Linear(cfg.gcn.input_dim, cfg.gcn.inter_dim*2),
            nn.ReLU(),
            nn.Linear(cfg.gcn.inter_dim*2, cfg.gcn.out_dim),
            nn.ReLU(),
        )

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        return self.nodes_feats_layer(x)


class AMSoftmaxLayer(nn.Module):
    """AMSoftmaxLayer"""
    def __init__(self,
                 in_feats,
                 n_classes,
                 s=30.):
        super(AMSoftmaxLayer, self).__init__()
        self.s = s
        self.in_feats = in_feats
        self.W = torch.nn.Parameter(torch.randn(in_feats, n_classes), requires_grad=True)
        nn.init.xavier_normal_(self.W, gain=1)

    def forward(self, x):
        batch, pts_num, embed_dim = x.shape
        x = x.view(batch*pts_num, embed_dim)
        x_norm = torch.norm(x, p=2, dim=1, keepdim=True).clamp(min=1e-12)
        x_norm = torch.div(x, x_norm)
        w_norm = torch.norm(self.W, p=2, dim=0, keepdim=True).clamp(min=1e-12)
        w_norm = torch.div(self.W, w_norm)
        costh = torch.mm(x_norm, w_norm) * self.s
        costh = costh.view(batch, pts_num, -1)
        return costh


class CADTGNN(nn.Module):
    def __init__(self, cfg, nodes_feats_layer='gatChebNet2Edge', features_fusion='add', GCNenable_mlp=True, 
                 edge_dim=None, use_residual=False, 
                 is_mulpts_sampling=False, pool_method='max_avg_cat', ):

        super().__init__()
        self.model_nn = cfg.model.model_nn   
        self.n_c = cfg.num_class + 1   
        self.inter_dim = cfg.inter_dim   
        self.is_mulpts_sampling = is_mulpts_sampling
        self.pool_method = pool_method

        self.input_embed = (
            InputEmbed(cfg, 
                       is_mulpts_sampling=self.is_mulpts_sampling,
                       pool_method=pool_method, ))

        self.input_embed_dim = cfg.input_embed_dim

        self.FF = features_fusion
        
        if nodes_feats_layer == 'gatChebNet2Edge':
            self.nodes_feats_layer = GATChebNet2_Embed_with_edge(edge_dim=edge_dim, cfg=cfg, enable_mlp=GCNenable_mlp, mlp_inter=cfg.gcn.mlpin_dim)
        elif nodes_feats_layer == 'mlp':
            self.nodes_feats_layer = NodesFeats_MLP(cfg)
        else:
            self.nodes_feats_layer = None

        self.WEIGHTED_STRATEGIES = {
            'GF', 
        }

        if self.FF == 'GF':
            self.WFF = GatedFusion(num_features=2, channel_dim=self.input_embed_dim, use_residual=use_residual)

        self.fc_cat = nn.Sequential(
            nn.Linear(self.inter_dim + cfg.gcn.out_dim, self.inter_dim),
            nn.LeakyReLU(),
        )
        self.fc_addcat = nn.Sequential(
            nn.Linear(self.inter_dim * 3, self.inter_dim * 2),
            nn.Tanh(),
            nn.Linear(self.inter_dim * 2, self.inter_dim),
            nn.LeakyReLU(),
        )
        self.fc_WFFcat = nn.Sequential(
            nn.Linear(self.inter_dim * 2, self.inter_dim * 2),
            nn.Tanh(),
            nn.Linear(self.inter_dim * 2, self.inter_dim),
            nn.LeakyReLU(),
        )
         
        self.fc_bottleneck = nn.Linear(self.input_embed_dim, cfg.inter_dim)   
        self.transformers = get_vit(pretrained=True,cfg=cfg)   
         
        self.fc3 = nn.Sequential(
            nn.Linear(self.inter_dim, self.inter_dim*2),
            nn.ReLU(),
            nn.Linear(self.inter_dim*2, self.inter_dim*2),
            nn.ReLU(),
        )   

        if cfg.am_softmax == 1:
            print("> AMSoftmaxLayer")
            self.last_linear = AMSoftmaxLayer(self.inter_dim*2, self.n_c, s=30)
        else:
            self.last_linear = nn.Linear(self.inter_dim*2, self.n_c)

    def forward(self, image, xy, nns, data, mulpts_coords=None):

        xy_embed = self.input_embed(image, xy, 
                                    mulpts_coords=mulpts_coords, pool_method=self.pool_method)

        if self.nodes_feats_layer is not None:
            nodes_embed = self.nodes_feats_layer(data)   
            if nodes_embed.dim() < 3:
                 
                num_unsqueeze = 3 - nodes_embed.dim()
                for _ in range(num_unsqueeze):
                    nodes_embed = nodes_embed.unsqueeze(0)   
            if nodes_embed.shape[0] != xy_embed.shape[0]:
                nodes_embed = nodes_embed.repeat(xy_embed.shape[0], 1, 1)

        if self.nodes_feats_layer is not None and self.FF == 'add':
            xy_embed = xy_embed + nodes_embed   
        elif self.nodes_feats_layer is not None and self.FF in self.WEIGHTED_STRATEGIES:
            xy_embed = self.WFF([xy_embed, nodes_embed])

         
        xy_embed_list = self.transformers([xy, xy_embed, nns])   
        xy_embed, attns = xy_embed_list   

        res = self.fc3(xy_embed)   
        res = self.last_linear(res)   
        return res


