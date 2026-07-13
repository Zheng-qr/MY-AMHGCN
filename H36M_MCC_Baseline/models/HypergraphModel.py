import copy
import torch
from torch import nn
from einops.layers.torch import Rearrange
from torch.nn.parameter import Parameter
import math
import numpy as np

class HyperGraphConvolution(nn.Module):
    def __init__(self, in_features, out_features, cur_used_dataset, ablation_mode='original', bias=True):
        super(HyperGraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.ablation_mode = ablation_mode
        self.node_n = cur_used_dataset.node_n * 3
        
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        self.global_att = Parameter(torch.FloatTensor(self.node_n, self.node_n))

        # Original Graph Attentions
        self.joint_att = Parameter(torch.FloatTensor(self.node_n, self.node_n))
        self.part_att = Parameter(torch.FloatTensor(self.node_n, self.node_n))
        self.pose_att = Parameter(torch.FloatTensor(self.node_n, self.node_n))
        
        # New Ablation Attentions
        self.mirror_att = Parameter(torch.FloatTensor(self.node_n, self.node_n))
        self.cross_att = Parameter(torch.FloatTensor(self.node_n, self.node_n))
        self.centric_att = Parameter(torch.FloatTensor(self.node_n, self.node_n))

        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
            
        # Obtain Masks
        masks_2d = self.obtain_hypergraph_mask(cur_used_dataset)
        masks_3d = self.obtain_hypergraph_mask_3d(masks_2d, cur_used_dataset)
        
        # Load Masks to GPU
        self.joint_Adj = torch.from_numpy(masks_3d[0]).float().cuda()
        self.part_Adj = torch.from_numpy(masks_3d[1]).float().cuda()
        self.pose_adj = torch.from_numpy(masks_3d[2]).float().cuda()
        self.mirror_Adj = torch.from_numpy(masks_3d[3]).float().cuda()
        self.cross_Adj = torch.from_numpy(masks_3d[4]).float().cuda()
        self.centric_Adj = torch.from_numpy(masks_3d[5]).float().cuda()
        
        self.reset_parameters()

    def obtain_hypergraph_mask(self, cur_used_dataset):
        def generate_adj(edges, n):
            adj = np.zeros((n, n))
            for item in edges:
                for i in item:
                    for j in item:
                        adj[j, i] = 1
                        adj[i, j] = 1
            return adj

        n = cur_used_dataset.node_n
        joint_adj = generate_adj(cur_used_dataset.joint_level_edge, n)
        part_adj = generate_adj(cur_used_dataset.part_level_edge, n)
        pose_adj = generate_adj(cur_used_dataset.pose_level_edge, n)
        
        # Use getattr to prevent errors on datasets that don't have these defined yet (like CMU/3DPW)
        mirror_adj = generate_adj(getattr(cur_used_dataset, 'sym_mirror', []), n)
        cross_adj = generate_adj(getattr(cur_used_dataset, 'sym_cross', []), n)
        centric_adj = generate_adj(getattr(cur_used_dataset, 'sym_centric', []), n)

        return (joint_adj, part_adj, pose_adj, mirror_adj, cross_adj, centric_adj)

    def obtain_hypergraph_mask_3d(self, masks_2d, cur_used_dataset):
        node_n = cur_used_dataset.node_n * 3
        masks_3d = []
        
        for adj in masks_2d:
            adj_mask_3d = np.zeros((node_n, node_n))
            for i in range(len(adj)):
                for j in range(len(adj[0])):
                    if adj[i][j] == 1:
                        for m in range(3):
                            for n in range(3):
                                adj_mask_3d[i * 3 + m, j * 3 + n] = 1
            masks_3d.append(adj_mask_3d)
            
        return tuple(masks_3d)

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        self.global_att.data.uniform_(-stdv, stdv)
        
        self.joint_att.data.uniform_(-stdv, stdv)
        self.part_att.data.uniform_(-stdv, stdv)
        self.pose_att.data.uniform_(-stdv, stdv)
        
        self.mirror_att.data.uniform_(-stdv, stdv)
        self.cross_att.data.uniform_(-stdv, stdv)
        self.centric_att.data.uniform_(-stdv, stdv)
        
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input):
        support = torch.matmul(input, self.weight)
        
        # Ablation Switch (Baseline represents global_att only)
        if self.ablation_mode == 'baseline':
            dynamic_att = self.global_att
        elif self.ablation_mode == 'mirror':
            dynamic_att = self.global_att + self.mirror_Adj * self.mirror_att
        elif self.ablation_mode == 'cross':
            dynamic_att = self.global_att + self.cross_Adj * self.cross_att
        elif self.ablation_mode == 'centric':
            dynamic_att = self.global_att + self.centric_Adj * self.centric_att
        elif self.ablation_mode == 'original':
            # 原始全开模式
            dynamic_att = self.global_att + self.joint_Adj * self.joint_att + self.part_Adj * self.part_att + self.pose_adj * self.pose_att
        else:
            raise ValueError(f"Unknown ablation mode: {self.ablation_mode}")

        output = torch.matmul(dynamic_att, support)
        if self.bias is not None:
            return input + output + self.bias
        else:
            return input + output

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'

class LN(nn.Module):
    def __init__(self, dim, epsilon=1e-5):
        super().__init__()
        self.epsilon = epsilon
        self.alpha = nn.Parameter(torch.ones([1, dim, 1]), requires_grad=True)
        self.beta = nn.Parameter(torch.zeros([1, dim, 1]), requires_grad=True)

    def forward(self, x):
        mean = x.mean(axis=1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=1, keepdim=True)
        std = (var + self.epsilon).sqrt()
        y = (x - mean) / std
        y = y * self.alpha + self.beta
        return y

class LN_v2(nn.Module):
    def __init__(self, dim, epsilon=1e-5):
        super().__init__()
        self.epsilon = epsilon
        self.alpha = nn.Parameter(torch.ones([1, 1, dim]), requires_grad=True)
        self.beta = nn.Parameter(torch.zeros([1, 1, dim]), requires_grad=True)

    def forward(self, x):
        mean = x.mean(axis=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        std = (var + self.epsilon).sqrt()
        y = (x - mean) / std
        y = y * self.alpha + self.beta
        return y

class Spatial_FC(nn.Module):
    def __init__(self, dim):
        super(Spatial_FC, self).__init__()
        self.fc = nn.Linear(dim, dim)
        self.arr0 = Rearrange('b n d -> b d n')
        self.arr1 = Rearrange('b d n -> b n d')

    def forward(self, x):
        x = self.arr0(x)
        x = self.fc(x)
        x = self.arr1(x)
        return x

class Temporal_FC(nn.Module):
    def __init__(self, dim):
        super(Temporal_FC, self).__init__()
        self.fc = nn.Linear(dim, dim)

    def forward(self, x):
        x = self.fc(x)
        return x

class HypergraphRepresentationExtractBlocks(nn.Module):
    def __init__(self, dim, seq, cur_used_dataset, use_norm=True, use_spatial_fc=False, layernorm_axis='spatial', ablation_mode='original'):
        super().__init__()

        if not use_spatial_fc:
            self.fc0 = Temporal_FC(seq)
        else:
            self.fc0 = Spatial_FC(dim)
            
        self.add_Temporal_FC = True
        if self.add_Temporal_FC:
            self.fc_temporal = Temporal_FC(seq)
            self.norm_temporal = LN_v2(seq)

        if use_norm:
            if layernorm_axis == 'spatial':
                self.norm0 = LN(dim)
            elif layernorm_axis == 'temporal':
                self.norm0 = LN_v2(seq)
            elif layernorm_axis == 'all':
                self.norm0 = nn.LayerNorm([dim, seq])
            else:
                raise NotImplementedError
        else:
            self.norm0 = nn.Identity()
            
        # 传入 ablation_mode 
        self.gcn_spatial = HyperGraphConvolution(seq, seq, cur_used_dataset=cur_used_dataset, ablation_mode=ablation_mode, bias=True)
        self.gcn_spatial_fc = LN(dim)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.fc0.fc.weight, gain=1e-8)
        nn.init.constant_(self.fc0.fc.bias, 0)
        if self.add_Temporal_FC:
            nn.init.xavier_uniform_(self.fc_temporal.fc.weight, gain=1e-8)
            nn.init.constant_(self.fc_temporal.fc.bias, 0)

    def forward(self, x):
        y_ = self.gcn_spatial(x)
        y_ = self.gcn_spatial_fc(y_)

        x_ = self.fc0(x + y_)
        x_ = self.norm0(x_)
        x = x + x_
        return x

class HypergraphRep(nn.Module):
    def __init__(self, config):
        self.config = copy.deepcopy(config)
        super(HypergraphRep, self).__init__()

        self.arr0 = Rearrange('b n d -> b d n')
        self.arr1 = Rearrange('b d n -> b n d')

        # 核心：将 config 中的 ablation_mode 传导进 Block
        self.HypergraphBlocks = nn.Sequential(*[
            HypergraphRepresentationExtractBlocks(
                dim=self.config.motion_mlp.hidden_dim, 
                seq=self.config.motion_mlp.seq_len, 
                cur_used_dataset=config._curUsed,
                use_norm=self.config.motion_mlp.with_normalization,
                use_spatial_fc=self.config.motion_mlp.spatial_fc_only, 
                layernorm_axis=self.config.motion_mlp.norm_axis,
                ablation_mode=self.config.ablation_mode
            )
            for i in range(self.config.motion_mlp.num_layers)])

        self.motion_fc_in = nn.Linear(self.config.motion.dim, self.config.motion.dim)
        self.motion_fc_out = nn.Linear(self.config.motion.dim, self.config.motion.dim)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.motion_fc_out.weight, gain=1e-8)
        nn.init.constant_(self.motion_fc_out.bias, 0)

    def forward(self, motion_input):
        motion_feats = self.motion_fc_in(motion_input)
        motion_feats = self.arr0(motion_feats)
        motion_feats = self.HypergraphBlocks(motion_feats)
        motion_feats = self.arr1(motion_feats)
        motion_feats = self.motion_fc_out(motion_feats)
        return motion_feats
