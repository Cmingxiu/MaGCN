import pdb

import torch.nn as nn
import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter
import math
import numpy as np
from model import SRGCN as GCN


class PositionEmbedding(nn.Module):
    def __init__(self, num_joint=128, feature=128):
        super(PositionEmbedding, self).__init__()
        self.num_joint= num_joint
        self.feature = feature
        self.pos_embed = self._build_sinusoidal_encoding()

    def _build_sinusoidal_encoding(self):
        pe = torch.zeros(self.num_joint, self.feature)
        position = torch.arange(0, self.num_joint, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.num_joint, 2).float() * (-math.log(10000.0) / self.feature))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)

    def forward(self, x):
        B, N, C = x.shape
        return x + self.pos_embed[:,:N].to(x.device)


class GCNMLP(nn.Module):

    def __init__(self, opt):

        super().__init__()
        self.drop_out = opt.drop_out

        self.input_n = opt.input_n
        self.output_n = opt.output_n

        self.num_gcn = opt.num_gcn
        self.node_n = opt.node_n
        self.num = opt.input_n + opt.output_n

        self.input_feature = opt.input_feature
        self.hidden_GCN = opt.hidden_gcn

        self.embedding0 = nn.Linear(self.num, self.input_feature)
        self.embedding1 = nn.Linear(self.input_n, self.input_feature)


        self.GCN = GCN.GCN(input_feature=self.input_feature, hidden_feature=self.hidden_GCN,
                            p_dropout=self.drop_out, input_n=self.input_feature, node_n=self.node_n)

        self.em =   PositionEmbedding(feature=self.input_feature)


        self.linear0 = nn.Linear(2 * self.num, self.num)

        self.final = nn.Linear(self.input_feature, self.num)
        self.final1 = nn.Linear(self.input_feature, self.input_n)


        self.ln = nn.LayerNorm(self.input_feature)
        self.bn = nn.BatchNorm1d(self.node_n * self.input_feature)


    def forward(self, x, mask):


        pad_idx = np.repeat([self.input_n - 1], self.output_n)
        i_idx = np.append(np.arange(0, self.input_n), pad_idx)
        x1 = x[:, i_idx, :]

        y = x1.clone()
        y = self.embedding0(y.permute(0, 2, 1))
        y = self.em(y)
        b, n, f = y.shape
        y = self.bn(y.reshape(b, -1)).reshape(b, n, f)

        mask_in = mask * x
        mean = torch.sum(mask_in, dim=1) / (torch.sum(mask, dim=1) + 1e-9)
        mask_in = mask_in + mean.unsqueeze(1) * (1 - mask)
        mask_in1 = self.ln(self.em(self.embedding1(mask_in.permute(0, 2, 1))))

        y, y_mask = self.GCN(y, mask_in1)

        y = self.final(y).permute(0, 2, 1) + x1
        y_mask = self.final1(y_mask).permute(0, 2, 1) + mask_in


        return y, mask_in, y_mask