#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import absolute_import
from __future__ import print_function

import numpy as np
from torch.nn.parameter import Parameter
import math

import torch
from torch import nn
# from model.RMSNorm import RMSNorm

class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features, bias=True, node_n=48, input_n=10):
        super().__init__()
        self.num_heads = 4  # 原self.k重命名避免冲突
        self.feature_dim = in_features // self.num_heads

        # 参数初始化
        self.att = nn.Parameter(torch.FloatTensor(0.01 + 0.99 * np.eye(node_n)[np.newaxis]))
        self.weight = nn.Parameter(torch.Tensor(in_features, in_features))
        self.alpha = nn.Parameter(torch.ones([]))

        # 注意力模块
        self.qkv = nn.ModuleList([nn.Linear(input_n, in_features) for _ in range(3)])

        self.conv = nn.Conv1d(in_features, in_features, 3, padding=1)
        self.conv1 = nn.Conv1d(in_features, in_features, 3, dilation=5, padding=5)

        self.scale = self.feature_dim ** -0.5
        self.mask_decoder = nn.Sequential(nn.Linear(in_features, input_n))
        self.linear = nn.Linear(in_features, out_features, bias)
        self.bias = nn.Parameter(torch.Tensor(out_features))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_normal_(self.weight)
        if self.bias is not None:
            self.bias.data.zero_()

    def forward(self, x, mask, y0=None, l=None, res=None):
        B, N, _ = x.shape

        # 注意力计算
        q, k, v = [proj(mask) for proj in self.qkv]
        att = (q @ k.transpose(-2, -1)) * self.scale
        att = att.softmax(dim=-1)

        # Mask处理
        y_mask = (att @ v)
        y_mask = self.mask_decoder(y_mask)

        att =  self.alpha * att  + self.att
        # if l <6:
        #     print("__________________________________")
        #     print(l)
        #     print(self.alpha)
        #
        # else:
        #     print(l)
        #     print(self.alpha)
        #     prin(123+"a")
        y = att @ x
        # 多分支卷积
        y = self.conv1(self.conv(y.permute(0, 2, 1))).permute(0, 2, 1)

        # 残差处理
        # if res is not None:
        #     theta = math.log(1.5 / (l + 1e-6) + 1)
        #     y = theta * self.linear(y) + (1 - theta) * ((1 - 0.2) * y + 0.2 * y0)
        # else:
        #     y = self.linear(y)
        y = self.linear(y)

        return y  , y_mask


class norm_Block(nn.Module):
    def __init__(self, in_features, p_dropout, bias=True, node_n=48,input_n=10):
        """
        Define a residual block of GCN
        """
        super(norm_Block, self).__init__()
        self.gc1 = GraphConvolution(in_features, in_features, node_n=node_n, bias=bias,input_n=input_n)
        self.bn1 = nn.BatchNorm1d(node_n * in_features)
        # self.bn1 = RMSNorm(node_n * in_features)

        self.do = nn.Dropout(p_dropout)
        self.act_f = nn.LeakyReLU(negative_slope=0.01)

        self.ffn = nn.Sequential(
            nn.LayerNorm(input_n),
            nn.Linear(input_n, in_features),
            nn.LeakyReLU(0.01),
            nn.Dropout(p=0.1),
            nn.Linear(in_features, input_n)
        )


    def forward(self, x, mask, y0, l , res=None):

        y, y_mask = self.gc1(x, mask, y0, l, res=res)
        b, n, f = y.shape
        y = self.bn1(y.view(b, -1)).view(b, n, f)
        y = self.act_f(y)
        y = self.do(y) + x

        y_mask = self.ffn(y_mask) + mask
        return y, y_mask

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'

class GCN(nn.Module):
    def __init__(self, input_feature, hidden_feature, p_dropout, input_n=10, node_n=48):
        """

        :param input_feature: num of input feature
        :param hidden_feature: num of hidden feature
        :param p_dropout: drop out prob.
        :param num_stage: number of residual blocks
        :param node_n: number of nodes in graph
        """
        super(GCN, self).__init__()
        self.input_feature=input_feature
        self.hidden_feature = hidden_feature
        self.gc1 = GraphConvolution(input_feature, hidden_feature, node_n=node_n, input_n=input_n)
        self.bn1 = nn.BatchNorm1d(node_n * hidden_feature)
        self.ln = nn.LayerNorm(input_n)

        self.ffn1 = nn.Sequential(
            nn.LayerNorm(input_n),
            nn.Linear(input_n, input_feature),
            nn.LeakyReLU(0.01),
            nn.Dropout(p=0.1),
            nn.Linear(input_feature, input_n)
        )

        self.gc2 = norm_Block(in_features=hidden_feature, p_dropout=p_dropout, node_n=node_n, input_n=input_n)
        self.gc3 = norm_Block(in_features=hidden_feature, p_dropout=p_dropout, node_n=node_n, input_n=input_n)
        self.gc4 = norm_Block(in_features=hidden_feature, p_dropout=p_dropout, node_n=node_n, input_n=input_n)
        self.gc5 = norm_Block(in_features=hidden_feature, p_dropout=p_dropout, node_n=node_n, input_n=input_n)
        self.gc6 = norm_Block(in_features=hidden_feature, p_dropout=p_dropout, node_n=node_n, input_n=input_n)
        self.gc7 = norm_Block(in_features=hidden_feature, p_dropout=p_dropout, node_n=node_n, input_n=input_n)
        # self.GCN = nn.ModuleList([norm_Block(in_features=hidden_feature, p_dropout=p_dropout, node_n=node_n, input_n=input_n)
        #                           for _ in range(6)])

        self.gc13 = GraphConvolution(hidden_feature, input_feature, node_n=node_n,input_n=input_n)
        self.bn13 = nn.BatchNorm1d(node_n * input_feature)

        self.do = nn.Dropout(p_dropout)
        self.act_f = nn.LeakyReLU(negative_slope=0.01)


    def forward(self, x, mask):

        y1, y_mask = self.gc1(x, mask, x, 0, res=None)
        b, n, f = y1.shape
        y1 = self.bn1(y1.view(b, -1)).view(b, n, f)
        y1 = self.act_f(y1)
        y0 = y1.clone()
        y1 = self.do(y1)

        y2, y_mask2 = self.gc2(y1, y_mask, y0, 1, res=True)
        y3, y_mask3 = self.gc3(y2, y_mask2, y0, 2, res=True)
        y4, y_mask4 = self.gc4(y3, y_mask3, y0, 3, res=True)
        y5, y_mask5 = self.gc5(y4, y_mask4, y0, 4, res=True)
        y6, y_mask6 = self.gc6(y5, y_mask5, y0, 5, res=True)
        y7, y_mask7 = self.gc7(y6, y_mask6, y0, 6, res=True)

        y, y_mask = self.gc13(y7, y_mask7, y0, 0, res=None)

        return  y + x, y_mask + mask



