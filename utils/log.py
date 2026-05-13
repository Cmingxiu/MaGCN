#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import absolute_import

import json
import os
import torch
import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt

N = 100
dct_m = np.zeros((N, N))
for k in range(N):
    for i in range(N):
        w = np.sqrt(2 / N)
        if k == 0:
            w = np.sqrt(1 / N)
        dct_m[k, i] = w * np.cos(np.pi * (2 * i + 1) * k / (2 * N))
idct_m = dct_m.T
dct_m = torch.tensor(dct_m).float().cuda().unsqueeze(0)
idct_m = torch.tensor(idct_m).float().cuda().unsqueeze(0)

def save_DCT(act, batch, joint, x, x1, pre,name):

    data_numpy = x.cpu()
    data_numpy1 = x1.cpu()
    pre = pre.cpu()

    fig, aix = plt.subplots(3, 1)

    for i in range(3):
        aix[i].plot(data_numpy[batch, :, joint * 3 + i].detach().numpy(), 'b-', label='input')
        aix[i].plot(data_numpy1[batch, :, joint * 3 + i].detach().numpy(), 'r-', label='output')
        aix[i].plot(pre[batch, :, joint * 3 + i].detach().numpy(), 'g-', label='prediction')
        aix[i].legend()

    fig.suptitle(f'{act} action {batch} batch {joint} joint {name}')

    path = os.path.join('DCT_act', act)  # 对预测或实际输出创建一个路径
    if not os.path.exists(path):
        os.makedirs(path)
    file_path = os.path.join(path, f'{act} action  {batch} batch {joint} joint {name}.png')
    plt.savefig(file_path)
    plt.close(fig)


def save_DCT_picture(opt, tru, pre, file_name='walking'):
    b, n, f = tru.shape
    num = opt.input_n + opt.output_n
    input = tru[:, :opt.input_n, :].clone()
    last = input[:, -1:, :].repeat(1, opt.output_n, 1)
    input = torch.cat((input, last), dim=1)
    # import pdb
    # pdb.set_trace()

    output = tru.clone()

    input_dct = torch.matmul(dct_m[:, :, :num], input.cuda())
    output_dct = torch.matmul(dct_m[:, :, :num], output.cuda())
    pre_dct = torch.matmul(dct_m[:, :, :num], pre.cuda())

    random_batch = random.randint(0, b - 1)
    random_joint = random.randint(0, 21)
    save_DCT(file_name, 1, 15, input_dct, output_dct, pre_dct,  'DCT')
    save_DCT(file_name, 1, 15, input, output, pre, 'time')



def save_npy_log(opt, path, value, is_create=False, file_name='walking'):

    path_npy = os.path.join(opt.point_npy, path)  # 对预测或实际输出创建一个路径
    if not os.path.exists(path_npy):
        os.makedirs(path_npy)

    if len(value.shape) < 2:
        value = np.expand_dims(value, axis=0)
    file_path = path_npy + '/{}.npy'.format(file_name)
    # print(file_path)
    np.save(file_path, value.cpu().detach().numpy() if hasattr(value, "cpu") else value)


def save_csv_log(opt, head, value, is_create=False, file_name='test'):
    if len(value.shape) < 2:
        value = np.expand_dims(value, axis=0)
    df = pd.DataFrame(value)
    file_path = opt.ckpt + '/{}.csv'.format(file_name)
    print(file_path)
    if not os.path.exists(file_path) or is_create:
        df.to_csv(file_path, header=head, index=False)
    else:
        with open(file_path, 'a') as f:
            df.to_csv(f, header=False, index=False)

def save_csv_eval_log(opt, head, value, is_create=False, file_name='test'):
    if len(value.shape) < 2:
        value = np.expand_dims(value, axis=0)
    df = pd.DataFrame(value)
    test_sample_num = opt.test_sample_num
    if test_sample_num == -1:
        test_sample_num = 'all'
    file_path = opt.ckpt + '/{}_{}_eval.csv'.format(file_name, test_sample_num)
    print(file_path)
    if not os.path.exists(file_path) or is_create:
        df.to_csv(file_path, header=head, index=False)
    else:
        with open(file_path, 'a') as f:
            df.to_csv(f, header=False, index=False)

def save_ckpt(state, is_best=True, file_name=['ckpt_best.pth.tar', 'ckpt_last.pth.tar'], opt=None):
    file_path = os.path.join(opt.ckpt, file_name[1])
    # if not os.path.exists(file_path):
    #     os.makedirs(file_path)
    torch.save(state, file_path)
    if is_best:
        file_path = os.path.join(opt.ckpt, file_name[0])
        torch.save(state, file_path)


def save_options(opt):
    with open(opt.ckpt + '/option.json', 'w') as f:
        f.write(json.dumps(vars(opt), sort_keys=False, indent=4))
