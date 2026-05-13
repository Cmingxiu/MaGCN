import os
import sys

from utils import CMU_motion_3d as CMU_Motion3D
from model import GCNMLP as model
from utils.cmu_opt import Options
from utils import util
from utils import log

from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import numpy as np
import time
import torch.optim as optim

import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

torch.backends.cudnn.enabled = False
import wandb
wandb.init(
    # set the wandb project where this run will be logged
    project="3090cmu"
)
def main(opt):
	lr_now = opt.lr_now
	start_epoch = 1
	# opt.is_eval = True
	print('>>> create models')

	net_pred = model.GCNMLP(opt=opt)
	net_pred.to(opt.cuda_idx)

	optimizer = optim.Adam(filter(lambda x: x.requires_grad, net_pred.parameters()), lr=opt.lr_now)
	print(">>> total params: {:.2f}M".format(sum(p.numel() for p in net_pred.parameters()) / 1000000.0))

	if opt.is_load or opt.is_eval:
		if opt.is_eval:
			model_path_len = './{}/ckpt_best.pth.tar'.format(opt.ckpt)
		else:
			model_path_len = './{}/ckpt_last.pth.tar'.format(opt.ckpt)
		print(">>> loading ckpt len from '{}'".format(model_path_len))
		ckpt = torch.load(model_path_len)
		start_epoch = ckpt['epoch'] + 1
		err_best = ckpt['err']
		lr_now = ckpt['lr']
		net_pred.load_state_dict(ckpt['state_dict'])
		# net.load_state_dict(ckpt)
		# optimizer.load_state_dict(ckpt['optimizer'])
		# lr_now = util.lr_decay_mine(optimizer, lr_now, 0.2)
		print(">>> ckpt len loaded (epoch: {} | err: {})".format(ckpt['epoch'], ckpt['err']))

	print('>>> loading datasets')

	if not opt.is_eval:
		# dataset = datasets.DatasetsSmooth(opt, split=0)
		# actions = ["walking", "eating", "smoking", "discussion", "directions",
		#            "greeting", "phoning", "posing", "purchases", "sitting",
		#            "sittingdown", "takingphoto", "waiting", "walkingdog",
		#            "walkingtogether"]
		dataset = CMU_Motion3D.CMU_Motion3D(opt, split=0)
		print('>>> Training dataset length: {:d}'.format(dataset.__len__()))
		data_loader = DataLoader(dataset, batch_size=opt.batch_size, shuffle=True, num_workers=2, pin_memory=True)
		valid_dataset = CMU_Motion3D.CMU_Motion3D(opt, split=1)
		print('>>> Validation dataset length: {:d}'.format(valid_dataset.__len__()))
		valid_loader = DataLoader(valid_dataset, batch_size=opt.test_batch_size, shuffle=True, num_workers=2,
		                          pin_memory=True)
	test_loader = {}
	acts = ["basketball", "basketball_signal", "directing_traffic", "jumping", "running", "soccer", "walking",
	        "washwindow"]
	for act in acts:
		test_dataset = CMU_Motion3D.CMU_Motion3D(opt=opt, split=1, actions=act)  # changed
		dim_used = test_dataset.dim_used
		test_loader[act] = DataLoader(test_dataset, batch_size=opt.test_batch_size, shuffle=False, num_workers=2,
		                              pin_memory=True)

	# test_dataset = CMU_Motion3D.CMU_Motion3D(opt, split=2)
	# print('>>> Testing dataset length: {:d}'.format(test_dataset.__len__()))
	# test_loader = DataLoader(test_dataset, batch_size=opt.test_batch_size, shuffle=False, num_workers=0,
	#                          pin_memory=True)

	if not opt.is_eval:
		dim_used = dataset.dim_used

	# evaluation
	if opt.is_eval:
		ret_test, out_seq, out_tru = run_model(net_pred, is_train=3, data_loader=test_loader, opt=opt, dim_used=dim_used)
		ret_log = np.array([])
		head = np.array([])
		for k in ret_test.keys():
			ret_log = np.append(ret_log, [ret_test[k]])
			head = np.append(head, [k])
		log.save_csv_log(opt, head, ret_log, is_create=True, file_name='test_basketball')
	# print('testing error: {:.3f}'.format(ret_test['m_p3d_h36']))
	# training
	if not opt.is_eval:

		if opt.is_load:
			model_path_len1 = './{}/ckpt_best.pth.tar'.format(opt.ckpt)
			ckpt1 = torch.load(model_path_len1)
			err_best = ckpt1['err']
		else:
			err_best = 10000

		for epo in range(start_epoch, opt.epoch + 1):
			is_best = False
			if epo % opt.lr_decay == 0:
			# lr_now = util.lr_decay_mine(optimizer, lr_now, 0.1 ** (1 / opt.epoch))
				lr_now = util.lr_decay_mine(optimizer, lr_now, opt.lr_gamma)
			print('>>> training epoch: {:d}'.format(epo))
			ret_train, out_seq, out_tru = run_model(net_pred, optimizer, is_train=0, data_loader=data_loader, epo=epo, opt=opt,
			                      dim_used=dim_used)
			print('train error: {:.3f}'.format(ret_train['m_p3d_h36']))

			ret_valid, out_seq, out_tru= run_model(net_pred, is_train=1, data_loader=valid_loader, opt=opt, epo=epo, dim_used=dim_used)
			print('validation error: {:.3f}'.format(ret_valid['m_p3d_h36']))

			wandb.log({"loss_all": ret_train['l_p3d'],  "loss_test": ret_valid['m_p3d_h36'],
					   "loss_train": ret_train['m_p3d_h36']})



			test_error = 0
			for act in acts:
				ret_test, out_seq, out_tru = run_model(net_pred, is_train=3, data_loader=test_loader[act], opt=opt, epo=epo,
				                     dim_used=dim_used)
				for j in range(1, opt.output_n + 1):
					test_error += ret_test["#{:d}ms".format(j * 40)]

			test_error = test_error / (25 * len(acts))
			print('testing error: {:.3f}'.format(test_error))

			ret_log = np.array([epo, lr_now])
			head = np.array(['epoch', 'lr'])
			for k in ret_train.keys():
				ret_log = np.append(ret_log, [ret_train[k]])
				head = np.append(head, [k])
			for k in ret_valid.keys():
				ret_log = np.append(ret_log, [ret_valid[k]])
				head = np.append(head, ['valid_' + k])
			for k in ret_test.keys():
				ret_log = np.append(ret_log, [ret_test[k]])
				head = np.append(head, ['test_' + k])
			log.save_csv_log(opt, head, ret_log, is_create=(epo == 1))
			#
			# if ret_valid['m_p3d_h36'] < err_best:
			#     err_best = ret_valid['m_p3d_h36']
			#     is_best = True

			if ret_valid['m_p3d_h36'] < err_best:
				err_best = ret_valid['m_p3d_h36']
				is_best = True

			log.save_ckpt({'epoch': epo,
			               'lr': lr_now,
			               'err': ret_valid['m_p3d_h36'],
			               'state_dict': net_pred.state_dict(),
			               'optimizer': optimizer.state_dict()},
			              is_best=is_best, opt=opt)


def eval(opt):
	lr_now = opt.lr_now
	start_epoch = 1
	print('>>> create models')
	net_pred = model.GCNMLP(opt=opt)
	net_pred.to(opt.cuda_idx)
	net_pred.eval()

	# load model
	model_path_len = './{}/ckpt_best.pth.tar'.format(opt.ckpt)
	print(">>> loading ckpt len from '{}'".format(model_path_len))
	ckpt = torch.load(model_path_len, map_location='cuda:0')
	# save weight
	# for i in ckpt['state_dict'].keys():
	#     if 'attn.proj.weight' in i:
	#         weight = ckpt['state_dict'][i].detach().cpu().numpy()
	#         ax = sns.heatmap(weight).get_figure()
	#         path = os.path.join(i + '.png')
	#         ax.savefig(path)
	# exit()
	net_pred.load_state_dict(ckpt['state_dict'])

	print(">>> ckpt len loaded (epoch: {} | err: {})".format(ckpt['epoch'], ckpt['err']))
	acts = ["basketball", "basketball_signal", "directing_traffic", "jumping", "running", "soccer", "walking",
	        "washwindow"]

	data_loader = {}

	for act in acts:
		dataset = CMU_Motion3D.CMU_Motion3D(opt=opt, split=1, actions=act)  # changed
		dim_used = dataset.dim_used
		data_loader[act] = DataLoader(dataset, batch_size=opt.test_batch_size, shuffle=False, num_workers=2,
		                              pin_memory=True)

	valid_dataset = CMU_Motion3D.CMU_Motion3D(opt, split=1)  # changed
	print('>>> Validation dataset length: {:d}'.format(valid_dataset.__len__()))
	valid_loader = DataLoader(valid_dataset, batch_size=opt.test_batch_size, shuffle=True, num_workers=2,
	                          pin_memory=True)

	ret_valid, out_seq, out_tru = run_model(net_pred, is_train=1, data_loader=valid_loader, opt=opt, dim_used=dim_used)
	print('validation error: {:.3f}'.format(ret_valid['m_p3d_h36']))
	# do test
	is_create = True
	avg_ret_log = []

	for act in acts:
		ret_test, out_seq, out_tru = run_model(net_pred, is_train=3, data_loader=data_loader[act], opt=opt, dim_used=dim_used)
		ret_log = np.array([act])
		head = np.array(['action'])

		for k in ret_test.keys():
			ret_log = np.append(ret_log, [ret_test[k]])
			head = np.append(head, ['test_' + k])

		avg_ret_log.append(ret_log[1:])
		log.save_csv_eval_log(opt, head, ret_log, is_create=is_create)
		log.save_npy_log(opt, opt.predict_npy, value=out_seq, is_create=is_create, file_name=act)  # 编写预测输出npy
		log.save_npy_log(opt, opt.truth_npy, value=out_tru, is_create=is_create, file_name=act)  # 编写实际输出npy
		is_create = False

	avg_ret_log = np.array(avg_ret_log, dtype=np.float64)
	avg_ret_log = np.mean(avg_ret_log, axis=0)

	write_ret_log = ret_log.copy()
	write_ret_log[0] = 'avg'
	write_ret_log[1:] = avg_ret_log
	log.save_csv_eval_log(opt, head, write_ret_log, is_create=False)


def run_model(net_pred, optimizer=None, is_train=0, data_loader=None, epo=1, opt=None, dim_used=None):
	if is_train == 0:
		net_pred.train()
	else:
		net_pred.eval()

	l_p3d = 0
	l_loss = 0
	l_loss1 = 0
	skeleton = 0
	if is_train <= 1:
		m_p3d_h36 = 0
	else:
		titles = (np.array(range(opt.output_n)) + 1) * 40
		m_p3d_h36 = np.zeros([opt.output_n])
	n = 0
	in_n = opt.input_n
	out_n = opt.output_n

	seq_in = opt.input_n
	# joints at same loc
	joint_to_ignore = np.array([16, 20, 29, 24, 27, 33, 36])
	index_to_ignore = np.concatenate((joint_to_ignore * 3, joint_to_ignore * 3 + 1, joint_to_ignore * 3 + 2))
	joint_equal = np.array([15, 15, 15, 23, 23, 32, 32])
	index_to_equal = np.concatenate((joint_equal * 3, joint_equal * 3 + 1, joint_equal * 3 + 2))

	connected_joints = np.array([[0, 1], [1, 2], [2, 3],
								 [4, 5], [5, 6], [6, 7],
								 [8, 9], [9, 10], [10, 11], [11, 12],
								 [9, 13], [13, 14], [14, 15], [15, 16], [16,17], [15,18],
								 [9, 19], [19, 20], [20, 21], [21, 22], [22, 23], [21,24]])

	itera = 1
	# idx = np.expand_dims(np.arange(seq_in + out_n), axis=1) + (
	#         out_n - seq_in + np.expand_dims(np.arange(itera), axis=0))
	st = time.time()
	for i, (p3d_h36) in tqdm(enumerate(data_loader), total=len(data_loader)):
		batch_size, seq_n, all_dim = p3d_h36.shape
		# when only one sample in this batch
		if batch_size == 1 and is_train == 0:
			continue
		n += batch_size
		bt = time.time()
		p3d_h36 = p3d_h36.float().to(opt.cuda_idx)


		input = p3d_h36[:, :in_n, dim_used].clone()

		p3d_sup_4 = p3d_h36.clone()[:, :, dim_used].reshape(
			[-1, in_n+out_n, len(dim_used) // 3, 3])

		if is_train == 0:
			mask = torch.bernoulli(torch.full_like(input, opt.mask))
		else:
			mask = torch.bernoulli(torch.full_like(input, opt.mask))
		imask = (1 - mask)

		p3d_out_all_4, _, mask_out = net_pred(input, mask)

		p3d_out_4 = p3d_h36.clone()[:, :in_n + out_n]
		p3d_out_4[:, :, dim_used] = p3d_out_all_4
		p3d_out_4[:, :, index_to_ignore] = p3d_out_4[:, :, index_to_equal]
		p3d_out_4 = p3d_out_4.reshape([-1, in_n + out_n, all_dim // 3, 3])
		out_seq = p3d_out_4.cpu().data.numpy()[:, in_n:in_n + out_n]

		p3d_h36 = p3d_h36.reshape([-1, in_n + out_n, all_dim // 3, 3])
		out_tru = p3d_h36[:, :]
		out_tru = out_tru.cpu().data.numpy()
		out_seq = np.concatenate([out_tru[:, :in_n, :, :], out_seq], axis=1)

		p3d_out_all_4 = p3d_out_all_4.reshape([batch_size, in_n+out_n, len(dim_used) // 3, 3])

		# 2d joint loss:
		grad_norm = 0
		if is_train == 0:
			mask_in = (input * imask).reshape(batch_size, in_n, -1, 3)
			mask_out = (mask_out * imask).reshape(batch_size, in_n, -1, 3)

			bone_vectors_pred = p3d_out_all_4[:, :, connected_joints[:, 1], :] - p3d_out_all_4[:, :,
																				 connected_joints[:, 0], :]
			bone_vectors_gt = p3d_sup_4[:, :, connected_joints[:, 1], :] - p3d_sup_4[:, :, connected_joints[:, 0], :]
			# bone_lengths_pred = torch.norm(bone_vectors_pred, dim=3)
			# bone_lengths_gt = torch.norm(bone_vectors_gt, dim=3)
			#
			# skeleton_loss = torch.mean(torch.abs(bone_lengths_pred - bone_lengths_gt))
			skeleton_loss = torch.mean(torch.norm(bone_vectors_pred - bone_vectors_gt, dim=3))

			loss = torch.mean(torch.norm(p3d_out_all_4 - p3d_sup_4, dim=3))
			loss1 = torch.mean(torch.norm(mask_in - mask_out, dim=3))

			loss_all = loss + loss1 + skeleton_loss

			optimizer.zero_grad()
			loss_all.backward()
			nn.utils.clip_grad_norm_(list(net_pred.parameters()), max_norm=opt.max_norm)
			optimizer.step()
			# update log values
			l_p3d += loss.cpu().data.numpy() * batch_size
			l_loss += loss.cpu().data.numpy() * batch_size
			l_loss1 += loss1.cpu().data.numpy() * batch_size
			skeleton += skeleton_loss.cpu().data.numpy() * batch_size

		if is_train <= 1:  # if is validation or train simply output the overall mean error
			mpjpe_p3d_h36 = torch.mean(torch.norm(p3d_h36[:, in_n:] - p3d_out_4[:, in_n:] , dim=3))
			m_p3d_h36 += mpjpe_p3d_h36.cpu().data.numpy() * batch_size
		else:
			mpjpe_p3d_h36 = torch.sum(torch.mean(torch.norm(p3d_h36[:, in_n:] - p3d_out_4[:, in_n:] , dim=3), dim=2), dim=0)
			m_p3d_h36 += mpjpe_p3d_h36.cpu().data.numpy()


	ret = {}
	if is_train == 0:
		ret["l_p3d"] = l_p3d / n
		l_loss /= n
		l_loss1 /= n
		skeleton /= n
		wandb.log({"loss": l_loss, "loss_1": l_loss1, "skeleton_loss": skeleton})

	if is_train <= 1:
		ret["m_p3d_h36"] = m_p3d_h36 / n
	else:
		m_p3d_h36 = m_p3d_h36 / n
		for j in range(out_n):
			ret["#{:d}ms".format(titles[j])] = m_p3d_h36[j]
	return ret, out_seq, out_tru


if __name__ == '__main__':

	option = Options().parse()

	# option.is_eval = True
	# option.is_load = True

	if not option.is_eval:
		main(option)
	else:
		eval(option)
