import torch
import os
import datetime
import time
import argparse
import numpy as np

parser = argparse.ArgumentParser(description='PyTorch Training')
# m,n,k is math level mnk
parser.add_argument('--m', default=1024, type=int, help='year(4)-month(2)-date(2)')
parser.add_argument('--n', default=2048, type=int, help='year(4)-month(2)-date(2)')
parser.add_argument('--k', default=4096, type=int, help='year(4)-month(2)-date(2)')

parser.add_argument('--ta', default=0, type=int, help='year(4)-month(2)-date(2)')
parser.add_argument('--tb', default=0, type=int, help='year(4)-month(2)-date(2)')




parser.add_argument('--abc_dtype', default='fp16', type=str, help='price 1')

# debug only
parser.add_argument('--ab_min', default=-5, type=int, help='year(4)-month(2)-date(2)')
parser.add_argument('--ab_max', default=5, type=int, help='year(4)-month(2)-date(2)')
parser.add_argument('--validate_high_accumulator', default=1, type=int, help='year(4)-month(2)-date(2)')

args = parser.parse_args()
dtype_str2dtype = {'fp16': torch.float16, 'fp32':  torch.float32}

a_mat = torch.rand(size=(args.m, args.k)).to(dtype_str2dtype[args.abc_dtype]).permute([1, 0] if args.ta > 0 else [0, 1]).cuda() * (args.ab_max - args.ab_min) + args.ab_min
b_mat = torch.rand(size=(args.k, args.n)).to(dtype_str2dtype[args.abc_dtype]).permute([1, 0] if args.tb > 0 else [0, 1]).cuda() * (args.ab_max - args.ab_min) + args.ab_min

save_dir = f'm_{args.m}_n_{args.n}_k_{args.k}_ta_{args.ta}_tb_{args.tb}_dtype_{args.abc_dtype}'
os.makedirs(save_dir, exist_ok=True)

a_save_name = f'{save_dir}/a_mat_m_{args.m}_k_{args.k}_ta_{args.ta}_dtype_{args.abc_dtype}.npy'
b_save_name = f'{save_dir}/b_mat_k_{args.k}_n_{args.n}_tb_{args.tb}_dtype_{args.abc_dtype}.npy'
c_save_name = f'{save_dir}/c_mat_m_{args.m}_n_{args.n}_ta_{args.ta}_tb_{args.tb}_dtype_{args.abc_dtype}.npy'
print(f'a_mat shape:{a_mat.shape}, dtype:{a_mat.dtype}, a_mat min:{a_mat.min()}, max:{a_mat.max()}, a_save_name: {a_save_name}')
print(f'b_mat shape:{b_mat.shape}, dtype:{b_mat.dtype}, b_mat min:{b_mat.min()}, max:{b_mat.max()}, b_save_name: {b_save_name}')

if args.validate_high_accumulator:
    half_k_len = int(args.k / 2)
    elem = 65560.0 / half_k_len
    if args.ta:
        a_mat[0:half_k_len, 0] = elem
        a_mat[half_k_len:, 0] = -elem
    else:
        a_mat[0, 0:half_k_len] = elem
        a_mat[0, half_k_len:] = -elem

    if args.tb:
        b_mat[0, :] = 1
    else:
        b_mat[:, 0] = 1

gemm_arg_a = a_mat.permute([1, 0] if args.ta > 0 else [0, 1])
gemm_arg_b = b_mat.permute([1, 0] if args.tb > 0 else [0, 1])
c_mat = torch.matmul(gemm_arg_a, gemm_arg_b)
print(f'c_mat shape:{c_mat.shape}, dtype:{c_mat.dtype}, c_mat min:{c_mat.min()}, max:{c_mat.max()}, c_save_name: {c_save_name}')


a_mat.cpu().numpy().tofile(a_save_name)
b_mat.cpu().numpy().tofile(b_save_name)
c_mat.cpu().numpy().tofile(c_save_name)

