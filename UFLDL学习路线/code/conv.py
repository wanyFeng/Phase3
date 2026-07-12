"""教学版 NCHW 二维卷积和最大池化，仅实现前向传播。"""

from __future__ import annotations

import numpy as np


def conv2d(x: np.ndarray, kernels: np.ndarray, bias=None, stride=1, padding=0) -> np.ndarray:
    """x:(N,C,H,W)，kernels:(K,C,KH,KW)，返回 (N,K,OH,OW)。"""
    if x.ndim != 4 or kernels.ndim != 4 or x.shape[1] != kernels.shape[1]:
        raise ValueError("输入应为 NCHW，卷积核应为 KCHW，且通道数相同")
    n, _, height, width = x.shape
    out_channels, _, kh, kw = kernels.shape
    oh = (height + 2*padding - kh) // stride + 1
    ow = (width + 2*padding - kw) // stride + 1
    if oh <= 0 or ow <= 0:
        raise ValueError("卷积核大于补边后的输入")
    padded = np.pad(x, ((0,0),(0,0),(padding,padding),(padding,padding)))
    output = np.empty((n, out_channels, oh, ow), dtype=float)
    bias = np.zeros(out_channels) if bias is None else np.asarray(bias)
    for i in range(oh):
        for j in range(ow):
            patch = padded[:, :, i*stride:i*stride+kh, j*stride:j*stride+kw]
            output[:, :, i, j] = np.einsum("nchw,kchw->nk", patch, kernels) + bias
    return output


def max_pool2d(x: np.ndarray, pool_size=2, stride=None) -> np.ndarray:
    stride = pool_size if stride is None else stride
    n, channels, height, width = x.shape
    oh = (height-pool_size)//stride + 1
    ow = (width-pool_size)//stride + 1
    output = np.empty((n, channels, oh, ow), dtype=x.dtype)
    for i in range(oh):
        for j in range(ow):
            patch = x[:, :, i*stride:i*stride+pool_size, j*stride:j*stride+pool_size]
            output[:, :, i, j] = patch.max(axis=(2,3))
    return output

