# UFLDL 配套代码

这些实现强调公式与代码的对应关系，不追求替代成熟框架。

## 运行

在本目录执行：

```powershell
python run_all_demos.py
python -m unittest discover -s tests -v
```

本机的 PyTorch 安装在名为 `pytorch` 的 Conda 环境中。先运行无需下载数据的
冒烟测试，确认模型、反向传播和 DataLoader 都正常：

```powershell
conda run -n pytorch python pytorch_cnn.py --smoke-test --epochs 1
```

再训练真实数据集（首次运行会自动下载）：

```powershell
conda run -n pytorch python pytorch_cnn.py --dataset mnist --epochs 3
conda run -n pytorch python pytorch_cnn.py --dataset cifar10 --epochs 10
```

当前环境安装的是 CPU 版 PyTorch；脚本默认自动选择设备，也可用
`--device cpu` 或 `--device cuda` 明确指定。`--seed` 控制随机种子，Windows 下
默认 `--num-workers 0` 最稳妥。

## 文件对应关系

| 文件 | 内容 |
|---|---|
| `linear_models.py` | 线性回归、逻辑回归、Softmax 回归 |
| `two_layer_net.py` | 两层网络、反向传播、梯度检查 |
| `conv.py` | 教学版二维卷积与最大池化 |
| `pca_whitening.py` | PCA、PCA whitening、ZCA whitening |
| `autoencoder.py` | 稀疏自编码器及 KL 稀疏约束 |
| `pytorch_cnn.py` | MNIST/CIFAR-10 CNN 训练入口 |
| `run_all_demos.py` | 只依赖 NumPy 的快速演示 |
