# Phase 3：神经网络与视觉深度学习

本仓库用于整理神经网络与视觉深度学习阶段的学习笔记、课程资料、经典教材代码、算法实践和论文阅读路线。

学习主线如下：

```text
损失函数与梯度下降
  → 多层感知机与反向传播
  → 正则化、初始化与训练优化
  → 卷积神经网络
  → 经典无监督表征学习
  → 视觉深度学习论文阅读与复现
```

## 内容导航

| 目录或文件 | 内容 | 建议用途 |
| --- | --- | --- |
| [`neural-networks学习笔记/`](neural-networks学习笔记/README.md) | 《Neural Networks and Deep Learning》中文学习笔记 | 系统理解反向传播、优化、梯度消失和 CNN |
| [`neural-networks-and-deep-learning/`](neural-networks-and-deep-learning/README.md) | Michael Nielsen 教材配套源码与 MNIST 数据 | 对照教材阅读经典网络实现 |
| [`UFLDL学习路线/`](UFLDL学习路线/README.md) | Stanford UFLDL 六周学习路线及 NumPy/PyTorch 实践 | 独立编码、实验和阶段验收 |
| [`paper_study.md`](paper_study.md) | 视觉深度学习经典论文学习路线 | 从 VGG、ResNet 等工作进入论文阅读与复现 |
| [`深度学习原理与设计.txt`](深度学习原理与设计.txt) | 深度学习课程内容提纲 | 快速浏览知识框架 |

## 推荐学习顺序

### 1. 建立神经网络基础

先阅读 [`neural-networks学习笔记/`](neural-networks学习笔记/README.md)，重点掌握：

- 神经元、层、权重与偏置的含义；
- 前向传播、损失函数与梯度下降；
- 反向传播的链式法则与矩阵形式；
- 交叉熵、正则化、权重初始化和学习率；
- 梯度消失、梯度爆炸及深层网络训练困难；
- 卷积、池化、感受野和 CNN 的基本结构。

### 2. 用代码验证原理

按照 [`UFLDL学习路线/`](UFLDL学习路线/README.md) 完成阶段实践：

1. NumPy 实现线性回归和逻辑回归；
2. 实现 Softmax、交叉熵和向量化训练；
3. 实现两层神经网络、反向传播和梯度检查；
4. 实现二维卷积，并使用 PyTorch 训练小型 CNN；
5. 完成 PCA、白化和自编码器实验；
6. 形成训练、评估、可视化和错例分析闭环。

### 3. 阅读教材源码

[`neural-networks-and-deep-learning/`](neural-networks-and-deep-learning/README.md) 保存教材配套代码、MNIST 数据和绘图脚本，可用于对照网络实现及实验结果。

> [!WARNING]
> 该教材仓库的原始代码主要面向 Python 2.6/2.7，并依赖旧版 Theano、NumPy、SciPy 和 scikit-learn。不要直接在当前 Python 3 环境中安装其中的 `requirements.txt`。建议将其作为教材参考，或在隔离环境中运行兼容版本。

### 4. 进入论文学习

具备反向传播和 CNN 基础后，按照 [`paper_study.md`](paper_study.md) 阅读经典论文。建议每篇论文至少留下：

- 问题定义与研究背景；
- 核心结构图和关键公式；
- 创新点与主要贡献；
- 实验设置、指标和消融结论；
- 最小可运行复现或关键模块代码；
- 局限性及可继续研究的问题。

## Python 3 实践环境

建议为 UFLDL 与个人实验单独创建虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy matplotlib pytest
```

需要运行 PyTorch CNN 时，请根据操作系统和硬件环境安装对应版本的 PyTorch。

## 学习方法

每个主题建议按照“理解—推导—实现—验证—总结”推进：

1. 明确模型的输入、输出和优化目标；
2. 手推前向公式及参数梯度；
3. 标注每个张量的形状；
4. 用小规模数据完成独立实现；
5. 使用数值梯度或单元测试验证结果；
6. 记录超参数、训练曲线、失败案例和改进方向。

不要把“读完资料”作为完成标准。能够独立解释公式、写出核心代码并分析实验现象，才算真正掌握。

## 资料说明

- 仓库中的教材源码及相关资源遵循其原项目许可证。
- 学习笔记和路线用于个人学习整理，请在引用论文、教材内容或图像时保留原始出处。
- Python 缓存、虚拟环境和测试缓存不应提交到版本库。
