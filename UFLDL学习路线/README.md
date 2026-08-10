# UFLDL 去重学习路线

这份路线只保留 UFLDL 相对《Neural Networks and Deep Learning》还值得继续学的内容。

如果你已经读过 neuralnetworks 里关于感知机、sigmoid 神经元、前向传播、反向传播、SGD、mini-batch、MNIST 和过拟合的章节，UFLDL 不需要从头顺读。它更适合作为“补技术细节 + 做视觉和无监督实践”的材料。

## 1. 可以跳过或快速复习的内容

这些内容和 neuralnetworks 重合较多，不建议再投入太多时间：

- 神经网络的基本结构：输入层、隐藏层、输出层。
- sigmoid / ReLU 等激活函数的直观理解。
- 前向传播、损失函数、反向传播的基本链式法则。
- SGD、mini-batch、learning rate 的基本训练流程。
- MNIST 手写数字分类的入门实验。
- 过拟合、正则化、训练集与测试集的基本概念。

处理方式：

- 不重新做长篇笔记。
- 只在需要写代码时回来看公式。
- 对照已有的 `network.py`，确认每个梯度量的 shape 和数学含义即可。

## 2. 还要继续学的重点

### 2.1 向量化和矩阵形式的反向传播

neuralnetworks 更适合建立直觉，UFLDL 更适合补“批量矩阵计算”的表达方式。你后面学 PyTorch、CNN、Transformer，真正天天碰到的是这种写法。

要掌握：

- batch 维度如何进入前向传播。
- `X @ W + b` 和逐样本公式的对应关系。
- softmax + cross entropy 为什么能得到简洁梯度 `p - y`。
- 每个中间变量和梯度的 shape。
- 梯度检查如何定位反向传播错误。

实践任务：

- [ ] 在 `code/two_layer_net.py` 里逐行标注 `W1`、`b1`、`W2`、`b2`、`z1`、`a1`、`logits` 的 shape。
- [ ] 手推一次两层网络的反向传播，并写到 `notes/backprop_shapes.md`。
- [ ] 运行梯度检查，记录最大相对误差。
- [ ] 故意把某一处梯度写错，观察梯度检查如何报错，再改回来。

验收标准：

- 看到一段反向传播代码时，能说出它在算哪个偏导。
- 能解释为什么 softmax 计算前要减去最大 logit。

### 2.2 Softmax 回归和多分类交叉熵

neuralnetworks 重点是二分类和 MNIST 神经网络直觉；UFLDL 的 softmax 回归适合补上“多分类线性分类器”的基础。

要掌握：

- softmax 是 logistic regression 的多分类版本。
- logits、概率、one-hot 标签之间的关系。
- cross entropy 的数值稳定实现。
- 线性分类器的能力边界：它能做什么，不能做什么。

实践任务：

- [ ] 用 `code/linear_models.py` 训练 Softmax 回归。
- [ ] 构造一个线性可分三分类数据集，确认 Softmax 可以学会。
- [ ] 构造一个非线性数据集，观察 Softmax 失败。
- [ ] 对比 Softmax 回归和两层 MLP 的分类边界。

验收标准：

- 能说明“Softmax 回归不是深度网络，但它是深度分类器输出层的基础”。

### 2.3 卷积、池化和 CNN

这是 UFLDL 相比 neuralnetworks 最值得继续学的部分之一。neuralnetworks 的主线偏全连接网络，UFLDL 会把你带到图像模型的核心：局部连接、权重共享、感受野。

要掌握：

- 2D convolution / cross-correlation 的计算过程。
- kernel、stride、padding 对输出尺寸的影响。
- 多输入通道、多输出通道如何组合。
- max pooling 的作用。
- CNN 为什么比 MLP 更适合图像。
- 参数量如何从“全连接巨大矩阵”变成“共享卷积核”。

实践任务：

- [ ] 在 `code/conv.py` 里给一个小矩阵手算一次卷积结果。
- [ ] 修改 stride 和 padding，记录输出尺寸变化。
- [ ] 用 NumPy 验证你手算的结果。
- [ ] 用 `code/pytorch_cnn.py` 训练一个小 CNN。
- [ ] 对比 MLP 和 CNN 在同一数据集上的参数量、准确率和训练速度。

建议实验记录表：

| 实验 | 模型 | 参数量 | 训练准确率 | 验证准确率 | 结论 |
|---|---|---:|---:|---:|---|
| 1 | MLP |  |  |  |  |
| 2 | CNN |  |  |  |  |
| 3 | CNN + weight decay |  |  |  |  |
| 4 | CNN + 数据增强 |  |  |  |  |

验收标准：

- 能用自己的话解释“局部连接”和“权重共享”分别解决了什么问题。
- 能根据输入尺寸、kernel、stride、padding 算出输出尺寸。

### 2.4 PCA 和白化

这部分是经典无监督学习。现在不一定是深度学习主流训练方法，但它能帮你理解“表示学习”“降维”“去相关”“数据预处理”这些基础概念。

要掌握：

- 数据中心化。
- 协方差矩阵。
- 特征值、特征向量和主成分。
- PCA 降维为什么会保留最大方差方向。
- PCA whitening 和 ZCA whitening 的区别。

实践任务：

- [ ] 用 `code/pca_whitening.py` 在二维数据上做 PCA，画出主成分方向。
- [ ] 在 MNIST 或小图像数据上做 PCA 降维。
- [ ] 比较保留不同主成分数量时的重建效果。
- [ ] 分别做 PCA whitening 和 ZCA whitening，观察图像外观差异。

验收标准：

- 能解释 PCA 是在找“数据变化最大的方向”。
- 能解释白化为什么会让不同方向的方差接近一致。

### 2.5 稀疏自编码器

这部分是 UFLDL 的历史核心。现在它不再是主流视觉模型的中心，但它是理解“无监督特征学习”和“自监督学习前史”的好入口。

要掌握：

- encoder、decoder、latent representation。
- reconstruction loss。
- 稀疏约束想让隐藏单元学到什么。
- KL divergence 在稀疏约束中的作用。
- 自编码器和 PCA 的联系与区别。

实践任务：

- [ ] 运行 `code/autoencoder.py` 中的稀疏自编码器实验。
- [ ] 比较普通自编码器和稀疏自编码器的隐藏层平均激活。
- [ ] 改变 sparsity target，观察重建误差和隐藏激活变化。
- [ ] 用同一批数据比较 PCA 重建和 autoencoder 重建。

验收标准：

- 能解释自编码器为什么不是简单“复制输入”。
- 能说清楚稀疏约束怎样迫使模型学习更有选择性的特征。

## 3. 最小实践路线

如果你不想把 UFLDL 拖成一个巨大的坑，就按这个顺序做：

1. Softmax 回归：理解多分类输出层。
2. 两层网络梯度检查：把反向传播彻底验明正身。
3. NumPy 卷积和池化：理解 CNN 的计算本体。
4. PyTorch CNN：进入真实深度学习训练流程。
5. PCA / whitening：补无监督预处理和表示学习基础。
6. 稀疏自编码器：理解自监督学习的历史来源。
7. CIFAR-10 小项目：把训练、验证、调参、错误分析串起来。

## 4. 现在文件夹里的代码任务

当前配套代码在 `code/` 目录下。建议按下面顺序使用：

| 文件 | 用途 | 你要完成的事 |
|---|---|---|
| `linear_models.py` | 线性回归、logistic regression、Softmax 回归 | 跑通并改学习率、正则化 |
| `two_layer_net.py` | 两层 MLP 和梯度检查 | 标注 shape，手推反向传播 |
| `conv.py` | NumPy 卷积和池化 | 手算小例子，再用代码验证 |
| `pca_whitening.py` | PCA、PCA whitening、ZCA whitening | 比较降维和重建效果 |
| `autoencoder.py` | 稀疏自编码器 | 改 sparsity target 并记录现象 |
| `pytorch_cnn.py` | PyTorch CNN 训练入口 | 在 MNIST 或 CIFAR-10 上训练 |
| `run_all_demos.py` | 快速跑通所有 NumPy demo | 确认环境和核心代码没坏 |

## 5. 实践产出要求

每学完一个模块，不要只写“看完了”。至少留下一个可检查的产出：

- 一份推导笔记。
- 一段能运行的代码。
- 一张 loss / accuracy 曲线。
- 一个实验对比表。
- 一段错误样本分析。
- 一个“我原来以为 A，实验后发现 B”的总结。

推荐新建这些笔记文件：

- `notes/backprop_shapes.md`
- `notes/softmax_experiments.md`
- `notes/cnn_output_size.md`
- `notes/pca_whitening.md`
- `notes/autoencoder_observations.md`
- `notes/cifar10_report.md`

## 6. CIFAR-10 综合项目

这是 UFLDL 阶段最值得留下来的最终作业。

最低要求：

- [ ] 建立一个 MLP baseline。
- [ ] 建立一个简单 CNN。
- [ ] 正确划分训练集和验证集。
- [ ] 做输入归一化。
- [ ] 记录训练 loss 和验证 accuracy。
- [ ] 比较有无 weight decay。
- [ ] 比较有无数据增强。
- [ ] 展示至少 10 个错误分类样本。
- [ ] 总结 CNN 相对 MLP 的优势和失败案例。

最终报告建议写到：

`notes/cifar10_report.md`

报告结构：

1. 任务说明。
2. 数据预处理。
3. MLP baseline。
4. CNN 模型。
5. 实验对比表。
6. 错误样本分析。
7. 结论：哪些东西真的提升了效果，哪些只是看起来高级。

## 7. 不建议深挖的内容

这些内容可以了解，但不应该卡住当前阶段：

- 老式 MATLAB 工程配置。
- 旧版 L-BFGS 接口细节。
- 堆叠自编码器的大型旧流程。
- tiled convolution 等历史结构。
- UFLDL 页面里的所有旧练习格式。

你的重点不是复刻 2010 年代早期深度学习环境，而是把其中仍然有生命力的概念搬到 NumPy 和 PyTorch 里。

## 8. 完成后的自测问题

- Softmax 回归和神经网络输出层是什么关系？
- 为什么 softmax + cross entropy 的梯度会变成 `p - y`？
- 梯度检查能发现什么错误，不能发现什么错误？
- CNN 为什么比 MLP 更适合图像？
- padding 和 stride 如何影响输出尺寸？
- PCA、白化、自编码器分别在解决什么问题？
- 稀疏自编码器和现代自监督学习有什么历史联系？
- 在 CIFAR-10 上，CNN 的提升来自哪里？

如果这些问题能不用资料讲清楚，UFLDL 这一段就够了，可以继续往 CS231n、ResNet、ViT 和现代自监督学习走。
