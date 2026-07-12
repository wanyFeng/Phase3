# Stanford UFLDL 学习路线

> 目标：不按网页顺序通读，而是用 UFLDL 补齐监督学习、反向传播、CNN 和经典无监督学习的核心原理。
>
> 建议周期：6 周；每天 1.5～2 小时。

## 1. 使用方法

每天按以下节奏推进：

- 30～40 分钟：阅读教程并推导关键公式；
- 50～70 分钟：独立编码和实验；
- 15 分钟：记录输入形状、前向公式、梯度形状与实验现象。

不要把“网页看完”当作完成。每一阶段都应留下代码、推导或实验结果。

## 2. 六周总路线

| 周次 | 学习主题 | 核心目标 | 必做产出 |
|---|---|---|---|
| 第 1 周 | 线性回归、逻辑回归、数值优化 | 理解损失、梯度下降和正则化 | NumPy 二分类逻辑回归 |
| 第 2 周 | Softmax 回归、交叉熵、向量化 | 掌握多分类和批量矩阵运算 | NumPy MNIST Softmax 分类器 |
| 第 3 周 | 多层网络与反向传播 | 能手推并实现完整反向传播 | 注释 `network.py`，完成梯度检查 |
| 第 4 周 | 卷积、池化与 CNN | 理解局部连接、权重共享和感受野 | NumPy 二维卷积 + PyTorch 小型 CNN |
| 第 5 周 | PCA、白化、稀疏自编码器 | 理解经典无监督表征学习 | PCA 实验 + 小型自编码器实验 |
| 第 6 周 | CIFAR-10 综合项目 | 建立训练、评估和诊断闭环 | 实验代码、曲线、错例分析和总结 |

## 3. 内容优先级

### A 级：必须精学并编码

- [ ] 逻辑回归
- [ ] Softmax 回归
- [ ] 交叉熵
- [ ] 向量化实现
- [ ] 多层神经网络
- [ ] 反向传播
- [ ] 梯度检查
- [ ] 卷积与池化
- [ ] CNN 基础

### B 级：理解并完成小实验

- [ ] 线性回归
- [ ] 数值优化与正则化
- [ ] PCA
- [ ] PCA whitening 与 ZCA whitening
- [ ] 稀疏自编码器
- [ ] 自我学习与无监督特征学习

### C 级：快速浏览

- MATLAB 特有语法和旧工程配置；
- 老式 L-BFGS 接口细节；
- 堆叠自编码器的完整旧式训练管线；
- 大量手工特征提取流程；
- tiled convolution 等非主流历史结构。

## 4. 分阶段任务

### 第 1 周：回归与优化基础

重点理解：

- 模型、参数、目标函数之间的关系；
- 均方误差和二元交叉熵；
- 梯度下降的参数更新；
- L2 正则化；
- 学习率过大或过小时的训练现象。

实践：

- [ ] NumPy 实现线性回归；
- [ ] NumPy 实现二分类逻辑回归；
- [ ] 绘制训练损失曲线；
- [ ] 比较至少三个学习率；
- [ ] 比较有无 L2 正则化。

验收：不看资料写出前向计算、损失和参数梯度。

### 第 2 周：Softmax 与向量化

关键公式：

$$
z = Wx+b, \qquad p = \operatorname{softmax}(z)
$$

交叉熵对 logits 的梯度：

$$
\frac{\partial L}{\partial z}=p-y
$$

重点理解：

- sigmoid 与二分类、softmax 与多分类；
- one-hot 标签和交叉熵；
- batch 维度及矩阵形状；
- 数值稳定的 softmax：计算前减去最大 logit。

实践：

- [ ] NumPy 实现稳定版 Softmax；
- [ ] 在 MNIST 上训练 Softmax 分类器；
- [ ] 用有限差分抽查 10～20 个参数；
- [ ] 用 PyTorch 重写并对比结果。

### 第 3 周：多层网络与反向传播

以两层网络为主线：

$$
z_1=W_1x+b_1, \qquad a_1=\sigma(z_1)
$$

$$
z_2=W_2a_1+b_2, \qquad p=\operatorname{softmax}(z_2)
$$

依次推导：

- [ ] $\partial L/\partial z_2$
- [ ] $\partial L/\partial W_2$ 和 $\partial L/\partial b_2$
- [ ] $\partial L/\partial a_1$
- [ ] $\partial L/\partial z_1$
- [ ] $\partial L/\partial W_1$ 和 $\partial L/\partial b_1$

结合当前项目：

- 阅读《Neural Networks and Deep Learning》第 2 章，建立直觉；
- 用 UFLDL 熟悉矩阵化表达；
- 对照 `../neural-networks-and-deep-learning/src/network.py`，标出每段代码对应的数学量；
- 使用现有的 `../第二章_反向传播学习笔记.md` 复习推导。

验收：看到任意一行反向传播代码，能说明数学含义、张量形状和计算原因。

### 第 4 周：卷积与 CNN

必须掌握：

- 二维卷积的计算过程；
- kernel、stride、padding；
- 输入和输出尺寸；
- 多输入通道与多输出通道；
- 局部连接、权重共享和感受野；
- 最大池化；
- 卷积层反向传播的基本思路。

实践：

- [ ] NumPy 实现单通道、单卷积核二维卷积；
- [ ] 验证不同 stride 和 padding 下的输出尺寸；
- [ ] PyTorch 实现 `Conv → ReLU → Pool → FC → Softmax`；
- [ ] 在 MNIST 或 CIFAR-10 上训练；
- [ ] 与全连接 MLP 比较参数量和准确率。

本周不要求用 NumPy 实现完整高性能 CNN。

### 第 5 周：经典无监督学习

#### PCA：必学

- [ ] 数据中心化；
- [ ] 协方差矩阵；
- [ ] 特征值、主成分和解释方差；
- [ ] PCA 与 SVD 的关系；
- [ ] 二维数据降维实验；
- [ ] MNIST 降维与可视化。

#### 白化：理解即可

- [ ] 理解去相关和统一不同方向方差的目标；
- [ ] 区分 PCA whitening 与 ZCA whitening；
- [ ] 观察 ZCA 处理后图像仍较接近原始外观。

#### 稀疏自编码器：做一次小实验

- [ ] 理解编码器、解码器和重构损失；
- [ ] 理解稀疏约束与平均激活；
- [ ] 理解 KL 散度在稀疏约束中的作用；
- [ ] 比较普通自编码器与稀疏自编码器。

历史衔接：

$$
\text{稀疏自编码器}
\rightarrow \text{代理任务}
\rightarrow \text{SimCLR}
\rightarrow \text{DINO}
\rightarrow \text{MAE}
$$

### 第 6 周：CIFAR-10 综合项目

最低要求：

- [ ] 建立一个 MLP 基线；
- [ ] 建立一个简单 CNN；
- [ ] 正确划分训练集与验证集；
- [ ] 完成归一化；
- [ ] 绘制训练损失和验证准确率曲线；
- [ ] 比较有无 weight decay；
- [ ] 比较有无数据增强；
- [ ] 展示并分析至少 10 个错误分类样本；
- [ ] 总结 CNN 相对 MLP 的改进及原因。

建议实验记录表：

| 实验 | 模型/变化 | 训练准确率 | 验证准确率 | 现象与结论 |
|---|---|---:|---:|---|
| Baseline | MLP |  |  |  |
| CNN-1 | 基础 CNN |  |  |  |
| CNN-2 | + weight decay |  |  |  |
| CNN-3 | + 数据增强 |  |  |  |

## 5. 完成后的视觉学习顺序

1. LeNet：建立 CNN 基本结构感；
2. VGG：理解重复堆叠卷积；
3. ResNet：理解残差连接与深层优化；
4. ResNeXt：理解分组卷积；
5. PSPNet、Deformable Conv：进入分割与几何建模；
6. ViT / Attention：转向现代视觉架构；
7. ConvNeXt：观察 CNN 如何吸收 Transformer 的设计经验；
8. SimCLR、DINO、MAE：学习现代视觉自监督方法。

可与 `../vision_model_learning_plan.md` 配合使用。

## 6. 最终自测

完成路线后，应能独立回答：

1. 为什么 Softmax 通常与交叉熵一起使用？
2. 为什么稳定版 Softmax 要减去最大 logit？
3. 链式法则如何变成批量矩阵运算？
4. 如何用梯度检查定位反向传播错误？
5. CNN 为什么比 MLP 更适合处理图像？
6. 训练集持续变好而验证集变差意味着什么？
7. PCA、白化和自编码器分别在解决什么问题？
8. 稀疏自编码器与现代自监督学习有什么历史联系？

## 7. 参考资源

- [Stanford UFLDL Tutorial](http://ufldl.stanford.edu/tutorial/)
- [UFLDL 旧版入口说明](https://lapix.ufsc.br/deeplearning/?lang=en)
- [UFLDL 公开目录整理](https://www.52cs.com/archives/34)
- [UFLDL 配套练习目录](https://socket.dev/go/package/github.com/weishandong/ufldl-tutorial-exercise)
- [Stanford CS231n](https://cs231n.stanford.edu/2020/index.html)
- [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/)

> 说明：UFLDL 官网可能间歇性不可访问。学习时优先保存必要页面或使用公开镜像；不要因为旧版 MATLAB 环境问题中断主线，可统一用 NumPy 和 PyTorch 重做练习。

## 8. 本地配套代码

路线中的核心实现已整理到 [`code/README.md`](code/README.md)，包括线性/逻辑/Softmax 回归、两层网络与梯度检查、卷积与池化、PCA/白化、稀疏自编码器，以及 PyTorch CNN 训练入口。
