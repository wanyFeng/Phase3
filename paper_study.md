# 视觉深度学习经典论文学习路线

> 本文在原有学习计划基础上扩充。Abstract 部分是依据论文原摘要整理的中文概述，并非逐句翻译。学习主线是：**深度 CNN 的建立与可训练性 → 空间与上下文建模 → 注意力与动态计算 → 现代 CNN → 自监督表征学习**。

## 0. 阅读前需要具备的基础

在进入论文前，先完成以下内容：

1. 掌握前向传播、反向传播、交叉熵、随机梯度下降和正则化。
2. 理解梯度消失、梯度爆炸以及初始化和激活函数的影响。
3. 能计算卷积层的输出尺寸、参数量和感受野。
4. 能使用 PyTorch 实现并训练一个简单 CNN。

基础材料：

- [Neural Networks and Deep Learning](https://neuralnetworksanddeeplearning.com/)
- [UFLDL Tutorial](http://ufldl.stanford.edu/tutorial/)
- 本目录中的《第三章学习指南与公式全集》和《第六章：深度学习与卷积神经网络学习指南》

---

## 第一阶段：从“加深网络”到“让深网可训练”

### 1. VGGNet：Very Deep Convolutional Networks for Large-Scale Image Recognition

- **作者**：Karen Simonyan, Andrew Zisserman
- **会议/年份**：ICLR 2015
- **原文**：[arXiv:1409.1556](https://arxiv.org/abs/1409.1556)
- **学习定位**：理解经典 CNN 如何通过统一、规则的结构增加深度。

#### Abstract 中文概述

论文系统研究了卷积网络深度对大规模图像识别精度的影响。作者将卷积核统一为较小的 $3\times3$，在尽量控制其他结构因素的条件下逐步把网络加深到 16～19 个有权重层。实验表明，更深的规则化网络显著优于此前结构，并在 ImageNet 2014 的定位和分类任务中取得领先成绩。训练得到的特征还能够迁移到其他视觉数据集。

#### 创新点

1. 用连续多个 $3\times3$ 卷积代替较大的卷积核，在获得相近感受野的同时引入更多非线性。
2. 采用高度统一的网络设计，使深度成为主要实验变量，从而较清楚地研究“加深网络”的作用。
3. 建立了以卷积块逐级提取特征、以池化逐级降低分辨率的经典 CNN 范式。

#### 主要贡献

1. 通过系统实验说明，把 CNN 加深到 16～19 层能够显著提高大规模图像识别性能。
2. VGG 特征表现出良好的迁移能力，后来长期被检测、分割和风格迁移等任务用作骨干网络或感知特征。
3. 提供了一种简单、易理解、易复现的深层 CNN 基线。

#### 核心公式、推理与代码对应：VGG：小卷积核为什么能构成深网络

##### 卷积输出尺寸

对核大小 $K$、步幅 $S$、补零 $P$、膨胀率 $d$ 的二维卷积，有效核大小为

$$
K_{\mathrm{eff}}=d(K-1)+1,
$$

输出尺寸为

$$
H_{out}=\left\lfloor\frac{H+2P-K_{\mathrm{eff}}}{S}\right\rfloor+1,
\qquad
W_{out}=\left\lfloor\frac{W+2P-K_{\mathrm{eff}}}{S}\right\rfloor+1.
$$

VGG 的 $3\times3$ 卷积通常取 $S=1,P=1,d=1$，因此空间尺寸不变。这样可以先在同一分辨率上连续提取特征，再用 $2\times2$、步幅 2 的池化将高宽减半。

##### 两个 $3\times3$ 为什么等效覆盖 $5\times5$

感受野递推公式为

$$
r_l=r_{l-1}+(K_l-1)j_{l-1},
\qquad
j_l=j_{l-1}S_l,
$$

其中 $r_l$ 是第 $l$ 层感受野，$j_l$ 是相邻输出在原输入上的间隔。连续两个 $3\times3$、步幅 1 卷积满足

$$
r_1=1+(3-1)=3,
\qquad
r_2=3+(3-1)=5.
$$

所以两个 $3\times3$ 层覆盖 $5\times5$ 输入区域；三个则覆盖 $7\times7$。

##### 参数量比较

忽略偏置，单个 $5\times5$ 卷积在输入输出通道都为 $C$ 时有

$$
25C^2
$$

个参数；两个 $3\times3$ 卷积有

$$
2\times9C^2=18C^2.
$$

后者参数减少 $28\%$，并且中间多出一次非线性激活：

$$
y=\operatorname{ReLU}\left(W_2*\operatorname{ReLU}(W_1*x)\right).
$$

因此 VGG 的关键并非“小核本身神奇”，而是用更少参数、更多非线性实现相同范围的空间建模。

##### 代码对应

```python
block = nn.Sequential(
    nn.Conv2d(cin, cout, 3, padding=1),
    nn.ReLU(inplace=True),
    nn.Conv2d(cout, cout, 3, padding=1),
    nn.ReLU(inplace=True),
    nn.MaxPool2d(2, 2),
)
```

检查点：输入 `[B, cin, H, W]`，池化前为 `[B, cout, H, W]`，池化后为 `[B, cout, H/2, W/2]`。

#### 局限与学习重点

VGG 参数量和计算量都很大，尤其是末端全连接层；它证明了深度有效，却没有解决网络继续加深后出现的优化退化。学习时应计算两个连续 $3\times3$ 卷积的有效感受野，并解释它相对单个 $5\times5$ 卷积的优势。

#### 与下一篇的联系

VGG 提出“更深通常更强”，但普通网络并不会随着深度增加而持续变好。ResNet 接下来要解决的正是深层网络的优化退化问题。

---

### 2. ResNet：Deep Residual Learning for Image Recognition

- **作者**：Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun
- **会议/年份**：CVPR 2016
- **原文**：[arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
- **学习定位**：整条路线中最重要的论文之一，理解残差连接如何改变深层网络优化。

#### Abstract 中文概述

随着神经网络加深，训练难度会显著增加。论文提出残差学习框架，不再让若干层直接拟合目标映射 $H(x)$，而是拟合相对输入的残差 $F(x)=H(x)-x$，输出写成 $F(x)+x$。大量实验表明，残差网络更容易优化，并能从显著增加的深度中获得精度收益。作者训练了最高 152 层的 ImageNet 网络，并将残差表征成功迁移到检测和分割任务。

#### 创新点

1. 引入恒等捷径连接，将模块写为 $y=F(x)+x$。
2. 把直接学习目标映射转化为学习残差，使恒等映射更容易被表示和优化。
3. 设计 basic block 与 bottleneck block，在网络加深时兼顾性能和计算量。

#### 主要贡献

1. 显著缓解了深层网络的优化退化，使百层级网络可以有效训练。
2. 建立了可迁移到分类、检测、定位和分割等任务的通用骨干网络。
3. 残差连接成为此后 CNN、Transformer 和自监督模型的基础组件之一。

#### 核心公式、推理与代码对应：ResNet：残差连接的前向与反向推理

##### 残差映射

普通模块直接拟合目标映射 $H(x)$。ResNet 改为

$$
F(x)=H(x)-x,
\qquad
y=F(x,W)+x.
$$

如果最优映射接近恒等映射 $H(x)\approx x$，普通网络要让多层共同逼近 $x$；残差模块只需让 $F(x)\approx0$。这是优化上的重新参数化，不是表达能力定理。

当尺寸或通道不一致时，恒等分支改为投影：

$$
y=F(x,W)+W_sx,
$$

其中 $W_s$ 常由 $1\times1$ 卷积实现。

##### 单个残差块的梯度

若损失为 $L$，由链式法则

$$
\frac{\partial L}{\partial x}
=\frac{\partial L}{\partial y}
\left(I+\frac{\partial F}{\partial x}\right).
$$

右侧包含一条不经过残差分支权重的恒等项 $I$。即使 $\partial F/\partial x$ 很小，梯度仍有直接路径传向前层。

对从第 $l$ 个块到第 $L$ 个块的简化网络，若激活不改变恒等路径，可写成

$$
x_L=x_l+\sum_{i=l}^{L-1}F(x_i,W_i),
$$

于是

$$
\frac{\partial L}{\partial x_l}
=\frac{\partial L}{\partial x_L}
\left(1+\frac{\partial}{\partial x_l}
\sum_{i=l}^{L-1}F(x_i,W_i)\right).
$$

这说明残差连接提供了跨多层的短梯度路径。它缓解优化困难，但不能保证梯度数值永远稳定。

##### Basic block 与 bottleneck

Basic block：

$$
F(x)=W_2*\sigma(W_1*x).
$$

Bottleneck 使用 $1\times1\rightarrow3\times3\rightarrow1\times1$：

$$
F(x)=W_3^{1\times1}*\sigma\left(
W_2^{3\times3}*\sigma(W_1^{1\times1}*x)
\right).
$$

第一个 $1\times1$ 压缩通道，中间 $3\times3$ 进行空间建模，最后 $1\times1$ 恢复通道，从而降低深层网络的计算量。

##### 代码对应

```python
identity = x
out = self.relu(self.bn1(self.conv1(x)))
out = self.bn2(self.conv2(out))
if self.downsample is not None:
    identity = self.downsample(x)
out = self.relu(out + identity)
```

调试时必须先确认 `out.shape == identity.shape`，再执行相加。

#### 局限与学习重点

残差连接改善了优化，但并不等于完全消除了梯度问题，也不保证任意增加深度都会有效。需要重点区分“梯度消失”和论文所说的“退化问题”。建议手写 basic block，并分别处理输入输出尺寸相同和需要投影捷径的情况。

#### 与下一篇的联系

ResNet 主要沿“深度”扩展模型。ResNeXt 保留残差框架，转而研究除深度和宽度之外的第三个扩展维度。

---

### 3. ResNeXt：Aggregated Residual Transformations for Deep Neural Networks

- **作者**：Saining Xie 等
- **会议/年份**：CVPR 2017
- **原文**：[arXiv:1611.05431](https://arxiv.org/abs/1611.05431)
- **学习定位**：理解分组卷积、并行变换和基数（cardinality）。

#### Abstract 中文概述

论文提出一种简单且高度模块化的图像分类架构。每个模块聚合若干个具有相同拓扑的并行变换，形成结构均匀、超参数较少的多分支网络。作者把并行变换的数量定义为“基数”。在维持模型复杂度大致不变时，提高基数可以改善 ImageNet 分类精度；在扩展模型容量时，提高基数往往比单纯增加深度或宽度更有效。该模型也在检测任务上优于对应的 ResNet。

#### 创新点

1. 提出基数这一结构维度，将多个同构分支的输出聚合到残差路径中。
2. 通过统一拓扑降低多分支网络的设计复杂度。
3. 展示了多分支聚合与分组卷积之间的等价实现方式。

#### 主要贡献

1. 把网络容量扩展从“深度、宽度”扩展到“深度、宽度、基数”。
2. 在相近计算复杂度下取得优于 ResNet 的分类与检测结果。
3. 推动分组卷积成为高效视觉网络的常用设计，影响了后来的现代 CNN。

#### 核心公式、推理与代码对应：ResNeXt：基数与分组卷积

##### 聚合残差变换

ResNeXt 把残差分支写成多个同构变换之和：

$$
y=x+\sum_{i=1}^{C}T_i(x),
$$

其中 $C$ 是基数，不是通道数。每个 $T_i$ 使用相同拓扑，但参数独立。

##### 与分组卷积的等价关系

若先用 $1\times1$ 卷积把特征映射到 $C\times d$ 个通道，再把通道分为 $C$ 组，每组宽度为 $d$，则 $3\times3$ 分组卷积可视作并行执行 $C$ 个变换。最后用 $1\times1$ 卷积融合：

$$
F(x)=W_3^{1\times1}*
\operatorname{GroupConv}_{3\times3,C}
(W_1^{1\times1}*x).
$$

标准卷积的参数量为

$$
K^2C_{in}C_{out},
$$

$g$ 组分组卷积的参数量为

$$
\frac{K^2C_{in}C_{out}}{g}.
$$

分组卷积减少了组间连接，因此前后的 $1\times1$ 卷积负责通道混合。

##### 为什么基数不是简单增加宽度

增加宽度是扩大一个变换内部的通道数；增加基数是增加并行变换的数量。在固定 FLOPs 下，论文实验表明后者常更有效，但这是经验结论，不是数学必然。

##### 代码对应

```python
nn.Conv2d(width, width, kernel_size=3,
          stride=stride, padding=1, groups=cardinality)
```

必须满足 `width % cardinality == 0`，每组通道数为 `width / cardinality`。

#### 局限与学习重点

基数并不是越大越好，它与每组通道宽度和硬件效率共同决定实际效果。学习时应画出多分支形式，并把它改写成分组卷积形式，解释两者为什么等价。

#### 与下一篇的联系

前三篇主要关注分类骨干网络。PSPNet 将问题转向像素级预测，研究如何在局部特征之上加入多尺度全局上下文。

---

## 第二阶段：空间结构、上下文与自适应计算

### 4. PSPNet：Pyramid Scene Parsing Network

- **作者**：Hengshuang Zhao 等
- **会议/年份**：CVPR 2017
- **原文**：[arXiv:1612.01105](https://arxiv.org/abs/1612.01105)
- **学习定位**：从图像分类过渡到语义分割，理解全局上下文和多尺度信息。

#### Abstract 中文概述

场景解析需要同时识别不同尺度的对象，并利用场景级线索消除局部歧义。论文在像素级特征之上引入金字塔池化模块，将不同空间尺度的池化结果上采样并融合，从而同时编码局部与全局上下文。作者还构建了高质量的场景解析系统，在多个语义分割基准上取得领先结果。

#### 创新点

1. 提出金字塔池化模块，在多个网格尺度上汇聚上下文。
2. 将不同尺度的全局先验重新注入像素级特征，缓解仅依赖局部感受野造成的类别混淆。
3. 配合深层残差骨干和辅助损失，改善分割网络的训练。

#### 主要贡献

1. 说明场景解析不仅需要局部外观，还需要场景级和多尺度上下文。
2. 提供了简单有效的多尺度上下文聚合方案。
3. 推动全局上下文模块成为语义分割网络的重要组成部分。

#### 核心公式、推理与代码对应：PSPNet：金字塔池化如何引入上下文

##### 多尺度池化

设骨干输出

$$
X\in\mathbb{R}^{B\times C\times H\times W}.
$$

对金字塔尺度 $s\in\{1,2,3,6\}$，自适应平均池化产生

$$
P_s=\operatorname{AAP}_s(X)
\in\mathbb{R}^{B\times C\times s\times s}.
$$

随后用 $1\times1$ 卷积压缩通道，例如压到 $C/4$：

$$
Z_s=\phi(W_s^{1\times1}*P_s)
\in\mathbb{R}^{B\times C/4\times s\times s}.
$$

再双线性插值回原尺寸：

$$
U_s=\operatorname{Up}(Z_s,H,W).
$$

最终拼接

$$
Y=\operatorname{Concat}(X,U_1,U_2,U_3,U_6),
$$

若每个分支输出 $C/4$ 通道，则 $Y$ 有 $2C$ 个通道。

##### $1\times1$ 分支的意义

$s=1$ 时，每个通道被池化为一个全局均值：

$$
P_1(b,c,1,1)=\frac{1}{HW}\sum_{i=1}^{H}\sum_{j=1}^{W}X(b,c,i,j).
$$

上采样后，同一个全局描述会广播到每个空间位置，像素分类器因此能同时看到局部特征和整幅图像的场景先验。

##### 辅助损失

深层骨干的中间特征可接辅助分类头：

$$
L=L_{main}+\lambda L_{aux}.
$$

辅助头只在训练时使用，作用是为较早层提供额外监督；它不是金字塔池化本身的一部分。

##### 代码对应

```python
p = F.adaptive_avg_pool2d(x, output_size=(s, s))
p = conv1x1(p)
p = F.interpolate(p, size=x.shape[-2:],
                  mode="bilinear", align_corners=False)
y = torch.cat([x, *pyramid_features], dim=1)
```

#### 局限与学习重点

固定尺度的池化层级由人工设定，融合后的高分辨率预测仍依赖上采样。学习时应给定一张特征图，写出各级池化、通道压缩、上采样和拼接后的张量形状。

#### 与下一篇的联系

PSPNet 改变的是“如何汇聚上下文”，但卷积采样位置仍是固定规则网格。Deformable ConvNets 进一步让采样位置也由数据决定。

---

### 5. Deformable ConvNets：Deformable Convolutional Networks

- **作者**：Jifeng Dai 等
- **会议/年份**：ICCV 2017
- **原文**：[arXiv:1703.06211](https://arxiv.org/abs/1703.06211)
- **学习定位**：理解卷积对几何形变建模能力不足的原因，以及可学习采样位置。

#### Abstract 中文概述

普通 CNN 的几何变换建模能力受固定采样网格限制。论文提出两个模块：可变形卷积在常规卷积采样位置上增加可学习偏移，可变形 RoI pooling 则为感兴趣区域的采样位置引入偏移。偏移量由网络根据输入特征学习，模块可以直接替换普通组件并进行端到端训练，在检测和语义分割任务上带来明显改进。

#### 创新点

1. 为卷积核每个采样点学习二维偏移，使感受野能随目标形状自适应变化。
2. 将相同思想扩展到 RoI pooling，以适应目标的非刚性几何结构。
3. 使用双线性插值处理非整数采样坐标，使偏移学习可反向传播。

#### 主要贡献

1. 突破固定规则网格对卷积几何建模能力的限制。
2. 提供可插入现有检测、分割网络并端到端训练的通用模块。
3. 开启了可变形卷积及自适应空间采样这一重要研究方向。

#### 核心公式、推理与代码对应：Deformable ConvNets：可学习偏移与双线性插值

##### 普通卷积

设规则卷积核采样位置集合为 $\mathcal R$。对 $3\times3$ 卷积，

$$
\mathcal R=\{(-1,-1),\ldots,(0,0),\ldots,(1,1)\}.
$$

普通卷积在位置 $p_0$ 的输出为

$$
y(p_0)=\sum_{p_n\in\mathcal R}w(p_n)x(p_0+p_n).
$$

##### 可变形卷积

为每个采样点增加输入相关偏移 $\Delta p_n$：

$$
y(p_0)=\sum_{p_n\in\mathcal R}
w(p_n)x(p_0+p_n+\Delta p_n).
$$

$3\times3$ 卷积有 9 个采样点，每点需要横纵两个偏移，因此偏移预测卷积输出 18 个通道。若扩展到 DCNv2 的调制形式，还会预测 9 个幅值 $\Delta m_n$：

$$
y(p_0)=\sum_{p_n\in\mathcal R}
w(p_n)x(p_0+p_n+\Delta p_n)\Delta m_n.
$$

注意：调制系数属于后续 DCNv2，不是第一篇 DCN 的原始核心公式。

##### 非整数位置如何采样

偏移后坐标通常不是整数。令待采样坐标为 $p$，双线性插值写为

$$
x(p)=\sum_q G(q,p)x(q),
$$

其中 $q$ 遍历 $p$ 周围四个整数网格点，

$$
G(q,p)=g(q_x,p_x)g(q_y,p_y),
\qquad
g(a,b)=\max(0,1-|a-b|).
$$

该权重对坐标几乎处处可导，因此损失能反向传播到偏移预测层。

##### 张量检查

输入为 `[B, Cin, H, W]` 时，偏移张量通常为 `[B, 2K², Hout, Wout]`。偏移改变采样位置，不直接改变输出尺寸；输出仍是 `[B, Cout, Hout, Wout]`。

#### 局限与学习重点

偏移采样会增加计算与实现复杂度，偏移模式也不一定容易解释。重点理解 $p_0+p_k+\Delta p_k$ 的含义、偏移预测层的输出通道数，以及双线性插值为何必要。

#### 与下一篇的联系

可变形卷积让局部采样位置随输入变化，而自注意力进一步取消固定局部邻域，让任意位置之间都可以直接建立内容相关的联系。

---

### 6. Transformer：Attention Is All You Need

- **作者**：Ashish Vaswani 等
- **会议/年份**：NeurIPS 2017
- **原文**：[arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- **学习定位**：理解注意力、序列 token、多头机制和位置编码；这是后续 DINO、MAE 的理论基础。

#### Abstract 中文概述

主流序列转换模型过去通常依赖循环网络或卷积网络。论文提出 Transformer，完全使用注意力机制建立编码器与解码器，不再使用循环和卷积。该结构具有更高的并行性，并能以较短的信息路径建模长距离依赖。在机器翻译任务上，Transformer 取得了更好的质量和更低的训练成本，并展示了对其他任务的泛化能力。

#### 创新点

1. 构建完全基于自注意力的编码器—解码器架构。
2. 提出缩放点积注意力与多头注意力，让模型在不同表示子空间中学习关系。
3. 使用位置编码补充注意力本身缺少的顺序信息。
4. 将残差连接、层归一化和前馈网络组织成可堆叠模块。

#### 主要贡献

1. 证明序列建模无需依赖循环或卷积也能达到领先性能。
2. 显著提高长序列训练的并行效率，并缩短远距离元素间的信息传递路径。
3. 奠定现代大模型和 Vision Transformer 的基本架构。

#### 核心公式、推理与代码对应：Transformer：从相似度到多头自注意力

##### Q、K、V 的构造

输入 token 矩阵为

$$
X\in\mathbb{R}^{B\times N\times D}.
$$

线性投影得到

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V.
$$

单头情况下，$Q,K\in\mathbb{R}^{B\times N\times d_k}$，$V\in\mathbb{R}^{B\times N\times d_v}$。

##### 缩放点积注意力

第 $i$ 个查询与第 $j$ 个键的相似度为

$$
s_{ij}=q_i^\top k_j.
$$

若 $q_i,k_j$ 各维近似独立、均值 0、方差 1，则点积方差约为 $d_k$。维度越大，softmax 输入越容易进入饱和区，因此缩放为

$$
S=\frac{QK^\top}{\sqrt{d_k}}.
$$

行方向 softmax 得到注意力权重：

$$
A_{ij}=\frac{\exp(S_{ij})}{\sum_{t=1}^{N}\exp(S_{it})},
\qquad
O=AV.
$$

$A\in\mathbb{R}^{B\times N\times N}$，每一行和为 1；$O\in\mathbb{R}^{B\times N\times d_v}$。

##### 多头注意力

每个头独立学习一组投影：

$$
head_i=\operatorname{Attention}(XW_i^Q,XW_i^K,XW_i^V),
$$

$$
\operatorname{MHA}(X)=
\operatorname{Concat}(head_1,\ldots,head_h)W^O.
$$

当 $d_k=d_v=D/h$ 时，拼接后恢复到维度 $D$。多头机制允许不同头关注不同位置关系或表示子空间，但不能把单个注意力头机械解释成固定的语义功能。

##### 位置编码

注意力对 token 排列本身没有顺序感，因此输入为

$$
Z_0=X+P,
$$

其中 $P$ 是位置编码。原论文使用正弦余弦形式：

$$
PE(pos,2i)=\sin\left(pos/10000^{2i/D}\right),
$$

$$
PE(pos,2i+1)=\cos\left(pos/10000^{2i/D}\right).
$$

##### 复杂度

生成 $Q,K,V$ 的主要复杂度约为 $O(ND^2)$，注意力矩阵约为 $O(N^2D)$，并需要 $O(N^2)$ 存储。视觉图像的 patch 越小，$N$ 越大，全局注意力成本增长很快。

#### 局限与学习重点

标准全局注意力的时间和空间复杂度随 token 数量呈二次增长；注意力也不天然携带空间位置先验。必须能够推导

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V,
$$

并写清楚每个矩阵的形状。由于清单没有列出 ViT，进入 DINO 和 MAE 前建议补读 **An Image is Worth 16×16 Words**，理解图像 patch 如何变成视觉 token。

#### 与下一篇的联系

注意力让算子根据输入内容动态聚合信息。Dynamic Convolution 把类似的动态选择思想带回卷积网络，让网络按输入混合多个卷积核。

---

### 7. Dynamic Convolution：Attention over Convolution Kernels

- **作者**：Yinpeng Chen 等
- **会议/年份**：CVPR 2020
- **原文**：[arXiv:1912.03458](https://arxiv.org/abs/1912.03458)
- **学习定位**：理解轻量网络中的条件计算和输入相关参数。

#### Abstract 中文概述

轻量网络因深度和通道数受限而难以获得足够的表达能力。论文提出动态卷积：保留多个并行卷积核，根据输入通过注意力计算一组权重，再对卷积核进行加权组合。由于组合后的卷积只执行一次，该方法只增加较少计算量，却能显著增强模型表达能力，并在多种轻量 CNN 上改善图像分类、关键点检测和动作识别性能。

#### 创新点

1. 将固定卷积核替换为多个卷积核的输入相关加权组合。
2. 在卷积核空间使用注意力，而不是仅对输出特征加权。
3. 使用温度退火等策略改善多个核的联合训练，避免注意力过早集中。

#### 主要贡献

1. 提出一种计算开销较小的动态参数化方法。
2. 说明条件计算能够有效弥补轻量网络容量不足。
3. 将注意力思想与传统卷积核设计直接结合。

#### 核心公式、推理与代码对应：Dynamic Convolution：注意力如何作用于卷积核

##### 动态参数

设有 $K$ 个候选卷积核 $W_1,\ldots,W_K$。从输入特征提取全局描述

$$
z=\operatorname{GAP}(x),
$$

再通过小型注意力网络产生权重

$$
\pi(x)=\operatorname{softmax}(f(z)/\tau),
\qquad
\sum_{k=1}^{K}\pi_k(x)=1.
$$

动态卷积核和偏置为

$$
\widetilde W(x)=\sum_{k=1}^{K}\pi_k(x)W_k,
\qquad
\widetilde b(x)=\sum_{k=1}^{K}\pi_k(x)b_k.
$$

输出为

$$
y=\widetilde W(x)*x+\widetilde b(x).
$$

##### 为什么不必执行 $K$ 次完整卷积

利用卷积对权重的线性性：

$$
\left(\sum_k\pi_kW_k\right)*x
=\sum_k\pi_k(W_k*x).
$$

可以先组合权重再进行一次卷积，从而避免显式计算 $K$ 张完整输出特征图。不过不同 batch 样本的动态核不同，实际实现通常需要分组卷积技巧，硬件效率不能只由 FLOPs 判断。

##### 温度的作用

训练早期使用较大温度 $\tau$，softmax 分布较平缓，多个核都能获得梯度；逐渐降低 $\tau$ 后，模型可以形成更有区分度的核选择。若过早变尖锐，少数核可能垄断权重，其余核训练不足。

##### 与特征注意力的区别

SE 等模块通常计算 $y=a(x)\odot (W*x)$，即先卷积再缩放特征；动态卷积计算 $y=W(x)*x$，改变的是卷积参数本身。二者都依赖输入，但作用位置不同。

#### 局限与学习重点

多个候选核会增加参数存储，实际加速效果也依赖算子和硬件实现。学习时应区分“对特征加权”和“对卷积核加权”，并写出动态核 $\widetilde W(x)=\sum_k \pi_k(x)W_k$。

#### 与下一篇的联系

动态卷积说明 CNN 仍可吸收注意力思想。ConvNeXt 则进行更系统的实验：如果把 Transformer 时代的训练策略和结构选择逐步移植给 ResNet，纯 CNN 能达到什么水平？

---

### 8. ConvNeXt：A ConvNet for the 2020s

- **作者**：Zhuang Liu 等
- **会议/年份**：CVPR 2022
- **原文**：[arXiv:2201.03545](https://arxiv.org/abs/2201.03545)
- **学习定位**：总结现代 CNN 设计，并理解 CNN 与视觉 Transformer 的可控比较。

#### Abstract 中文概述

Vision Transformer，特别是分层的 Swin Transformer，在视觉领域显示出强大性能，但其许多设计同时继承自 CNN。论文以标准 ResNet 为起点，逐步引入宏观结构、深度可分离卷积、更大卷积核、倒置瓶颈、LayerNorm 以及现代训练策略，将其现代化为纯卷积网络 ConvNeXt。ConvNeXt 在分类、检测和分割任务上可与 Transformer 竞争，同时保留标准卷积网络的简洁性。

#### 创新点

1. 采用逐项、可控的现代化实验，而不是一次性提出难以归因的新结构。
2. 将 stage 比例、patchify 式下采样、深度可分离大核卷积、倒置瓶颈和 LayerNorm 等设计整合到纯 CNN。
3. 用与 Transformer 更公平的训练方案重新评估 CNN 的能力。

#### 主要贡献

1. 证明卷积网络在现代设计和训练策略下仍具有很强竞争力。
2. 提供了结构简洁、适合作为通用视觉骨干的 ConvNeXt 系列。
3. 揭示性能提升不应简单归因于“注意力取代卷积”，训练方法和宏观设计同样重要。

#### 核心公式、推理与代码对应：ConvNeXt：现代卷积块的计算结构

##### ConvNeXt block

给定输入 $x\in\mathbb{R}^{B\times C\times H\times W}$，一个典型块可概括为

$$
u=\operatorname{DWConv}_{7\times7}(x),
$$

$$
v=W_2\,\operatorname{GELU}(W_1\operatorname{LN}(u)),
$$

$$
y=x+\gamma\odot v.
$$

其中深度卷积 `groups=C`，$W_1$ 将通道从 $C$ 扩展到 $4C$，$W_2$ 再压回 $C$；$\gamma$ 是可学习的 layer scale。

##### 深度卷积的参数量

普通 $K\times K$ 卷积参数量为

$$
K^2C_{in}C_{out}.
$$

当输入输出通道均为 $C$ 时，深度卷积只有

$$
K^2C
$$

个参数，但不进行通道间混合。ConvNeXt 用前后的逐点线性层完成通道混合，因此可在较低参数成本下使用 $7\times7$ 大核。

##### LayerNorm

对一个位置的 $C$ 维向量 $x$，

$$
\mu=\frac1C\sum_{c=1}^{C}x_c,
\qquad
\sigma^2=\frac1C\sum_{c=1}^{C}(x_c-\mu)^2,
$$

$$
\operatorname{LN}(x_c)=
\gamma_c\frac{x_c-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta_c.
$$

它不像 BatchNorm 那样依赖 batch 统计量。实际代码必须确认 LayerNorm 是在 channels-last 还是 channels-first 布局上执行。

##### Stochastic Depth

训练时可随机丢弃整条残差分支：

$$
y=x+\frac{m}{1-p}F(x),
\qquad m\sim\operatorname{Bernoulli}(1-p).
$$

除以 $1-p$ 保持期望不变。推理时不再随机丢弃。

#### 局限与学习重点

ConvNeXt 的成功来自一组改动的组合，并非单个组件的决定性突破；大核深度卷积的实际效率也依赖硬件。建议制作从 ResNet-50 到 ConvNeXt 的改动表，并实现一个 ConvNeXt block。

#### 阶段总结

这一阶段展示了视觉模型的三种扩展方向：PSPNet 扩展上下文尺度，Deformable ConvNets 改变采样几何，Transformer 与 Dynamic Convolution 引入内容相关计算，ConvNeXt 则重新整合这些时代积累，说明 CNN 与 Transformer 的边界并非简单二选一。

---

## 第三阶段：视觉自监督学习的范式演进

### 9. Jigsaw：Unsupervised Learning of Visual Representations by Solving Jigsaw Puzzles

- **作者**：Mehdi Noroozi, Paolo Favaro
- **会议/年份**：ECCV 2016
- **原文**：[arXiv:1603.09246](https://arxiv.org/abs/1603.09246)
- **学习定位**：理解早期自监督学习如何通过人工代理任务生成监督信号。

#### Abstract 中文概述

论文把图像切分成多个区域并随机打乱，要求网络预测这些图块的正确相对排列。为了完成拼图，模型必须学习物体部件、空间布局和场景结构，而不需要人工类别标签。作者将学到的特征迁移到物体分类和检测等任务，证明代理任务能够产生具有语义价值的视觉表示。

#### 创新点

1. 将拼图排列识别设计为无需人工标注的监督任务。
2. 通过限制排列集合降低组合空间，并减少歧义。
3. 使用图块间隔、颜色处理等手段抑制色差和边缘连续性等捷径。

#### 主要贡献

1. 展示了空间关系预测可以驱动通用视觉特征学习。
2. 推动“构造代理任务”成为早期视觉自监督学习的重要范式。
3. 强调自监督任务设计必须防止模型利用与语义无关的捷径。

#### 核心公式、推理与代码对应：Jigsaw：代理标签与排列分类

##### 代理任务

将图像分成 $n$ 个 patch。理论上共有 $n!$ 种排列，若 $n=9$，则有

$$
9!=362{,}880
$$

种，直接分类过大。论文从中选取一个排列子集 $\Pi=\{\pi_1,\ldots,\pi_K\}$，把代理任务转为 $K$ 分类。

每个 patch 经过共享编码器：

$$
h_i=f_\theta(x_{\pi(i)}),
$$

拼接后预测排列：

$$
p=\operatorname{softmax}\left(g_\phi([h_1;\ldots;h_n])\right).
$$

交叉熵损失为

$$
L_{jig}=-\log p_y,
$$

其中 $y$ 是实际排列在候选集合中的编号。

##### 为什么排列集合要彼此差异较大

可用排列间的汉明距离

$$
d_H(\pi_a,\pi_b)=\sum_{i=1}^{n}\mathbf 1[\pi_a(i)\ne\pi_b(i)]
$$

衡量两个排列有多少位置不同。候选排列之间距离较大，可减少类别过度相似造成的歧义，并迫使网络利用更完整的空间关系。

##### 捷径问题

如果 patch 紧密切割，网络可能利用边缘连续性；如果相机色差稳定，网络可能根据绝对位置留下的色彩统计猜答案。因此需加入随机间隔、裁剪和颜色处理。这里的核心教训是：代理损失下降不一定意味着学到了语义特征。

#### 局限与学习重点

代理任务与下游语义目标并不完全一致，模型可能仍会找到低层统计捷径。重点思考：网络为什么必须理解物体结构，以及哪些数据处理是在防止作弊。

#### 与下一篇的联系

Jigsaw 依赖人工设计某一种任务。SimCLR 不再预测拼图类别，而是把学习目标改写为“同一图像的不同视图应该接近，不同图像应该分离”。

---

### 10. SimCLR：A Simple Framework for Contrastive Learning of Visual Representations

- **作者**：Ting Chen 等
- **会议/年份**：ICML 2020
- **原文**：[arXiv:2002.05709](https://arxiv.org/abs/2002.05709)
- **学习定位**：掌握视觉对比学习的标准组件和表示不变性。

#### Abstract 中文概述

论文提出简洁的对比学习框架 SimCLR，并系统研究影响对比表征学习的关键因素。对每张图像进行两次随机增强得到正样本对，同一批次中的其他图像作为负样本；编码器与非线性投影头产生用于对比损失的表示。实验表明，数据增强组合、投影头以及更大的 batch 和更长训练时间非常关键。无标签预训练得到的表示在 ImageNet 线性评估和少标签场景中具有很强性能。

#### 创新点

1. 去除记忆库和复杂代理任务，构建端到端、结构简洁的对比学习框架。
2. 系统识别随机裁剪与颜色增强组合的重要性。
3. 在编码表示后加入非线性投影头，使对比空间与下游表示空间分离。
4. 使用归一化温度缩放交叉熵损失（NT-Xent）优化正负样本关系。

#### 主要贡献

1. 把视觉对比学习整理为可复现的强基线。
2. 证明数据增强并非辅助细节，而是在定义模型应学习的不变性。
3. 推动自监督预训练在少标签和迁移学习场景中的应用。

#### 核心公式、推理与代码对应：SimCLR：NT-Xent 损失逐步推导

##### 两视图流程

对一个 batch 的 $B$ 张图像，各随机增强两次，得到 $2B$ 个视图：

$$
\tilde x_{2k-1}=t_1(x_k),
\qquad
\tilde x_{2k}=t_2(x_k).
$$

编码器和投影头分别产生

$$
h_i=f(\tilde x_i),
\qquad
z_i=g(h_i).
$$

训练损失作用在 $z_i$，下游线性评估通常使用 $h_i$。

##### 余弦相似度

$$
\operatorname{sim}(z_i,z_j)=
\frac{z_i^\top z_j}{\|z_i\|_2\|z_j\|_2}.
$$

归一化后，相似度只依赖方向而非向量长度。

##### 单向 NT-Xent

若 $j$ 是锚点 $i$ 的正样本，损失为

$$
\ell_{i,j}=-\log
\frac{\exp(\operatorname{sim}(z_i,z_j)/\tau)}
{\sum_{k=1}^{2B}\mathbf 1[k\ne i]
\exp(\operatorname{sim}(z_i,z_k)/\tau)}.
$$

分子提高正样本相似度；分母包含除自身外的全部样本，因此其余 $2B-2$ 个视图作为负样本。总损失对每对正样本双向计算：

$$
L=\frac{1}{2B}\sum_{k=1}^{B}
(\ell_{2k-1,2k}+\ell_{2k,2k-1}).
$$

##### 温度与梯度直觉

$\tau$ 越小，softmax 对相似度差异越敏感，更强调难负样本；过小会造成梯度过于集中，过大则区分压力不足。它不是一个纯粹的数值稳定参数，而会改变优化目标的锐度。

##### 矩阵实现

将归一化表示堆叠为 $Z\in\mathbb R^{2B\times D}$：

$$
S=ZZ^\top/\tau.
$$

屏蔽对角线后，每一行都可视作以对应正样本索引为标签的分类 logits。实现时最常见的错误是正样本索引错位或没有屏蔽自身相似度。

#### 局限与学习重点

SimCLR 对大 batch、较长训练和大量负样本较为依赖；增强过强或选择不当也可能删除任务需要的信息。必须理解正样本、负样本、temperature、projection head 和 linear evaluation protocol。

#### 与下一篇的联系

SimCLR 通过显式负样本防止表示坍塌。DINO 改用教师—学生自蒸馏，不显式构造负样本，并展示 ViT 自监督特征独特的语义结构。

---

### 11. DINO：Emerging Properties in Self-Supervised Vision Transformers

- **作者**：Mathilde Caron 等
- **会议/年份**：ICCV 2021
- **原文**：[arXiv:2104.14294](https://arxiv.org/abs/2104.14294)
- **学习定位**：理解无标签自蒸馏、动量教师、多裁剪训练，以及 ViT 特征的涌现性质。

#### Abstract 中文概述

论文研究自监督学习在 Vision Transformer 上产生的特性。DINO 使用结构相同的教师和学生网络，使学生对不同增强视图的输出匹配教师输出；教师参数由学生参数的指数移动平均更新。该方法不需要人工标签，并通过 centering、sharpening 和多裁剪训练避免坍塌。训练后的 ViT 特征在分类和近邻检索中表现良好，其自注意力图还会自然突出图像中的语义对象边界。

#### 创新点

1. 将无标签知识蒸馏与动量教师用于视觉自监督学习。
2. 结合多裁剪视图，实现局部视图和全局视图之间的一致性学习。
3. 通过教师输出 centering 与温度 sharpening 抑制表示坍塌。
4. 展示自监督 ViT 的注意力图能够涌现出对象级分割线索。

#### 主要贡献

1. 证明不使用标签和显式负样本也能学习高质量视觉表征。
2. 揭示 ViT 在自监督训练后具有 CNN 监督训练中不明显的语义性质。
3. 推动动量教师和自蒸馏成为视觉自监督的重要路线。

#### 核心公式、推理与代码对应：DINO：自蒸馏、EMA 与防坍塌

##### 学生和教师分布

对学生网络输出 logits $g_s(x)$，其概率为

$$
P_s^{(i)}(x)=
\frac{\exp(g_s^{(i)}(x)/\tau_s)}
{\sum_k\exp(g_s^{(k)}(x)/\tau_s)}.
$$

教师输出先减去中心向量 $c$，再使用温度 $\tau_t$：

$$
P_t^{(i)}(x)=
\frac{\exp((g_t^{(i)}(x)-c_i)/\tau_t)}
{\sum_k\exp((g_t^{(k)}(x)-c_k)/\tau_t)}.
$$

教师通常只看全局裁剪，学生看全局和局部裁剪。

##### 跨视图交叉熵

对教师视图 $x_1$ 和与其不同的学生视图 $x_2$：

$$
H(P_t(x_1),P_s(x_2))
=-\sum_iP_t^{(i)}(x_1)\log P_s^{(i)}(x_2).
$$

总损失对允许的跨视图组合求和。教师分支 stop-gradient，所以损失只直接更新学生参数。

##### 教师的 EMA 更新

教师不通过梯度下降更新，而由学生参数的指数移动平均得到：

$$
\theta_t\leftarrow m\theta_t+(1-m)\theta_s.
$$

$m$ 接近 1 时，教师变化较慢，相当于学生历史状态的平滑集成，为学习提供较稳定目标。

##### Centering 与 sharpening

中心向量也用移动平均更新：

$$
c\leftarrow m_c c+(1-m_c)\frac1B\sum_{b=1}^{B}g_t(x_b).
$$

centering 防止某些输出维度长期占优，但可能使分布趋向均匀；较小教师温度带来的 sharpening 使目标分布保持信息性。两者共同作用以抑制常量输出式坍塌，不能只保留其中一个便假定训练仍稳定。

##### 数据流检查

```text
global views ─→ teacher ─→ center + softmax ─┐
                                             ├→ cross entropy
global/local views → student → softmax ──────┘
student parameters ──EMA──→ teacher parameters
```

实现中教师输出必须 `detach`，教师参数不进入优化器。

#### 局限与学习重点

DINO 对训练技巧、温度、教师动量和多裁剪配置较敏感，训练成本也不低。建议画清学生、教师、stop-gradient 和 EMA 更新的数据流，解释 centering 与 sharpening 分别抑制哪类坍塌。

#### 与下一篇的联系

DINO 通过不同视图之间的预测一致性学习语义。MAE 转向另一条路线：遮住大部分图像，让模型通过重建缺失 patch 学习表示。

---

### 12. MAE：Masked Autoencoders Are Scalable Vision Learners

- **作者**：Kaiming He 等
- **会议/年份**：CVPR 2022
- **原文**：[arXiv:2111.06377](https://arxiv.org/abs/2111.06377)
- **学习定位**：理解视觉掩码建模、不对称编码器—解码器和可扩展预训练。

#### Abstract 中文概述

论文提出用于视觉自监督学习的掩码自编码器。输入图像被切分为 patch，并随机遮挡其中很高比例；编码器只处理可见 patch，轻量解码器接收编码结果与 mask token，重建缺失像素。高遮挡率降低了输入冗余，使编码器训练更高效，也迫使模型学习更整体的图像结构。MAE 结构简单、可扩展，在 ImageNet 预训练和多种下游任务上取得了良好效果。

#### 创新点

1. 使用非对称编码器—解码器：大型编码器只处理可见 patch，轻量解码器负责重建。
2. 采用约 75% 的高遮挡率，以适应图像比语言更强的空间冗余。
3. 将 mask token 延后到解码器，使预训练主要计算集中在可见 token 上。
4. 使用简单的像素重建目标实现可扩展的自监督训练。

#### 主要贡献

1. 建立了简单、高效、可扩展的视觉掩码建模范式。
2. 证明高比例随机遮挡既能降低计算量，也能产生有效的视觉学习任务。
3. 使掩码图像建模成为继对比学习、自蒸馏之后的主流自监督路线。

#### 核心公式、推理与代码对应：MAE：随机掩码、非对称结构与重建损失

##### Patchify

图像

$$
x\in\mathbb R^{B\times C\times H\times W}
$$

被划分为边长 $P$ 的 patch。若 $H,W$ 可被 $P$ 整除，则 patch 数

$$
N=\frac{H}{P}\frac{W}{P},
$$

每个展平 patch 的维度为 $P^2C$。线性投影后

$$
X_p\in\mathbb R^{B\times N\times D}.
$$

例如 $224\times224$ 图像、$P=16$ 时，$N=14^2=196$。

##### 随机 masking

设遮挡比例为 $r$，保留 token 数

$$
N_{keep}=\lfloor(1-r)N\rfloor.
$$

对每张图像生成随机噪声并排序，选择前 $N_{keep}$ 个索引作为可见 patch。编码器只处理

$$
X_{vis}\in\mathbb R^{B\times N_{keep}\times D}.
$$

当 $r=0.75$ 时，编码器只处理约四分之一 token。若注意力主成本按 $N^2$ 估算，理论上的注意力矩阵规模约降为原来的

$$
(1-r)^2=0.25^2=0.0625,
$$

但完整训练加速还受投影层、解码器和硬件利用率影响。

##### 非对称编码器—解码器

编码器输出可见 token：

$$
H_{vis}=f_{enc}(X_{vis}).
$$

在进入解码器前加入 mask token，并按原索引恢复长度：

$$
H_{full}=\operatorname{Unshuffle}
([H_{vis};M]).
$$

解码器预测所有位置的像素：

$$
\hat x=f_{dec}(H_{full}+P_{dec}).
$$

关键点是 mask token 不进入重型编码器，只进入轻量解码器。

##### 重建损失

对每个 patch 的像素向量 $x_i$，仅在被遮挡位置计算均方误差：

$$
L_{MAE}=\frac{1}{|\mathcal M|}
\sum_{i\in\mathcal M}\|x_i-\hat x_i\|_2^2.
$$

论文还可对每个 patch 的像素做归一化，再计算重建目标。只在 mask 区域计算损失，可避免模型把大量精力花在复制已可见输入上。

##### 代码对应

```python
noise = torch.rand(B, N, device=x.device)
ids_shuffle = torch.argsort(noise, dim=1)
ids_restore = torch.argsort(ids_shuffle, dim=1)
ids_keep = ids_shuffle[:, :len_keep]
x_visible = torch.gather(x, 1,
    ids_keep.unsqueeze(-1).expand(-1, -1, D))
```

必须同时保存 `ids_restore`，否则解码器无法把可见 token 和 mask token 放回原空间顺序。

#### 局限与学习重点

像素重建目标可能偏重低层细节，预训练收益通常需要充分规模和训练时长才能体现。学习时应实现 patchify、随机 masking、unshuffle 和 unpatchify，并解释为什么编码器看不到 mask token。

---

## 四、把 12 篇论文联系起来

### 4.1 模型结构演进主线

```text
VGG：规则堆叠小卷积，证明深度有效
  ↓ 普通深网出现优化退化
ResNet：用恒等捷径学习残差，使更深网络可训练
  ↓ 除深度和宽度外还能怎样扩展？
ResNeXt：增加并行变换的基数
  ↓ 从分类走向像素级理解
PSPNet：聚合多尺度全局上下文
  ↓ 固定网格仍难适应几何形变
Deformable ConvNets：学习输入相关的采样偏移
  ↓ 从局部自适应走向全局内容交互
Transformer：以自注意力直接建立 token 间关系
  ↓ 将内容相关计算带回卷积
Dynamic Convolution：按输入动态组合卷积核
  ↓ 系统吸收现代结构和训练经验
ConvNeXt：证明现代化 CNN 仍能与 Transformer 竞争
```

这条主线围绕三个问题展开：模型如何扩大容量，信息如何在空间上传播，计算方式能否随输入自适应。VGG、ResNet 和 ResNeXt主要回答容量与优化问题；PSPNet 和 Deformable ConvNets 处理上下文尺度与几何适应性；Transformer 和 Dynamic Convolution 引入内容相关计算；ConvNeXt 则重新评价现代卷积网络。

### 4.2 自监督学习演进主线

```text
Jigsaw：人为构造代理任务
  ↓ 代理任务与语义目标可能不一致
SimCLR：通过增强视图和正负样本学习不变性
  ↓ 对大 batch 和显式负样本依赖较强
DINO：通过教师—学生自蒸馏学习跨视图一致性
  ↓ 另一条路线是不比较视图，而是恢复缺失内容
MAE：通过高比例遮挡和重建学习可扩展表征
```

四篇论文的差异，本质上是“监督信号从哪里来”：Jigsaw 来自人为定义的排列标签；SimCLR 来自样本间关系；DINO 来自教师网络产生的软目标；MAE 来自输入自身被遮挡的内容。它们共同说明，无标签不等于无监督信号，真正关键的是如何从数据自身构造学习目标并避免模型走捷径或发生表示坍塌。

### 4.3 两条主线如何汇合

结构设计回答“编码器能表示什么以及怎样计算”，自监督学习回答“没有人工标签时用什么目标训练编码器”。DINO 和 MAE 正是两条路线的汇合点：它们使用 ViT 作为编码器，同时分别用自蒸馏和掩码重建学习表示。残差连接、归一化、注意力、数据增强和优化策略并不属于某一篇孤立论文，而是在后续模型中反复组合。

需要特别注意：**网络结构的进步与训练方法的进步不能混为一谈**。ConvNeXt 说明训练策略会显著影响架构比较；SimCLR、DINO 和 MAE 则说明，即便编码器结构相同，学习目标和数据处理方式也会产生完全不同的表示性质。

---

## 五、推荐学习顺序与完成标准

| 顺序 | 论文 | 核心问题 | 最小实践任务 | 完成标准 |
|---:|---|---|---|---|
| 1 | VGG | 深度为什么有效 | 实现 VGG block | 会算感受野与参数量 |
| 2 | ResNet | 深网为何难优化 | 实现 basic block | 能解释 $F(x)+x$ 的梯度路径 |
| 3 | ResNeXt | 如何扩展容量 | 实现 grouped convolution block | 能解释 cardinality |
| 4 | PSPNet | 如何利用全局上下文 | 实现金字塔池化 | 会跟踪多尺度张量形状 |
| 5 | Deformable ConvNets | 如何适应几何形变 | 观察偏移和采样点 | 能解释偏移与双线性插值 |
| 6 | Transformer | 如何建立全局依赖 | 手写单头注意力 | 会推导 Q、K、V 形状 |
| 补充 | ViT | 图像如何成为 token | 实现 patch embedding | 能解释位置编码和 class token |
| 7 | Dynamic Convolution | 参数如何随输入改变 | 实现核权重混合 | 能区分核注意力与特征注意力 |
| 8 | ConvNeXt | 现代 CNN 如何设计 | 实现 ConvNeXt block | 能列出相对 ResNet 的改动 |
| 9 | Jigsaw | 代理任务如何产生监督 | 制作拼图样本 | 能指出潜在捷径 |
| 10 | SimCLR | 如何学习增强不变性 | 实现双视图与 NT-Xent | 能解释正负样本和温度 |
| 11 | DINO | 无负样本怎样避免坍塌 | 画 teacher/student 流程 | 能解释 EMA、centering、sharpening |
| 12 | MAE | 掩码重建为何有效 | 实现 patch masking | 能解释高遮挡率与非对称结构 |

每篇论文读完后固定产出四项内容：

1. 用三句话回答“问题是什么、方法是什么、结果说明什么”。
2. 画一张核心模块或训练数据流图。
3. 写出关键公式并标注张量形状。
4. 完成一个最小实现或消融实验，不要求完整复现论文规模。

## 六、横向公式对照与复习题

### 7.1 三类“动态性”不要混淆

| 方法 | 输入相关的对象 | 核心式 | 改变了什么 |
|---|---|---|---|
| Deformable Conv | 采样坐标 | $p_n+\Delta p_n(x)$ | 从哪里取特征 |
| Self-Attention | token 聚合权重 | $\operatorname{softmax}(QK^T)V$ | 从哪些位置聚合 |
| Dynamic Conv | 卷积核参数 | $\sum_k\pi_k(x)W_k$ | 用什么核计算 |

### 7.2 三类自监督目标

| 方法 | 预测目标 | 正监督信号来源 | 主要风险 |
|---|---|---|---|
| Jigsaw | 排列类别 | 人工构造的空间代理标签 | 利用低层捷径 |
| SimCLR | 正样本在候选集中的匹配关系 | 同一图像的两次增强 | 增强假设错误、大 batch 依赖 |
| DINO | 教师软分布 | EMA 教师的跨视图输出 | 表示坍塌、超参数敏感 |
| MAE | 被遮挡 patch 像素 | 输入图像自身 | 偏重低层重建细节 |

### 7.3 必须能够独立完成的推理题

1. 为什么两个 $3\times3$ 卷积的感受野是 $5\times5$，但参数少于一个 $5\times5$ 卷积？
2. 从 $y=x+F(x)$ 推导 $\partial L/\partial x$，说明恒等项的作用。
3. 给定 `Cin=64, Cout=128, K=3, groups=32`，计算分组卷积参数量，并说明通道如何分组。
4. 给定 `[B, 2048, 60, 60]` 的 PSPNet 特征，写出四个池化分支各阶段形状。
5. 为什么可变形 $3\times3$ 卷积需要 18 个偏移通道？为什么要双线性插值？
6. 给定 `B=8, N=196, D=768, heads=12`，写出 Q、K、V 和注意力矩阵形状。
7. 证明“先混合卷积核再卷积”等价于“分别卷积再加权求和”。
8. SimCLR 中 $B$ 张原图为什么会产生 $2B-2$ 个负视图？
9. DINO 中 centering 和 sharpening 为什么需要相互制衡？
10. MAE 遮挡 75% patch 后，为什么编码器的注意力计算量会大幅下降？

## 七、最终总结

这组论文不是十二个彼此独立的知识点，而是一段连续的视觉学习史。第一阶段从 VGG 的“堆得更深”发展到 ResNet 的“先保证深网能训练”，再由 ResNeXt 探索更有效的容量扩展；第二阶段把关注点从分类骨干扩展到上下文、几何形变、全局关系和动态计算，并最终由 ConvNeXt 重新整合现代 CNN 设计；第三阶段改变训练信号，从人工代理任务走向对比关系、自蒸馏和掩码重建。

学完整条路线后，应形成两种能力：一是看到新结构时，能判断它改变了深度、宽度、连接、采样、上下文还是参数生成方式；二是看到新的自监督方法时，能判断它的正监督信号、避免坍塌机制、数据增强假设和下游评估方式。具备这两种分析框架后，继续阅读新的视觉论文就不再依赖死记模型名称，而能够把它放回已有技术演进中理解。
