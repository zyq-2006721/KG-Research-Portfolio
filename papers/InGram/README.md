# InGram
## 核心算法
1. 关系图构建：通过关系频率统计与归一化的得到关系和矩阵
2. 亲和度分桶：将结构亲和度等级转化为可学习的注意力偏置
3. 双GNN架构：生成关系表示，再利用关系辅助实体消息进行传播
4. 动态划分与随机化初始：让模型学习嵌入机制，而不是记忆固定嵌入

---
## 亲和度分桶设计

```mermaid
flowchart TD
    A[输入知识图谱] --> B[计算亲和度矩阵]
    B --> C[全局排序]
    C --> D[亲和度分桶]
    D --> E[获取对应桶偏置]
    F[关系隐藏向量] --> G[计算向量注意力分数]
    E --> H[注意力分数相加]
    G --> H
    H --> I[Softmax归一化]
    I --> J[消息加权聚合]
    J --> K[评分与损失计算]
    K -->|反向传播| E
```
### 桶设计（个人理解）
对于亲和度分桶的设计，我的理解是亲和度及按等级进行划分，得到了亲和度排名，可以实现不同的图谱中亲和度等级不变，从而缓解不桶图谱之间的尺度差异


### Affinity Binning（亲和度分桶）

#### 1. 分桶目的

不同知识图谱的规模、实体度数和关系分布存在差异，
导致亲和度的绝对数值可能存在较大差异。

InGram 通过对亲和度进行全局排序和等级划分，
将绝对数值转换为相对等级，从而缓解不同图谱之间的数值尺度差异。

#### 2. 分桶计算

```math
s(i,j)= \left\lceil \frac{\mathrm{rank}(a_{ij})\times B} {\mathrm{nnz}(A)} \right\rceil
```

其中：

- $a_{ij}$：关系之间的亲和度。
- $B$：桶的数量，属于超参数。
- $\mathrm{rank}(a_{ij})$：亲和度的全局降序排名。
- $\mathrm{nnz}(A)$：亲和矩阵中非零元素的数量。
- $s(i,j)$：关系对所属的桶编号。

桶编号越小，表示关系对的相对亲和度越高。

#### 3. 可学习的分桶偏置

为每个桶设置可学习的偏置参数：

```math
c_1,c_2,\ldots,c_B
```

将对应的偏置加入关系级注意力计算：

```math
\alpha_{ij}^{(l)} = \mathrm{Softmax}_j \left( e_{ij}^{(l)}+c_{s(i,j)}^{(l)} \right)
```

亲和度提供关系之间的结构关联信息，
桶偏置决定模型如何利用不同等级的亲和度信息。

同一个桶中的关系对共享偏置参数，
但由于关系向量产生的注意力分数不同，
最终的注意力权重不一定相同。

#### 4. 参数更新机制

| 对象          | 是否可学习 | 更新方式               |
| ------------- | ---------- | ---------------------- |
| 桶数量 B      | 否         | 人为设置               |
| 亲和矩阵 A    | 否         | 根据事实集重新计算     |
| 桶编号 s(i,j) | 否         | 根据亲和度排名重新划分 |
| 桶偏置 c      | 是         | 反向传播更新           |
| 注意力权重    | 由模型计算 | 每层前向传播重新计算   |

由于 InGram 使用动态划分机制，每个 Epoch 的事实集可能不同，
因此关系图、亲和度以及关系对所属的桶都可能发生变化。

但是桶的数量保持不变，桶偏置参数继承上一轮训练结果，
并通过反向传播继续优化。

#### 5. Training and Inference（训练与推理）

**Training：**

1. 动态划分事实集与监督集。
2. 构建关系图并计算亲和度。
3. 根据全局排名进行分桶。
4. 使用桶偏置进行注意力计算。
5. 通过损失函数和反向传播更新偏置参数。

**Inference：**

1. 根据新图谱的已知事实重新计算亲和度。
2. 重新进行全局排序与分桶。
3. 使用训练阶段学习好的桶偏置。
4. 进行消息传播与链接预测。

推理阶段不再更新桶偏置及 GNN 参数。

#### 6. Generalization（泛化原理）

模型学习的不是特定关系之间的亲和度数值，
而是如何利用不同亲和度等级的信息进行消息聚合。

因此，即使推理阶段出现全新的实体和关系，
仍然可以通过重新计算亲和度和分桶，
利用训练好的偏置参数辅助关系表示学习。

#### 7. Personal Thoughts（个人思考）

Advantages：

- 缓解不同知识图谱之间的亲和度数值尺度差异。
- 通过参数共享学习不同亲和度等级的重要程度。
- 不依赖训练阶段固定的关系类型。

Limitations：

- 同一个桶中的关系对共享偏置，可能损失细粒度亲和度信息。
- 亲和度接近的关系对可能被划分到不同的桶。
- 不同图谱中的相同亲和度等级不一定具有相同的结构意义。

Potential Improvement：

可以尝试使用连续的可学习函数代替离散分桶：

```math
\alpha_{ij} = \mathrm{Softmax}_j \left(e_{ij}+g_{\theta}(a_{ij})\right)
```

通过对照实验分析连续亲和度建模与离散分桶机制
对跨图谱泛化性能的影响。


---
## 5.4 Training Regime（训练策略）

为了提高模型的归纳泛化能力，InGram 采用了两种训练策略：

- Dynamic Split（动态划分）
- Random Re-initialization（随机重新初始化）

### 1. Dynamic Split（动态划分）

在每个 Epoch 开始时，将训练图谱中的三元组重新划分为事实集与监督集。

```math
\mathcal{E}_{tr}=\mathcal{F}_{tr}\cup\mathcal{T}_{tr}
```

```math
\mathcal{F}_{tr}\cap\mathcal{T}_{tr}=\varnothing
```

划分比例为：

```math
|\mathcal{F}_{tr}|:|\mathcal{T}_{tr}|=3:1
```

- $\mathcal{F}_{tr}$：用于构建关系图、生成实体和关系表示。
- $\mathcal{T}_{tr}$：用于三元组评分、负采样及损失计算。

划分时需要满足以下约束：

1. 事实集包含用于保持图谱连通性的生成树。
2. 事实集覆盖训练图谱中的所有关系类型。

**设计目的：**

- 增加训练过程中图结构的多样性。
- 减少模型对固定图结构的依赖。
- 提高模型的归纳泛化能力。

### 2. Random Re-initialization（随机重新初始化）

将每个特征向量进行随机初始化，可以实现模型不会依靠记忆嵌入进行更新向量，并且可以保证模型在不断优化

在每个 Epoch 开始时，使用 Xavier 初始化重新生成实体和关系的初始特征向量。

```math
x_k \leftarrow \mathrm{XavierInit}()
```

```math
\hat{x}_i \leftarrow \mathrm{XavierInit}()
```

通过可学习矩阵进行线性变换：

```math
z_k^{(0)}=Hx_k
```

```math
h_i^{(0)}=\hat{H}\hat{x}_i
```

其中：

- $x_k$：关系的初始特征向量。
- $\hat{x}_i$：实体的初始特征向量。
- $H,\hat{H}$：可学习的线性变换矩阵。

**注意：** 每轮重新初始化的是实体和关系的输入特征，而不是 GNN 的可学习参数。

**设计目的：**

避免模型记忆特定实体和关系的固定嵌入，使模型学习基于图结构生成嵌入表示的通用机制。

### 3. Summary

动态划分改变模型的输入图结构，随机重新初始化改变模型的输入特征。

两种训练策略共同促使模型学习具有可迁移性的嵌入生成机制，从而支持未知实体和未知关系的归纳推理。

### 4.训练流程图

```mermaid
flowchart TD
    A[Epoch 开始] --> B[动态划分三元组]
    B --> C[随机初始化实体和关系]
    C --> D[双 GNN 生成嵌入表示]
    D --> E[评分与损失计算]
    E --> F[反向传播与参数更新]
    F -->|Next Epoch| A
```

## 6. Experimental Results（实验结果）

### 6.1 Datasets and Baseline Methods（数据集与基线模型）

#### 1. Datasets

作者基于三个原始知识图谱构建了12个归纳式链接预测数据集。

| 原始数据集  | 简称 |
| ----------- | ---- |
| NELL-995    | NL   |
| Wikidata68K | WK   |
| FB15K237    | FB   |

每个知识图谱分别按照涉及未知关系的三元组比例构建四种数据集：

- 100%：全归纳场景
- 75%：半归纳场景
- 50%：半归纳场景
- 25%：半归纳场景

所有数据集均满足训练实体与推理实体互不相交：

```math
V_{tr}\cap V_{inf}=\varnothing
```

对于全归纳场景，还满足：

```math
R_{tr}\cap R_{inf}=\varnothing
```

注意：数据集名称中的百分比表示涉及新关系的三元组比例，而不是新关系类型的数量占比。

#### 2. Baseline Methods

论文选择14种已有方法进行对比，主要包括：

- 子图推理：GraIL、CoMPILE、SNRI、RMPI
- 逻辑规则学习：NeuralLP、DRUM
- 路径推理：NBFNet、RED-GNN
- 图神经网络：CompGCN、INDIGO
- 文本语义方法：BLP、QBLP、RAILD
- 锚点表示学习：NodePiece

实验统一使用32维的初始特征设置，并采用相同的推理数据划分。

---

### 6.2 Inductive Link Prediction（归纳式链接预测）

#### 1. Evaluation Metrics（评价指标）

**MR（Mean Rank）**

```math
MR=\frac{1}{N}\sum_{i=1}^{N}rank_i
```

**MRR（Mean Reciprocal Rank）**

```math
MRR=\frac{1}{N}\sum_{i=1}^{N}\frac{1}{rank_i}
```

**Hits@K**

表示正确实体在候选实体排序中进入前K名的比例。

- MR：越低越好。
- MRR：越高越好。
- Hits@10：越高越好。
- Hits@1：越高越好。

#### 2. 全归纳实验结果

以下为论文 Table 1 中的 MRR 数据。

| Dataset | 最优基线模型 | Baseline MRR | InGram MRR |
| ------- | ------------ | ------------ | ---------- |
| NL-100  | RMPI         | 0.220        | **0.309**  |
| WK-100  | RED-GNN      | 0.096        | **0.107**  |
| FB-100  | RED-GNN      | 0.121        | **0.223**  |

**实验结论：**

- InGram 在三个全归纳数据集上均取得最优表现。
- 关系级聚合能够有效辅助未知关系的表示学习。
- 模型具有较好的未知实体与未知关系推理能力。

#### 3. 半归纳实验结果

以 FB 系列数据集为例：

| Dataset | NBFNet    | RED-GNN | InGram    |
| ------- | --------- | ------- | --------- |
| FB-25   | **0.224** | 0.145   | 0.133     |
| FB-50   | **0.130** | 0.129   | 0.117     |
| FB-75   | 0.089     | 0.107   | **0.189** |
| FB-100  | 0.072     | 0.121   | **0.223** |

**实验分析：**

当已知关系占比较高时，NBFNet 等模型可以利用训练阶段学到的特定关系模式进行推理。

InGram 更侧重于学习可迁移的关系表示生成机制，因此在未知关系占比较高的实验中具有明显优势。

但不同数据集本身的结构也存在差异，不能将性能变化完全归因于未知关系比例。

---

### 6.3 Inductive Link Prediction with Known Relations

已知关系的归纳式链接预测。

实验条件：

```math
V_{tr}\cap V_{inf}=\varnothing
```

```math
R_{inf}\subseteq R_{tr}
```

即实体全部未知，但关系全部已知。

以下为论文 Table 3 的部分 MRR 数据。

| Model     | NL-0      | NELL-995-v1 |
| --------- | --------- | ----------- |
| GraIL     | 0.192     | 0.499       |
| RMPI      | 0.225     | 0.484       |
| NodePiece | 0.094     | 0.677       |
| NBFNet    | 0.263     | 0.613       |
| InGram    | **0.269** | **0.739**   |

**实验结论：**

InGram 不仅能够处理未知关系，在传统的归纳式链接预测场景中也具有较好的性能。

---

### 6.4 Ablation Studies（消融实验）

#### 1. 实验目的

通过删除或替换模型中的部分模块，分析各模块对模型性能的贡献。

#### 2. 消融实验结果

以下为论文 Table 4 中的 MRR 数据。

| Model               | NL-100    | WK-100    | FB-100    |
| ------------------- | --------- | --------- | --------- |
| Mean Aggregator     | 0.259     | 0.047     | 0.110     |
| Sum Aggregator      | 0.049     | 0.000     | 0.001     |
| Self-loop Vector    | 0.133     | 0.007     | 0.014     |
| w/o Dynamic Split   | 0.234     | 0.036     | 0.134     |
| w/o Relation Update | 0.235     | 0.057     | 0.183     |
| w/o Binning         | 0.209     | 0.070     | 0.142     |
| InGram              | **0.309** | **0.107** | **0.223** |

#### 3. Attention Mechanism（注意力机制）

将关系级聚合与实体级聚合中的注意力机制替换为平均聚合或求和聚合。

注意力聚合：

```math
h_i'=\sigma\left( \sum_{j\in N_i}\alpha_{ij}Wh_j \right)
```

平均聚合：

```math
h_i'=\sigma\left( \frac{1}{|N_i|} \sum_{j\in N_i}Wh_j \right)
```

求和聚合：

```math
h_i'=\sigma\left( \sum_{j\in N_i}Wh_j \right)
```

上述公式为简化表示。

**实验结论：**

注意力机制能够根据不同邻居的重要程度进行加权聚合，实验性能优于平均聚合与求和聚合。

但注意力权重不等于噪声识别结果，不能保证模型能够有效识别错误边。

#### 4. Self-loop Representation（自环关系表示）

原始模型通过相邻关系向量的平均聚合生成自环关系表示：

```math
\bar{z}_i=\frac{1}{n}\sum_{k=1}^{n}z_k
```

消融实验将其替换为独立的可学习自环向量：

```math
\bar{z}_i=z_{\mathrm{self}}
```

**实验结论：**

利用局部关系结构生成自环表示，比直接使用独立的可学习自环向量更加有效。

**个人思考：**

不同邻居关系的重要程度可能不同，可以尝试使用加权聚合代替平均聚合：

```math
\bar{z}_i=\sum_{k=1}^{n}\omega_{ik}z_k
```

```math
\sum_{k=1}^{n}\omega_{ik}=1
```

需要独立设计权重计算机制，避免与后续实体级注意力产生循环依赖。

该方法能否提高模型性能与噪声鲁棒性，需要进一步实验验证。

#### 5. Dynamic Split（动态划分）

原始模型在每个 Epoch 重新划分事实集与监督集：

```math
\mathcal{E}_{tr} =\mathcal{F}_{tr}^{(e)} \cup\mathcal{T}_{tr}^{(e)}
```

消融实验中固定划分结果，不再重新构建不同的事实集。

NL-100 的 MRR 变化：

```math
0.309\rightarrow0.234
```

**实验结论：**

动态划分能够增加训练过程中输入图结构的多样性，减少模型对固定图结构的依赖。

注意：论文没有在 Table 4 中单独验证随机重新初始化的贡献。

#### 6. Relation Update（关系更新）

消融实验取消关系级聚合中的关系表示更新。

实体级聚合不再使用经过关系 GNN 更新后的关系表示。

**实验结论：**

移除关系更新后，模型性能出现下降，说明关系层面的结构信息有助于实体表示学习。

该实验为双 GNN 架构的有效性提供了支持。

#### 7. Affinity Binning（亲和度分桶）

原始关系级注意力计算：

```math
\alpha_{ij} =\mathrm{Softmax}_j \left(e_{ij}+c_{s(i,j)}\right)
```

将分桶数量设置为：

```math
B=1
```

所有关系对使用相同的偏置参数。

由于 Softmax 对统一的加法偏置不敏感：

```math
\mathrm{Softmax}(x+c) =\mathrm{Softmax}(x)
```

因此消除了亲和度等级对注意力权重的直接影响，但仍然保留关系图的连接结构。

**实验结论：**

亲和度分桶可以为关系级聚合提供额外的结构信息，提高模型的表示学习能力。

---

### 6.5 Qualitative Analysis（定性分析）

作者通过可视化分桶偏置参数，分析关系亲和度对注意力机制的影响。

对于分桶数量：

```math
B=10
```

模型学习对应的偏置参数：

```math
c_1,c_2,\ldots,c_{10}
```

根据分桶规则：

- 桶编号越小，关系亲和度越高。
- 高亲和度关系对通常具有较大的注意力偏置。
- 低亲和度关系对通常具有较小的注意力偏置。

实验中偏置整体呈下降趋势，但并非严格单调递减。

作者还比较了不同分桶数量：

```math
B\in\{1,5,10\}
```

其中 B=10 在论文的实验设置下表现最好。

**实验结论：**

模型能够通过训练学习不同亲和度等级对关系聚合的影响，验证了亲和度分桶机制的有效性。

---

### 6.6 Personal Thoughts（个人思考）

#### 1. 语义信息利用不足

InGram 主要使用知识图谱中的结构信息，没有显式利用实体和关系的文本语义信息。

可以探索结构表示与语义表示相结合的方法。

#### 2. 噪声鲁棒性

虽然模型使用度归一化与注意力机制，但并没有显式识别和删除噪声边。

可以进一步研究：

- 关系图中的低价值边筛选。
- 消息传播过程中的噪声抑制。
- 自环关系表示的加权聚合。

#### 3. 跨图谱泛化能力

InGram 通过动态划分与随机重新初始化学习可迁移的嵌入生成机制。

但当训练图谱与推理图谱存在较大的结构分布差异时，模型的泛化性能仍值得进一步研究。

可以控制以下变量进行实验：

- 图谱边密度。
- 实体度数分布。
- 关系频率分布。
- 关系亲和度分布。
- 噪声三元组比例。

以上均为个人研究假设，需要通过文献调研和实验进一步验证，暂不认定为创新点。

## Conclusion and Future Work(结论与未来工作)

### Conclusion
作者研究了新实体与新关系同时出现的、更具挑战性且更贴近现实的全归纳场景，InGram能够为推理阶段才出现的实体和关系生成嵌入表示，并且仅依赖知图谱结构，不需要额外的实体和关系信息，也不需要复杂的语言模型

---
## 7. Limitations and Future Work（局限性与未来工作）

### 7.1 Limitations（局限性）

#### 1. Lack of Semantic Information（语义信息利用不足）

InGram 主要依赖知识图谱的结构信息进行推理，
没有显式利用实体和关系的文本描述、语义类别及类型信息。

当两个关系在语义上具有较强的关联性，但不存在共享实体时，
关系图可能无法建立两者之间的直接联系。

#### 2. Limitations of Relation Graph（关系图的局限性）

关系亲和矩阵具有对称性，难以直接表达关系之间的有向组合依赖。

同时，亲和度分桶将连续数值转换为离散等级，
可能造成细粒度结构信息的损失。

#### 3. Cross-domain Generalization（跨领域泛化）

虽然 InGram 支持未知实体和未知关系的全归纳推理，
但不同领域的知识图谱可能具有不同的结构分布、
关系语义和关系组合模式。

模型在跨领域场景下的泛化能力与稳定性仍需进一步验证。

#### 4. Noise Robustness（噪声鲁棒性）

模型通过度归一化和注意力机制调整信息的重要程度，
但缺少显式的噪声检测与可靠性评估机制。

错误三元组可能影响关系图构建，
并通过双 GNN 架构进一步影响实体与关系的嵌入表示。

#### 5. Known Relation Patterns（已知关系模式利用不足）

InGram 更侧重未知关系的泛化能力，
对已知关系特定推理模式的利用相对不足。

当已知关系占比较高时，模型不一定具有性能优势。

---

### 7.2 Future Work（作者提出的未来工作）

#### 1. Known Relation Pattern Learning

增强对已知关系特定推理模式的利用，
在未知关系泛化能力与已知关系推理能力之间取得平衡。

#### 2. Theoretical Analysis

进一步分析 InGram 的理论性质，
包括模型的表达能力和归纳表示学习机制。

#### 3. Hyper-relational Facts

将模型扩展至超关系事实，
处理包含时间、属性和其他限定信息的复杂知识表示。

#### 4. Bi-level and Hierarchical Structures

将模型扩展至双层及层次化知识图谱结构，
研究更加复杂的知识表示与推理任务。

#### 5. Noise Robustness

提高模型面对知识图谱中潜在噪声信息时的
预测鲁棒性与可靠性。

---

### 7.3 Personal Thoughts（个人研究思考）

在原论文基础上，可以进一步考虑以下研究方向：

1. Semantic Label-guided Reasoning（语义标签辅助推理）

   将语义信息转换为多标签或层次化标签，
   辅助关系表示学习和消息传播，
   弥补纯结构信息的不足。

2. Cross-domain Generalization（跨领域泛化）

   研究不同领域知识图谱之间的结构分布偏移，
   验证模型在未知领域中的迁移能力，
   探索更加稳定的关系表示学习机制。

3. Noise-aware Message Passing（噪声感知消息传播）

   通过语义约束、边可靠性评估、门控机制或关系图剪枝，
   抑制潜在噪声信息在双 GNN 架构中的传播。

4. Adaptive Affinity Modeling（自适应亲和度建模）

   探索连续亲和度建模或自适应分桶机制，
   减少离散分桶造成的信息损失，
   提高模型对不同图谱结构分布的适应能力。

以上为个人研究思考及潜在改进方向，
其有效性与创新性仍需通过文献调研和实验验证。

---

## 8. Limitations and Personal Thoughts（局限性与个人思考）


### 8.1 Semantic Information（语义信息）

#### Limitations

InGram 主要依赖知识图谱的结构信息生成关系与实体表示，
没有显式利用关系名称、文本描述以及实体类型等语义信息。

当两个关系在语义上相似，但缺少共享实体时，
原始关系图可能无法建立两者之间的直接关联。

#### Potential Improvement

尝试将语义信息转化为语义标签，
标记在关系图的节点上，辅助关系表示学习。

例如：

| Relation | Semantic Labels      |
| -------- | -------------------- |
| BornIn   | 人物、地理、出生事件 |
| LivedIn  | 人物、地理、居住状态 |
| FatherOf | 人物、亲属关系       |
| Treats   | 药物、疾病、治疗作用 |
| Inhibits | 抑制作用、生物机制   |

保留原始关系图的结构，在关系节点上增加语义属性。

##### 1. Semantic Initialization（语义辅助初始化）

原始初始化方式：

```math
z_i^{(0)}=Hx_i
```

改进后的初始化方式：

```math
z_i^{(0)}=H[x_i\|s_i]
```

其中：

- $x_i$：随机初始化特征。
- $s_i$：语义标签的编码向量。
- $H$：可学习的线性变换矩阵。

利用语义标签为关系表示提供额外的先验信息。

##### 2. Semantic Attention（语义辅助注意力）

原始注意力计算：

```math
\alpha_{ij}^{(l)} = \mathrm{Softmax}_j \left(e_{ij}^{(l)}+c_{s(i,j)}^{(l)}\right)
```

可以尝试引入语义关联分数：

```math
\alpha_{ij}^{(l)} = \mathrm{Softmax}_j \left( e_{ij}^{(l)} +c_{s(i,j)}^{(l)} +\lambda q_{ij} \right)
```

其中：

- $e_{ij}$：关系向量产生的注意力分数。
- $c_{s(i,j)}$：亲和度分桶偏置。
- $q_{ij}$：语义标签产生的关联分数。
- $\lambda$：语义信息的影响系数。

通过结构信息与语义信息共同辅助消息聚合。

#### Challenges

- 如何处理推理阶段出现的未知语义标签？
- 如何保证语义标签在不同领域之间具有可迁移性？
- 如何避免错误的语义标签引入额外噪声？
- 语义相似不一定意味着关系具有相同的推理功能。
- 如何处理缺少文本描述或语义标签的知识图谱？

可以考虑多标签表示、层次化标签以及预训练文本编码器。

需要进一步调研 SEMMA 等语义增强的全归纳推理方法，
避免将已有的语义融合设计直接认定为创新点。

---

### 8.2 Cross-domain Generalization（跨领域泛化）

#### Limitations

InGram 可以处理训练阶段未出现的实体和关系，
但全归纳能力并不等同于稳定的跨领域泛化能力。

不同领域的知识图谱可能存在以下差异：

- 实体度数分布。
- 关系频率分布。
- 图谱稀疏程度。
- 关系组合模式。
- 实体类型与关系语义。

可以将其描述为结构分布偏移：

```math
P_{\mathrm{train}}(G) \neq P_{\mathrm{test}}(G)
```

亲和度分桶可以缓解亲和度数值尺度的差异，
但无法保证消除所有结构分布偏移。

#### Potential Experiments

使用源领域知识图谱训练模型，
在不更新模型参数的情况下迁移至目标领域知识图谱。

例如：

General KG -> Medical KG

General KG -> Industrial KG

Medical KG -> General KG

通过 MRR、Hits@1 和 Hits@10 等指标，
分析模型在不同领域中的泛化性能。

研究不同结构分布对关系表示学习和实体表示学习的影响。

---

### 8.3 Noise Robustness（噪声鲁棒性）

#### Limitations

InGram 使用度归一化、亲和度分桶与 Softmax 注意力机制，
但缺少显式的噪声检测与边筛选模块。

注意力权重表示消息的相对重要程度，
并不能直接表示三元组的真实性或可靠性。

错误三元组可能影响频率矩阵和亲和度矩阵，
进一步影响关系级聚合与实体级聚合。

#### Noise Propagation

Noisy Triples
-> Frequency Matrix
-> Affinity Matrix
-> Relation Graph
-> Relation Embedding
-> Entity Embedding
-> Link Prediction

#### Potential Improvement

##### 1. Relation Graph Pruning（关系图剪枝）

根据结构关联程度、语义一致性或边可靠性，
对关系图中的低价值边进行筛选。

需要注意低亲和度不一定意味着噪声，
高亲和度也不能保证边的可靠性。

##### 2. Gated Message Passing（门控消息传播）

在原始注意力机制的基础上增加门控系数：

```math
g_{ij} = \mathrm{Sigmoid} \left(f_{\theta}(z_i,z_j,a_{ij})\right)
```

消息聚合方式：

```math
z_i^{(l+1)} = \sigma \left( \sum_{j\in N_i} \alpha_{ij}^{(l)} g_{ij}^{(l)} W^{(l)}z_j^{(l)} \right)
```

其中：

- $\alpha_{ij}$：消息的相对重要程度。
- $g_{ij}$：消息的通过程度。

需要设计有效的可靠性学习机制，
不能仅凭增加 Sigmoid 门控就认定模型具有降噪能力。

##### 3. Weighted Self-loop（加权自环）

原始自环关系表示：

```math
\bar{z}_i=\frac{1}{n}\sum_{k=1}^{n}z_k
```

尝试使用加权聚合：

```math
\bar{z}_i=\sum_{k=1}^{n}\omega_{ik}z_k
```

```math
\sum_{k=1}^{n}\omega_{ik}=1
```

降低低价值关系对自环表示的潜在影响。

#### Potential Experiments

在推理图谱的已知事实中注入不同比例的合成噪声，
保持测试查询不变，对比模型性能变化。

例如：

- Noise Ratio = 0%
- Noise Ratio = 5%
- Noise Ratio = 10%
- Noise Ratio = 20%

比较原始模型与改进模型的 MRR 下降程度，
验证改进方法的噪声鲁棒性。

---

### 8.4 Research Summary（研究思考总结）

目前值得关注的三个研究问题：

1. Semantic Information：如何利用语义标签辅助结构推理？
2. Cross-domain Generalization：如何缓解跨图谱结构分布偏移？
3. Noise Robustness：如何抑制不可靠信息在双 GNN 中的传播？

三个问题可以统一为：

Robust and Generalizable Relation Representation Learning
（鲁棒且具有泛化能力的关系表示学习）

后续需要通过文献调研、基线复现、受控实验以及消融实验，
确定具有实际研究价值的问题，而不是简单堆叠算法模块。

---
### 个人总结
对于本文，整体就是先将原知识图谱进行随机动态划分并且添加关系进行双向表示，通过频率矩阵E->度矩阵D->亲和矩阵A构建关系图，通过亲和度分桶进行全局排序，加上可学习的偏置通过关系层GNN及逆行传播与聚合，实现关系表示，再将关系表示进行传递到实体层GNN，通过关系表示+实体特征以及自环获得自身消息进行聚合获得实体表示，最终，得到关系表示与实体表示，进行嵌入向量投影，再进行预训练，预训练过程中，将负样本与正样本进行更新损失函数，反向传播更新参数得到预测实体表示，进行打分排序。

## InGram Overall Architecture（整体架构）

```mermaid
flowchart TD
    A["原始知识图谱 KG"] --> B["动态划分 Dynamic Split"]
    B --> C["事实集 Fact Set"]
    B --> D["监督集 Training Set"]

    C --> E["添加反向关系"]
    E --> F["频率矩阵 E_h, E_t"]
    F --> G["度矩阵 D_h, D_t"]
    G --> H["亲和矩阵 A"]
    H --> I["构建关系图 Relation Graph"]
    H --> J["亲和度排序与分桶"]

    K["关系特征 Xavier 初始化"] --> L
    I --> L
    J --> L

    subgraph RGNN["Relation-level GNN"]
        L["计算注意力分数"]
        L --> M["加入亲和度分桶偏置"]
        M --> N["Softmax 归一化"]
        N --> O["关系消息加权聚合"]
        O --> P["最终关系隐藏表示"]
    end

    Q["实体特征 Xavier 初始化"] --> R
    E --> R
    P --> R

    subgraph EGNN["Entity-level GNN"]
        R["实体与关系向量拼接"]
        R --> S["构建自环关系表示"]
        R --> T["计算注意力权重"]
        S --> T
        T --> U["实体消息加权聚合"]
        U --> V["最终实体隐藏表示"]
    end

    P --> W["关系嵌入线性投影"]
    V --> X["实体嵌入线性投影"]

    W --> Y["DistMult 三元组评分"]
    X --> Y
    D --> Z["正样本与负采样"]
    Z --> Y

    Y --> AA["Margin Ranking Loss"]
    AA --> AB["反向传播 Adam"]

    AB -.->|参数更新| RGNN
    AB -.->|参数更新| EGNN
    AB -.->|参数更新| W
    AB -.->|参数更新| X
    AB -.->|参数更新| Y
    AB -.->|Next Epoch| B

    classDef relation fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef entity fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef training fill:#ffedd5,stroke:#ea580c,color:#7c2d12
    classDef structure fill:#f1f5f9,stroke:#64748b,color:#334155

    class L,M,N,O,P,W relation
    class R,S,T,U,V,X entity
    class Y,Z,AA,AB training
    class A,B,C,D,E,F,G,H,I,J,K,Q structure
```
### 超关系事实介绍
在普通的三元组的基础上，加上时间、空间等的限信息，与语义标签的作用相似，但作用对象不同，该作用于一条具体事实。

例如：

| 核心三元组                 | 限定属性 | 属性值 |
| -------------------------- | -------- | ------ |
| 姚明，效力于，休斯敦火箭队 | 开始时间 | 2002年 |
| 姚明，效力于，休斯敦火箭队 | 结束时间 | 2011年 |
| 姚明，效力于，休斯敦火箭队 | 场上位置 | 中锋   |

```mermaid
flowchart TD
    A["姚明"] --> B["效力于"]
    B --> C["休斯敦火箭队"]
    B -.-> D["开始时间：2002年"]
    B -.-> E["结束时间：2011年"]
    B -.-> F["场上位置：中锋"]
```


## 8. Reproduction Experiment（复现实验）

### 8.1 Experimental Environment（实验环境）

| Environment         | Configuration                      |
| ------------------- | ---------------------------------- |
| Operating System    | Windows                            |
| GPU                 | NVIDIA GeForce RTX 5060 Laptop GPU |
| VRAM                | 8 GB                               |
| Python              | 3.12.7                             |
| PyTorch             | 2.12.0.dev20260408+cu128           |
| CUDA                | 12.8                               |
| IDE                 | Visual Studio Code                 |
| Virtual Environment | ingram_env                         |

Official Repository:

https://github.com/bdi-lab/InGram

Paper:

https://proceedings.mlr.press/v202/lee23c.html

---

### 8.2 Dataset（数据集）

本次实验使用 InGram 官方提供的 NL-100 数据集。

NL-100 属于全归纳知识图谱补全场景，
推理阶段的实体与关系均未在训练阶段出现。

#### Dataset Statistics

| Dataset         | Entities | Relations | Triplets |
| --------------- | -------: | --------: | -------: |
| Training Graph  |     1258 |        55 |     7832 |
| Inference Graph |     1709 |        53 |     3964 |

#### Dataset Split

| File      | Triplets | Function           |
| --------- | -------: | ------------------ |
| train.txt |     7832 | 模型训练           |
| msg.txt   |     2378 | 推理阶段的已知事实 |
| valid.txt |      793 | 验证集             |
| test.txt  |      793 | 测试集             |

训练阶段采用动态划分机制，将训练三元组按照
3:1 的目标比例划分为事实集与监督集。

- Fact Set：用于关系图构建与双 GNN 消息传播。
- Supervision Set：用于正负样本评分和损失计算。

推理阶段使用 msg.txt 构建新的关系图，
分别利用 valid.txt 和 test.txt 进行验证与测试。

---

### 8.3 Code Compatibility（代码兼容性修改）

由于原论文使用的 Python、PyTorch 和 NumPy 版本较旧，
本次复现需要进行两处代码兼容性修改。

#### 1. PyTorch Data Type

File: utils.py

Function: generate_neg()

Error:

RuntimeError: Index put requires the source and
destination dtypes match.

原始代码：

```python
neg_triplets = triplets.unsqueeze(dim=1).repeat(1,num_neg,1)
```

修改后：

```python
neg_triplets = triplets.long().unsqueeze(dim=1).repeat(1,num_neg,1)
```

原因：

原始三元组张量与随机负采样索引的数据类型不同，
通过 long() 将负采样三元组统一为 int64 类型。

#### 2. NumPy Compatibility

File: utils.py

Function: get_metrics()

Error:

AttributeError: module 'numpy' has no attribute 'int'.

原始代码：

```python
rank = np.array(rank, dtype = np.int)
```

修改后：

```python
rank = np.array(rank, dtype = np.int64)
```

原因：

新版 NumPy 已移除 np.int，需要使用明确的整数类型。

以上修改仅用于解决软件版本兼容性问题，
未改变 InGram 原有的模型结构及算法逻辑。

---

### 8.4 Hyperparameters（实验参数）

本次正式实验采用官方代码的默认模型配置，
将验证间隔设置为500轮。

| Hyperparameter             |  Value |
| -------------------------- | -----: |
| Entity Initial Dimension   |     32 |
| Relation Initial Dimension |     32 |
| Entity Hidden Dimension    |    256 |
| Relation Hidden Dimension  |    128 |
| Relation GNN Layers        |      2 |
| Entity GNN Layers          |      2 |
| Attention Heads            |      8 |
| Affinity Bins              |     10 |
| Negative Samples           |     10 |
| Margin                     |    2.0 |
| Learning Rate              | 0.0005 |
| Optimizer                  |   Adam |
| Training Epochs            |  10000 |
| Validation Interval        |    500 |
| Fact Set Ratio             |   0.75 |

注：官方训练代码默认随机种子为0，本次未主动修改随机种子。

本次采用的是官方默认模型参数，
不一定与论文中 NL-100 的最优超参数完全一致。

---

### 8.5 Preliminary Experiments（预备实验）

在正式实验之前，首先降低隐藏层维度、
注意力头数及负采样数量，验证模型能否正常运行。

#### Lightweight Configuration

| Hyperparameter            | Value |
| ------------------------- | ----: |
| Entity Hidden Dimension   |   128 |
| Relation Hidden Dimension |    64 |
| Attention Heads           |     4 |
| Negative Samples          |     5 |
| Affinity Bins             |    10 |

#### Preliminary Results

| Epochs |   Loss |    MR |   MRR | Hits@10 | Hits@1 |
| -----: | -----: | ----: | ----: | ------: | -----: |
|     10 | 1.8953 |     - |     - |       - |      - |
|    100 | 1.5479 | 536.6 | 0.011 |   0.018 |  0.003 |
|   1000 | 0.5191 | 178.8 | 0.174 |   0.328 |  0.093 |

以上为不同独立训练实验的最终验证结果，
并非同一次训练的连续记录。

#### 1000 Epoch Training Results

| Epoch |   Loss |    MR |   MRR | Hits@10 | Hits@1 |
| ----: | -----: | ----: | ----: | ------: | -----: |
|   200 | 1.7823 | 453.7 | 0.035 |   0.076 |  0.012 |
|   400 | 0.6089 | 348.6 | 0.050 |   0.102 |  0.019 |
|   600 | 0.6145 | 231.8 | 0.106 |   0.195 |  0.055 |
|   800 | 0.5281 | 186.2 | 0.175 |   0.299 |  0.111 |
|  1000 | 0.5191 | 178.8 | 0.174 |   0.328 |  0.093 |

实验结果表明，随着训练轮数增加，
Loss 整体下降，链接预测性能逐渐提高。

通过预备实验验证了以下模块能够正常运行：

- Dynamic Split
- Relation Graph Construction
- Affinity Binning
- Relation-level GNN
- Entity-level GNN
- Negative Sampling
- Backpropagation
- Evaluation

---

### 8.6 Formal Training（正式训练）

恢复官方默认模型配置，进行10000轮完整训练。

#### Training Command

```powershell
python train.py --data_name NL-100 --exp baseline10000 -e 10000 -v 500 2>&1 | Tee-Object -FilePath baseline10000.log
```

#### Training Statistics

| Indicator              |      Result |
| ---------------------- | ----------: |
| Training Epochs        |       10000 |
| Training Time          | 13 min 45 s |
| Average Training Speed |  12.12 it/s |
| Final Loss             |      0.3811 |
| Validation Interval    |         500 |
| Number of Evaluations  |          20 |
| Best Epoch             |        5000 |
| Best Validation MRR    |       0.321 |

#### Validation Results

|    Epoch | Validation MRR |
| -------: | -------------: |
|      500 |          0.089 |
|     1000 |          0.205 |
|     1500 |          0.221 |
|     2000 |          0.225 |
|     2500 |          0.200 |
|     3000 |          0.266 |
|     3500 |          0.243 |
|     4000 |          0.257 |
|     4500 |          0.276 |
| **5000** |      **0.321** |
|     5500 |          0.288 |
|     6000 |          0.239 |
|     6500 |          0.231 |
|     7000 |          0.263 |
|     7500 |          0.262 |
|     8000 |          0.265 |
|     8500 |          0.229 |
|     9000 |          0.274 |
|     9500 |          0.265 |
|    10000 |          0.249 |

#### Validation MRR Curve

```mermaid
xychart-beta
    title "InGram NL-100 Validation MRR"
    x-axis "Epoch" [500,1000,1500,2000,2500,3000,3500,4000,4500,5000,5500,6000,6500,7000,7500,8000,8500,9000,9500,10000]
    y-axis "MRR" 0 --> 0.35
    line [0.089,0.205,0.221,0.225,0.200,0.266,0.243,0.257,0.276,0.321,0.288,0.239,0.231,0.263,0.262,0.265,0.229,0.274,0.265,0.249]
```

#### Training Analysis

在500至3000轮之间，模型的 MRR 整体快速提高，
说明模型逐渐学习到有效的图结构表示与聚合机制。

在3000至5000轮之间，模型继续学习，
并在第5000轮达到最佳验证集 MRR。

在5000至10000轮之间，验证集性能出现一定波动，
但未超过第5000轮的结果。

可能的影响因素包括：

- 动态事实集与监督集划分。
- 实体与关系特征的随机初始化。
- 训练后期潜在的过拟合现象。

仅根据当前曲线无法确定性能波动的具体原因。

#### Final Validation Results

| Metric  | Epoch 10000 |
| ------- | ----------: |
| Loss    |      0.3811 |
| MR      |        99.3 |
| MRR     |       0.249 |
| Hits@10 |       0.425 |
| Hits@1  |       0.165 |

---

### 8.7 Model Selection（模型选择）

根据验证集 MRR 选择最优模型，
而不是直接选择最后一轮训练得到的模型。

```math
e^*=\mathrm{argmax}_{e\in E_{\mathrm{val}}}
\mathrm{MRR}_{\mathrm{val}}(e)
```

其中：

- $e^*$：最优模型对应的训练轮次。
- $E_{\mathrm{val}}$：所有进行验证的训练轮次集合。

本次实验：

```math
e^*=5000
```

```math
\mathrm{MRR}_{\mathrm{val}}=0.321
```

因此选择第5000轮保存的模型检查点进行独立测试。

---

### 8.8 Testing（测试实验）

测试阶段不再更新模型参数。

根据目标图谱中的已知事实重新构建关系图，
使用训练完成的模型生成新实体和新关系的表示，
最终完成链接预测。

#### Test Command

```powershell
python test.py --data_name NL-100 --exp baseline10000 -e 10000 -v 500 --target_epoch 5000
```

#### Test Results

| Metric  | Result |
| ------- | -----: |
| MR      |  111.2 |
| MRR     |  0.313 |
| Hits@10 |  0.518 |
| Hits@1  |  0.204 |

其中：

- MR：正确实体的平均排名。
- MRR：正确实体排名倒数的平均值。
- Hits@10：正确实体排名进入前10的比例。
- Hits@1：正确实体排名第一的比例。

测试结果表明，约51.8%的预测目标能够进入前10名，
约20.4%的预测目标能够排名第一。

---

### 8.9 Comparison with Original Paper（与原论文对比）

Dataset: NL-100

Reference: InGram, Table 1.

| Metric    | Original Paper | Reproduction | Difference |
| --------- | -------------: | -----------: | ---------: |
| MR ↓      |       **92.6** |        111.2 |      +18.6 |
| MRR ↑     |          0.309 |    **0.313** |     +0.004 |
| Hits@10 ↑ |          0.506 |    **0.518** |     +0.012 |
| Hits@1 ↑  |      **0.212** |        0.204 |     -0.008 |

#### Performance Comparison

```mermaid
xychart-beta
    title "Original Paper vs Reproduction"
    x-axis ["MRR","Hits@10","Hits@1"]
    y-axis "Score" 0 --> 0.6
    bar [0.309,0.506,0.212]
    bar [0.313,0.518,0.204]
```

第一组柱状图为原论文结果，第二组为本次复现结果。

#### Result Analysis

本次复现实验的 MRR 为0.313，
与原论文的0.309相差0.004。

相对于原论文：

- MRR 提高约1.29%。
- Hits@10 提高1.2个百分点。
- Hits@1 下降0.8个百分点。
- MR 高于原论文，表示平均排名有所下降。

整体实验结果与原论文较为接近。

可能造成实验差异的因素包括：

- Python、PyTorch 和 NumPy 版本差异。
- GPU 硬件环境差异。
- 验证间隔差异（论文200轮，本次500轮）。
- 超参数配置差异。
- 随机初始化与训练过程中的随机性。

由于目前仅进行了一次正式实验，
不能据此认为复现模型的性能超过原论文。

---

### 8.10 Experiment Summary（实验总结）

本次实验成功完成了 InGram 在 NL-100 数据集上的复现。

主要完成内容：

1. 配置 Python、PyTorch 与 CUDA 环境。
2. 解决官方代码的软件版本兼容性问题。
3. 跑通关系图构建与双 GNN 消息传播。
4. 完成低资源配置下的预备实验。
5. 完成官方默认模型配置下的10000轮训练。
6. 根据验证集 MRR 选择最优模型。
7. 完成独立测试集的链接预测评估。
8. 将复现结果与原论文进行比较。

实验验证了 RTX 5060 Laptop GPU（8 GB VRAM）
能够完成 InGram 在 NL-100 数据集上的训练与测试。

本次复现结果与原论文较为接近，
可以作为后续算法分析与改进实验的初步基线。

---

### 8.11 Future Experiments（后续实验）

后续计划：

- 使用不同随机种子重复实验，统计均值与标准差。
- 扩展至 NL-75、NL-50 和 NL-25 数据集。
- 尝试 WK 和 FB 系列数据集。
- 分析不同图谱结构分布对泛化性能的影响。
- 进行亲和度分桶消融实验。
- 探索语义标签辅助关系表示学习。
- 探索噪声感知的关系图构建与消息传播。

在开展算法改进之前，需要进一步阅读源码，
将代码实现与论文中的数学公式进行对应，
建立稳定且可重复的基线实验。

### Reproduction Status

- [x] Paper Reading
- [x] Environment Configuration
- [x] Source Code Download
- [x] Compatibility Modification
- [x] Preliminary Training
- [x] Formal Training
- [x] Model Selection
- [x] NL-100 Testing
- [x] Results Comparison
- [ ] Multi-seed Experiments
- [ ] Other Dataset Experiments
- [ ] Source Code Analysis
- [ ] Algorithm Improvement

### 个人学习
*重点*：总结在第一次跑实验的学习内容
NL-100：100即三元组中涉及的未知关系的三元组的比例，NL-100是一套完整的全归纳实验数据

在NL-100中，包含训练集、验证集、测试集
训练中含有事实集和监督集
事实：进行训练模型中亲和度等、进行GNN消息传播、构建图谱等
监督集：用于计算损失函数和更新模型参数
训练集：学习模型参数
验证集：选择最优模型
测试集：评估最终泛化能力
流程：训练集学习模型参数->验证集选择模型->测试集评价模型
