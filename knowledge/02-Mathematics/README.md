
# Double Equivariance（双重等变性）

> **Category:** Mathematics / Graph Neural Networks
>
> **Keywords:** Permutation, Invariance, Equivariance, Fully-inductive Learning
>
> **Related Papers:** ISDEA, MTDEA, ULTRA

## Table of Contents

- [1. Overview](#1-overview)
- [2. Invariance and Equivariance](#2-invariance-and-equivariance)
- [3. Entity Permutation Equivariance](#3-entity-permutation-equivariance)
- [4. Relation Permutation Equivariance](#4-relation-permutation-equivariance)
- [5. Double Equivariance](#5-double-equivariance)
- [6. Numerical Example](#6-numerical-example)
- [7. Application in ULTRA](#7-application-in-ultra)
- [8. Generalization](#8-generalization)
- [9. Limitations](#9-limitations)
- [10. Personal Understanding](#10-personal-understanding)
- [11. References](#11-references)

---

## 1. Overview

双重等变性（Double Equivariance）是知识图谱全归纳推理中的重要理论概念，
用于描述模型在实体和关系同时发生置换时所应满足的性质。

对于知识图谱：

```math
G=(V,R,E)
```

其中：

- $V$：实体集合。
- $R$：关系集合。
- $E$：三元组集合。

传统图神经网络主要关注实体或节点的置换等变性。

然而，知识图谱属于多关系图，
除了实体编号可以发生变化之外，关系编号也可以发生变化。

因此，需要同时考虑：

- Entity Permutation Equivariance（实体置换等变性）
- Relation Permutation Equivariance（关系置换等变性）

二者共同构成双重等变性的核心思想。

---

## 2. Invariance and Equivariance

### 2.1 Invariance（不变性）

如果对输入进行某种变换后，模型输出保持不变，
则称模型对该变换具有不变性。

```math
f(T(x))=f(x)
```

其中：

- $x$：原始输入。
- $T$：输入变换。
- $f$：模型或函数。

例如，求和聚合函数：

```math
f(x_1,x_2,x_3)=x_1+x_2+x_3
```

交换输入顺序：

```math
f(x_3,x_1,x_2)=x_3+x_1+x_2
```

由于求和结果保持不变，因此 Sum 聚合具有置换不变性。

### 2.2 Equivariance（等变性）

如果输入发生变换之后，输出也发生相应的变换，
则称模型对该变换具有等变性。

```math
f(T(x))=T(f(x))
```

例如，原始节点特征为：

```math
X=
\begin{bmatrix}
x_A\\
x_B\\
x_C
\end{bmatrix}
```

交换节点 A 与节点 C 的排列顺序：

```math
X'=
\begin{bmatrix}
x_C\\
x_B\\
x_A
\end{bmatrix}
```

模型输出也应当发生相应的排列变化。

### 2.3 Comparison

| Property     | Mathematical Definition | Meaning                |
| :----------- | :---------------------- | :--------------------- |
| Invariance   | $f(T(x))=f(x)$          | 输入变化，输出不变     |
| Equivariance | $f(T(x))=T(f(x))$       | 输入变化，输出相应变化 |

> [!IMPORTANT]
> 等变性并不要求模型输出完全不变，
> 而是要求输出与输入保持一致的变换关系。

---

## 3. Entity Permutation Equivariance

### 3.1 Definition

实体置换等变性是指：

当图谱中的实体重新编号时，
模型生成的实体表示应当按照相同方式重新排列。

实体编号本身不应影响实体在图谱中的结构角色。

### 3.2 Mathematical Principle

设：

- $X$：节点特征矩阵。
- $A$：图的邻接矩阵。
- $P$：实体置换矩阵。

实体重新编号后：

```math
X'=PX
```

```math
A'=PAP^T
```

如果模型满足实体置换等变性，则：

```math
f(PX,PAP^T)=Pf(X,A)
```

对于多关系图，上述邻接矩阵变换可以分别应用于每种关系的邻接矩阵。

### 3.3 Graph Example

原始知识图谱：

```mermaid
flowchart LR
    A((A)) -->|r1| B((B))
    B -->|r2| C((C))
```

对实体进行重新编号：

| Original Entity | New Entity ID |
| :-------------: | :-----------: |
|        A        |       3       |
|        B        |       1       |
|        C        |       2       |

置换后的知识图谱：

```mermaid
flowchart LR
    A((3)) -->|r1| B((1))
    B -->|r2| C((2))
```

虽然实体编号发生了变化，
但实体之间的连接关系和结构角色没有发生变化。

### 3.4 Application

GCN、GAT 以及标准消息传播图神经网络，
通常可以在参数共享、邻居聚合具有置换不变性等条件下，
实现节点置换等变性。

---

## 4. Relation Permutation Equivariance

### 4.1 Definition

关系置换等变性是指：

当知识图谱中的关系类型进行重新编号时，
模型输出应当根据关系的置换发生对应的变化。

模型不应依赖关系的具体编号来判断其结构作用。

### 4.2 Graph Example

原始知识图谱：

```mermaid
flowchart LR
    A((A)) -->|r1| B((B))
    B -->|r2| C((C))
```

交换两种关系的编号：

```math
\tau(r_1)=r_2
```

```math
\tau(r_2)=r_1
```

置换后的知识图谱：

```mermaid
flowchart LR
    A((A)) -->|r2| B((B))
    B -->|r1| C((C))
```

这里的置换是对关系标识进行一致的重新编号，
并不是在保留原有语义的情况下任意替换真实关系。

例如，不能直接将医学图谱中的治疗关系替换为致病关系，
然后要求模型仍然产生相同预测。

### 4.3 Mathematical Principle

设关系表示矩阵为：

```math
Z=
\begin{bmatrix}
z_{r_1}\\
z_{r_2}\\
\vdots\\
z_{r_m}
\end{bmatrix}
```

关系置换矩阵为：

```math
Q\in\mathbb{R}^{m\times m}
```

其中 $m$ 为关系数量。

记关系置换后的图谱为 $\tau(G)$。

如果非条件化关系编码函数满足关系置换等变性，则：

```math
f_r(\tau(G))=Qf_r(G)
```

如果关系编码函数依赖查询关系 $q$，
那么查询关系也必须同步置换：

```math
f_r(\tau(G),\tau(q))
=
Qf_r(G,q)
```

### 4.4 Motivation

传统知识图谱嵌入模型通常为每种关系学习独立的参数向量。

当推理阶段出现新关系时，
模型无法直接从原有关系嵌入矩阵中获取对应表示。

关系置换等变性的设计思想要求模型减少对固定关系标识的依赖，
更多地利用关系之间的结构信息生成关系表示。

---

## 5. Double Equivariance

### 5.1 Definition

双重等变性是指模型同时满足：

1. 实体置换等变性。
2. 关系置换等变性。

即实体编号和关系编号同时发生置换时，
模型的输出也按照对应的规则发生变化。

### 5.2 Knowledge Graph Transformation

设原始知识图谱为：

```math
G=(V,R,E)
```

定义实体置换函数：

```math
\pi:V\rightarrow V
```

定义关系置换函数：

```math
\tau:R\rightarrow R
```

对于任意三元组：

```math
(h,r,t)\in E
```

经过实体和关系置换后得到：

```math
(\pi(h),\tau(r),\pi(t))
```

因此，置换后的三元组集合为：

```math
E'=
\{
(\pi(h),\tau(r),\pi(t))
\mid
(h,r,t)\in E
\}
```

记置换后的图谱为：

```math
G'=T_{\pi,\tau}(G)
```

### 5.3 Mathematical Representation

设知识图谱的三元组表示张量为：

```math
F(G)\in
\mathbb{R}^{n\times m\times n\times d}
```

其中：

- $n$：实体数量。
- $m$：关系数量。
- $d$：表示向量维度。

双重等变性要求：

```math
F(G')_{\pi(h),\tau(r),\pi(t)}
=
F(G)_{h,r,t}
```

也就是说，置换后的三元组与原始三元组在对应位置上，
具有一致的表示。

### 5.4 Link Prediction Formulation

对于链接预测评分函数：

```math
s_G(h,r,t)
```

双重等变的评分张量应当满足：

```math
s_{G'}(\pi(h),\tau(r),\pi(t))
=
s_G(h,r,t)
```

需要注意：

- 对整个评分张量而言，输出按照实体和关系的置换重新排列。
- 对同步置换后的对应三元组而言，其标量评分保持不变。

### 5.5 Overall Structure

```mermaid
flowchart TD
    A["Original Knowledge Graph"] --> B["Entity Permutation"]
    A --> C["Relation Permutation"]

    B --> D["Permuted Knowledge Graph"]
    C --> D

    A --> E["Shared Model"]
    D --> F["Shared Model"]

    E --> G["Original Representation"]
    F --> H["Permuted Representation"]

    G --> I["Consistent Transformation"]
    H --> I
```

两个模型框表示使用同一个具有共享参数的模型，
而不是分别训练两个不同的模型。

---

## 6. Numerical Example

### 6.1 Original Knowledge Graph

假设原始图谱中存在两个已知三元组：

```math
(A,r_1,B)
```

```math
(B,r_2,C)
```

关系结构如下：

```mermaid
flowchart LR
    A((A)) -->|r1| B((B))
    B -->|r2| C((C))
```

### 6.2 Entity and Relation Permutation

定义实体置换：

| Original Entity | New ID |
| :-------------: | :----: |
|        A        |   3    |
|        B        |   1    |
|        C        |   2    |

定义关系重新编号：

| Original Relation | New ID |
| :---------------: | :----: |
|        r1         |   r5   |
|        r2         |   r7   |

这里使用不同名称说明一致重命名，
它与固定编号集合上的置换具有相同的直观含义。

经过变换后：

```math
(3,r_5,1)
```

```math
(1,r_7,2)
```

```mermaid
flowchart LR
    A((3)) -->|r5| B((1))
    B -->|r7| C((2))
```

### 6.3 Representation Consistency

假设原模型生成的实体表示为：

| Entity | Representation |
| :----: | :------------- |
|   A    | [0.2, 0.5]     |
|   B    | [0.8, 0.1]     |
|   C    | [0.4, 0.6]     |

当图谱、查询以及相关输入特征均同步置换时，
对应实体的输出表示应该保持一致。

| New Entity ID | Representation |
| :-----------: | :------------- |
|       1       | [0.8, 0.1]     |
|       2       | [0.4, 0.6]     |
|       3       | [0.2, 0.5]     |

可以发现，表示的排列顺序发生了变化，
但是每个对应实体的表示没有因为编号变化而发生改变。

假设原始模型对某个待预测三元组的评分为：

```math
s_G(A,r_2,C)=0.85
```

那么对于对应的置换图谱：

```math
s_{G'}(3,r_7,2)=0.85
```

以上数值均为说明双重等变性的假设性示例。

---

## 7. Application in ULTRA

### 7.1 Motivation

ULTRA 的研究目标是使模型能够迁移到具有任意实体和关系词表的知识图谱。

为了减少模型对具体实体与关系编号的依赖，
ULTRA 采用关系交互图与查询条件化表示。

### 7.2 Fundamental Relation Interactions

ULTRA 将关系之间的交互抽象为四种基本类型：

```math
R_{\mathrm{fund}}
=
\{
\mathrm{h2h},
\mathrm{h2t},
\mathrm{t2h},
\mathrm{t2t}
\}
```

| Interaction | Full Name    | Meaning            |
| :---------: | :----------- | :----------------- |
|     h2h     | Head-to-Head | 共享头实体         |
|     h2t     | Head-to-Tail | 头实体与尾实体相同 |
|     t2h     | Tail-to-Head | 尾实体与头实体相同 |
|     t2t     | Tail-to-Tail | 共享尾实体         |

对于原始图谱：

```math
A\xrightarrow{r_1}B\xrightarrow{r_2}C
```

可以构建关系交互：

```math
r_1\xrightarrow{\mathrm{t2h}}r_2
```

当实体和关系重新编号后：

```math
3\xrightarrow{r_5}1\xrightarrow{r_7}2
```

对应关系交互为：

```math
r_5\xrightarrow{\mathrm{t2h}}r_7
```

虽然实体与关系的标识发生变化，
但基本关系交互类型保持不变。

这就是 ULTRA 利用关系结构进行参数共享的重要依据。

### 7.3 Conditional Relation Representations

ULTRA 使用 Labeling Trick 对查询关系进行初始化：

```math
z_{v|q}^{(0)}
=
\begin{cases}
\mathbf{1}_d, & v=q\\
\mathbf{0}_d, & v\neq q
\end{cases}
```

初始化过程仅依赖当前节点是否为查询关系，
而不依赖具体的关系编号。

当关系发生置换时，
查询关系也随之发生置换。

因此，初始化特征矩阵会按照相同方式重新排列。

关系级 GNN 可以表示为：

```math
R_q=f_{\theta_r}(G_r,q)
```

在一致的关系置换下，其输出满足相应的排列关系：

```math
R'_{\tau(q)}=QR_q
```

其中 $Q$ 为关系置换矩阵。

### 7.4 Entity-level Representations

ULTRA 使用第一个 GNN 生成的关系表示，
初始化第二个 GNN 中的查询头实体：

```math
h_{v|u}^{(0)}
=
\begin{cases}
R_q[q], & v=u\\
\mathbf{0}_d, & v\neq u
\end{cases}
```

其中：

- $u$：查询头实体。
- $q$：查询关系。
- $R_q[q]$：查询关系对应的条件化表示。

然后利用关系表示与图谱结构进行消息传播，
生成查询条件化的实体表示。

对于同步置换后的图谱及查询：

```math
H'_{\pi(u),\tau(q)}
=
PH_{u,q}
```

其中 $P$ 为实体置换矩阵。

### 7.5 Architectural Design

```mermaid
flowchart TD
    A["Original Knowledge Graph"] --> B["Relation Graph Construction"]
    B --> C["Four Fundamental Interactions"]

    Q["Query Relation"] --> D["Labeling Trick"]
    C --> E["Relation-level GNN"]
    D --> E

    E --> F["Conditional Relation Representations"]

    F --> G["Entity-level GNN"]
    A --> G
    H["Query Head Entity"] --> G

    G --> I["Conditional Entity Representations"]
    I --> J["Link Prediction"]
```

ULTRA 的设计符合双重等变性的基本思想：

- 不依赖固定实体嵌入矩阵。
- 不依赖固定关系嵌入矩阵。
- 使用与查询角色相关的初始化。
- 使用具有统一定义的基本关系交互。
- 利用共享参数进行消息传播。
- 根据目标图谱重新生成实体和关系表示。

严格的等变性结论仍需建立在建图、初始化、
消息传播和评分过程均满足相应变换性质的基础上。

---

## 8. Generalization

### 8.1 Parameter Transfer

双重等变性有助于模型减少对具体实体和关系标识的依赖。

模型训练阶段学习共享参数：

```math
\theta=\{\theta_r,\theta_e,\theta_s\}
```

其中：

- $\theta_r$：关系级 GNN 参数。
- $\theta_e$：实体级 GNN 参数。
- $\theta_s$：评分网络参数。

迁移到新图谱时，
模型可以使用相同参数重新生成表示。

```math
R_{\mathrm{new},q}
=
f_{\theta_r}(G_{\mathrm{new}}^r,q)
```

```math
H_{\mathrm{new},u,q}
=
g_{\theta_e}
(G_{\mathrm{new}},R_{\mathrm{new},q},u)
```

因此，模型迁移的是表示生成机制，
而不是训练图谱中已有的实体与关系表示。

### 8.2 Double Equivariance vs Generalization

| Property | Double Equivariance  | Cross-graph Generalization |
| :------- | :------------------- | :------------------------- |
| 研究对象 | 实体与关系置换       | 不同知识图谱               |
| 结构变化 | 置换前后结构保持一致 | 结构可能发生变化           |
| 实体数量 | 置换前后相同         | 可能不同                   |
| 关系数量 | 置换前后相同         | 可能不同                   |
| 主要目标 | 保持输出变换的一致性 | 保持有效的推理能力         |
| 性质     | 数学与架构性质       | 理论与实验性能问题         |

> [!IMPORTANT]
> 双重等变性不等于跨图谱泛化能力。
>
> 它是支持全归纳推理的重要理论性质，
> 但不能单独保证模型在任意未知图谱上取得良好性能。

---

## 9. Limitations

### 9.1 Distribution Shift

双重等变性主要考虑实体与关系重新编号，
而不会直接解决不同图谱之间的结构分布差异。

例如：

- 实体度分布变化。
- 关系频率变化。
- 图谱规模变化。
- 图谱稀疏程度变化。
- 关系交互分布变化。

### 9.2 Structural Symmetry

如果不同实体或关系在图谱中具有完全对称的结构角色，
仅依赖结构的等变模型可能难以区分它们。

查询条件化表示可以打破部分结构对称性，
但不能保证消除所有不可区分情况。

### 9.3 Semantic Information

结构相似并不意味着语义相同。

例如：

```math
\mathrm{Person}
\xrightarrow{\mathrm{BornIn}}
\mathrm{City}
```

与：

```math
\mathrm{Drug}
\xrightarrow{\mathrm{Treats}}
\mathrm{Disease}
```

可能具有相似的局部连接结构，
但其语义与推理规律完全不同。

因此，仅依赖结构信息可能无法充分表达关系语义。

### 9.4 Potential Research Directions

- Semantic-enhanced Relation Representations
- Distribution-aware Message Passing
- Robust Relation Graph Construction
- Cross-domain Generalization
- Adaptive Relation Interaction Modeling

上述方向属于潜在研究思考，
尚不能作为已经验证的算法改进结论。

---

## 10. Personal Understanding

双重等变性的核心思想是：

模型不应该依赖实体和关系的具体编号，
而应该根据它们在知识图谱中的结构角色进行表示学习。

实体置换等变性要求模型对实体重新编号保持一致的行为。

关系置换等变性要求模型对关系重新编号保持一致的行为。

双重等变性则同时考虑这两种变换。

ULTRA 通过构建关系交互图，
将原本依赖具体关系类型的表示学习问题，
转化为基于四种基本交互类型的结构表示学习问题。

然后利用关系级 GNN 生成未知关系表示，
再通过实体级 GNN 生成未知实体表示，
从而支持全归纳知识图谱推理。

但是，双重等变性主要解决实体与关系标识变化的问题，
不能直接解决不同知识图谱之间的结构分布偏移、
语义差异以及推理规律差异。

因此，在研究跨图谱泛化时，
除了保证模型具有合理的等变性质之外，
还需要分析训练图谱与目标图谱之间的分布差异。

---

## 11. References

### Original Papers

1. [Double Equivariance for Inductive Link Prediction for Both New Nodes and New Relation Types](https://arxiv.org/abs/2302.01313)

2. [Towards Foundation Models for Knowledge Graph Reasoning (ULTRA)](https://arxiv.org/abs/2310.04562)

### Source Code

- [ISDEA](https://github.com/PurdueMINDS/ISDEA)
- [ULTRA](https://github.com/DeepGraphLearning/ULTRA)

### Related Paper Notes

- [ULTRA](../../papers/ULTRA/README.md)
- [FLOCK](../../papers/FLOCK/README.md)
- [InGram](../../papers/InGram/README.md)
- [GraphOracle](../../papers/GraphOracle/README.md)

### Related Knowledge

- Permutation Invariance
- Permutation Equivariance
- Graph Automorphism
- Labeling Trick
- Fully-inductive Learning
- Distribution Shift

---

[Back to Knowledge Base](../README.md) |
[Back to Project](../../README.md)
