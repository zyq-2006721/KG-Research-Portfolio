
# Ranking Metrics（排名评价指标）

> **Category:** Evaluation
>
> **Keywords:** MR, MRR, Hits@K, Link Prediction
>
> **Related Papers:** InGram, ULTRA, NBFNet, GraphOracle

## Table of Contents

- [1. Overview](#1-overview)（简介）
- [2. Mean Rank](#2-mean-rank)（MR）
- [3. Mean Reciprocal Rank](#3-mean-reciprocal-rank)（MRR）
- [4. Hits@K](#4-hitsk)（命中率）
- [5. Numerical Example](#5-numerical-example)
- [6. Metric Comparison](#6-metric-comparison)
- [7. Filtered Ranking](#7-filtered-ranking)
- [8. Python Implementation](#8-python-implementation)
- [9. Experimental Results](#9-experimental-results)
- [10. Personal Understanding](#10-personal-understanding)
- [11. References](#11-references)

---

## 1. Overview

在知识图谱链接预测任务中，模型需要对所有候选实体进行评分，
并根据评分结果从高到低进行排序。

假设查询为：

```math
(h,r,?)
```

模型需要从候选实体集合中预测正确的尾实体。

常见的排名评价指标包括：

| Metric | Full Name            | 中文含义      |
| :----- | :------------------- | :------------ |
| MR     | Mean Rank            | 平均排名      |
| MRR    | Mean Reciprocal Rank | 平均倒数排名  |
| Hits@K | Hits at K            | 前 K 名命中率 |

---

## 2. Mean Rank

### 2.1 Definition

MR（Mean Rank）表示所有预测任务中正确实体排名的平均值。

### 2.2 Mathematical Formula

```math
\mathrm{MR}
=
\frac{1}{N}
\sum_{i=1}^{N}r_i
```

其中：

- $N$：预测任务的总数量。
- $r_i$：第 $i$ 次预测中正确实体的排名。

### 2.3 Evaluation Principle

正确实体的排名越靠前，排名数值越小。

因此：

```math
\mathrm{MR}\downarrow
```

MR 的最优值为 1，即所有正确答案均排名第一。

### 2.4 Advantages and Limitations

**Advantages**

- 能够反映正确答案的整体平均排名。
- 计算简单，具有直观的物理意义。

**Limitations**

- 容易受到极端排名的影响。
- 不同候选实体数量的数据集之间难以直接比较。

---

## 3. Mean Reciprocal Rank

### 3.1 Definition

MRR（Mean Reciprocal Rank）表示所有正确实体排名倒数的平均值。

### 3.2 Mathematical Formula

```math
\mathrm{MRR}
=
\frac{1}{N}
\sum_{i=1}^{N}
\frac{1}{r_i}
```

其中：

- $N$：预测任务的总数量。
- $r_i$：第 $i$ 次预测中正确实体的排名。
- $\frac{1}{r_i}$：对应排名的倒数。

### 3.3 Evaluation Principle

| Rank  | Reciprocal Rank |
| :---: | :-------------: |
|   1   |      1.000      |
|   2   |      0.500      |
|   3   |      0.333      |
|   5   |      0.200      |
|  10   |      0.100      |
|  100  |      0.010      |
| 1000  |      0.001      |

正确实体的排名越靠前，其倒数越大。

因此：

```math
\mathrm{MRR}\uparrow
```

MRR 的取值范围为：

```math
0 < \mathrm{MRR} \leq 1
```

### 3.4 Advantages and Limitations

**Advantages**

- 更关注排名靠前的预测结果。
- 对极端靠后的排名相对不敏感。
- 是知识图谱链接预测的常用核心评价指标。

**Limitations**

- 对排名靠后的预测结果区分能力较弱。
- 无法完整反映所有预测结果的排名分布。

> [!IMPORTANT]
> MRR 并不是 MR 的倒数。

```math
\mathrm{MRR}
\neq
\frac{1}{\mathrm{MR}}
```

MRR 是先对每个排名取倒数，再计算平均值。

---

## 4. Hits@K

### 4.1 Definition

Hits@K 表示正确实体排名进入前 K 名的预测任务比例。

### 4.2 Mathematical Formula

```math
\mathrm{Hits@K}
=
\frac{1}{N}
\sum_{i=1}^{N}
\mathbb{1}(r_i\leq K)
```

其中，指示函数为：

```math
\mathbb{1}(r_i\leq K)
=
\begin{cases}
1, & r_i\leq K \\
0, & r_i>K
\end{cases}
```

### 4.3 Common Metrics

| Metric  | Meaning                    |
| :------ | :------------------------- |
| Hits@1  | 正确实体排名第一的比例     |
| Hits@3  | 正确实体排名进入前三的比例 |
| Hits@10 | 正确实体排名进入前十的比例 |

其取值范围为：

```math
0\leq\mathrm{Hits@K}\leq1
```

因此：

```math
\mathrm{Hits@K}\uparrow
```

### 4.4 Advantages and Limitations

**Advantages**

- 能够直观反映模型的预测命中率。
- 适用于关注 Top-K 推荐结果的实际应用。

**Limitations**

- 无法区分前 K 名内部的排名差异。
- 例如，在 Hits@10 中，排名第一与排名第十的贡献相同。

---

## 5. Numerical Example

假设模型执行了五次链接预测任务，
正确实体的排名如下：

| Query | Rank | Reciprocal Rank |
| :---: | ---: | --------------: |
|  Q1   |    1 |          1.0000 |
|  Q2   |    2 |          0.5000 |
|  Q3   |    3 |          0.3333 |
|  Q4   |   10 |          0.1000 |
|  Q5   |  100 |          0.0100 |

### 5.1 Calculate MR

```math
\begin{aligned}
\mathrm{MR}
&=
\frac{1+2+3+10+100}{5}\\
&=23.2
\end{aligned}
```

### 5.2 Calculate MRR

```math
\begin{aligned}
\mathrm{MRR}
&=
\frac{1}{5}
\left(
1+\frac{1}{2}+\frac{1}{3}
+\frac{1}{10}+\frac{1}{100}
\right)\\
&\approx0.3887
\end{aligned}
```

### 5.3 Calculate Hits@K

```math
\mathrm{Hits@1}
=
\frac{1}{5}
=0.2
```

```math
\mathrm{Hits@3}
=
\frac{3}{5}
=0.6
```

```math
\mathrm{Hits@10}
=
\frac{4}{5}
=0.8
```

### 5.4 Final Results

| Metric  |  Result |
| :------ | ------: |
| MR      | 23.2000 |
| MRR     |  0.3887 |
| Hits@1  |  0.2000 |
| Hits@3  |  0.6000 |
| Hits@10 |  0.8000 |

---

## 6. Metric Comparison

### 6.1 General Comparison

| Metric  | Optimal Value | Direction | Main Concern   |
| :------ | :-----------: | :-------: | :------------- |
| MR      |       1       |     ↓     | 整体平均排名   |
| MRR     |       1       |     ↑     | 靠前的预测结果 |
| Hits@1  |       1       |     ↑     | 第一名命中率   |
| Hits@3  |       1       |     ↑     | 前三名命中率   |
| Hits@10 |       1       |     ↑     | 前十名命中率   |

### 6.2 Sensitivity to Extreme Ranks

假设两个模型的预测排名分别为：

- Model A: [1, 1, 1, 1, 10]
- Model B: [1, 1, 1, 1, 1000]

| Metric  | Model A | Model B |
| :------ | ------: | ------: |
| MR      |     2.8 |   200.8 |
| MRR     |  0.8200 |  0.8002 |
| Hits@1  |  0.8000 |  0.8000 |
| Hits@10 |  1.0000 |  0.8000 |

可以发现，极端靠后的排名会显著增大 MR，
但对 MRR 的影响相对较小。

因此，在实际实验中应结合多个评价指标，
而不是仅依据单个指标判断模型性能。

---

## 7. Filtered Ranking

### 7.1 Motivation

在知识图谱中，一个查询可能具有多个真实答案。

例如，存在以下假设性三元组：

- (A, FriendOf, B)
- (A, FriendOf, C)
- (A, FriendOf, D)

当模型预测目标三元组 (A, FriendOf, B) 时，
C 和 D 同样属于正确答案。

如果直接对所有实体进行排名，
C 和 D 可能被错误地视为与 B 竞争的负样本。

### 7.2 Raw Ranking vs Filtered Ranking

假设模型产生以下排名：

| Rank | Entity | Score | Status         |
| ---: | :----: | ----: | :------------- |
|    1 |   C    |  0.95 | 其他真实答案   |
|    2 |   X    |  0.90 | 非已知真实答案 |
|    3 |   D    |  0.85 | 其他真实答案   |
|    4 |   B    |  0.80 | 当前预测目标   |

Raw Ranking：

```math
r_{\mathrm{raw}}=4
```

Filtered Ranking 会从候选实体中排除
除当前预测目标之外的其他已知真实答案。

| Rank | Entity | Score |
| ---: | :----: | ----: |
|    1 |   X    |  0.90 |
|    2 |   B    |  0.80 |

因此：

```math
r_{\mathrm{filtered}}=2
```

### 7.3 Purpose

Filtered Ranking 避免将其他已知真实事实误判为错误预测，
使链接预测的评价更加合理。

> [!NOTE]
> 用于过滤评价的真实三元组不应因此参与模型的消息传播
> 或参数训练。过滤评价与模型输入是两个不同的过程。

---

## 8. Python Implementation

```python
import numpy as np

# 正确实体的预测排名
ranks = np.array([1, 2, 3, 10, 100], dtype=np.int64)

# Mean Rank
mr = np.mean(ranks)

# Mean Reciprocal Rank
mrr = np.mean(1.0 / ranks)

# Hits@K
hits1 = np.mean(ranks <= 1)
hits3 = np.mean(ranks <= 3)
hits10 = np.mean(ranks <= 10)

# Output
print(f"MR: {mr:.4f}")
print(f"MRR: {mrr:.4f}")
print(f"Hits@1: {hits1:.4f}")
print(f"Hits@3: {hits3:.4f}")
print(f"Hits@10: {hits10:.4f}")
```

### Output

```text
MR: 23.2000
MRR: 0.3887
Hits@1: 0.2000
Hits@3: 0.6000
Hits@10: 0.8000
```

---

## 9. Experimental Results

### 9.1 InGram Reproduction

Dataset: NL-100

Selected Checkpoint: Epoch 5000

| Metric  | Test Result |
| :------ | ----------: |
| MR      |       111.2 |
| MRR     |       0.313 |
| Hits@1  |       0.204 |
| Hits@10 |       0.518 |

### 9.2 Result Interpretation

- MR = 111.2：正确答案的平均排名为 111.2。
- MRR = 0.313：正确答案排名倒数的平均值为 0.313。
- Hits@1 = 0.204：20.4% 的正确答案排名第一。
- Hits@10 = 0.518：51.8% 的正确答案进入前十名。

这些指标来自同一次独立测试集评估，
但分别反映模型预测性能的不同方面。

---

## 10. Personal Understanding

MR 关注正确实体的整体平均排名，
而 MRR 更关注正确实体是否出现在靠前的位置。

Hits@K 关注正确实体是否进入指定的排名范围，
但无法反映该范围内部的具体排名差异。

在知识图谱补全实验中，
可以优先关注 MRR 和 Hits@10，
同时结合 MR、Hits@1 等指标进行综合分析。

当不同评价指标产生不一致的变化时，
应进一步分析预测排名分布，而不是直接判断模型优劣。

---

## 11. References

### Related Paper Notes

- [InGram](../../papers/InGram/README.md)
- [ULTRA](../../papers/ULTRA/README.md)
- [GraphOracle](../../papers/GraphOracle/README.md)
- [NBFNet](../../papers/NBFNet/README.md)

### Related Knowledge

- Link Prediction
- Negative Sampling
- Dataset Split
- Model Evaluation
- Knowledge Graph Completion

---

[Back to Knowledge Base](../README.md) |
[Back to Project](../../README.md)
