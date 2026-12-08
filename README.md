# KG-Generalization

> 面向知识图谱外推任务的全归纳补全泛化方法研究

![Python](https://img.shields.io/badge/Python-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C)
![Knowledge Graph](https://img.shields.io/badge/Knowledge_Graph-blue)
![Status](https://img.shields.io/badge/Status-In_Progress-green)

## 1. 项目简介

本项目围绕全归纳知识图谱补全任务展开研究，
重点关注未知实体、未知关系及不同图谱结构条件下
模型的跨图谱泛化能力。

通过模型复现、结构差异分析及算法改进，
探索具有稳定性和可迁移性的结构表示学习方法。

## 2. 研究目标

- 掌握全归纳知识图谱补全的基本理论与主流算法。
- 完成代表性模型的复现及性能评估。
- 分析不同知识图谱结构差异对泛化能力的影响。
- 探索具有跨图谱迁移能力的结构表示学习方法。
- 完成算法实现、实验验证及学术论文撰写。

## 3. 研究流程

```mermaid
flowchart TD
    A[论文调研与理论学习] --> B[基线模型复现]
    B --> C[跨图谱结构差异分析]
    C --> D[泛化问题发现]
    D --> E[算法设计与改进]
    E --> F[对比实验与消融实验]
    F --> G[实验结果分析]
    G --> H[论文撰写与成果总结]
    G --> E
```

## 4. 项目目录

```text
KG-Generalization/
├── papers/          # 论文学习与理论分析
├── baselines/       # 基线模型复现
├── data/            # 数据集与数据预处理
├── analysis/        # 图谱结构与泛化分析
├── models/          # 自主算法设计与实现
├── experiments/     # 实验代码与参数配置
├── results/         # 实验结果及可视化
├── .gitignore       # Git忽略文件配置
└── README.md        # 项目说明文档
```

## 5. 研究内容

### 5.1 全归纳知识图谱补全

研究未知实体与未知关系条件下的表示学习、
关系图构建及消息传递机制。

### 5.2 跨图谱结构差异分析

- 实体邻域分布
- 实体节点度分布
- 关系频率分布
- 关系依赖结构
- 多跳推理路径
- 图谱结构分布变化

### 5.3 泛化方法探索

根据前期实验发现的问题，探索可迁移的结构表示
学习方法，提高模型在未知图谱中的补全能力。

## 6. 科研学习与论文积累

本仓库不仅用于本科生科研立项项目的开发与实验，
同时作为个人在知识图谱推理、图神经网络、归纳式表示学习
及知识图谱基础模型方向的长期科研记录。

### 6.1 代表性论文

| 论文        | 发表会议     | 核心方法                         | 学习进度 |
| ----------- | ------------ | -------------------------------- | -------- |
| NBFNet      | NeurIPS 2021 | 广义Bellman-Ford算法、路径推理   | 已阅读   |
| InGram      | ICML 2023    | 关系图、关系亲和度、注意力机制   | 精读中   |
| ULTRA       | ICLR 2024    | 通用关系表示、跨图谱零样本推理   | 待精读   |
| FLOCK       | ICLR 2026    | 随机游走、概率等变性、共识机制   | 已阅读   |
| GraphOracle | AAAI 2026    | 有向关系依赖图、查询相关关系表示 | 已阅读   |

### 6.2 论文研究内容

#### NBFNet

- 广义Bellman-Ford算法
- Indicator、Message、Aggregate三种组件
- PNA聚合机制
- 多跳路径推理与链接预测

#### FLOCK

- 节点与关系的概率等变性
- 随机游走与匿名化机制
- Recording Protocol
- Sequence Processor
- Consensus Protocol
- 知识图谱基础模型与零样本推理

#### GraphOracle

- 关系依赖图（RDG）构建
- 查询相关关系表示学习
- 有向关系依赖结构
- 注意力机制与门控机制
- 全归纳知识图谱推理

#### InGram

- 关系亲和度矩阵
- 关系图构建与归一化
- 关系注意力聚合
- 实体表示学习
- 未知实体与未知关系推理

#### ULTRA

- 通用知识图谱推理框架
- 四种基本关系交互类型
- 查询相关关系表示
- 跨图谱知识迁移
- 零样本链接预测

### 6.3 科研关注方向

- Knowledge Graph Completion (KGC)
- Knowledge Graph Reasoning (KGR)
- Fully-Inductive Learning
- Graph Neural Networks (GNNs)
- Knowledge Graph Foundation Models (KGFMs)
- Cross-Graph Generalization
- Structural Distribution Shift

### 6.4 科研积累方式

- 论文精读与理论分析
- 核心算法数学推导
- 模型架构与源码分析
- 公开模型复现
- 实验结果记录与分析
- 现有方法局限性探索
- 自主算法设计与实验验证

## 7. 实验设计

### 实验类型

- 基线模型对比实验
- 跨图谱泛化实验
- 结构分布变化实验
- 算法消融实验
- 参数敏感性实验
- 计算效率分析

### 评价指标

| 指标    | 含义             |
| ------- | ---------------- |
| MRR     | 平均倒数排名     |
| Hits@1  | 排名前1的命中率  |
| Hits@3  | 排名前3的命中率  |
| Hits@10 | 排名前10的命中率 |

## 8. 研究进度

- [x] 确定科研研究方向
- [x] 完成科研立项申报书
- [x] 建立GitHub科研仓库
- [ ] 完成代表性论文学习
- [ ] 完成基线模型复现
- [ ] 完成图谱结构特征统计
- [ ] 开展跨图谱泛化分析
- [ ] 提出算法改进方案
- [ ] 完成算法实现
- [ ] 完成对比实验与消融实验
- [ ] 撰写学术论文
- [ ] 完成项目结题

## 9. 开发环境

- Programming Language: Python
- Deep Learning Framework: PyTorch
- Development Tool: Visual Studio Code
- Version Control: Git & GitHub

## 10. 项目状态

本项目目前处于理论学习与基线模型复现准备阶段。
具体算法及实验方案将根据研究进展持续更新。