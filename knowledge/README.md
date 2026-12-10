# Personal Knowledge Base

> 知识图谱研究个人知识库
>
> Knowledge Graph · Graph Neural Networks · Inductive Reasoning · Generalization

![Status](https://img.shields.io/badge/Status-In%20Progress-blue)
![Language](https://img.shields.io/badge/Language-Python-green)
![Framework](https://img.shields.io/badge/Framework-PyTorch-orange)
![Research](https://img.shields.io/badge/Rese

## 1. Introduction（简介）

本知识库用于记录知识图谱研究过程中涉及的基础理论、
数学知识、深度学习方法、图神经网络、推理算法、
实验方法以及个人科研思考。

不同于以单篇论文为单位的阅读笔记，
本知识库以知识点为单位进行分类、总结与关联，
逐步形成系统化的科研知识体系。

## 2. Knowledge System（知识体系）

```mermaid
flowchart TD
    A["Knowledge Graph Research"]
    A --> B["数学与理论基础"]
    A --> C["深度学习"]
    A --> D["图神经网络"]
    A --> E["知识图谱推理"]
    A --> F["归纳与泛化"]
    A --> G["训练与评价"]
    A --> H["科研思考"]

    B --> C
    C --> D
    D --> E
    E --> F
    F --> H
    G --> H
```
## 3. Knowledge Index

| ID  | Module                                   | Description    |
| --- | ---------------------------------------- | -------------- |
| 01  | [KG Fundamentals](./01-KG-Fundamentals/) | 知识图谱基础   |
| 02  | [Mathematics](./02-Mathematics/)         | 数学与理论基础 |
| 03  | [Deep Learning](./03-Deep-Learning/)     | 深度学习       |
| 04  | [GNN](./04-GNN/)                         | 图神经网络     |
| 05  | [KG Reasoning](./05-KG-Reasoning/)       | 知识图谱推理   |
| 06  | [Generalization](./06-Generalization/)   | 归纳学习与泛化 |
| 07  | [Training](./07-Training/)               | 模型训练       |
| 08  | [Evaluation](./08-Evaluation/)           | 实验与评价     |
| 09  | [Research Ideas](./09-Research-Ideas/)   | 科研思考       |
| 10  | [Implementation](./10-Implementation/)   | 代码与复现     |

---
