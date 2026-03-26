# 下一个词预测器

> 基于 N-gram 的输入法下一个词预测算法

## 简介

本项目实现了两种下一个词预测器：
1. **SimplePredictor** - 极简版，直接内置常见搭配
2. **NGramPredictor** - N-gram 语言模型，需要训练数据

## 快速开始

```bash
python predictor.py
```

## 示例输出

```
📌 方法 1: 极简版预测器

   输入: 「我」
   预测: 是(1.00), 在(0.50), 有(0.33), 的(0.25), 我(0.20)

📌 方法 2: N-gram 预测器

   输入: 「我」
   预测: 是(0.50), 爱(0.25), (0.00)
```

## 原理

### N-gram 模型

统计语言模型，计算：
```
P(下一个词 | 当前词) = count(当前词, 下一个词) / count(当前词)
```

### 预测流程

```
用户输入 → 分词 → 查找 N-gram 表 → 返回概率最高的词
```

## 项目结构

```
input-predictor/
├── predictor.py         # 预测器实现
├── tests/              # 测试
│   └── test_predictor.py
├── README.md
└── requirements.txt
```

## 扩展

可以进一步扩展为：
- 基于 LSTM 的神经网络预测器
- 基于 Transformer 的模型
- 结合用户习惯的个性化预测
