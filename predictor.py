"""
下一个词预测器 - N-gram 语言模型
简单实现，适合学习理解原理
"""
from collections import Counter, defaultdict
import random
import os


class NGramPredictor:
    """
    基于 N-gram 的下一个词预测器
    """
    
    def __init__(self, n: int = 2):
        """
        :param n: N-gram 的 n 值 (2 = bigram, 3 = trigram)
        """
        self.n = n
        self.ngram_counts = Counter()      # (w1,w2) -> count
        self.context_counts = Counter()    # (w1,) -> count
        self.vocabulary = set()
        self.default_predictions = ["的", "了", "是", "在", "和", "我", "你", "他", "有", "这"]
    
    def train(self, sentences: list):
        """
        训练模型
        :param sentences: 句子列表，每个句子是词列表
        """
        for sentence in sentences:
            # 添加开始/结束标记
            padded = ["<s>"] * (self.n - 1) + sentence + ["</s>"]
            
            for i in range(len(padded) - self.n + 1):
                # 提取 n-gram
                ngram = tuple(padded[i:i + self.n])
                context = ngram[:-1]
                word = ngram[-1]
                
                self.ngram_counts[ngram] += 1
                self.context_counts[context] += 1
                self.vocabulary.add(word)
    
    def predict(self, context: list) -> list:
        """
        预测下一个词
        :param context: 当前输入的词列表
        :return: 预测结果列表 [(word, probability), ...]
        """
        # 取最后 n-1 个词作为上下文
        context = context[-(self.n - 1):] if len(context) >= self.n - 1 else context
        context = tuple(["<s>"] * (self.n - 1 - len(context)) + context)
        
        # 候选词及其概率
        candidates = []
        
        # 查找所有以 context 开头的 n-gram
        for ngram, count in self.ngram_counts.items():
            if ngram[:-1] == context:
                word = ngram[-1]
                if word != "</s>":
                    prob = count / self.context_counts[context]
                    candidates.append((word, prob))
        
        # 按概率排序
        candidates.sort(key=lambda x: x[1], reverse=True)
        
        # 返回 top 5
        if candidates:
            return candidates[:5]
        
        # 如果没有匹配，返回默认预测
        return [(w, 0.1) for w in self.default_predictions[:5]]
    
    def save(self, path: str):
        """保存模型"""
        import pickle
        with open(path, 'wb') as f:
            pickle.dump({
                'n': self.n,
                'ngram_counts': self.ngram_counts,
                'context_counts': self.context_counts,
                'vocabulary': self.vocabulary
            }, f)
    
    def load(self, path: str):
        """加载模型"""
        import pickle
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.n = data['n']
            self.ngram_counts = data['ngram_counts']
            self.context_counts = data['context_counts']
            self.vocabulary = data['vocabulary']


class SimplePredictor:
    """
    极简版预测器 - 无需训练，直接用
    """
    
    def __init__(self):
        # 内置常见搭配
        self.corrections = {
            "我": ["是", "在", "有", "的", "想", "要", "和", "去", "来", "看"],
            "你": ["是", "在", "有", "的", "好", "吗", "想", "要", "看", "说"],
            "他": ["是", "在", "有", "的", "说", "想", "要", "去", "看", "来"],
            "她": ["是", "在", "有", "的", "说", "想", "要", "去", "看", "来"],
            "今天": ["是", "在", "有", "天", "的", "天气", "去", "来", "上班", "休息"],
            "明天": ["是", "在", "有", "天", "的", "天气", "去", "来", "上班", "休息"],
            "现在": ["是", "在", "有", "的", "时间", "可以", "要", "去", "来", "开始"],
            "这个": ["是", "有", "的", "东西", "人", "地方", "事情", "问题", "时候", "星期"],
            "我想": ["要", "去", "吃", "看", "说", "听", "知道", "回家", "睡觉", "学习"],
            "你要": ["去", "吃", "看", "说", "知道", "做", "什么", "回家", "睡觉", "学习"],
        }
    
    def predict(self, last_word: str) -> list:
        """
        预测下一个词
        :param last_word: 最后一个词
        :return: 预测结果列表
        """
        if last_word in self.corrections:
            words = self.corrections[last_word]
            return [(w, 1.0 / (i + 1)) for i, w in enumerate(words)]
        return []


def demo():
    """演示"""
    print("=" * 50)
    print("下一个词预测器演示")
    print("=" * 50)
    
    # 方法 1: 极简版（直接用）
    print("\n📌 方法 1: 极简版预测器\n")
    
    predictor = SimplePredictor()
    
    test_cases = ["我", "你", "他", "今天", "我想"]
    for word in test_cases:
        results = predictor.predict(word)
        if results:
            print(f"   输入: 「{word}」")
            print(f"   预测: {', '.join([f'{w}({p:.2f})' for w, p in results[:5]])}")
            print()
    
    # 方法 2: N-gram 版（需要训练）
    print("\n📌 方法 2: N-gram 预测器\n")
    
    # 训练数据
    sentences = [
        ["我", "是", "学生"],
        ["你", "是", "老师"],
        ["他", "是", "程序员"],
        ["我", "在", "北京"],
        ["你", "在", "上海"],
        ["他", "在", "深圳"],
        ["我", "爱", "编程"],
        ["你", "爱", "学习"],
        ["今天", "天气", "很好"],
        ["明天", "会", "下雨"],
    ]
    
    # 训练
    ngram = NGramPredictor(n=2)
    ngram.train(sentences)
    
    # 测试
    test_contexts = [
        ["我"],
        ["你"],
        ["他"],
        ["今天"],
    ]
    
    for context in test_contexts:
        results = ngram.predict(context)
        print(f"   输入: 「{' '.join(context)}」")
        print(f"   预测: {', '.join([f'{w}({p:.2f})' for w, p in results[:5]])}")
        print()


if __name__ == "__main__":
    demo()
