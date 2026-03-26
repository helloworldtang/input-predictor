"""
测试 - 预测器
"""
import unittest


class TestPredictor(unittest.TestCase):
    """测试预测器"""
    
    def test_simple_predictor(self):
        """测试极简版预测器"""
        from predictor import SimplePredictor
        
        predictor = SimplePredictor()
        
        # 测试常见词
        result = predictor.predict("我")
        self.assertTrue(len(result) > 0)
        self.assertEqual(result[0][0], "是")
    
    def test_ngram_predictor(self):
        """测试 N-gram 预测器"""
        from predictor import NGramPredictor
        
        predictor = NGramPredictor(n=2)
        
        # 训练
        sentences = [["我", "是", "学生"], ["你", "是", "老师"]]
        predictor.train(sentences)
        
        # 测试
        result = predictor.predict(["我"])
        self.assertTrue(len(result) > 0)
        # "是" 应该有最高概率
        self.assertEqual(result[0][0], "是")
    
    def test_unknown_context(self):
        """测试未知上下文"""
        from predictor import SimplePredictor
        
        predictor = SimplePredictor()
        result = predictor.predict("未知词")
        
        # 未知词应该返回空
        self.assertEqual(result, [])


if __name__ == "__main__":
    unittest.main()
