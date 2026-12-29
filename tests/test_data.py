import unittest
from src.train import generate, FEATURES

class DataTests(unittest.TestCase):
    def test_reproducible(self):
        self.assertTrue(generate(100).equals(generate(100)))
    def test_schema(self):
        df=generate(100)
        self.assertEqual(len(df),100)
        self.assertTrue(set(FEATURES).issubset(df.columns))
        self.assertTrue(set(df.default).issubset({0,1}))

if __name__ == '__main__':
    unittest.main()
