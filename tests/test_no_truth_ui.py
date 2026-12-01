"""Regression: no user-supplied transport label in the website."""
from pathlib import Path
import unittest
ROOT = Path(__file__).resolve().parents[1]
class NoTruthUI(unittest.TestCase):
    def test_no_label_controls(self):
        for name in ('frontend/index.html','frontend/js/app.js'):
            text=(ROOT/name).read_text(encoding='utf-8')
            for token in ('groundTruth','ground_truth','truthLabel','實際搭乘交通工具','真實標籤','真實交通工具','m.correct'):
                self.assertNotIn(token,text,name)
    def test_no_label_api(self):
        for name in ('backend/app.py','backend/inference.py'):
            text=(ROOT/name).read_text(encoding='utf-8')
            for token in ('ground_truth','truth=','correct='):
                self.assertNotIn(token,text,name)
