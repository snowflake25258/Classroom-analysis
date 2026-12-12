# -*- coding: utf-8 -*-
"""离线测试：不调用任何外部 API。"""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "01_项目源码"
SAMPLE = ROOT / "04_交付样例"
sys.path.insert(0, str(SRC))


class TestDataContracts(unittest.TestCase):
    def test_dialogue_csv(self):
        path = SAMPLE / "test_dialogue.csv"
        rows = list(csv.DictReader(path.read_text(encoding="utf-8-sig").splitlines()))
        self.assertGreater(len(rows), 0)
        self.assertEqual(list(rows[0].keys()), ["时间", "角色", "内容"])
        self.assertTrue(all(row["角色"] in ("老师", "学生", "未知") for row in rows))

    def test_metrics_json(self):
        data = json.loads((SAMPLE / "discourse_metrics.json").read_text(encoding="utf-8"))
        form = data["discourse_form"]
        self.assertEqual(len(form["classifications"]), 4)
        self.assertEqual(form["total"], 119)
        self.assertEqual(form["valid"], 82)
        total = sum(item["ratio"] for item in form["classifications"])
        self.assertAlmostEqual(total, 100.0, delta=0.5)

    def test_metrics_csv(self):
        rows = list(
            csv.DictReader(
                (SAMPLE / "discourse_metrics.csv").read_text(encoding="utf-8-sig").splitlines()
            )
        )
        self.assertEqual(len(rows), 12)
        self.assertEqual(
            list(rows[0].keys()),
            ["维度", "一级指标", "二级指标", "频次(次)", "总计(次)", "占比", "汇总", "优质课"],
        )


class TestScoring(unittest.TestCase):
    def test_behavior_and_emotion_scores(self):
        from comprehensive_assessment import (
            load_weights,
            read_indicator_csv,
            weighted_score,
        )

        behavior, b_actual, b_quality = read_indicator_csv(SAMPLE / "师生行为.csv")
        emotion, e_actual, e_quality = read_indicator_csv(SAMPLE / "师生情绪.csv")
        weights = load_weights(SAMPLE / "local_weight_vectors.json")

        b_score, _, _ = weighted_score(b_actual, b_quality, weights["师生行为"])
        e_score, _, _ = weighted_score(e_actual, e_quality, weights["师生情绪"])

        self.assertAlmostEqual(b_score, 89.63, places=2)
        self.assertAlmostEqual(e_score, 76.54, places=2)

    def test_length_mismatch(self):
        from comprehensive_assessment import weighted_score

        with self.assertRaises(ValueError):
            weighted_score([1, 2], [1, 2, 3], [1, 2])


class TestClassificationCleaning(unittest.TestCase):
    def test_clean_variants(self):
        from discourse_analyzer import clean_category

        cases = {
            "[说明论证]": "说明论证",
            "“主观看法”": "主观看法",
            "分类：观察记忆。": "观察记忆",
            "[跳过]": "跳过",
            "": "跳过",
            "知识理解": "未分类",
        }
        for raw, expected in cases.items():
            self.assertEqual(clean_category(raw), expected, raw)

    def test_all_subcategories_mapped(self):
        from discourse_analyzer import SUBCATEGORIES

        self.assertEqual(len(SUBCATEGORIES), 12)
        self.assertEqual(set(SUBCATEGORIES.values()), {"知识理解", "表达交流", "实践应用", "创造迁移"})


if __name__ == "__main__":
    unittest.main()
