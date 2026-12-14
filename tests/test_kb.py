"""话术库解析与检索命中判定。

这些是最该被回归保护的逻辑：命中判定一旦放宽，坐席就会拿到「半对」的话术，
而这种问题在手工测试里很难被发现（看起来有输出就算正常）。
"""

from __future__ import annotations

import unittest
from pathlib import Path

try:
    import numpy  # noqa: F401

    HAS_NUMPY = True
except Exception:  # pragma: no cover
    HAS_NUMPY = False

from app.kb.loader import load_documents, split_answer

KB_DIR = Path(__file__).resolve().parent.parent / "data" / "kb"


class TestLoader(unittest.TestCase):
    def test_sample_kb_parses(self):
        docs, report = load_documents(KB_DIR)
        self.assertGreaterEqual(len(docs), 10)
        self.assertEqual(report.errors, [])
        self.assertEqual(report.files, 1)

    def test_markdown_structure(self):
        docs, _ = load_documents(KB_DIR)
        first = next(d for d in docs if "退保" in d.question)
        self.assertIn("退保", first.tags)
        self.assertTrue(first.answer.strip())
        self.assertTrue(first.id)

    def test_bullets_are_split_from_body(self):
        docs, _ = load_documents(KB_DIR)
        doc = next(d for d in docs if "退保" in d.question)
        main, bullets = split_answer(doc.answer)
        self.assertNotIn("- ", main)
        self.assertGreaterEqual(len(bullets), 3)
        self.assertTrue(all(not b.startswith("- ") for b in bullets))

    def test_duplicate_questions_are_deduped(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dup.md"
            path.write_text(
                "## 同一个问题\n回答甲\n\n## 同一个问题\n回答乙\n", encoding="utf-8"
            )
            docs, _ = load_documents(Path(tmp))
        self.assertEqual(len(docs), 1)
        self.assertIn("甲", docs[0].answer)

    def test_missing_dir_reports_error(self):
        docs, report = load_documents(Path("__not_exists__"))
        self.assertEqual(docs, [])
        self.assertTrue(report.errors)


@unittest.skipUnless(HAS_NUMPY, "需要 numpy")
class TestRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import logging

        from app.config import AppConfig
        from app.kb.retriever import Retriever

        cfg = AppConfig()
        cfg.kb.enable_vectors = False          # CI 不装 torch
        cls.retriever = Retriever(
            cfg.kb, KB_DIR, Path("data/index"), logging.getLogger("test")
        )
        cls.retriever.ensure_ready()

    def test_index_ready(self):
        self.assertTrue(self.retriever.ready)
        self.assertGreater(self.retriever.stats.docs, 10)
        self.assertFalse(self.retriever.stats.vectors)

    def test_near_verbatim_hits(self):
        cases = {
            "我不想交了，我要退保": "退保",
            "我要打12315举报你们": "12315",
            "这个月扣的钱怎么比上个月多": "扣",
        }
        for query, expect in cases.items():
            with self.subTest(query=query):
                result = self.retriever.retrieve(query)
                self.assertTrue(result.hit, f"{query} 应命中，实际 {result.reason}")
                self.assertIn(expect, result.hits[0].doc.question)

    def test_single_keyword_ambiguity_falls_through(self):
        """「投诉」同时命中两条话术 → 必须判为歧义，交给大模型。

        这是被修复过的真实缺陷：曾有一条「分数够高就跳过间隔检查」的例外，
        会让这种查询被判成命中，坐席拿到只对一半的话术。
        """
        result = self.retriever.retrieve("投诉")
        self.assertFalse(result.hit)
        self.assertEqual(result.reason, "ambiguous")
        self.assertGreaterEqual(len(result.hits), 2)
        self.assertLess(result.hits[0].score - result.hits[1].score, 0.06)

    def test_irrelevant_query_returns_empty(self):
        result = self.retriever.retrieve("今天天气不错啊")
        self.assertFalse(result.hit)
        self.assertEqual(result.reason, "empty")

    def test_too_short_query_is_rejected(self):
        result = self.retriever.retrieve("嗯")
        self.assertFalse(result.hit)
        self.assertEqual(result.reason, "empty")

    def test_confidence_is_bounded(self):
        for query in ["退保", "投诉", "扣费", "领导"]:
            result = self.retriever.retrieve(query)
            for hit in result.hits:
                self.assertGreaterEqual(hit.score, 0.0)
                self.assertLessEqual(hit.score, 1.0)


if __name__ == "__main__":
    unittest.main()
