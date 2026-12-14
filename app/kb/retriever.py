"""检索与命中判定。

命中判定的直觉：不是「有结果就算命中」，而是「这条话术可以直接念给客户听」。
所以要求两点同时成立：
1. 置信度 ≥ hit_threshold（话术确实相关）；
2. top1 与 top2 有明显间隔（不存在两条都差不多的话术）。

第 2 条是关键。真实话术库里「退保流程」和「退保损失」两条高度相似，
如果只按 top1 是否达标就返回，坐席会拿到一条半对的话术，比没有更糟。
这种情况下宁可走大模型生成。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

from ..config import KBConfig
from ..core.models import Hit, RetrievalResult
from ..nlp.normalize import query_of
from .index import HybridIndex
from .loader import load_documents


@dataclass
class KBStats:
    docs: int = 0
    files: int = 0
    vectors: bool = False
    build_ms: float = 0.0
    errors: list[str] | None = None


class Retriever:
    def __init__(self, cfg: KBConfig, kb_dir: Path, index_dir: Path, log: logging.Logger) -> None:
        self.cfg = cfg
        self.kb_dir = kb_dir
        self.index = HybridIndex(cfg, index_dir, log)
        self.log = log
        self.ready = False
        self.stats = KBStats(errors=[])
        self.last_latency_ms = 0.0

    def ensure_ready(self) -> None:
        started = time.perf_counter()
        docs, report = load_documents(self.kb_dir)
        self.index.build(docs)
        self.stats = KBStats(
            docs=len(docs),
            files=report.files,
            vectors=self.index.vector_enabled,
            build_ms=(time.perf_counter() - started) * 1000.0,
            errors=list(report.errors),
        )
        self.ready = True
        self.log.info(
            "话术库就绪：%d 条 / %d 文件 / 语义检索=%s / %.0fms",
            self.stats.docs, self.stats.files,
            "开" if self.stats.vectors else "关", self.stats.build_ms,
        )
        for err in report.errors:
            self.log.warning("话术库：%s", err)

    def retrieve(self, text: str, top_k: int | None = None) -> RetrievalResult:
        if not self.ready:
            return RetrievalResult(hit=False, reason="not_ready")
        query = query_of(text)
        if len(query) < 2:
            return RetrievalResult(hit=False, reason="empty")

        k = top_k or self.cfg.top_k
        started = time.perf_counter()
        bm_hits = self.index.search_bm25(query, max(k * 3, 8))
        vec_hits = self.index.search_vector(query, max(k * 3, 8)) if self.index.vector_enabled else []
        hits: list[Hit] = self.index.fuse(bm_hits, vec_hits)
        self.last_latency_ms = (time.perf_counter() - started) * 1000.0

        if not hits:
            return RetrievalResult(hit=False, reason="empty")

        top = hits[0]
        second = hits[1].score if len(hits) > 1 else 0.0

        if top.score < self.cfg.hit_threshold:
            return RetrievalResult(False, hits[:k], top.score, "low_score")
        # 不做「分数够高就跳过间隔检查」的例外：实测「投诉」「扣费」这类单词查询会让
        # 两条话术得分只差 0.01，给了例外就会把歧义判成命中，坐席拿到半对的答案。
        if (top.score - second) < self.cfg.margin:
            return RetrievalResult(False, hits[:k], top.score, "ambiguous")
        return RetrievalResult(True, hits[:k], top.score, "hit")
