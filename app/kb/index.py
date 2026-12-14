"""混合索引：BM25 词面检索 + BGE 语义向量。

为什么两者都要：
- 话术库的词很「硬」（退保、违约金、工信部），BM25 一次命中，语义模型反而可能
  被近义句带偏；
- 客户说的是白话（「不想用了」「你们这个钱扣得不对」），字面不重合，这时只有
  向量能救。
融合用 RRF（倒数排名融合）排序——它对两路分数的量纲差异免疫，不需要调权重；
但 RRF 只用于排序，置信度另算（见 retriever.py 的说明）。

BM25 自己实现（约 40 行），省掉一个依赖；带倒排索引，几千条话术的分词检索在 10ms 内。
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections import Counter
from pathlib import Path

import numpy as np

from ..config import KBConfig
from ..core.models import Hit, KBDoc
from ..nlp.normalize import tokenize

BGE_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


class BM25:
    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(corpus)
        self.doc_len = np.asarray([len(d) for d in corpus], dtype=np.float32)
        self.avgdl = float(self.doc_len.mean()) if self.n_docs else 1.0
        self.postings: dict[str, list[tuple[int, int]]] = {}
        df: Counter[str] = Counter()
        for i, doc in enumerate(corpus):
            counts = Counter(doc)
            for term, freq in counts.items():
                self.postings.setdefault(term, []).append((i, freq))
                df[term] += 1
        self.idf = {
            term: math.log((self.n_docs - n + 0.5) / (n + 0.5) + 1.0) for term, n in df.items()
        }

    def score_and_coverage(self, query_tokens: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """返回 (BM25 分数, 查询词覆盖率)。

        覆盖率 = 该文档命中的「不同查询词」占查询词总数的比例。
        它比原始 BM25 分数更适合做「命中判定」：BM25 分数受文档长度、词频饱和
        影响，在不同话术库里量纲不一致；覆盖率是 0~1 的稳定量，能跨库使用。
        """
        scores = np.zeros(self.n_docs, dtype=np.float32)
        coverage = np.zeros(self.n_docs, dtype=np.float32)
        if not self.n_docs:
            return scores, coverage
        terms = [t for t in set(query_tokens) if t in self.postings]
        if not terms:
            return scores, coverage
        for term in terms:
            idf = self.idf.get(term) or 0.0
            for idx, freq in self.postings[term]:
                coverage[idx] += 1.0
                if idf <= 0:
                    continue
                denom = freq + self.k1 * (
                    1.0 - self.b + self.b * float(self.doc_len[idx]) / max(self.avgdl, 1e-6)
                )
                scores[idx] += idf * freq * (self.k1 + 1.0) / denom
        coverage /= float(len(terms))
        return scores, coverage


class HybridIndex:
    def __init__(self, cfg: KBConfig, index_dir: Path, log: logging.Logger) -> None:
        self.cfg = cfg
        self.index_dir = index_dir
        self.log = log
        self.docs: list[KBDoc] = []
        self.bm25: BM25 | None = None
        self.vectors: np.ndarray | None = None
        self._st_model = None
        self.vector_dim = 0
        self.vector_enabled = False

    # ---------------- 构建 ----------------

    def build(self, docs: list[KBDoc]) -> None:
        self.docs = docs
        corpus = [tokenize(f"{d.question} {d.question} {d.answer}") for d in docs]
        self.bm25 = BM25(corpus)
        self.vectors = None
        self.vector_dim = 0
        self.vector_enabled = False
        if self.cfg.enable_vectors and docs:
            self._build_vectors()

    def _signature(self) -> str:
        raw = "\n".join(f"{d.id}|{d.question}|{d.answer}" for d in self.docs)
        raw += f"|{self.cfg.embedding_model}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def _cache_paths(self) -> tuple[Path, Path]:
        return self.index_dir / "vectors.npy", self.index_dir / "vectors.meta.json"

    def _build_vectors(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except Exception:
            self.log.warning(
                "未安装 sentence-transformers，语义检索关闭，仅用 BM25。"
                "需要语义检索请执行：pip install -r requirements-optional.txt"
            )
            return

        signature = self._signature()

        # 模型必须加载：缓存省的是「文档编码」的时间，而查询侧每次都要用它编码
        try:
            self._st_model = SentenceTransformer(self.cfg.embedding_model)
        except Exception as exc:
            self.log.warning("语义模型加载失败（%s），退化为纯 BM25", exc)
            return

        cached = self._load_cache(signature)
        if cached is not None:
            self.vectors = cached
            self.vector_dim = int(cached.shape[1])
            self.vector_enabled = True
            self.log.info("语义向量已从缓存加载：%d 条 / %d 维", cached.shape[0], self.vector_dim)
            return

        try:
            texts = [f"{d.question}。{d.answer}" for d in self.docs]
            vectors = self._st_model.encode(
                texts,
                batch_size=32,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            self.vectors = np.asarray(vectors, dtype=np.float32)
            self.vector_dim = int(self.vectors.shape[1])
            self.vector_enabled = True
            self._save_cache(signature)
            self.log.info("语义向量构建完成：%d 条 / %d 维", *self.vectors.shape)
        except Exception as exc:
            self.log.warning("语义向量构建失败（%s），退化为纯 BM25", exc)
            self.vectors = None
            self.vector_enabled = False

    def _load_cache(self, signature: str) -> np.ndarray | None:
        vec_path, meta_path = self._cache_paths()
        if not (vec_path.exists() and meta_path.exists()):
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("signature") != signature or meta.get("count") != len(self.docs):
                return None
            return np.load(vec_path)
        except Exception:
            return None

    def _save_cache(self, signature: str) -> None:
        if self.vectors is None:
            return
        vec_path, meta_path = self._cache_paths()
        try:
            self.index_dir.mkdir(parents=True, exist_ok=True)
            np.save(vec_path, self.vectors)
            meta_path.write_text(
                json.dumps(
                    {
                        "signature": signature,
                        "count": int(self.vectors.shape[0]),
                        "dim": int(self.vectors.shape[1]),
                        "model": self.cfg.embedding_model,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        except Exception as exc:
            self.log.debug("向量缓存写入失败：%s", exc)

    # ---------------- 检索 ----------------

    def search_bm25(self, query: str, top_k: int) -> list[tuple[int, float, float]]:
        """返回 [(文档下标, BM25 分数, 查询词覆盖率)]。"""
        if self.bm25 is None:
            return []
        scores, coverage = self.bm25.score_and_coverage(tokenize(query))
        if scores.size == 0:
            return []
        k = min(top_k, scores.size)
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [(int(i), float(scores[i]), float(coverage[i])) for i in idx if scores[i] > 0]

    def search_vector(self, query: str, top_k: int) -> list[tuple[int, float]]:
        if not self.vector_enabled or self.vectors is None:
            return []
        model = self._st_model
        if model is None:
            # 走缓存启动时没有模型实例，按需补加载
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                model = SentenceTransformer(self.cfg.embedding_model)
                self._st_model = model
            except Exception:
                self.vector_enabled = False
                return []
        try:
            qv = model.encode(
                [BGE_QUERY_PREFIX + query],
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        except Exception as exc:
            self.log.debug("查询向量化失败：%s", exc)
            return []
        sims = self.vectors @ np.asarray(qv, dtype=np.float32).reshape(-1)
        k = min(top_k, sims.size)
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        return [(int(i), float(sims[i])) for i in idx]

    def vector_confidence(self, cos: float) -> float:
        """把 BGE 余弦相似度映射到 0~1 的可用置信度。

        BGE-small-zh 的相关句对通常落在 0.55~0.78，无关句对 0.25~0.40。
        线性映射比直接取余弦更接近「命中/未命中」的实际体感。
        """
        return max(0.0, min(1.0, (cos - 0.30) / 0.45))

    @staticmethod
    def bm25_confidence(score: float, coverage: float) -> float:
        """覆盖率为主、分数饱和为辅。

        为什么以覆盖率为主：BM25 原始分数受文档长度与词频饱和影响，跨话术库没有
        统一量纲（同一句话在短库得 3 分、在长库得 12 分都正常），拿它当阈值不可移植。
        覆盖率是 0~1 的稳定量，阈值才有意义。
        """
        if score <= 0 and coverage <= 0:
            return 0.0
        saturate = 1.0 - math.exp(-max(0.0, score) / 6.0)
        return max(0.0, min(1.0, 0.65 * coverage + 0.35 * saturate))

    def fuse(
        self,
        bm25_hits: list[tuple[int, float, float]],
        vec_hits: list[tuple[int, float]],
    ) -> list[Hit]:
        k = max(1, self.cfg.rrf_k)
        fused: dict[int, float] = {}
        for rank, item in enumerate(bm25_hits):
            idx = item[0]
            fused[idx] = fused.get(idx, 0.0) + self.cfg.bm25_weight / (k + rank + 1)
        for rank, item in enumerate(vec_hits):
            idx = item[0]
            fused[idx] = fused.get(idx, 0.0) + self.cfg.vector_weight / (k + rank + 1)
        if not fused:
            return []

        bm_conf = {i: self.bm25_confidence(s, c) for i, s, c in bm25_hits}
        vec_conf = {i: self.vector_confidence(s) for i, s in vec_hits}

        rows: list[tuple[float, float, int]] = []
        for idx, rrf in fused.items():
            # 取两路证据的最大值：词面强命中不该被语义分拖累，同义改写也不该被 0 分拖累
            conf = max(bm_conf.get(idx, 0.0), vec_conf.get(idx, 0.0))
            rows.append((conf, rrf, idx))

        # 置信度主排序，RRF 处理置信度并列的情况
        rows.sort(key=lambda r: (-r[0], -r[1]))
        return [Hit(doc=self.docs[idx], score=conf, source="fused") for conf, _, idx in rows]
