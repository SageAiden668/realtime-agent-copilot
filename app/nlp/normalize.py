"""文本归一化与分词。

会话口语带大量填充词（「那个」「就是说」），直接拿去检索会稀释关键词权重，
也会让 BM25 命中一堆无关话术。所以检索前必须做一次「去噪」。
分词优先 jieba；缺失时退化为汉字二元组，保证 BM25 仍可用。
"""

from __future__ import annotations

import re
import threading

from ..utils.text import strip_punct

FILLERS = [
    # 「就是说」必须排在「就是」之前，否则长填充词会被截成残句
    "就是说", "怎么说呢", "我跟你说", "那个", "这个", "然后", "就是", "其实", "反正",
    "对吧", "是不是", "好不好", "对不对", "呃", "嗯", "啊", "哦", "呀", "嘛",
]

STOPWORDS = set(
    "的 了 是 在 我 你 他 她 它 我们 你们 他们 这 那 这个 那个 就 都 也 还 又 再 和 与 跟 "
    "但 但是 而 而且 所以 因为 如果 虽然 一个 一些 什么 怎么 怎样 为什么 可以 能 会 要 "
    "有 没有 不 没 很 太 更 最 已经 正在 一下 这样 那样 时候 现在 就是 的话".split()
)

_jieba = None
_jieba_lock = threading.Lock()


def _get_jieba():
    global _jieba
    if _jieba is not None:
        return _jieba
    with _jieba_lock:
        if _jieba is None:
            try:
                import jieba  # type: ignore

                jieba.setLogLevel(60)
                jieba.initialize()
                _jieba = jieba
            except Exception:
                _jieba = False
        return _jieba


def strip_fillers(text: str) -> str:
    out = text
    for filler in FILLERS:
        out = out.replace(filler, " ")
    return re.sub(r"\s+", " ", out).strip()


def clean(text: str) -> str:
    text = strip_punct(text)
    return re.sub(r"\s+", "", text)


def tokenize(text: str) -> list[str]:
    text = strip_fillers(text)
    jieba = _get_jieba()
    if jieba:
        words = list(jieba.cut(text))
    else:
        chars = clean(text)
        words = [chars[i : i + 2] for i in range(max(0, len(chars) - 1))]
    tokens = []
    for w in words:
        w = w.strip()
        if not w or w in STOPWORDS:
            continue
        if len(w) == 1 and "\u4e00" <= w <= "\u9fff":
            # 单字信息量太低，除非是业务强相关字
            continue
        if w.isdigit():
            continue
        tokens.append(w)
    return tokens or [clean(text)]


def query_of(text: str, limit: int = 60) -> str:
    """把一句口语压成检索查询串。"""
    q = strip_fillers(text)
    q = re.sub(r"[^\w\u4e00-\u9fff]+", " ", q).strip()
    return q[:limit]


def keywords(text: str, top: int = 6) -> list[str]:
    tokens = tokenize(text)
    seen: list[str] = []
    for t in tokens:
        if t not in seen:
            seen.append(t)
    return seen[:top]
