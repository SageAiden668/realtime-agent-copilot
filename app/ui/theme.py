"""视觉主题。

深色是刻意的：整窗 alpha 0.94 时，深色底上的浅色文字对比度远高于浅色底，
这是「必须整窗半透明」这一 tkinter 限制下唯一能让文字保持可读的做法。
"""

from __future__ import annotations

from ..config import UIConfig

PALETTE = {
    "bg": "#15171C",
    "panel": "#1D2027",
    "panel_alt": "#232833",
    "border": "#2E3440",
    "text": "#E6E9EF",
    "muted": "#8E97A8",
    "accent": "#6FA8FF",
    "customer": "#F0B45A",
    "agent": "#7FB2FF",
    "danger": "#F06A6A",
    "warn": "#E5C15E",
    "ok": "#5FCF9B",
}

SOURCE_LABEL = {
    "kb": "知识库",
    "llm": "大模型",
    "fallback": "降级",
}

SOURCE_COLOR = {
    "kb": PALETTE["ok"],
    "llm": PALETTE["accent"],
    "fallback": PALETTE["warn"],
}


def fonts(cfg: UIConfig) -> dict[str, tuple]:
    family = cfg.font_family or "Microsoft YaHei UI"
    size = max(8, int(cfg.font_size))
    return {
        "title": (family, size, "bold"),
        "body": (family, size),
        "body_bold": (family, size, "bold"),
        "small": (family, max(8, size - 1)),
        "tiny": (family, max(7, size - 2)),
        "mono": ("Consolas", max(8, size - 1)),
    }
