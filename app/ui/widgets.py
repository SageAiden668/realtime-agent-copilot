"""界面组件。

刻意全部用 tk / ttk 原生控件，不引第三方 UI 库：
坐席机通常有安全软件白名单，依赖越少越容易过；而且这个窗口只需要显示文本与色条，
用 Web 技术栈属于杀鸡用牛刀。
"""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable

from ..core.models import EmotionState, Suggestion, TranscriptSegment
from ..utils.text import fmt_clock
from .theme import PALETTE, SOURCE_LABEL


def make_button(master: tk.Misc, text: str, font, command: Callable[[], None]) -> tk.Label:
    # width 留 0（自然宽度）：中文字宽约为 ASCII 两倍，写死字符宽度会把「设置」裁掉
    btn = tk.Label(
        master,
        text=text,
        font=font,
        fg=PALETTE["muted"],
        bg=PALETTE["panel"],
        padx=6,
        cursor="hand2",
    )
    btn.bind("<Button-1>", lambda _e: command())
    btn.bind("<Enter>", lambda _e: btn.configure(fg=PALETTE["text"], bg=PALETTE["panel_alt"]))
    btn.bind("<Leave>", lambda _e: btn.configure(fg=PALETTE["muted"], bg=PALETTE["panel"]))
    return btn


class TitleBar(tk.Frame):
    def __init__(
        self,
        master: tk.Misc,
        font_title,
        font_small,
        on_collapse: Callable[[], None],
        on_settings: Callable[[], None],
        on_click_through: Callable[[], None],
        on_close: Callable[[], None],
    ) -> None:
        super().__init__(master, bg=PALETTE["panel"], height=30)
        self.pack_propagate(False)

        left = tk.Frame(self, bg=PALETTE["panel"])
        left.pack(side="left", fill="y", padx=(10, 0))

        self.dot = tk.Canvas(left, width=10, height=10, bg=PALETTE["panel"], highlightthickness=0)
        self.dot.pack(side="left", pady=(10, 0))
        self._dot_id = self.dot.create_oval(1, 1, 9, 9, fill=PALETTE["muted"], outline="")

        self.title = tk.Label(
            left, text="坐席辅助", font=font_title, fg=PALETTE["text"], bg=PALETTE["panel"]
        )
        self.title.pack(side="left", padx=(6, 0))

        self.hint = tk.Label(
            left, text="监听中", font=font_small, fg=PALETTE["muted"], bg=PALETTE["panel"]
        )
        self.hint.pack(side="left", padx=(8, 0))

        right = tk.Frame(self, bg=PALETTE["panel"])
        right.pack(side="right", fill="y", padx=(0, 6))
        for text, cmd in (
            ("—", on_collapse),
            ("设置", on_settings),
            ("穿透", on_click_through),
            ("✕", on_close),
        ):
            make_button(right, text, font_small, cmd).pack(side="left", fill="y")

        self._draggable = [self, left, self.title, self.hint]

    def set_state(self, listening: bool, text: str = "") -> None:
        self.dot.itemconfigure(self._dot_id, fill=PALETTE["ok"] if listening else PALETTE["danger"])
        self.hint.configure(text=text or ("监听中" if listening else "已停止"))


class TranscriptView(tk.Frame):
    MAX_LINES = 800

    def __init__(self, master: tk.Misc, fonts: dict) -> None:
        super().__init__(master, bg=PALETTE["panel"])
        self.fonts = fonts

        self.text = tk.Text(
            self,
            bg=PALETTE["panel"],
            fg=PALETTE["text"],
            font=fonts["body"],
            bd=0,
            highlightthickness=0,
            wrap="word",
            state="disabled",
            padx=12,
            pady=10,
            spacing1=2,
            spacing3=6,
            insertbackground=PALETTE["text"],
            selectbackground=PALETTE["panel_alt"],
            cursor="arrow",
        )
        self.scroll = tk.Scrollbar(
            self, orient="vertical", command=self.text.yview, width=8,
            bg=PALETTE["panel"], troughcolor=PALETTE["panel"], bd=0,
            highlightthickness=0, elementborderwidth=0,
        )
        self.text.configure(yscrollcommand=self.scroll.set)
        self.text.pack(side="left", fill="both", expand=True)
        self.scroll.pack(side="right", fill="y")

        self.text.tag_configure("ts", foreground=PALETTE["muted"], font=fonts["tiny"])
        self.text.tag_configure("spk_c", foreground=PALETTE["customer"], font=fonts["body_bold"])
        self.text.tag_configure("spk_a", foreground=PALETTE["agent"], font=fonts["body_bold"])
        self.text.tag_configure("body", foreground=PALETTE["text"], font=fonts["body"])
        self.text.tag_configure("sys", foreground=PALETTE["muted"], font=fonts["small"])

    def _enable(self) -> None:
        self.text.configure(state="normal")

    def _disable(self) -> None:
        self.text.configure(state="disabled")

    def _at_bottom(self) -> bool:
        try:
            return self.text.yview()[1] > 0.985
        except tk.TclError:
            return True

    def append(self, seg: TranscriptSegment) -> None:
        stick = self._at_bottom()
        self._enable()
        self.text.insert("end", f"[{fmt_clock(seg.t_start)}] ", "ts")
        self.text.insert("end", f"{seg.label} ", "spk_c" if seg.speaker == "customer" else "spk_a")
        self.text.insert("end", seg.text + "\n", "body")
        self._trim()
        self._disable()
        if stick:
            self.text.see("end")

    def system(self, message: str) -> None:
        stick = self._at_bottom()
        self._enable()
        self.text.insert("end", f"{message}\n", "sys")
        self._disable()
        if stick:
            self.text.see("end")

    def _trim(self) -> None:
        try:
            lines = int(self.text.index("end-1c").split(".")[0])
        except (tk.TclError, ValueError):
            return
        if lines > self.MAX_LINES:
            self.text.delete("1.0", f"{lines - self.MAX_LINES // 2}.0")

    def clear(self) -> None:
        self._enable()
        self.text.delete("1.0", "end")
        self._disable()


class SuggestionView(tk.Frame):
    def __init__(self, master: tk.Misc, fonts: dict) -> None:
        super().__init__(master, bg=PALETTE["panel_alt"])
        self.fonts = fonts

        self.text = tk.Text(
            self,
            bg=PALETTE["panel_alt"],
            fg=PALETTE["text"],
            font=fonts["body"],
            bd=0,
            highlightthickness=0,
            wrap="word",
            state="disabled",
            padx=12,
            pady=8,
            spacing1=1,
            spacing3=4,
            cursor="arrow",
        )
        self.scroll = tk.Scrollbar(
            self, orient="vertical", command=self.text.yview, width=8,
            bg=PALETTE["panel_alt"], troughcolor=PALETTE["panel_alt"], bd=0,
            highlightthickness=0, elementborderwidth=0,
        )
        self.text.configure(yscrollcommand=self.scroll.set)
        self.text.pack(side="left", fill="both", expand=True)
        self.scroll.pack(side="right", fill="y")

        self.text.tag_configure("badge", font=fonts["tiny"], foreground=PALETTE["ok"])
        self.text.tag_configure("meta", font=fonts["tiny"], foreground=PALETTE["muted"])
        self.text.tag_configure("reply", font=fonts["body"], foreground=PALETTE["text"], spacing1=4, spacing3=6)
        self.text.tag_configure("bullet", font=fonts["small"], foreground=PALETTE["muted"])
        self.text.tag_configure("risk", font=fonts["small"], foreground=PALETTE["warn"])
        self.text.tag_configure("idle", font=fonts["small"], foreground=PALETTE["muted"])

        self.show_idle("等待客户发言…")

    def _rewrite(self, blocks: list[tuple[str, str]]) -> None:
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        for content, tag in blocks:
            self.text.insert("end", content, tag)
        self.text.configure(state="disabled")
        self.text.yview_moveto(0.0)

    def show_idle(self, message: str = "等待客户发言…") -> None:
        self._rewrite([(message, "idle")])

    def show(self, sug: Suggestion) -> None:
        blocks: list[tuple[str, str]] = []
        label = SOURCE_LABEL.get(sug.source, sug.source)
        blocks.append((f"[{label}]", "badge"))
        if sug.note:
            blocks.append((f"  {sug.note}", "meta"))
        if sug.latency_ms:
            blocks.append((f"  {sug.latency_ms:.0f}ms", "meta"))
        blocks.append(("\n", "meta"))
        blocks.append((sug.text, "reply"))
        if sug.points:
            for point in sug.points[:4]:
                blocks.append((f"\n· {point}", "bullet"))
        if sug.risk:
            blocks.append((f"\n风险：{sug.risk}", "risk"))
        self._rewrite(blocks)


class EmotionBar(tk.Frame):
    HEIGHT = 54

    def __init__(self, master: tk.Misc, fonts: dict) -> None:
        super().__init__(master, bg=PALETTE["panel"], height=self.HEIGHT)
        self.pack_propagate(False)
        self.fonts = fonts
        self.canvas = tk.Canvas(
            self, bg=PALETTE["panel"], height=self.HEIGHT, highlightthickness=0, bd=0
        )
        self.canvas.pack(fill="both", expand=True)
        self._state: EmotionState | None = None
        self.canvas.bind("<Configure>", lambda _e: self._draw())

    def update_state(self, state: EmotionState) -> None:
        self._state = state
        self._draw()

    def _color(self, score: int) -> str:
        if score < 40:
            return PALETTE["ok"]
        if score < 60:
            return PALETTE["accent"]
        if score < 78:
            return PALETTE["warn"]
        return PALETTE["danger"]

    def _draw(self) -> None:
        c = self.canvas
        c.delete("all")
        width = max(c.winfo_width(), 120)
        state = self._state
        label = state.label if state else "—"
        score = state.score if state else 0
        trend = {"up": "↑", "down": "↓", "flat": "→"}.get(state.trend if state else "flat", "→")

        c.create_text(12, 16, text="客户情绪", anchor="w", fill=PALETTE["muted"], font=self.fonts["tiny"])
        c.create_text(
            width - 12, 16, text=f"{label} {score}{trend}", anchor="e",
            fill=self._color(score) if state else PALETTE["muted"], font=self.fonts["small"],
        )

        top, bottom = 32, 38
        c.create_rectangle(12, top, width - 12, bottom, fill=PALETTE["panel_alt"], outline="")
        if state and score > 0:
            bar_w = (width - 24) * min(score, 100) / 100.0
            c.create_rectangle(12, top, 12 + bar_w, bottom, fill=self._color(score), outline="")
        for ratio in (0.3, 0.5, 0.7):
            x = 12 + (width - 24) * ratio
            c.create_line(x, top, x, bottom, fill=PALETTE["bg"])


class StatusBar(tk.Frame):
    def __init__(self, master: tk.Misc, fonts: dict) -> None:
        super().__init__(master, bg=PALETTE["panel"], height=20)
        self.pack_propagate(False)
        self.var = tk.StringVar(value="初始化…")
        tk.Label(
            self, textvariable=self.var, font=fonts["tiny"], fg=PALETTE["muted"],
            bg=PALETTE["panel"], anchor="w",
        ).pack(fill="x", padx=10)

    def set(self, text: str) -> None:
        self.var.set(text)
