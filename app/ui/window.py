"""置顶半透明悬浮窗。

窗口行为：
- 无标题栏（overrideredirect），自绘拖拽区，避免坐席误拖到屏幕外还找不回来；
- 整窗半透明 + 置顶，压在通话软件上方但不遮挡关键区域（默认贴右下角）；
- 「穿透」模式让鼠标直接穿过窗口点到下面的通话软件，处理完再点回来；
- 所有 UI 更新只发生在主线程，靠 root.after(50) 轮询队列——线程直接碰 tk 控件
  在 Windows 上会随机崩（Tcl_AsyncDelete），这是 tkinter 最典型的坑。
"""

from __future__ import annotations

import ctypes
import logging
import queue
import tkinter as tk

from ..config import AppConfig
from ..core.bus import (
    EV_EMOTION,
    EV_HOTKEY,
    EV_LOG,
    EV_STATUS,
    EV_SUGGESTION,
    EV_TRANSCRIPT,
)
from ..core.models import EmotionState, Suggestion, TranscriptSegment
from .theme import PALETTE
from .theme import fonts as build_fonts
from .widgets import EmotionBar, StatusBar, SuggestionView, TitleBar, TranscriptView

_GWL_EXSTYLE = -20
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_LAYERED = 0x00080000


class FloatingWindow:
    def __init__(self, cfg: AppConfig, ui_queue: queue.Queue, controller, log: logging.Logger) -> None:
        self.cfg = cfg
        self.ui_q = ui_queue
        self.controller = controller
        self.log = log
        self.fonts = build_fonts(cfg.ui)

        self._click_through = False
        self._collapsed = False
        self._expanded_height = int(cfg.ui.height)
        self._drag_off = (0, 0)
        self._keyboard = None

        self.root = tk.Tk()
        self.root.title("坐席辅助")
        self.root.configure(bg=PALETTE["border"])
        self._setup_window_attrs()
        self._build()
        self._place_window()
        self._setup_hotkeys()

        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(50, self._pump)
        self.root.after(1000, self._tick)

    # ---------------- 构建 ----------------

    def _setup_window_attrs(self) -> None:
        try:
            self.root.overrideredirect(True)
        except tk.TclError:
            pass
        try:
            self.root.attributes("-topmost", bool(self.cfg.ui.topmost))
        except tk.TclError:
            pass
        try:
            self.root.attributes("-alpha", float(self.cfg.ui.alpha))
        except tk.TclError:
            pass
        try:
            self.root.attributes("-toolwindow", True)
        except tk.TclError:
            pass

    def _build(self) -> None:
        outer = tk.Frame(self.root, bg=PALETTE["border"])
        outer.pack(fill="both", expand=True)
        inner = tk.Frame(outer, bg=PALETTE["bg"])
        inner.pack(fill="both", expand=True, padx=1, pady=1)

        self.titlebar = TitleBar(
            inner,
            self.fonts["title"],
            self.fonts["small"],
            on_collapse=self.toggle_collapse,
            on_settings=self.open_settings,
            on_click_through=self.toggle_click_through,
            on_close=self.close,
        )
        self.titlebar.pack(fill="x")
        for widget in self.titlebar._draggable:
            widget.bind("<ButtonPress-1>", self._drag_start)
            widget.bind("<B1-Motion>", self._drag_move)

        self.body = tk.Frame(inner, bg=PALETTE["bg"])
        self.body.pack(fill="both", expand=True)

        self.transcript = TranscriptView(self.body, self.fonts)
        self.transcript.pack(fill="both", expand=True)

        tk.Frame(self.body, bg=PALETTE["border"], height=1).pack(fill="x")

        self.emotion = EmotionBar(self.body, self.fonts)
        self.emotion.pack(fill="x")

        holder = tk.Frame(self.body, bg=PALETTE["panel_alt"], height=190)
        holder.pack(fill="x")
        holder.pack_propagate(False)
        self.suggestion = SuggestionView(holder, self.fonts)
        self.suggestion.pack(fill="both", expand=True)

        self.statusbar = StatusBar(inner, self.fonts)
        self.statusbar.pack(fill="x")

    def _place_window(self) -> None:
        width = int(self.cfg.ui.width)
        height = int(self.cfg.ui.height)
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        x = max(0, screen_w - width - 24)
        y = max(0, screen_h - height - 90)
        self.root.geometry(f"{width}x{height}+{x}+{y}")

    # ---------------- 交互 ----------------

    def _drag_start(self, event) -> None:
        self._drag_off = (
            event.x_root - self.root.winfo_x(),
            event.y_root - self.root.winfo_y(),
        )

    def _drag_move(self, event) -> None:
        x = event.x_root - self._drag_off[0]
        y = event.y_root - self._drag_off[1]
        self.root.geometry(f"+{x}+{y}")

    def toggle_collapse(self) -> None:
        if self._collapsed:
            self.body.pack(fill="both", expand=True, after=self.titlebar)
            self.statusbar.pack(fill="x")
            width = int(self.cfg.ui.width)
            x = self.root.winfo_x()
            y = self.root.winfo_y()
            self.root.geometry(f"{width}x{self._expanded_height}+{x}+{y}")
        else:
            self._expanded_height = max(60, self.root.winfo_height())
            self.body.pack_forget()
            self.statusbar.pack_forget()
            width = int(self.cfg.ui.width)
            x = self.root.winfo_x()
            y = self.root.winfo_y()
            self.root.geometry(f"{width}x32+{x}+{y}")
        self._collapsed = not self._collapsed

    def toggle_click_through(self) -> None:
        self._click_through = not self._click_through
        if self._apply_click_through(self._click_through):
            self.statusbar.set("穿透模式：开（快捷键可关闭）" if self._click_through else "穿透模式：关")
        else:
            self._click_through = False

    def _apply_click_through(self, enabled: bool) -> bool:
        try:
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id()) or self.root.winfo_id()
            style = ctypes.windll.user32.GetWindowLongW(hwnd, _GWL_EXSTYLE)
            if enabled:
                style |= _WS_EX_LAYERED | _WS_EX_TRANSPARENT
            else:
                style &= ~_WS_EX_TRANSPARENT
            ctypes.windll.user32.SetWindowLongW(hwnd, _GWL_EXSTYLE, style)
            return True
        except Exception as exc:
            self.log.warning("切换鼠标穿透失败（非 Windows 或权限不足）：%s", exc)
            return False

    def open_settings(self) -> None:
        try:
            self.controller.open_settings()
        except Exception as exc:
            self.log.exception("打开设置失败：%s", exc)

    def _setup_hotkeys(self) -> None:
        if not self.cfg.ui.hotkeys:
            return
        try:
            import keyboard  # type: ignore

            keyboard.add_hotkey(
                self.cfg.ui.toggle_hotkey, lambda: self._post_hotkey("toggle")
            )
            keyboard.add_hotkey(
                self.cfg.ui.click_through_hotkey, lambda: self._post_hotkey("through")
            )
            self._keyboard = keyboard
            self.log.info(
                "全局热键已注册：%s 折叠 / %s 穿透",
                self.cfg.ui.toggle_hotkey, self.cfg.ui.click_through_hotkey,
            )
        except Exception as exc:
            self.log.warning("全局热键不可用（%s），可在窗口内手动操作", exc)

    def _post_hotkey(self, action: str) -> None:
        # 热键回调跑在 keyboard 的线程里，不能直接碰 tk，必须转到 UI 队列
        try:
            self.ui_q.put_nowait((EV_HOTKEY, action))
        except queue.Full:
            pass

    # ---------------- 事件循环 ----------------

    def _pump(self) -> None:
        try:
            for _ in range(60):
                try:
                    kind, payload = self.ui_q.get_nowait()
                except queue.Empty:
                    break
                self._dispatch(kind, payload)
        except tk.TclError:
            return
        self.root.after(50, self._pump)

    def _dispatch(self, kind: str, payload) -> None:
        if kind == EV_TRANSCRIPT and isinstance(payload, TranscriptSegment):
            self.transcript.append(payload)
        elif kind == EV_SUGGESTION and isinstance(payload, Suggestion):
            self.suggestion.show(payload)
        elif kind == EV_EMOTION and isinstance(payload, EmotionState):
            self.emotion.update_state(payload)
        elif kind == EV_STATUS:
            self.statusbar.set(str(payload))
        elif kind == EV_LOG:
            self.transcript.system(str(payload))
        elif kind == EV_HOTKEY:
            if payload == "toggle":
                self.toggle_collapse()
            elif payload == "through":
                self.toggle_click_through()

    def _tick(self) -> None:
        try:
            self.statusbar.set(self.controller.status_line())
        except Exception:
            pass
        try:
            self.titlebar.set_state(self.controller.audio_running)
        except Exception:
            pass
        self.root.after(1000, self._tick)

    # ---------------- 关闭 ----------------

    def close(self) -> None:
        if self._keyboard is not None:
            try:
                self._keyboard.unhook_all_hotkeys()
            except Exception:
                pass
            self._keyboard = None
        try:
            self.controller.shutdown()
        except Exception as exc:
            self.log.exception("关闭时出错：%s", exc)
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def run(self) -> None:
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            self.close()
