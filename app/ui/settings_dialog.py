"""设置面板：设备选择、话术库维护、模型状态。

为什么必须给「设备选择」：坐席机的音频设备五花八门（USB 耳麦、蓝牙耳机、
笔记本内置阵列麦），自动挑默认设备经常挑错——挑到内置麦就会把整个办公室的
人声都转写进来。让用户能在界面上换设备，比让用户改 YAML 现实得多。
"""

from __future__ import annotations

import logging
import tkinter as tk
from tkinter import ttk

from ..config import AppConfig
from .theme import PALETTE
from .theme import fonts as build_fonts


class SettingsDialog(tk.Toplevel):
    def __init__(self, master: tk.Misc, controller, cfg: AppConfig, log: logging.Logger) -> None:
        super().__init__(master)
        self.controller = controller
        self.cfg = cfg
        self.log = log
        self.fonts = build_fonts(cfg.ui)

        self.title("坐席辅助 · 设置")
        self.configure(bg=PALETTE["bg"])
        self.resizable(False, False)
        self.transient(master)
        try:
            self.attributes("-topmost", True)
        except tk.TclError:
            pass

        self._devices = controller.list_devices()
        self._build()
        self._poll_levels()

        self.update_idletasks()
        x = max(0, master.winfo_x() - 380)
        y = master.winfo_y()
        self.geometry(f"+{x}+{y}")

    # ---------------- 构建 ----------------

    def _build(self) -> None:
        pad = {"padx": 14}
        row = 0

        tk.Label(
            self, text="音频设备", font=self.fonts["body_bold"], fg=PALETTE["accent"], bg=PALETTE["bg"]
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=(14, 6), **pad)
        row += 1

        self.loopback_var = tk.StringVar(value=self._current_label(is_loopback=True))
        self.mic_var = tk.StringVar(value=self._current_label(is_loopback=False))
        loopbacks = [d for d in self._devices if d.is_loopback]
        inputs = [d for d in self._devices if not d.is_loopback]

        row = self._combo_row(row, "客户声（Loopback）", loopbacks, self.loopback_var)
        row = self._combo_row(row, "客服声（麦克风）", inputs, self.mic_var)

        self.level_var = tk.StringVar(value="电平：—")
        tk.Label(
            self, textvariable=self.level_var, font=self.fonts["tiny"],
            fg=PALETTE["muted"], bg=PALETTE["bg"], anchor="w",
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=(2, 10), **pad)
        row += 1

        tk.Frame(self, bg=PALETTE["border"], height=1).grid(
            row=row, column=0, columnspan=2, sticky="ew", padx=14, pady=6
        )
        row += 1

        tk.Label(
            self, text="知识库 / 模型", font=self.fonts["body_bold"],
            fg=PALETTE["accent"], bg=PALETTE["bg"],
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=(6, 4), **pad)
        row += 1

        info = self.controller.status_info()
        self.kb_var = tk.StringVar(
            value=f"话术库：{info.get('kb_docs', 0)} 条 / 语义检索={'开' if info.get('kb_vectors') else '关'}"
        )
        self.asr_var = tk.StringVar(value=f"语音识别：{info.get('asr', '-')}")
        self.llm_var = tk.StringVar(value=f"大模型：{info.get('llm', '-')}")
        for var in (self.kb_var, self.asr_var, self.llm_var):
            tk.Label(
                self, textvariable=var, font=self.fonts["tiny"], fg=PALETTE["muted"],
                bg=PALETTE["bg"], anchor="w", wraplength=340, justify="left",
            ).grid(row=row, column=0, columnspan=2, sticky="w", pady=2, **pad)
            row += 1

        actions = tk.Frame(self, bg=PALETTE["bg"])
        actions.grid(row=row, column=0, columnspan=2, sticky="w", pady=(8, 4), **pad)
        row += 1
        self._action(actions, "重建索引", self._on_reload_kb).pack(side="left", padx=(0, 8))
        self._action(actions, "导出会话", self._on_export).pack(side="left")

        footer = tk.Frame(self, bg=PALETTE["bg"])
        footer.grid(row=row, column=0, columnspan=2, sticky="e", pady=(10, 14), **pad)
        self._action(footer, "关闭", self.destroy).pack(side="right")
        self._action(footer, "应用", self._on_apply, primary=True).pack(side="right", padx=(0, 8))

    def _combo_row(self, row: int, label: str, options, var: tk.StringVar) -> int:
        tk.Label(
            self, text=label, font=self.fonts["small"], fg=PALETTE["text"],
            bg=PALETTE["bg"], anchor="w", width=16,
        ).grid(row=row, column=0, sticky="w", padx=(14, 6), pady=3)
        values = [str(d) for d in options] or ["（无可用设备）"]
        combo = ttk.Combobox(self, textvariable=var, values=values, width=44, state="readonly")
        if var.get() not in values:
            var.set(values[0])
        combo.grid(row=row, column=1, sticky="w", padx=(0, 14), pady=3)
        return row + 1

    def _action(self, master, text: str, command, primary: bool = False) -> tk.Label:
        btn = tk.Label(
            master,
            text=text,
            font=self.fonts["small"],
            fg=PALETTE["bg"] if primary else PALETTE["text"],
            bg=PALETTE["accent"] if primary else PALETTE["panel_alt"],
            padx=12,
            pady=4,
            cursor="hand2",
        )
        btn.bind("<Button-1>", lambda _e: command())
        return btn

    # ---------------- 数据 ----------------

    def _current_label(self, is_loopback: bool) -> str:
        info = self.controller.status_info()
        key = "loopback_name" if is_loopback else "mic_name"
        name = info.get(key, "")
        for d in self._devices:
            if d.is_loopback == is_loopback and (d.name == name):
                return str(d)
        pool = [d for d in self._devices if d.is_loopback == is_loopback]
        return str(pool[0]) if pool else "（无可用设备）"

    def _selected_index(self, var: tk.StringVar, is_loopback: bool) -> int | None:
        text = var.get()
        for d in self._devices:
            if str(d) == text and d.is_loopback == is_loopback:
                return d.index
        return None

    def _poll_levels(self) -> None:
        try:
            levels = self.controller.audio_levels()
            self.level_var.set(
                f"电平：客户 {levels.get('customer', 0) * 100:5.1f}%   客服 {levels.get('agent', 0) * 100:5.1f}%"
            )
        except Exception:
            pass
        try:
            self.after(300, self._poll_levels)
        except tk.TclError:
            pass

    # ---------------- 回调 ----------------

    def _on_apply(self) -> None:
        loop_idx = self._selected_index(self.loopback_var, True)
        mic_idx = self._selected_index(self.mic_var, False)
        self.controller.apply_devices(loop_idx, mic_idx)
        self.destroy()

    def _on_reload_kb(self) -> None:
        self.kb_var.set("话术库：正在重建…")
        self.controller.reload_kb()

    def _on_export(self) -> None:
        path = self.controller.export_session()
        self.kb_var.set(f"已导出：{path}" if path else "导出失败（详见日志）")
