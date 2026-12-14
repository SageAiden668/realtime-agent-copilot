"""会话记录与导出。

只记录转写文本与建议，不落盘原始音频（合规默认：音频不落地）。
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

from ..utils.text import fmt_clock, srt_time
from .models import Suggestion, TranscriptSegment


class SessionRecorder:
    def __init__(self) -> None:
        self.started_at = datetime.now()
        self.segments: list[TranscriptSegment] = []
        self.suggestions: list[Suggestion] = []

    def add_segment(self, seg: TranscriptSegment) -> None:
        # 只留文本，丢掉 PCM：一句最长 12s（约 380KB），长通话累积会把内存吃光，
        # 而导出/回看只需要文字。
        self.segments.append(replace(seg, pcm=None))

    def add_suggestion(self, sug: Suggestion) -> None:
        self.suggestions.append(sug)

    @property
    def duration(self) -> float:
        return self.segments[-1].t_end if self.segments else 0.0

    def export_jsonl(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        stamp = self.started_at.strftime("%Y%m%d-%H%M%S")
        path = directory / f"session-{stamp}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for seg in self.segments:
                row = {k: v for k, v in asdict(seg).items() if k != "pcm"}
                row["type"] = "segment"
                row["ts"] = fmt_clock(seg.t_start)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            for sug in self.suggestions:
                row = asdict(sug)
                row["type"] = "suggestion"
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return path

    def export_srt(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        stamp = self.started_at.strftime("%Y%m%d-%H%M%S")
        path = directory / f"session-{stamp}.srt"
        with path.open("w", encoding="utf-8") as fh:
            for idx, seg in enumerate(self.segments, start=1):
                fh.write(f"{idx}\n")
                fh.write(f"{srt_time(seg.t_start)} --> {srt_time(seg.t_end)}\n")
                fh.write(f"{seg.label}：{seg.text}\n\n")
        return path

    def export_markdown(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        stamp = self.started_at.strftime("%Y%m%d-%H%M%S")
        path = directory / f"session-{stamp}.md"
        lines = [
            f"# 通话记录 {self.started_at:%Y-%m-%d %H:%M:%S}",
            "",
            f"- 句数：{len(self.segments)}",
            f"- 时长：{fmt_clock(self.duration)}",
            "",
            "## 对话流",
            "",
        ]
        for seg in self.segments:
            lines.append(f"**{fmt_clock(seg.t_start)} {seg.label}**：{seg.text}")
            lines.append("")
        if self.suggestions:
            lines += ["## 推荐话术", ""]
            for sug in self.suggestions:
                lines.append(f"- [{sug.source}] {sug.text}")
        path.write_text("\n".join(lines), encoding="utf-8")
        return path
