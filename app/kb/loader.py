"""话术库加载。

支持 4 种格式，都按「一条话术 = 触发问题 + 标准答复」建模：
- .md   ：`## 触发问题` 作为标题，正文为标准答复（推荐，运营最好维护）
- .txt  ：空行分块，首行问题、其余答复
- .csv  ：表头含 question/answer/tags
- .json ：[{ "question": ..., "answer": ..., "tags": [...] }]

编码按 utf-8 → gbk 顺序尝试，避免运营用记事本另存后出现乱码。
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from ..core.models import KBDoc

SUPPORTED = {".md", ".markdown", ".txt", ".csv", ".json"}
_TAG_LINE = re.compile(r"^\s*(?:标签|tags?)\s*[:：]\s*(.+)$", re.I)
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.、)])\s+")


@dataclass
class LoadReport:
    docs: int = 0
    files: int = 0
    errors: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.errors is None:
            self.errors = []


def _read_text(path: Path) -> str:
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="ignore")


def _make_id(path: Path, index: int, question: str) -> str:
    digest = hashlib.sha1(f"{path.name}|{index}|{question}".encode()).hexdigest()[:10]
    return f"{path.stem}-{digest}"


def _parse_tags(line: str) -> list[str]:
    return [t.strip() for t in re.split(r"[,，;；|]", line) if t.strip()]


def _from_markdown(path: Path, text: str) -> list[KBDoc]:
    docs: list[KBDoc] = []
    blocks = re.split(r"^##\s+", text, flags=re.MULTILINE)
    for idx, block in enumerate(blocks[1:], start=1):
        lines = block.splitlines()
        if not lines:
            continue
        question = lines[0].strip().lstrip("#").strip()
        if not question:
            continue
        tags: list[str] = []
        body: list[str] = []
        for line in lines[1:]:
            m = _TAG_LINE.match(line)
            if m:
                tags = _parse_tags(m.group(1))
                continue
            body.append(line)
        answer = "\n".join(body).strip()
        if answer:
            docs.append(KBDoc(_make_id(path, idx, question), question, answer, tags, path.name))
    return docs


def _from_plain(path: Path, text: str) -> list[KBDoc]:
    docs: list[KBDoc] = []
    blocks = re.split(r"\n\s*\n", text)
    for idx, block in enumerate(blocks, start=1):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        question = lines[0].lstrip("#").strip()
        tags: list[str] = []
        body: list[str] = []
        for line in lines[1:]:
            m = _TAG_LINE.match(line)
            if m:
                tags = _parse_tags(m.group(1))
                continue
            body.append(line)
        if body:
            docs.append(KBDoc(_make_id(path, idx, question), question, "\n".join(body), tags, path.name))
    return docs


def _from_csv(path: Path, text: str) -> list[KBDoc]:
    docs: list[KBDoc] = []
    reader = csv.DictReader(text.splitlines())
    for idx, row in enumerate(reader, start=1):
        lower = {str(k).strip().lower(): (v or "").strip() for k, v in row.items() if k}
        question = lower.get("question") or lower.get("问题") or lower.get("q") or ""
        answer = lower.get("answer") or lower.get("话术") or lower.get("答复") or lower.get("a") or ""
        tags_raw = lower.get("tags") or lower.get("标签") or ""
        if question and answer:
            docs.append(
                KBDoc(_make_id(path, idx, question), question, answer, _parse_tags(tags_raw), path.name)
            )
    return docs


def _from_json(path: Path, text: str) -> list[KBDoc]:
    docs: list[KBDoc] = []
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return docs
    items = data if isinstance(data, list) else data.get("items", []) if isinstance(data, dict) else []
    for idx, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            continue
        question = str(item.get("question") or item.get("问题") or "").strip()
        answer = str(item.get("answer") or item.get("话术") or "").strip()
        tags = item.get("tags") or item.get("标签") or []
        if isinstance(tags, str):
            tags = _parse_tags(tags)
        if question and answer:
            docs.append(
                KBDoc(
                    str(item.get("id") or _make_id(path, idx, question)),
                    question,
                    answer,
                    [str(t).strip() for t in tags if str(t).strip()],
                    path.name,
                )
            )
    return docs


def load_documents(kb_dir: Path) -> tuple[list[KBDoc], LoadReport]:
    report = LoadReport()
    docs: list[KBDoc] = []
    if not kb_dir.exists():
        report.errors.append(f"话术库目录不存在：{kb_dir}")
        return docs, report

    for path in sorted(kb_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED:
            continue
        try:
            text = _read_text(path)
            suffix = path.suffix.lower()
            if suffix in (".md", ".markdown"):
                parsed = _from_markdown(path, text)
            elif suffix == ".csv":
                parsed = _from_csv(path, text)
            elif suffix == ".json":
                parsed = _from_json(path, text)
            else:
                parsed = _from_plain(path, text)
            if not parsed:
                report.errors.append(f"{path.name}：未解析出话术条目（检查格式）")
            docs.extend(parsed)
            report.files += 1
        except Exception as exc:
            report.errors.append(f"{path.name}：{exc}")

    # 去重：同一问题只保留首条
    seen: set[str] = set()
    unique: list[KBDoc] = []
    for doc in docs:
        key = re.sub(r"\s+", "", doc.question).lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(doc)

    report.docs = len(unique)
    return unique, report


def split_answer(answer: str) -> tuple[str, list[str]]:
    """把「主体话术 + 要点清单」拆开，方便 UI 分两块渲染。"""
    main: list[str] = []
    bullets: list[str] = []
    for line in answer.splitlines():
        if _BULLET.match(line):
            bullets.append(_BULLET.sub("", line).strip())
        elif line.strip():
            main.append(line.strip())
    return "\n".join(main).strip(), bullets
