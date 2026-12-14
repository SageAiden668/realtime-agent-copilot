"""提示词。

三条硬约束写进 system prompt，原因是它们直接决定坐席敢不敢念：
1. 口语化、短句 —— 书面语念出来不自然，坐席会临时改写，反而更慢；
2. 只输出可直接说出口的话，不要解释、不要「建议您可以…」这类元话语；
3. 涉及金额、时效、政策的承诺一律标注风险，不许编造。

输出强制 JSON，避免解析自由文本时正则失配导致 UI 白屏。
"""

from __future__ import annotations

from ..core.models import Hit
from ..kb.loader import split_answer

SYSTEM_ASSIST = """你是一名资深客服坐席的实时辅助助手。客户正在通话中，你的输出会被坐席直接念给客户听。

要求：
1. 只输出坐席可以立刻说出口的话：口语、短句、礼貌、不超过 90 个汉字。
2. 先共情、再给方案；不用书面语，不用「建议您」「根据相关规定」这类套话开头。
3. 不编造金额、时限、政策条款。信息不足时，说「我帮您核实一下，稍等」这类可执行的话。
4. 若客户情绪激动，第一句必须先安抚，不要直接讲流程。
5. 只输出 JSON，不要任何多余文字。

输出格式：
{"reply": "坐席要说的原话", "points": ["要点1", "要点2"], "risk": "合规风险提示，没有则留空字符串"}"""

SYSTEM_ASSIST_WITH_KB = SYSTEM_ASSIST + """

本次附带了知识库中的相似话术，请以知识库的事实为准改写，不要与之矛盾。
如果知识库内容与客户问题只是部分相关，只取相关部分，不要硬套。"""


def _format_history(history: list[tuple[str, str]], limit: int = 6) -> str:
    if not history:
        return "（无）"
    rows = history[-limit:]
    lines = []
    for speaker, text in rows:
        label = "客户" if speaker == "customer" else "客服"
        lines.append(f"{label}：{text}")
    return "\n".join(lines)


def _format_hits(hits: list[Hit]) -> str:
    if not hits:
        return "（无匹配话术）"
    blocks = []
    for i, hit in enumerate(hits[:3], start=1):
        main, bullets = split_answer(hit.doc.answer)
        block = f"[{i}] 相似度 {hit.score:.2f} | 适用问题：{hit.doc.question}\n标准话术：{main}"
        if bullets:
            block += "\n要点：" + "；".join(bullets)
        blocks.append(block)
    return "\n\n".join(blocks)


def build_assist_messages(
    history: list[tuple[str, str]],
    customer_text: str,
    hits: list[Hit],
    emotion_label: str = "",
    max_history: int = 6,
) -> list[dict[str, str]]:
    system = SYSTEM_ASSIST_WITH_KB if hits else SYSTEM_ASSIST
    user_parts = [
        f"【最近对话】\n{_format_history(history, max_history)}",
        f"【客户刚说】\n{customer_text}",
    ]
    if hits:
        user_parts.append(f"【知识库参考】\n{_format_hits(hits)}")
    if emotion_label:
        user_parts.append(f"【客户情绪】{emotion_label}（偏高时先安抚）")
    user_parts.append("请给出坐席现在最该说的一句话。")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


FALLBACK_LINES = [
    "您说的这个情况我记下了，我先帮您核实一下，请稍等。",
    "不好意思让您久等了，我这边正在查您的情况。",
    "您先别着急，我帮您把这个问题处理掉。",
]
