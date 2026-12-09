"""稿件校验与首次适应递减(FFD)拼包。

一包可放多篇稿件，每篇必须完整入包；单篇长度超过每包词元上限时，
退回整批并报出稿号。
"""

from __future__ import annotations

import random
from dataclasses import dataclass

IGNORE_INDEX = -100
NEG_INF = -1.0e9  # 有限大数，避免整行被遮时 softmax 出现 NaN


class BatchRejected(ValueError):
    """整批被退回（含稿号等定位信息）。"""


@dataclass
class Doc:
    doc_id: str
    tokens: list[int]

    @property
    def length(self) -> int:
        return len(self.tokens)


@dataclass
class Bin:
    """一个拼包：按入包顺序记录稿件在批次中的下标。"""

    doc_indexes: list[int]
    lengths: list[int]

    @property
    def load(self) -> int:
        return sum(self.lengths)


def make_sample(seed: int = 20261208, vocab_size: int = 40, n_docs: int = 10):
    """固定种子生成长短混合的样例稿件。"""
    rng = random.Random(seed)
    # 固定长短搭配，保证包里既有多稿合包也有单稿成包
    length_plan = [22, 3, 14, 1, 9, 17, 4, 25, 6, 11]
    docs = []
    for i, length in enumerate(length_plan[:n_docs]):
        tokens = [rng.randrange(vocab_size) for _ in range(length)]
        docs.append(Doc(doc_id=f"D{i + 1:02d}", tokens=tokens))
    return docs


def validate_docs(docs: list[Doc], limit: int) -> None:
    """校验整批稿件；不合规即抛 BatchRejected，整批退回。"""
    if limit <= 0:
        raise BatchRejected(f"每包词元上限必须为正整数，当前为 {limit!r}")
    if not docs:
        raise BatchRejected("批次为空，请至少填写一篇稿件")

    seen: set[str] = set()
    for doc in docs:
        if not doc.doc_id or not doc.doc_id.strip():
            raise BatchRejected("存在空稿号，请为每篇稿件填写稿号")
        if doc.doc_id in seen:
            raise BatchRejected(f"稿号重复：{doc.doc_id}，请保持稿号唯一")
        seen.add(doc.doc_id)

        if doc.length == 0:
            raise BatchRejected(f"稿件 {doc.doc_id} 的词元序列为空，无法入包")
        if any((not isinstance(t, int)) or t < 0 for t in doc.tokens):
            raise BatchRejected(f"稿件 {doc.doc_id} 含非法词元 ID，词元须为非负整数")
        if doc.length > limit:
            raise BatchRejected(
                f"单稿超限：稿号 {doc.doc_id} 长度 {doc.length} > 每包上限 {limit}，整批退回"
            )


def pack_docs(docs: list[Doc], limit: int) -> list[Bin]:
    """首次适应递减拼包：长稿优先，能塞进现有包就不开新包。"""
    validate_docs(docs, limit)
    order = sorted(range(len(docs)), key=lambda i: (-docs[i].length, i))

    bins: list[Bin] = []
    loads: list[int] = []
    for idx in order:
        length = docs[idx].length
        for slot, load in enumerate(loads):
            if load + length <= limit:
                bins[slot].doc_indexes.append(idx)
                bins[slot].lengths.append(length)
                loads[slot] += length
                break
        else:
            bins.append(Bin(doc_indexes=[idx], lengths=[length]))
            loads.append(length)
    return bins


def parse_docs_text(text: str) -> list[Doc]:
    """解析页面文本：每行 ``稿号, 词元ID 词元ID ...``。"""
    docs: list[Doc] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if "," not in line:
            raise BatchRejected(f"第 {lineno} 行格式有误，应为：稿号, 词元ID 词元ID ...")
        doc_id, seq_text = line.split(",", 1)
        doc_id = doc_id.strip()
        try:
            tokens = [int(part) for part in seq_text.split()]
        except ValueError as exc:
            raise BatchRejected(
                f"第 {lineno} 行（稿号 {doc_id or '?'}）含非整数词元 ID"
            ) from exc
        docs.append(Doc(doc_id=doc_id, tokens=tokens))
    return docs


def docs_to_text(docs: list[Doc]) -> str:
    return "\n".join(
        f"{doc.doc_id}, " + " ".join(str(t) for t in doc.tokens) for doc in docs
    )
