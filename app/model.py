"""单层因果注意力小模型（CPU PyTorch，手写注意力，不依赖 nn.MultiheadAttention）。

模型结构：词元/位置嵌入 -> 单头因果自注意力 -> 残差+LayerNorm ->
逐位置前馈(gelu) -> 残差+LayerNorm -> 线性输出到词表。

提供两路完全等价的前向：
* :func:`forward_packed`：一个拼包一条序列，用块对角（稿内因果）注意力掩码；
* :func:`forward_single_docs`：每篇稿件单独一条因果序列。

两路从同一参数初值出发时，按 (稿号, 词元位置) 对齐的 logits 完全一致。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .packing import IGNORE_INDEX, NEG_INF, Bin, Doc


class TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 24, max_len: int = 256, seed: int = 7,
                 dtype: torch.dtype = torch.float32):
        super().__init__()
        # 固定生成器，保证两路拿到完全相同的初始参数
        gen = torch.Generator().manual_seed(seed)
        self.token_emb = nn.Embedding(vocab_size, d_model, dtype=dtype)
        self.pos_emb = nn.Embedding(max_len, d_model, dtype=dtype)
        self.attn_q = nn.Linear(d_model, d_model, dtype=dtype)
        self.attn_k = nn.Linear(d_model, d_model, dtype=dtype)
        self.attn_v = nn.Linear(d_model, d_model, dtype=dtype)
        self.attn_out = nn.Linear(d_model, d_model, dtype=dtype)
        self.norm1 = nn.LayerNorm(d_model, dtype=dtype)
        self.ffn_in = nn.Linear(d_model, d_model * 2, dtype=dtype)
        self.ffn_out = nn.Linear(d_model * 2, d_model, dtype=dtype)
        self.norm2 = nn.LayerNorm(d_model, dtype=dtype)
        self.lm_head = nn.Linear(d_model, vocab_size, dtype=dtype)

        with torch.no_grad():
            for param in self.parameters():
                if param.dim() > 1:
                    nn.init.normal_(param, mean=0.0, std=0.2, generator=gen)
                else:
                    nn.init.zeros_(param)
            # LayerNorm 缩放恢复为 1
            nn.init.ones_(self.norm1.weight)
            nn.init.ones_(self.norm2.weight)

        self.d_model = d_model
        self.max_len = max_len

    # -- 基本构件 ----------------------------------------------------------

    def _embed(self, token_ids: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        # 拼包时 position_ids 按稿内偏移编号，保证与逐稿路“同稿同位置”对齐
        if position_ids is None:
            position_ids = torch.arange(token_ids.size(-1), device=token_ids.device)
        return self.token_emb(token_ids) + self.pos_emb(position_ids)

    def _attention(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)；attn_mask: (B, T, T)，True 表示该位置被屏蔽
        q = self.attn_q(x)
        k = self.attn_k(x)
        v = self.attn_v(x)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_model)
        scores = scores.masked_fill(attn_mask, NEG_INF)
        probs = F.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, v)
        return self.attn_out(ctx)

    def _block(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self._attention(x, attn_mask))
        ffn = self.ffn_out(F.gelu(self.ffn_in(x)))
        x = self.norm2(x + ffn)
        return x

    def _causal_mask(self, length: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)

    # -- 两路前向 ----------------------------------------------------------

    def forward_single_docs(self, docs: list[Doc]) -> list[torch.Tensor]:
        """逐稿前向，返回每篇稿件 (length, vocab) 的 logits。"""
        logits_by_doc: list[torch.Tensor] = []
        for doc in docs:
            ids = torch.tensor(doc.tokens, dtype=torch.long).view(1, -1)
            x = self._embed(ids)
            mask = self._causal_mask(ids.size(1), ids.device).unsqueeze(0)
            x = self._block(x, mask)
            logits_by_doc.append(self.lm_head(x).squeeze(0))
        return logits_by_doc

    def forward_packed(self, docs: list[Doc], bins: list[Bin]) -> list[torch.Tensor]:
        """拼包前向，返回按原稿号顺序排列的每篇 (length, vocab) logits。"""
        logits_by_doc: list[torch.Tensor] = [None] * len(docs)  # type: ignore[list-item]
        for bin_ in bins:
            ids = torch.tensor(
                [t for idx in bin_.doc_indexes for t in docs[idx].tokens],
                dtype=torch.long,
            ).view(1, -1)
            total = ids.size(1)
            block_mask = torch.ones(total, total, dtype=torch.bool)
            position_ids = torch.empty(total, dtype=torch.long)
            offset = 0
            for idx, length in zip(bin_.doc_indexes, bin_.lengths):
                block_mask[offset:offset + length, offset:offset + length] = self._causal_mask(
                    length, block_mask.device
                )
                # 稿内位置重新从 0 编号，与逐稿路保持一致
                position_ids[offset:offset + length] = torch.arange(length)
                offset += length
            x = self._embed(ids, position_ids=position_ids)
            x = self._block(x, block_mask.unsqueeze(0))
            packed_logits = self.lm_head(x).squeeze(0)

            offset = 0
            for idx, length in zip(bin_.doc_indexes, bin_.lengths):
                logits_by_doc[idx] = packed_logits[offset:offset + length].clone()
                offset += length
        return logits_by_doc


# -- 目标与损失 -------------------------------------------------------------


def build_targets(docs: list[Doc]) -> list[torch.Tensor]:
    """稿内下一词目标：最后一个位置无下一词，置为 IGNORE_INDEX。"""
    targets = []
    for doc in docs:
        t = torch.full((doc.length,), IGNORE_INDEX, dtype=torch.long)
        if doc.length >= 2:
            t[:-1] = torch.tensor(doc.tokens[1:], dtype=torch.long)
        targets.append(t)
    return targets


def doc_logits_loss(logits_by_doc: list[torch.Tensor], targets: list[torch.Tensor]):
    """按全批有效目标求交叉熵均值；无有效目标时返回 None。"""
    flat_logits = torch.cat([x.reshape(-1, x.size(-1)) for x in logits_by_doc], dim=0)
    flat_targets = torch.cat(targets, dim=0)
    valid = flat_targets != IGNORE_INDEX
    if int(valid.sum().item()) == 0:
        return None
    return F.cross_entropy(flat_logits[valid], flat_targets[valid])


def clone_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: param.detach().clone() for name, param in model.state_dict().items()}


def max_abs_param_diff(state_a: dict[str, torch.Tensor], state_b: dict[str, torch.Tensor]) -> float:
    diffs = [
        (a - b).abs().max().item()
        for a, b in zip(state_a.values(), state_b.values())
    ]
    return max(diffs) if diffs else 0.0
