"""拼包 / 逐稿两路整批 SGD 对照训练。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from .model import (
    TinyCausalLM,
    build_targets,
    clone_state,
    doc_logits_loss,
    max_abs_param_diff,
)
from .packing import Bin, Doc, pack_docs, validate_docs


@dataclass
class BinView:
    index: int
    doc_ids: list[str]
    lengths: list[int]
    load: int

    @property
    def entries(self) -> list[tuple[str, int]]:
        return list(zip(self.doc_ids, self.lengths))


@dataclass
class RouteReport:
    name: str
    step_seconds: float
    loss: float | None
    skipped: bool


@dataclass
class ExperimentResult:
    limit: int
    bins: list[BinView]
    packed: RouteReport
    single: RouteReport
    logits_max_abs_diff: float
    loss_abs_diff: float | None
    param_max_abs_diff: float
    n_valid_targets: int
    skipped: bool
    skip_message: str
    checks: list[tuple[str, bool, str]] = field(default_factory=list)
    tolerance: float = 1e-6


def _run_route(model: TinyCausalLM, docs: list[Doc], bins: list[Bin] | None,
               targets: list[torch.Tensor], lr: float, packed: bool):
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    optimizer.zero_grad()

    start = time.perf_counter()
    if packed:
        logits_by_doc = model.forward_packed(docs, bins)  # type: ignore[arg-type]
    else:
        logits_by_doc = model.forward_single_docs(docs)
    loss = doc_logits_loss(logits_by_doc, targets)

    skipped = loss is None
    if not skipped:
        loss.backward()
        optimizer.step()
    step_seconds = time.perf_counter() - start
    return logits_by_doc, loss, step_seconds, skipped


def run_experiment(
    docs: list[Doc],
    limit: int,
    lr: float = 0.05,
    seed: int = 7,
    d_model: int = 24,
    max_len: int = 512,
    torch_seed: int = 20261208,
    dtype: torch.dtype = torch.float32,
) -> ExperimentResult:
    """两路同初值各做一次整批 SGD，并逐项核对。"""
    validate_docs(docs, limit)
    vocab_size = max(max(t for doc in docs for t in doc.tokens) + 1, 16)
    if any(doc.length > max_len for doc in docs):
        raise ValueError(f"存在长度超过模型最大序列长度 {max_len} 的稿件")

    bins = pack_docs(docs, limit)
    targets = build_targets(docs)
    n_valid_targets = sum(doc.length - 1 for doc in docs)

    torch.manual_seed(torch_seed)
    model_packed = TinyCausalLM(vocab_size, d_model=d_model, max_len=max_len, seed=seed, dtype=dtype)
    init_state = clone_state(model_packed)
    # 同初值复制一份给逐稿路
    model_single = TinyCausalLM(vocab_size, d_model=d_model, max_len=max_len, seed=seed, dtype=dtype)
    model_single.load_state_dict(init_state)

    logits_packed, loss_packed, t_packed, skipped_p = _run_route(
        model_packed, docs, bins, targets, lr, packed=True
    )
    logits_single, loss_single, t_single, skipped_s = _run_route(
        model_single, docs, None, targets, lr, packed=False
    )

    # 按 (稿号, 词元位置) 对齐 logits
    logits_diff = max(
        (a - b).abs().max().item()
        for a, b in zip(logits_packed, logits_single)
    )

    skipped = skipped_p and skipped_s
    loss_diff = None
    if not skipped:
        loss_diff = abs(loss_packed.item() - loss_single.item())
        param_diff = max_abs_param_diff(model_packed.state_dict(), model_single.state_dict())
        packed_loss = float(loss_packed.item())
        single_loss = float(loss_single.item())
        skip_message = ""
    else:
        # 无更新时参数应保持初值
        param_diff = max(
            max_abs_param_diff(model_packed.state_dict(), init_state),
            max_abs_param_diff(model_single.state_dict(), init_state),
        )
        packed_loss = None
        single_loss = None
        skip_message = "全批无有效下一词目标（所有稿件长度均为 1），跳过参数更新"

    checks = [
        ("logits 按稿号/词元位置对照最大绝对差 ≤ 1e-6", logits_diff <= 1e-6,
         f"实测 {logits_diff:.3e}"),
    ]
    if skipped:
        checks.append(("全批无目标，两路均跳过更新且参数不变", param_diff == 0.0,
                       f"参数与初值最大绝对差 {param_diff:.3e}"))
    else:
        checks.extend([
            ("损失绝对差 ≤ 1e-6", (loss_diff or 0.0) <= 1e-6, f"实测 {loss_diff:.3e}"),
            ("更新后参数最大绝对差 ≤ 1e-6", param_diff <= 1e-6, f"实测 {param_diff:.3e}"),
        ])

    bin_views = [
        BinView(
            index=i + 1,
            doc_ids=[docs[idx].doc_id for idx in bin_.doc_indexes],
            lengths=list(bin_.lengths),
            load=bin_.load,
        )
        for i, bin_ in enumerate(bins)
    ]

    return ExperimentResult(
        limit=limit,
        bins=bin_views,
        packed=RouteReport("拼包路", t_packed, packed_loss, skipped),
        single=RouteReport("逐稿路", t_single, single_loss, skipped),
        logits_max_abs_diff=logits_diff,
        loss_abs_diff=loss_diff,
        param_max_abs_diff=param_diff,
        n_valid_targets=n_valid_targets,
        skipped=skipped,
        skip_message=skip_message,
        checks=checks,
    )


# 新功能（审定稿损失一阶贡献分析）的引擎入口在此再导出，
# 方便调用方统一从 app.trainer 引用；contribution 不依赖 trainer，无循环导入。
from .contribution import (  # noqa: E402,F401
    ContributionReport,
    DraftContribution,
    analyze_contributions,
    compute_contributions,
    run_contribution_analysis,
)
