"""审定稿损失的单步一阶贡献分析。

场景：编辑部为续写模型挑选训练稿。给定**一篇留作评估的审定稿**与一批
**候选训练稿**，编辑勾选本轮实际使用的稿件后，本模块在同一个模型初值 θ₀
（词表由全部输入——审定稿 + 全部候选——的词元 ID 确定）上：

1. 计算审定稿平均下一词损失 ``L_E(θ₀)`` 及其梯度 ``g_E``；
2. 对每篇候选稿单独前向/反传，得到该稿**有效下一词目标求和损失**的梯度
   ``∇S_d``（每稿有效目标数 ``n_d``）；
3. 对勾选的训练稿按页面每包上限做 FFD 拼包，用当前学习率真实执行一次
   拼包 SGD，得到实跑参数改变量 ``δ = θ₁ - θ₀``；
4. 每稿的单步一阶贡献（按所选训练稿有效目标总数 ``N`` 折算）为

       c_d = -(lr / N) · ⟨g_E, ∇S_d⟩

   正值表示该稿参与本轮更新后，审定稿损失的一阶变化预计上升。
   合计 ``Σ c_d`` 与以实跑参数改变量为准的一阶变化
   ``ΔL_E^(1) = ⟨g_E, δ⟩`` 在数学上相等，浮点核算阈值 1e-6。

每稿贡献只依赖该稿自己的稿内前向（位置在稿内从 0 编号、块对角因果掩码），
与拼包上限无关，因此同一组用稿换每包上限时各稿贡献不变（≤1e-6）。

模型默认使用 float32（与 :mod:`app.model` 和既有两路对照工具一致），所有
点积统一以 float64 累加；实测贡献合计与实跑一阶变化的闭合差在随机压力下
仍远小于 1e-6。也可传 ``dtype=torch.float64`` 得到约 1e-16 的闭合余量。
拼包 SGD 始终是真实的前向 + 反传 + ``optimizer.step()``。
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from .model import TinyCausalLM, build_targets, clone_state
from .packing import IGNORE_INDEX, Bin, Doc, pack_docs

CONTRIBUTION_TOL = 1e-6
DEFAULT_SEED = 7
DEFAULT_D_MODEL = 24
DEFAULT_MAX_LEN = 512
DEFAULT_LR = 0.05
DEFAULT_LIMIT = 30


# -- 数据结构 ----------------------------------------------------------------


@dataclass
class DraftContribution:
    """单篇候选训练稿的贡献明细。"""

    doc_id: str
    length: int
    n_targets: int
    selected: bool
    #: 该稿对审定稿平均损失的单步一阶贡献；未勾选时为 None
    contribution: float | None
    #: 该稿自身平均下一词交叉熵（初值处，仅供参考）
    own_mean_loss: float | None
    #: 折算前分子 ``-lr * n_d * <g_E, grad(mean L_d)>`` 等价量
    raw_value: float | None = None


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
class ContributionReport:
    """一次贡献分析的完整结果（可直接 JSON 序列化）。"""

    status: str  # "ok" | "skipped" | "eval_no_targets"
    message: str
    limit: int
    lr: float
    seed: int
    dtype: str
    tolerance: float = CONTRIBUTION_TOL

    vocab_size: int = 0
    init_checksum: str = ""

    eval_doc_id: str | None = None
    eval_length: int = 0
    eval_n_targets: int = 0
    eval_loss_initial: float | None = None
    eval_loss_after_step: float | None = None
    eval_loss_actual_change: float | None = None

    selected_ids: list[str] = field(default_factory=list)
    n_candidates: int = 0
    n_selected: int = 0
    n_selected_targets: int = 0
    skipped_update: bool = False

    contributions: list[DraftContribution] = field(default_factory=list)
    bins: list[BinView] = field(default_factory=list)

    contribution_sum: float | None = None
    first_order_change: float | None = None
    consistency_diff: float | None = None
    consistency_ok: bool = False

    compute_seconds: float = 0.0
    packed_step_seconds: float | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data


# -- 工具 --------------------------------------------------------------------


def valid_target_count(doc: Doc) -> int:
    """稿内有效下一词目标数（长度为 L 的稿件有 max(L-1, 0) 个）。"""
    return max(doc.length - 1, 0)


def _init_checksum(init_state: dict[str, torch.Tensor]) -> str:
    """对初值参数做确定性指纹，用于证明改选后沿用同一模型初值。"""
    h = hashlib.sha256()
    for name in sorted(init_state):
        t = init_state[name].detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        # 以原始字节参与指纹，不依赖 numpy
        raw = t.view(torch.uint8).flatten().tolist()
        h.update(bytes(raw))
    return h.hexdigest()[:16]


def _dot_with_delta(
    g_eval: dict[str, torch.Tensor],
    delta: dict[str, torch.Tensor],
) -> float:
    """``Σ_p <g_E,p, δ_p>``，统一以 float64 累加降低求和误差。"""
    total = 0.0
    for name, g in g_eval.items():
        d = delta[name]
        total += float(
            (g.detach().to(torch.float64) * d.detach().to(torch.float64))
            .sum()
            .item()
        )
    return total


def _dot_gradients(
    g_eval: dict[str, torch.Tensor],
    grads: dict[str, torch.Tensor],
) -> float:
    total = 0.0
    for name, g in g_eval.items():
        gd = grads[name]
        total += float(
            (g.to(torch.float64) * gd.detach().to(torch.float64)).sum().item()
        )
    return total


def _bin_views(bins: list[Bin], docs: list[Doc]) -> list[BinView]:
    views: list[BinView] = []
    for i, bin_ in enumerate(bins, start=1):
        views.append(
            BinView(
                index=i,
                doc_ids=[docs[idx].doc_id for idx in bin_.doc_indexes],
                lengths=list(bin_.lengths),
                load=bin_.load,
            )
        )
    return views


def _validate_all_inputs(
    eval_doc: Doc,
    candidates: list[Doc],
    selected_ids: list[str],
    limit: int,
    max_len: int,
) -> list[str]:
    """跨审定稿/候选的全局校验，返回勾选稿号的有序列表（去重保序）。"""
    if limit <= 0:
        raise ValueError(f"每包词元上限必须为正整数，当前为 {limit!r}")
    if not candidates:
        raise ValueError("候选训练稿为空，请至少填写一篇候选稿")
    if not eval_doc.doc_id or not eval_doc.doc_id.strip():
        raise ValueError("审定稿缺少稿号，格式应为：稿号, 词元ID 词元ID ...")

    all_docs = [eval_doc] + candidates
    seen: set[str] = set()
    for doc in all_docs:
        if not doc.doc_id or not doc.doc_id.strip():
            raise ValueError("存在空稿号，请为每篇稿件填写稿号")
        if doc.doc_id in seen:
            raise ValueError(f"稿号重复：{doc.doc_id}（审定稿与候选稿/候选之间均须唯一）")
        seen.add(doc.doc_id)
        if doc.length == 0:
            raise ValueError(f"稿件 {doc.doc_id} 的词元序列为空，无法分析")
        if any((not isinstance(t, int)) or t < 0 for t in doc.tokens):
            raise ValueError(f"稿件 {doc.doc_id} 含非法词元 ID，词元须为非负整数")
        if doc.length > max_len:
            raise ValueError(
                f"稿件 {doc.doc_id} 长度 {doc.length} 超过模型最大序列长度 {max_len}"
            )

    candidate_ids = {d.doc_id for d in candidates}
    ordered_selected: list[str] = []
    selected_set: set[str] = set()
    for sid in selected_ids:
        sid = sid.strip()
        if not sid:
            continue
        if sid not in candidate_ids:
            raise ValueError(f"勾选了不存在的候选稿号：{sid}")
        if sid not in selected_set:
            selected_set.add(sid)
            ordered_selected.append(sid)
    return ordered_selected


# -- 主分析 ------------------------------------------------------------------


def analyze_contributions(
    eval_doc: Doc,
    candidate_docs: list[Doc],
    selected_ids: list[str] | set[str] | tuple[str, ...],
    limit: int = DEFAULT_LIMIT,
    lr: float = DEFAULT_LR,
    seed: int = DEFAULT_SEED,
    d_model: int = DEFAULT_D_MODEL,
    max_len: int = DEFAULT_MAX_LEN,
    dtype: torch.dtype = torch.float32,
) -> ContributionReport:
    """计算每篇所选训练稿对审定稿平均下一词损失的单步一阶贡献。

    参数
    ----
    eval_doc:
        留作评估的审定稿（不参与训练拼包）。
    candidate_docs:
        全部候选训练稿（含本轮未勾选者；词表按它们与审定稿的全部 ID 确定）。
    selected_ids:
        本轮勾选参与训练的候选稿号。
    limit:
        拼包每包词元上限（仅影响实跑拼包 SGD 的打包方式，不影响各稿贡献）。
    lr:
        当前学习率。
    dtype:
        核算精度，默认 ``torch.float32``（与页面小模型/既有对照工具一致）；
        点积统一以 float64 累加，实测闭合差远小于 1e-6。需要极限余量时可传
        ``torch.float64``（闭合差约 1e-16）。

    返回 :class:`ContributionReport`；审定稿无有效目标时 ``status ==
    "eval_no_targets"``；所选稿无有效目标时 ``status == "skipped"``。
    """
    started = time.perf_counter()
    torch.set_num_threads(1)

    ordered_selected = _validate_all_inputs(
        eval_doc, list(candidate_docs), list(selected_ids), int(limit), max_len
    )
    selected_set = set(ordered_selected)
    lr = float(lr)
    if not (lr > 0.0):
        raise ValueError(f"学习率必须是正数，当前为 {lr!r}")
    limit = int(limit)

    all_docs = [eval_doc] + list(candidate_docs)
    # 词表按全部输入确定：改选不改变词表，从而不改模型初值
    vocab_size = max(max(t for doc in all_docs for t in doc.tokens) + 1, 16)
    dtype_name = "float64" if dtype == torch.float64 else "float32"

    report = ContributionReport(
        status="ok",
        message="",
        limit=limit,
        lr=lr,
        seed=seed,
        dtype=dtype_name,
        vocab_size=vocab_size,
        eval_doc_id=eval_doc.doc_id,
        eval_length=eval_doc.length,
        eval_n_targets=valid_target_count(eval_doc),
        selected_ids=ordered_selected,
        n_candidates=len(candidate_docs),
    )

    # 同一固定种子 + 同一全量词表 -> 每次分析拿到逐元素相同的 θ₀
    model = TinyCausalLM(
        vocab_size, d_model=d_model, max_len=max_len, seed=seed, dtype=dtype
    )
    init_state = clone_state(model)
    report.init_checksum = _init_checksum(init_state)

    # -- 审定稿损失与梯度 g_E（θ₀ 处，平均下一词 CE） -----------------------
    eval_targets = build_targets([eval_doc])[0]
    eval_valid_mask = eval_targets != IGNORE_INDEX
    n_eval = int(eval_valid_mask.sum().item())
    if n_eval == 0:
        report.status = "eval_no_targets"
        report.message = (
            f"审定稿 {eval_doc.doc_id} 长度为 {eval_doc.length}，没有有效的"
            "下一词目标（至少需要 2 个词元），无法分析其损失贡献"
        )
        report.compute_seconds = time.perf_counter() - started
        return report

    eval_logits = model.forward_single_docs([eval_doc])[0]
    eval_loss0 = F.cross_entropy(
        eval_logits[eval_valid_mask], eval_targets[eval_valid_mask]
    )
    model.zero_grad(set_to_none=True)
    eval_loss0.backward()
    g_eval: dict[str, torch.Tensor] = {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }
    eval_loss_initial = float(eval_loss0.detach().item())
    report.eval_loss_initial = eval_loss_initial
    model.zero_grad(set_to_none=True)

    # -- 每篇候选稿：稿内求和损失梯度与 <g_E, grad S_d> ----------------------
    # raw[d] = -lr * <g_E, ∇S_d>；最终 c_d = raw[d] / N_selected
    # （S_d 为该稿全部有效目标的求和损失，N 为所选稿有效目标总数）
    raw_value: dict[str, float] = {}
    own_loss: dict[str, float | None] = {}
    grads_by_name = {name: param for name, param in model.named_parameters()}

    for doc in candidate_docs:
        n_d = valid_target_count(doc)
        if n_d == 0:
            raw_value[doc.doc_id] = 0.0
            own_loss[doc.doc_id] = None
            continue
        targets = build_targets([doc])[0]
        mask = targets != IGNORE_INDEX
        logits = model.forward_single_docs([doc])[0]
        # reduction='sum'：直接得到稿内全部有效目标的求和损失 S_d
        loss_sum_d = F.cross_entropy(logits[mask], targets[mask], reduction="sum")
        loss_mean_d = float(loss_sum_d.detach().item()) / n_d
        model.zero_grad(set_to_none=True)
        loss_sum_d.backward()
        grads_d = {
            name: param.grad.detach()
            for name, param in grads_by_name.items()
            if param.grad is not None
        }
        dot_ed = _dot_gradients(g_eval, grads_d)
        # loss_sum_d 是稿内全部 n_d 个有效目标的求和损失 S_d，其梯度即 ∇S_d；
        # 训练损失 L_T = (1/N) Σ_d S_d，故 c_d = -(lr/N) <g_E, ∇S_d>。
        raw_value[doc.doc_id] = -lr * dot_ed
        own_loss[doc.doc_id] = loss_mean_d
        model.zero_grad(set_to_none=True)

    # -- 本轮勾选稿与有效目标总数 N ------------------------------------------
    selected_docs = [d for d in candidate_docs if d.doc_id in selected_set]
    n_selected_targets = sum(valid_target_count(d) for d in selected_docs)
    report.n_selected = len(selected_docs)
    report.n_selected_targets = n_selected_targets

    contrib_rows: list[DraftContribution] = []
    for doc in candidate_docs:
        is_sel = doc.doc_id in selected_set
        n_d = valid_target_count(doc)
        if is_sel and n_selected_targets > 0 and n_d > 0:
            c_d = raw_value[doc.doc_id] / n_selected_targets
        elif is_sel:
            c_d = 0.0
        else:
            c_d = None
        contrib_rows.append(
            DraftContribution(
                doc_id=doc.doc_id,
                length=doc.length,
                n_targets=n_d,
                selected=is_sel,
                contribution=c_d,
                own_mean_loss=own_loss.get(doc.doc_id),
                raw_value=raw_value.get(doc.doc_id),
            )
        )
    report.contributions = contrib_rows

    # -- 所选稿无有效目标（或未勾选）：跳过更新 ------------------------------
    if n_selected_targets == 0:
        report.skipped_update = True
        report.status = "skipped"
        if not ordered_selected:
            report.message = "本轮未勾选任何候选训练稿，跳过拼包 SGD 更新；各稿贡献均为 0"
        else:
            report.message = (
                "所选训练稿均无有效下一词目标（稿件长度均为 1），"
                "跳过拼包 SGD 更新，模型参数保持初值；各稿贡献均为 0"
            )
        report.contribution_sum = 0.0
        report.first_order_change = 0.0
        report.consistency_diff = 0.0
        report.consistency_ok = True
        report.eval_loss_after_step = eval_loss_initial
        report.eval_loss_actual_change = 0.0
        report.compute_seconds = time.perf_counter() - started
        return report

    # -- 真实拼包 SGD 单步（当前学习率、当前每包上限） -----------------------
    bins = pack_docs(selected_docs, limit)
    report.bins = _bin_views(bins, selected_docs)

    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    optimizer.zero_grad(set_to_none=True)

    step_start = time.perf_counter()
    packed_logits = model.forward_packed(selected_docs, bins)
    train_targets = build_targets(selected_docs)
    # 全批有效目标均值损失（与旧对照工具同一口径）
    flat_logits = torch.cat([x.reshape(-1, x.size(-1)) for x in packed_logits], dim=0)
    flat_targets = torch.cat(train_targets, dim=0)
    valid = flat_targets != IGNORE_INDEX
    train_loss = F.cross_entropy(flat_logits[valid], flat_targets[valid])
    train_loss.backward()
    optimizer.step()
    report.packed_step_seconds = time.perf_counter() - step_start

    # 实跑参数改变量 δ = θ1 - θ0（以真实 step 后的参数为准）
    delta: dict[str, torch.Tensor] = {
        name: param.detach() - init_state[name]
        for name, param in model.named_parameters()
    }
    first_order_change = _dot_with_delta(g_eval, delta)
    report.first_order_change = float(first_order_change)

    # 更新后审定稿实际损失（仅作参考展示；一阶变化以上面的 g_E·δ 为准）
    eval_logits_1 = model.forward_single_docs([eval_doc])[0]
    eval_loss_1 = F.cross_entropy(
        eval_logits_1[eval_valid_mask], eval_targets[eval_valid_mask]
    )
    eval_loss_after = float(eval_loss_1.detach().item())
    report.eval_loss_after_step = eval_loss_after
    report.eval_loss_actual_change = eval_loss_after - eval_loss_initial

    # -- 合计与闭合核对 -------------------------------------------------------
    contribution_sum = sum(
        row.contribution for row in contrib_rows if row.contribution is not None
    )
    report.contribution_sum = float(contribution_sum)
    diff = abs(contribution_sum - first_order_change)
    report.consistency_diff = float(diff)
    report.consistency_ok = diff <= CONTRIBUTION_TOL

    report.message = (
        f"已按 {len(selected_docs)} 篇所选稿件（{n_selected_targets} 个有效目标）"
        f"完成拼包 SGD 单步；贡献合计与审定稿损失一阶变化差 {diff:.3e}（阈值 1e-6）"
    )
    report.compute_seconds = time.perf_counter() - started
    return report


# 语义别名，便于不同调用方引用
compute_contributions = analyze_contributions
run_contribution_analysis = analyze_contributions
contribution_analysis = analyze_contributions


def make_analysis_sample(
    seed: int = 20261209,
    vocab_size: int = 40,
) -> tuple[Doc, list[Doc]]:
    """固定种子的演示样例：一篇审定稿 + 一批长短混合候选稿（含长度 1 稿件）。"""
    import random

    rng = random.Random(seed)
    eval_doc = Doc(
        doc_id="RV01",
        tokens=[rng.randrange(vocab_size) for _ in range(12)],
    )
    # 固定长短搭配：长稿触发多包/合包，长度 1 稿无有效目标
    length_plan = [22, 3, 14, 1, 9, 17, 4, 25, 6, 11]
    candidates: list[Doc] = []
    for i, length in enumerate(length_plan, start=1):
        candidates.append(
            Doc(
                doc_id=f"C{i:02d}",
                tokens=[rng.randrange(vocab_size) for _ in range(length)],
            )
        )
    return eval_doc, candidates
