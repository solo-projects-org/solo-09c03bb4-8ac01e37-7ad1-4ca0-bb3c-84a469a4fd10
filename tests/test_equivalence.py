"""命令行核对脚本：样例与边界情形下两路一致性（阈值 1e-6）。

用法： python -m tests.test_equivalence
"""

from __future__ import annotations

import sys

import torch

from app.model import build_targets, doc_logits_loss
from app.packing import BatchRejected, Doc, make_sample, pack_docs
from app.trainer import run_experiment

TOL = 1e-6


def check(name: str, value: float, tol: float = TOL) -> bool:
    ok = value <= tol
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {value:.3e} (阈值 {tol:.0e})")
    return ok


def main() -> int:
    torch.set_num_threads(1)
    failures = 0

    # 1) 固定种子样例，多档上限重新拼包
    docs = make_sample()

    # 上限小于最长稿（25）时必须报稿号退回
    try:
        run_experiment(docs, limit=12)
        print("\n[FAIL] 上限 12 未触发单稿超限退回")
        failures += 1
    except BatchRejected as exc:
        assert "D01" in str(exc) and "22" in str(exc), str(exc)
        print(f"[PASS] 上限 12 整批退回：{exc}")

    for limit in (25, 30, 50):
        print(f"\n== 样例批次，每包上限 {limit} ==")
        result = run_experiment(docs, limit=limit)
        print(f"包数={len(result.bins)}，拼包耗时={result.packed.step_seconds:.4f}s，"
              f"逐稿耗时={result.single.step_seconds:.4f}s，"
              f"损失 拼包={result.packed.loss:.8f} / 逐稿={result.single.loss:.8f}")
        failures += not check("logits 最大绝对差", result.logits_max_abs_diff)
        failures += not check("损失绝对差", result.loss_abs_diff)
        failures += not check("更新后参数最大绝对差", result.param_max_abs_diff)
        # 拼包约束：每包不超限、稿件全覆盖且不重不漏
        covered = [doc_id for b in result.bins for doc_id in b.doc_ids]
        assert sorted(covered) == sorted(d.doc_id for d in docs), "稿件覆盖不完整"
        assert all(b.load <= limit for b in result.bins), "存在超限包"

    # 2) 单稿超限：报稿号并退回整批
    overlimit = make_sample() + [Doc("D99", list(range(30)))]
    try:
        pack_docs(overlimit, limit=25)
        print("\n[FAIL] 单稿超限未触发退回")
        failures += 1
    except BatchRejected as exc:
        assert "D99" in str(exc), str(exc)
        print(f"\n[PASS] 单稿超限整批退回：{exc}")

    # 3) 全批无有效目标（全部长度为 1）：跳过更新
    unit_docs = [Doc("U1", [1]), Doc("U2", [2]), Doc("U3", [3])]
    result = run_experiment(unit_docs, limit=10)
    print(f"\n== 全长度 1 稿件 == skipped={result.skipped}，{result.skip_message}")
    assert result.skipped and result.packed.loss is None and result.single.loss is None
    failures += not check("无更新时参数保持初值", result.param_max_abs_diff, tol=0.0)
    print("[PASS] 全批无目标提示跳过更新")

    # 4) 单篇长度 1 混在正常批次里：该稿无目标，其余照常
    mixed = docs[:3] + [Doc("U0", [5])]
    result = run_experiment(mixed, limit=30)
    failures += not check("混合批次 logits 差", result.logits_max_abs_diff)
    failures += not check("混合批次参数差", result.param_max_abs_diff)
    print(f"[PASS] 混合批次有效目标 {result.n_valid_targets} 个，损失={result.packed.loss:.8f}")

    # 5) 损失只计稿内目标的直接核验：手工小批次
    tiny = [Doc("A", [1, 2, 3]), Doc("B", [4, 5])]
    from app.model import TinyCausalLM
    model = TinyCausalLM(vocab_size=8, d_model=16, max_len=64, seed=3)
    targets = build_targets(tiny)
    bins = pack_docs(tiny, limit=10)
    loss_packed = doc_logits_loss(model.forward_packed(tiny, bins), targets)
    loss_single = doc_logits_loss(model.forward_single_docs(tiny), targets)
    # 有效目标数 = (3-1)+(2-1) = 3，即只统计稿内下一词
    n_targets = sum(int(t.ne(-100).sum().item()) for t in targets)
    assert n_targets == 3, n_targets
    failures += not check("手工批次损失一致", abs(loss_packed.item() - loss_single.item()))
    print(f"[PASS] 稿内目标数=3，损失={loss_packed.item():.8f}")

    # 6) float64 下两路应精确到舍入极限地一致（证明 fp32 残差仅为浮点舍入）
    result64 = run_experiment(docs, limit=30, dtype=torch.float64)
    failures += not check("fp64 logits 最大绝对差", result64.logits_max_abs_diff, tol=1e-12)
    failures += not check("fp64 损失绝对差", result64.loss_abs_diff, tol=1e-12)
    failures += not check("fp64 更新后参数最大绝对差", result64.param_max_abs_diff, tol=1e-12)

    print("\n" + ("全部核对通过 ✅" if failures == 0 else f"{failures} 项未通过 ❌"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
