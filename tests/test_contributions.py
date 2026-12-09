"""贡献分析功能的核对脚本 / pytest 用例。

覆盖任务书的全部硬性约定：

* 贡献合计与「拼包 SGD 实跑参数改变量」的一阶变化闭合（阈值 1e-6）；
* 同一组用稿换每包上限，各稿贡献相差 ≤ 1e-6（实测为 0，稿内独立前向）；
* 改选后沿用同一模型初值（全量词表，固定种子 -> 指纹一致）；
* 词表按全部输入（审定稿 + 全部候选，含未勾选者）确定；
* 每稿贡献按所选训练稿有效下一词目标总数 N 折算，并与独立复算公式一致；
* 所选稿无有效目标 / 未勾选 -> 跳过更新且贡献全 0；
* 审定稿无有效目标 -> 提示「无法分析」；
* 单稿超每包上限 -> 退回并报稿号；非法参数 -> 明确报错；
* Flask 页面与 JSON API、旧两路对照路由均可正常工作；
* 首算/重算用时字段存在且为正。

命令行：``python -m tests.test_contributions``
pytest：``pytest tests/test_contributions.py``
"""

from __future__ import annotations

import json
import sys

import torch

from app.contribution import (
    CONTRIBUTION_TOL,
    analyze_contributions,
    make_analysis_sample,
)
from app.model import TinyCausalLM, build_targets
from app.packing import IGNORE_INDEX, BatchRejected, Doc, docs_to_text, pack_docs

TOL = 1e-6


def _sample():
    return make_analysis_sample()


# -- 核心不变量 --------------------------------------------------------------


def test_default_sample_closure_within_tolerance():
    eval_doc, candidates = _sample()
    ids = [d.doc_id for d in candidates]
    report = analyze_contributions(eval_doc, candidates, ids, limit=30, lr=0.05)
    assert report.status == "ok"
    assert report.consistency_diff is not None
    assert report.consistency_diff <= TOL, report.consistency_diff
    assert report.consistency_ok is True
    assert abs(report.contribution_sum - report.first_order_change) <= TOL
    # 默认 fp32 下实测约 1e-8，远小于阈值
    assert report.consistency_diff < 1e-5
    assert report.compute_seconds > 0
    assert report.packed_step_seconds is not None and report.packed_step_seconds > 0
    assert report.n_selected_targets == sum(max(d.length - 1, 0) for d in candidates)


def test_float64_closure_machine_precision():
    eval_doc, candidates = _sample()
    ids = [d.doc_id for d in candidates]
    report = analyze_contributions(
        eval_doc, candidates, ids, limit=30, lr=0.05, dtype=torch.float64
    )
    assert report.status == "ok"
    assert report.consistency_diff < 1e-10, report.consistency_diff


def test_cross_limit_per_doc_contribution_invariant():
    eval_doc, candidates = _sample()
    ids = [d.doc_id for d in candidates]
    base = analyze_contributions(eval_doc, candidates, ids, limit=30)
    base_map = {c.doc_id: c.contribution for c in base.contributions}
    for limit in (25, 26, 40, 50, 100):
        other = analyze_contributions(eval_doc, candidates, ids, limit=limit)
        other_map = {c.doc_id: c.contribution for c in other.contributions}
        max_diff = max(
            abs(base_map[d] - other_map[d])
            for d in ids
            if base_map[d] is not None and other_map[d] is not None
        )
        assert max_diff <= TOL, (limit, max_diff)
        assert max_diff == 0.0  # 各稿走稿内独立前向，打包上限不参与其计算
        assert other.consistency_ok


def test_selection_change_keeps_same_init_and_normalizes_by_n():
    eval_doc, candidates = _sample()
    r_all = analyze_contributions(
        eval_doc, candidates, [d.doc_id for d in candidates], limit=30
    )
    r_sub = analyze_contributions(eval_doc, candidates, ["C01", "C02", "C03"], limit=30)
    assert r_sub.init_checksum == r_all.init_checksum  # 同一全量词表 + 同种子
    assert r_sub.vocab_size == r_all.vocab_size

    # c_d = raw_d / N；C01 的分子不变，故 c 之比等于 N_all / N_sub
    n_all = r_all.n_selected_targets
    n_sub = r_sub.n_selected_targets
    c_all = next(c.contribution for c in r_all.contributions if c.doc_id == "C01")
    c_sub = next(c.contribution for c in r_sub.contributions if c.doc_id == "C01")
    assert abs(c_sub / c_all - n_all / n_sub) < 1e-9
    # 未勾选稿在子集结果中为 None
    c_c05 = next(c for c in r_sub.contributions if c.doc_id == "C05")
    assert c_c05.selected is False and c_c05.contribution is None


def test_vocab_uses_all_inputs_including_unselected():
    eval_doc, candidates = _sample()
    ids = [d.doc_id for d in candidates]
    # 未勾选的 C99 携带大词元 ID 999：词表必须仍由全部输入确定
    extended = candidates + [Doc("C99", [1, 2, 999, 3])]
    r = analyze_contributions(eval_doc, extended, ids, limit=30)
    assert r.vocab_size == 1000
    r2 = analyze_contributions(eval_doc, extended, ids + ["C99"], limit=30)
    assert r2.vocab_size == 1000


def test_contribution_formula_matches_independent_reference():
    torch.set_num_threads(1)
    eval_doc = Doc("E", [1, 2, 3, 4, 5])
    candidates = [Doc("A", [2, 3, 4]), Doc("B", [5, 6])]
    selected = ["A", "B"]
    limit, lr, seed = 10, 0.05, 7
    report = analyze_contributions(
        eval_doc, candidates, selected, limit=limit, lr=lr, seed=seed,
        dtype=torch.float32,
    )

    vocab = max(max(t for d in [eval_doc] + candidates for t in d.tokens) + 1, 16)
    model = TinyCausalLM(vocab, d_model=24, max_len=512, seed=seed, dtype=torch.float32)

    et = build_targets([eval_doc])[0]
    emask = et != IGNORE_INDEX
    elogits = model.forward_single_docs([eval_doc])[0]
    eloss = torch.nn.functional.cross_entropy(elogits[emask], et[emask])
    model.zero_grad(set_to_none=True)
    eloss.backward()
    g_eval = {n: p.grad.detach().clone() for n, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)

    n_total = sum(max(d.length - 1, 0) for d in candidates)  # 2 + 1 = 3
    assert n_total == 3
    expected = {}
    for doc in candidates:
        t = build_targets([doc])[0]
        mask = t != IGNORE_INDEX
        logits = model.forward_single_docs([doc])[0]
        loss_sum = torch.nn.functional.cross_entropy(logits[mask], t[mask], reduction="sum")
        model.zero_grad(set_to_none=True)
        loss_sum.backward()
        dot = 0.0
        for name, p in model.named_parameters():
            dot += float(
                (g_eval[name].to(torch.float64) * p.grad.detach().to(torch.float64)).sum().item()
            )
        expected[doc.doc_id] = -(lr / n_total) * dot
        model.zero_grad(set_to_none=True)

    for row in report.contributions:
        assert row.contribution is not None
        assert abs(row.contribution - expected[row.doc_id]) < 1e-8, (
            row.doc_id, row.contribution, expected[row.doc_id]
        )
    assert abs(report.contribution_sum - sum(expected.values())) < 1e-8


def test_sample_has_both_signs_and_sign_semantics():
    eval_doc, candidates = _sample()
    r = analyze_contributions(eval_doc, candidates, [d.doc_id for d in candidates], limit=30)
    values = [c.contribution for c in r.contributions if c.contribution is not None]
    assert any(v > 1e-6 for v in values)   # 存在预计拉高损失的稿
    assert any(v < -1e-6 for v in values)  # 存在预计降低损失的稿


# -- 边界情形 ---------------------------------------------------------------


def test_eval_without_valid_targets_cannot_analyze():
    eval_doc = Doc("EV0", [9])  # 长度 1，无下一词目标
    _, candidates = _sample()
    r = analyze_contributions(eval_doc, candidates, [d.doc_id for d in candidates], limit=30)
    assert r.status == "eval_no_targets"
    assert "无法分析" in r.message
    assert r.eval_n_targets == 0
    assert r.contribution_sum is None and r.first_order_change is None


def test_selected_docs_without_targets_skip_update():
    eval_doc, candidates = _sample()
    # C04 是长度 1 的样例稿
    r = analyze_contributions(eval_doc, candidates, ["C04"], limit=30)
    assert r.status == "skipped"
    assert r.skipped_update is True
    assert r.contribution_sum == 0.0
    assert r.first_order_change == 0.0
    assert r.consistency_diff == 0.0 and r.consistency_ok
    row_c04 = next(c for c in r.contributions if c.doc_id == "C04")
    assert row_c04.contribution == 0.0 and row_c04.n_targets == 0
    # 审定稿损失仍正常给出，参数未更新（实跑后损失等于初值）
    assert r.eval_loss_initial is not None
    assert r.eval_loss_after_step == r.eval_loss_initial


def test_empty_selection_skips():
    eval_doc, candidates = _sample()
    r = analyze_contributions(eval_doc, candidates, [], limit=30)
    assert r.status == "skipped" and r.skipped_update
    assert r.contribution_sum == 0.0 and r.first_order_change == 0.0
    assert all(c.contribution is None for c in r.contributions)


def test_overlimit_selected_doc_raises_with_id():
    eval_doc, candidates = _sample()
    try:
        analyze_contributions(eval_doc, candidates, ["C08"], limit=10)  # C08 长度 25
    except BatchRejected as exc:
        assert "C08" in str(exc) and "25" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("单稿超限应当抛出 BatchRejected")


def test_duplicate_ids_across_eval_and_candidates_rejected():
    eval_doc = Doc("D01", [1, 2, 3])
    candidates = [Doc("D01", [4, 5]), Doc("D02", [1, 2])]
    try:
        analyze_contributions(eval_doc, candidates, ["D02"], limit=10)
    except ValueError as exc:
        assert "稿号重复" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("跨输入稿号重复应当报错")


def test_bad_lr_and_limit_rejected():
    eval_doc, candidates = _sample()
    ids = [d.doc_id for d in candidates]
    for bad_lr in (0.0, -0.1):
        try:
            analyze_contributions(eval_doc, candidates, ids, limit=30, lr=bad_lr)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"非法 lr={bad_lr} 应当报错")
    try:
        analyze_contributions(eval_doc, candidates, ids, limit=0)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("limit=0 应当报错")


def test_pack_docs_invariance_helper_used_by_engine():
    # 直接确认拼包函数本身在不同上限下的覆盖完整性（引擎依赖它做实跑）
    _, candidates = _sample()
    for limit in (25, 30, 50):
        bins = pack_docs(candidates, limit)
        covered = [cand_idx for b in bins for cand_idx in b.doc_indexes]
        assert sorted(covered) == list(range(len(candidates)))
        assert all(b.load <= limit for b in bins)


# -- Flask 页面 / API --------------------------------------------------------


def _client():
    from app.web import create_app
    return create_app().test_client()


def test_health_and_home_page_markers():
    client = _client()
    resp = client.get("/health")
    assert resp.status_code == 200 and resp.get_json() == {"status": "ok"}

    html = client.get("/").get_data(as_text=True)
    assert resp is not None
    for marker in (
        "审定稿", "候选训练稿", 'name="eval_text"', 'name="candidates_text"',
        'id="checkbox-panel"', 'name="selected_ids"', "每包词元上限", "SGD 学习率",
        "贡献合计", "首算", "计算用时记录",
        "/api/analyze", "/equivalence",
    ):
        assert marker in html, marker
    # 首算结果直接服务端渲染：样例 10 篇候选 + 闭合核对通过
    assert 'id="contrib-table"' in html
    assert "通过 ✅" in html or "通过" in html


def test_api_analyze_json_end_to_end():
    client = _client()
    eval_doc, candidates = _sample()
    payload = {
        "eval_text": docs_to_text([eval_doc]),
        "candidates_text": docs_to_text(candidates),
        "selected_ids": [d.doc_id for d in candidates],
        "limit": 30,
        "lr": 0.05,
    }
    resp = client.post("/api/analyze", json=payload)
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["ok"] is True
    r = body["report"]
    assert r["status"] == "ok"
    assert r["consistency_diff"] <= TOL
    assert len(r["contributions"]) == len(candidates)
    assert r["compute_seconds"] > 0

    # 别名路由同样可用
    resp2 = client.post("/api/contributions", json=payload)
    assert resp2.status_code == 200 and resp2.get_json()["ok"] is True

    # 跨上限 API 一致性
    payload2 = dict(payload, limit=50)
    r2 = client.post("/api/analyze", json=payload2).get_json()["report"]
    m1 = {c["doc_id"]: c["contribution"] for c in r["contributions"]}
    m2 = {c["doc_id"]: c["contribution"] for c in r2["contributions"]}
    assert max(abs(m1[d] - m2[d]) for d in m1 if m1[d] is not None) <= TOL


def test_api_edge_cases_and_validation():
    client = _client()
    eval_doc, candidates = _sample()
    base = {
        "eval_text": docs_to_text([eval_doc]),
        "candidates_text": docs_to_text(candidates),
        "selected_ids": [d.doc_id for d in candidates],
        "limit": 30, "lr": 0.05,
    }
    # 审定稿无目标：200 + 结构化状态
    bad_eval = dict(base, eval_text="EV0, 9")
    r = client.post("/api/analyze", json=bad_eval).get_json()
    assert r["ok"] is True and r["report"]["status"] == "eval_no_targets"
    assert "无法分析" in r["report"]["message"]

    # 只选长度 1 稿：skipped
    skip = dict(base, selected_ids=["C04"])
    r = client.post("/api/analyze", json=skip).get_json()
    assert r["report"]["status"] == "skipped"
    assert r["report"]["contribution_sum"] == 0.0

    # 非法学习率：400 + 中文错误
    bad_lr = dict(base, lr=-0.2)
    resp = client.post("/api/analyze", json=bad_lr)
    assert resp.status_code == 400 and "学习率" in resp.get_json()["error"]

    # 单稿超限：400 + 稿号
    over = dict(base, selected_ids=["C08"], limit=10)
    resp = client.post("/api/analyze", json=over)
    assert resp.status_code == 400 and "C08" in resp.get_json()["error"]


def test_form_post_fallback_and_timing_log():
    client = _client()
    eval_doc, candidates = _sample()
    ids = [d.doc_id for d in candidates]
    # 先 GET 取种子 run_log
    home = client.get("/").get_data(as_text=True)
    seed_log = json.dumps([{"label": "首算", "seconds": 0.01, "packed_seconds": None,
                            "limit": 30, "lr": 0.05, "status": "ok",
                            "consistency_diff": 1e-8, "at": "00:00:00"}], ensure_ascii=False)
    resp = client.post(
        "/",
        data={
            "eval_text": docs_to_text([eval_doc]),
            "candidates_text": docs_to_text(candidates),
            "limit": "30", "lr": "0.05",
            "selected_ids": ids,
            "run_log": seed_log,
        },
    )
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "贡献合计" in html and "首算" in html and "重算 #1" in html


def test_legacy_equivalence_routes_still_work():
    client = _client()
    assert client.get("/equivalence").status_code == 200
    resp = client.post(
        "/run",
        data={"docs_text": "D01, 3 17 5 5 22\nD02, 8 1\nD03, 1 2 3 4",
              "limit": "20", "lr": "0.05"},
    )
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "核对项" in html and "拼包结果" in html


# -- 命令行入口 ---------------------------------------------------------------


def main() -> int:
    torch.set_num_threads(1)
    test_items = sorted(
        (name, fn) for name, fn in globals().items()
        if name.startswith("test_") and callable(fn)
    )
    failures = 0
    for name, fn in test_items:
        try:
            fn()
            print(f"[PASS] {name}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
    print(f"\n共 {len(test_items)} 项，失败 {failures} 项")
    print("全部核对通过 ✅" if failures == 0 else f"{failures} 项未通过 ❌")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
