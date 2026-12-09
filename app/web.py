"""Flask 试跑页。

主页 ``/`` 为「审定稿损失一阶贡献分析」：填写一篇审定稿与一批候选训练稿，
勾选本轮用稿后查看每篇稿件对审定稿平均下一词损失的单步一阶贡献、贡献合计
与拼包 SGD 实跑参数改变量对应的一阶变化、闭合核对与各次用时。

旧的「拼包/逐稿两路等价对照」工具保留在 ``/equivalence`` 与 ``/run``。
"""

from __future__ import annotations

import json
from datetime import datetime

from flask import Flask, render_template, request, jsonify

from .contribution import (
    CONTRIBUTION_TOL,
    DEFAULT_LIMIT,
    DEFAULT_LR,
    analyze_contributions,
    make_analysis_sample,
)
from .packing import BatchRejected, docs_to_text, make_sample, parse_docs_text
from .trainer import run_experiment


def _parse_number(text: str, kind: str, default: float | int):
    text = (text if text is not None else str(default)).strip()
    if kind == "int":
        try:
            value = int(text)
        except ValueError as exc:
            raise ValueError(f"每包词元上限必须是整数，当前为 {text!r}") from exc
        return value
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"学习率必须是数字，当前为 {text!r}") from exc
    if value <= 0:
        raise ValueError("学习率必须是正数")
    return value


def _build_analysis(eval_text: str, candidates_text: str, selected_ids,
                    limit_text: str, lr_text: str):
    """解析输入并执行贡献分析；返回 (report, error)。"""
    try:
        limit = _parse_number(limit_text, "int", DEFAULT_LIMIT)
        lr = _parse_number(lr_text, "float", DEFAULT_LR)
        eval_docs = parse_docs_text(eval_text or "")
        if len(eval_docs) != 1:
            raise BatchRejected(
                "审定稿只能填写一篇稿件（每行一篇，格式：稿号, 词元ID 词元ID …）"
            )
        eval_doc = eval_docs[0]
        candidates = parse_docs_text(candidates_text or "")
        if not candidates:
            raise BatchRejected("候选训练稿为空，请至少填写一篇候选稿")
        if selected_ids is None:
            selected_ids = [d.doc_id for d in candidates]
        report = analyze_contributions(
            eval_doc,
            candidates,
            list(selected_ids),
            limit=limit,
            lr=lr,
        )
        return report, None
    except (BatchRejected, ValueError) as exc:
        return None, str(exc)


def _timing_entry(label: str, report) -> dict:
    return {
        "label": label,
        "seconds": round(float(report.compute_seconds), 4),
        "packed_seconds": (
            round(float(report.packed_step_seconds), 4)
            if report.packed_step_seconds is not None else None
        ),
        "limit": report.limit,
        "lr": report.lr,
        "status": report.status,
        "consistency_diff": (
            round(float(report.consistency_diff), 12)
            if report.consistency_diff is not None else None
        ),
        "at": datetime.now().strftime("%H:%M:%S"),
    }


def _signed(value, digits: int = 6) -> str:
    """带符号的定点格式；None 显示为 —。"""
    if value is None:
        return "—"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    return ("+" if v >= 0 else "") + f"{v:.{digits}f}"


def _sci(value, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}e}"


def _contrib_class(value) -> str:
    """贡献着色：正（预计损失上升）红，负（预计下降）绿。"""
    if value is None:
        return "muted"
    if value > 1e-9:
        return "pos"
    if value < -1e-9:
        return "neg"
    return "muted"


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["JSON_AS_ASCII"] = False
    try:  # Flask 3：JSON 直接输出中文
        app.json.ensure_ascii = False
    except AttributeError:  # pragma: no cover
        pass
    app.jinja_env.filters["signed"] = _signed
    app.jinja_env.filters["sci"] = _sci
    app.jinja_env.filters["contrib_class"] = _contrib_class

    @app.get("/health")
    def health():
        return {"status": "ok"}

    # -- 新功能：贡献分析主页 -------------------------------------------------

    @app.get("/")
    def index():
        eval_doc, candidates = make_analysis_sample()
        eval_text = docs_to_text([eval_doc])
        candidates_text = docs_to_text(candidates)
        report, error = _build_analysis(
            eval_text,
            candidates_text,
            [d.doc_id for d in candidates],
            str(DEFAULT_LIMIT),
            str(DEFAULT_LR),
        )
        run_log = [_timing_entry("首算", report)] if report is not None else []
        return render_template(
            "index.html",
            page="contrib",
            eval_text=eval_text,
            candidates_text=candidates_text,
            limit=DEFAULT_LIMIT,
            lr=DEFAULT_LR,
            report=report,
            report_dict=report.to_dict() if report is not None else None,
            error=error,
            run_log=run_log,
            run_log_json=json.dumps(run_log, ensure_ascii=False),
            tolerance=CONTRIBUTION_TOL,
        )

    @app.post("/")
    def index_post():
        eval_text = request.form.get("eval_text", "")
        candidates_text = request.form.get("candidates_text", "")
        limit_text = request.form.get("limit", str(DEFAULT_LIMIT))
        lr_text = request.form.get("lr", str(DEFAULT_LR))
        selected_ids = request.form.getlist("selected_ids")

        try:
            prev_log = json.loads(request.form.get("run_log", "[]") or "[]")
            if not isinstance(prev_log, list):
                prev_log = []
        except (json.JSONDecodeError, ValueError):
            prev_log = []

        report, error = _build_analysis(
            eval_text, candidates_text, selected_ids, limit_text, lr_text
        )
        run_log = list(prev_log)
        if report is not None:
            n_recompute = sum(1 for e in run_log if str(e.get("label", "")).startswith("重算"))
            label = "首算" if not run_log else f"重算 #{n_recompute + 1}"
            run_log.append(_timing_entry(label, report))
        return render_template(
            "index.html",
            page="contrib",
            eval_text=eval_text,
            candidates_text=candidates_text,
            limit=limit_text,
            lr=lr_text,
            report=report,
            report_dict=report.to_dict() if report is not None else None,
            error=error,
            run_log=run_log,
            run_log_json=json.dumps(run_log, ensure_ascii=False),
            tolerance=CONTRIBUTION_TOL,
        )

    @app.post("/api/analyze")
    def api_analyze():
        if request.is_json:
            payload = request.get_json(silent=True) or {}
            eval_text = payload.get("eval_text", "")
            candidates_text = payload.get("candidates_text", "")
            selected_ids = payload.get("selected_ids")
            if isinstance(selected_ids, str):
                selected_ids = [s.strip() for s in selected_ids.split(",") if s.strip()]
            limit_text = str(payload.get("limit", DEFAULT_LIMIT))
            lr_text = str(payload.get("lr", DEFAULT_LR))
        else:
            eval_text = request.form.get("eval_text", "")
            candidates_text = request.form.get("candidates_text", "")
            selected_ids = request.form.getlist("selected_ids")
            limit_text = request.form.get("limit", str(DEFAULT_LIMIT))
            lr_text = request.form.get("lr", str(DEFAULT_LR))

        report, error = _build_analysis(
            eval_text, candidates_text, selected_ids, limit_text, lr_text
        )
        if error is not None:
            return jsonify({"ok": False, "error": error}), 400
        return jsonify({"ok": True, "report": report.to_dict()})

    @app.post("/api/contributions")
    def api_contributions_alias():
        return api_analyze()

    @app.post("/api/contribute")
    def api_contribute_alias():
        return api_analyze()

    # -- 旧功能：拼包/逐稿两路等价对照 ---------------------------------------

    @app.get("/equivalence")
    def equivalence_index():
        docs = make_sample()
        return render_template(
            "equivalence.html",
            docs_text=docs_to_text(docs),
            limit=DEFAULT_LIMIT,
            lr=DEFAULT_LR,
            result=None,
            error=None,
        )

    @app.post("/run")
    def run():
        docs_text = request.form.get("docs_text", "")
        limit_text = request.form.get("limit", str(DEFAULT_LIMIT)).strip()
        lr_text = request.form.get("lr", str(DEFAULT_LR)).strip()
        try:
            limit = int(limit_text)
        except ValueError:
            return render_template(
                "equivalence.html", docs_text=docs_text, limit=limit_text, lr=lr_text,
                result=None, error="每包词元上限必须是整数",
            )
        try:
            lr = float(lr_text)
            if lr <= 0:
                raise ValueError
        except ValueError:
            return render_template(
                "equivalence.html", docs_text=docs_text, limit=limit, lr=lr_text,
                result=None, error="学习率必须是正数",
            )
        try:
            docs = parse_docs_text(docs_text)
            result = run_experiment(docs, limit=limit, lr=lr)
        except BatchRejected as exc:
            return render_template(
                "equivalence.html", docs_text=docs_text, limit=limit, lr=lr,
                result=None, error=str(exc),
            )
        except ValueError as exc:
            return render_template(
                "equivalence.html", docs_text=docs_text, limit=limit, lr=lr,
                result=None, error=str(exc),
            )
        return render_template(
            "equivalence.html", docs_text=docs_text, limit=limit, lr=lr,
            result=result, error=None,
        )

    return app


app = create_app()
