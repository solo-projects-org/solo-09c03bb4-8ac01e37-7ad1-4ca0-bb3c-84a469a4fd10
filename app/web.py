"""Flask 试跑页：填写稿号、词元 ID 序列与每包词元上限，执行两路对照训练。"""

from __future__ import annotations

from flask import Flask, render_template, request

from .packing import BatchRejected, docs_to_text, make_sample, parse_docs_text
from .trainer import run_experiment

DEFAULT_LIMIT = 30
DEFAULT_LR = 0.05


def create_app() -> Flask:
    app = Flask(__name__)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/")
    def index():
        docs = make_sample()
        return render_template(
            "index.html",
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
                "index.html", docs_text=docs_text, limit=limit_text, lr=lr_text,
                result=None, error="每包词元上限必须是整数",
            )
        try:
            lr = float(lr_text)
            if lr <= 0:
                raise ValueError
        except ValueError:
            return render_template(
                "index.html", docs_text=docs_text, limit=limit, lr=lr_text,
                result=None, error="学习率必须是正数",
            )
        try:
            docs = parse_docs_text(docs_text)
            result = run_experiment(docs, limit=limit, lr=lr)
        except BatchRejected as exc:
            return render_template(
                "index.html", docs_text=docs_text, limit=limit, lr=lr,
                result=None, error=str(exc),
            )
        except ValueError as exc:
            return render_template(
                "index.html", docs_text=docs_text, limit=limit, lr=lr,
                result=None, error=str(exc),
            )
        return render_template(
            "index.html", docs_text=docs_text, limit=limit, lr=lr,
            result=result, error=None,
        )

    return app


app = create_app()
