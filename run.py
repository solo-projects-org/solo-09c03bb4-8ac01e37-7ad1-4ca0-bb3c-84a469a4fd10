"""本地/容器统一启动入口。"""

from app.web import app

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
