# 长短稿件拼包训练试跑

编辑部续写模型训练用的拼包（sequence packing）对照实验：把长短稿件尽量塞满
每一包、减少填充，并用一个 CPU PyTorch 单层因果注意力小模型，验证「拼包训练」
与「逐稿训练」在数学上完全等价。

## 功能

- **FFD 拼包**（`app/packing.py`）：长稿优先的首次适应递减算法，每篇稿件完整入包；
  单稿长度超过每包词元上限时报出稿号并**整批退回**。
- **单层因果注意力小模型**（`app/model.py`，CPU、手写单头注意力）：
  词元/位置嵌入 → 因果自注意力 → 残差+LayerNorm → 前馈 → 残差+LayerNorm → LM 头。
  - 拼包路用**块对角稿内因果掩码**：同包内每个词只能看到本稿当前及之前的词元；
  - 位置 ID 在每篇稿件内重新从 0 编号，保证与逐稿路「同稿同位置」对齐。
- **两路对照**（`app/trainer.py`）：拼包、逐稿从**同一参数初值**出发，各做一次
  整批 SGD；损失只计稿内下一词预测，按全批有效目标求交叉熵均值；
  全批无有效目标（所有稿件长度为 1）时提示跳过更新、参数不变。
- **核对项（阈值 1e-6）**：按稿号与词元位置对齐的 logits 最大绝对差、损失绝对差、
  更新后参数最大绝对差；另附 float64 核对，证明 fp32 残差仅为浮点舍入。
- **Flask 试跑页**（`app/web.py`）：填写稿号与词元 ID 序列、每包词元上限、学习率；
  页面展示各包稿件构成、两路单步耗时与全部核对结论；内置固定种子的长短稿件样例，
  可只改上限重新拼包。

## 目录

```
app/
  packing.py   稿件校验与 FFD 拼包
  model.py     单层因果注意力模型、两路前向、损失
  trainer.py   两路整批 SGD 对照与核对
  web.py       Flask 路由
  templates/   试跑页模板
tests/
  test_equivalence.py  命令行核对脚本
run.py                 启动入口
Dockerfile / docker-compose.yml / requirements.txt
```

## Docker Compose 启动

```bash
docker compose up --build
# 浏览器打开 http://localhost:8000
```

页面健康检查：`GET /health` 返回 `{"status": "ok"}`。

## 本地运行（无 Docker 时）

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python run.py
```

## 核对脚本

```bash
python -m tests.test_equivalence
```

覆盖：多档上限拼包、单稿超限报稿号退回、全批无目标跳过更新、长度 1 稿件混入
正常批次、稿内目标计数，以及 float64 下两路一致性（阈值 1e-12）。

## 输入格式

每行一篇稿件：`稿号, 词元ID 词元ID ...`，例如：

```
D01, 3 17 5 5 22
D02, 8 1
```

词元须为非负整数，稿号唯一；词表大小取全批最大词元 ID + 1（下限 16）。
