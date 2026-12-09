# 续写模型训练稿挑选试跑

编辑部为续写模型挑选训练稿时，需要知道**哪些候选稿可能拉高审定稿（评估稿）的损失**。
本项目在原有「长短稿件拼包训练等价对照」的基础上，新增了**审定稿损失的单步一阶贡献分析**
主页：填写一篇留作评估的审定稿与一批候选训练稿，勾选本轮用稿后，逐篇给出该稿对审定稿
平均下一词损失的单步一阶贡献（正值＝预计损失上升），并与拼包 SGD 单步实跑的参数改变量
闭合核对（阈值 1e-6）。

技术栈不变：CPU PyTorch 单层因果注意力小模型（手写单头注意力）+ Flask + FFD 拼包，
可通过 Docker Compose 一键启动。

## 主页：审定稿损失一阶贡献（`/`）

### 输入

沿用「稿号, 词元 ID 词元 ID …」的行格式，两个文本框：

- **审定稿**：仅 1 篇，留作评估，**不参与训练拼包**；至少 2 个词元才有有效下一词目标。
- **候选训练稿**：每行一篇；稿号唯一，词元为非负整数。

页面还提供：

- **每包词元上限**：只影响本轮拼包 SGD 的打包方式；
- **SGD 学习率**：当前学习率；
- **本轮用稿勾选**：每篇候选一个勾选框（默认全选，样例中含 1 篇长度为 1 的无目标稿）。

词表大小取**全部输入**（审定稿 + 全部候选，含本轮未勾选者）最大词元 ID + 1（下限 16）。
因此改选不改变词表；模型初值由固定种子 + 全量词表确定性生成，每次分析逐元素相同
（页面展示初值指纹，接口返回 `init_checksum`）。

### 贡献的数学口径

设 θ₀ 为同一模型初值，审定稿平均下一词损失为 `L_E(θ)`，其梯度 `g_E = ∇L_E(θ₀)`；
候选稿 d 有 `n_d` 个有效下一词目标，其稿内求和损失为 `S_d = Σ_{i∈d} CE_i`，梯度 `∇S_d`。
本轮所选稿集合为 S，有效目标总数 `N = Σ_{d∈S} n_d`，拼包训练损失为

```
L_T(θ) = (1/N) · Σ_{d∈S} S_d(θ)
```

以学习率 η 真实执行一次拼包 SGD：`θ₁ = θ₀ − η·g_T`（fp32 实跑前向/反传/`optimizer.step()`），
实跑参数改变量 `δ = θ₁ − θ₀`。每稿的单步一阶贡献按 N 折算：

```
c_d = −(η / N) · ⟨g_E, ∇S_d⟩
```

- `c_d > 0`：该稿参与更新会使审定稿损失的一阶变化为正（**预计拉高损失**，页面红色 ↑）；
- `c_d < 0`：预计降低审定稿损失（绿色 ↓）。

页面展示**贡献合计 `Σ c_d`** 与**审定稿损失一阶变化 `ΔL_E⁽¹⁾ = ⟨g_E, δ⟩`**
（以后者以拼包 SGD 实跑参数改变量为准），并给出闭合差 `|Σ c_d − ΔL_E⁽¹⁾|`，
要求 ≤ 1e-6。默认 fp32 核算、点积以 float64 累加，样例实测闭合差约 1e-8；
`analyze_contributions(..., dtype=torch.float64)` 下约 1e-16。

每稿贡献由该稿**自己的稿内前向**（位置在稿内从 0 编号、块对角稿内因果掩码）计算，
与拼包上限无关，因此**同一组用稿更换每包上限，各稿贡献逐项相同（差异 0，远小于 1e-6）**。

### 边界与提示

- 所选稿没有有效目标（全部长度为 1）或一个都未勾选：**跳过更新**，δ=0、各稿贡献为 0，
  页面黄色提示；
- 审定稿没有有效目标（长度为 1）：返回 `eval_no_targets`，页面红色提示
  「无法分析」；
- 所选稿长度超过每包上限：按既有拼包规则报出稿号并退回（接口 400，页面/横幅显示原因）；
- 学习率非正、上限非正整数、稿号重复、词元非法等均给出中文错误。

### 用时记录

页面「计算用时记录」表列出**首算**与**每次重算**的服务端核算用时（含模型初值构建、
审定稿与各稿梯度、拼包 SGD 实跑、闭合核对），以及其中拼包 SGD 单步耗时、
上限/学习率、闭合差与时刻。勾选、改上限/学习率后页面以 `fetch` 调用 JSON 接口自动重算
并追加记录；禁用脚本时表单 POST 仍可完整使用，用时记录通过隐藏字段在页面间累积。

### JSON 接口

`POST /api/analyze`（也兼容表单编码；别名 `POST /api/contributions`），请求：

```json
{
  "eval_text": "RV01, 3 17 5 5 22 8 1 9",
  "candidates_text": "C01, 3 17 5\nC02, 8 1",
  "selected_ids": ["C01", "C02"],
  "limit": 30,
  "lr": 0.05
}
```

返回 `{"ok": true, "report": {...}}`，`report` 含：

- `status`：`ok` / `skipped` / `eval_no_targets`；`message` 中文说明；
- `vocab_size`、`init_checksum`、`dtype`、`seed`；
- `eval_doc_id`、`eval_n_targets`、`eval_loss_initial`、`eval_loss_after_step`
  （实跑后参考损失）、`eval_loss_actual_change`（含高阶项，仅供参考）；
- `contributions[]`：每篇候选的 `doc_id/length/n_targets/selected/contribution/own_mean_loss`
  （未勾选者 `contribution=null`）；
- `contribution_sum`、`first_order_change`、`consistency_diff`、`consistency_ok`；
- `bins[]`：本轮拼包构成；`compute_seconds`、`packed_step_seconds`。

校验失败返回 HTTP 400 与 `{"ok": false, "error": "中文原因"}`。

## 原有功能：拼包 / 逐稿两路等价对照（`/equivalence`）

保留基线工具：FFD 拼包（长稿优先、每篇完整入包、单稿超限整批退回）与单层因果注意力
小模型的拼包路（块对角稿内因果掩码、稿内位置重编号）/逐稿路同初值整批 SGD 对照，
核对 logits、损失、更新后参数的最大绝对差（阈值 1e-6，另附 float64 核对）。

- 页面：`GET /equivalence`，表单 `POST /run`；
- 命令行核对脚本：`python -m tests.test_equivalence`。

## 目录

```
app/
  contribution.py       审定稿一阶贡献分析引擎、样例、报告数据结构
  packing.py            稿件校验与 FFD 拼包、文本解析、样例
  model.py              单层因果注意力模型、两路前向、目标与损失
  trainer.py            两路整批 SGD 对照与核对（旧工具）
  web.py                Flask 路由：/ 与 /api/analyze、/equivalence 与 /run、/health
  templates/
    index.html          贡献分析主页（勾选/自动重算/用时记录/JS 渲染）
    _report_body.html   贡献结果的服务端渲染主体
    equivalence.html    旧两路对照页面
tests/
  test_contributions.py 贡献功能 19 项核对（可 pytest 或 python -m 运行）
  test_equivalence.py   旧两路一致性命令行核对脚本
run.py                  启动入口（0.0.0.0:8000）
Dockerfile / docker-compose.yml / requirements.txt
```

## Docker Compose 启动

```bash
docker compose up --build
# 浏览器打开 http://localhost:8000 （贡献分析主页）
# 旧对照工具：http://localhost:8000/equivalence
```

健康检查：`GET /health` 返回 `{"status": "ok"}`。
容器内 `OMP_NUM_THREADS=1`，保证 CPU 小模型数值与用时稳定。

## 本地运行（无 Docker 时）

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python run.py
```

## 核对脚本

```bash
python -m tests.test_contributions   # 贡献闭合/跨上限不变/同初值/边界/HTTP，19 项
python -m tests.test_equivalence     # 旧两路一致性（多档上限、退回、跳过、fp64）
pytest tests/                        # 同上（pytest 收集 test_* 用例）
```

`test_contributions.py` 覆盖：样例默认 fp32 闭合 ≤1e-6（实测 ~1e-8）、fp64 机器精度、
多档上限各稿贡献差为 0、改选初值指纹一致与 N 折算比例、词表按全部输入、
独立复算公式逐稿一致、正负贡献并存、审定稿无目标/所选无目标/空选/超限/非法参数、
Flask 页面与 JSON/表单路由及旧路由回归。

## 输入格式

每行一篇稿件：`稿号, 词元ID 词元ID ...`，例如：

```
RV01, 3 17 5 5 22 8 1 9
C01, 3 17 5 5 22
C02, 8 1
```

词元须为非负整数，稿号唯一；词表大小取全部输入最大词元 ID + 1（下限 16）。
