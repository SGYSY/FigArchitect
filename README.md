# FigArchitect

FigArchitect 从科学文字描述构建可编辑的论文配图。主流程维护一份分层图稿状态，用原生 SVG 绘制文字、形状与连接线；需要时通过图表工具生成原生图形，或生成独立的小图标。每轮构建后渲染预览，供独立评审和局部修订使用。

## 1. 安装并做离线检查

环境：macOS 或 Linux，推荐 Python 3.13，Node.js 22+ 和 npm。模型走 API，本地无需 GPU。

```bash
git clone https://github.com/SGYSY/FigArchitect.git
cd FigArchitect

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
npm ci --prefix src/scientific_fig_agent/assembly

figarchitect check
figarchitect smoke --output runs/smoke
python -m pytest -q
```

`check` 验证论文工作流能加载。`smoke` 将一个固定的可编辑场景渲染成 `runs/smoke/final.svg` 和 `final.png`。离线检查不需要密钥。每次运行请使用新的输出目录。

## 2. 跑一张图

复制配置模板，填上自己有权限使用的服务地址和密钥，再加载配置。

```bash
cp .env.example .env
# 在编辑器里填写 .env
set -a
source .env
set +a
```

| 配置项 | 怎么填 |
| --- | --- |
| `FIGARCHITECT_CONTROLLER_URL` | 支持 OpenAI Chat Completions 的 API 基地址，通常以 `/v1` 结尾。模型需要支持看图、工具调用和流式输出。 |
| `FIGARCHITECT_CONTROLLER_KEY` | 对应的 API key。实验室无认证服务可留空。 |
| `FIGARCHITECT_CONTROLLER_MODEL` | 通常省略。若服务商使用不同的模型路由名，在这里填实际名称。 |
| `FIGARCHITECT_IMAGE_URL` | OpenAI 兼容的图像服务。可填 `/v1` 基地址或完整 `/images/generations` 地址。需要返回 PNG/JPEG 的 `b64_json`。 |
| `FIGARCHITECT_IMAGE_KEY` / `FIGARCHITECT_IMAGE_MODEL` | 图像服务的独立 key 和模型。默认图像模型名为 `Qwen/Qwen-Image-2.1`。 |

有上述图像服务时，运行论文 Full 工作流：

```bash
figarchitect run --input examples/encoder.json --output runs/encoder-full
```

只有文字／视觉控制器 API 时，可先测试原生图元流程：

```bash
figarchitect run --variant native_build_only \
  --input examples/encoder.json --output runs/encoder-native
```

输入 JSON 必填 `prompt`，可选 `title`。把目标图要表达的科学内容、主要关系和格式要求写在 `prompt` 里。`examples/encoder.json` 可直接改用。

## 3. 批量测试和消融

每个 JSON 对应一个任务，文件名用于区分输出目录。建议先确认单题能跑，再调批量并发。

```bash
figarchitect batch --inputs examples --output runs/batch-full --jobs 2
figarchitect check --variant no_detailed_guidance
figarchitect check --profile deepseek
```

`--profile qwen` 使用论文 Qwen 路由配置。`--profile deepseek` 用于 Full 的控制器迁移；评审图像、工具调用和流式响应仍取决于实际后端。`--variant native_build_only` 移除专用图表和局部生图工具，仍可用原生图元构建。`--variant no_detailed_guidance` 保留独立评审和修图，控制器只接收当前图、确定性诊断及修图范围，不接收评审的详细解释和建议。仓库也保留了 `no_hierarchy` 和 `no_local_model_repair` 两个实验条件。

做对照时用同一份输入和模型配置，给每组一个新输出目录。默认保留论文的单次工作流和内部选稿。论文中的额外采样和外评属于实验编排，可使用同一固定题单在工作流之外组织。

## 4. 去哪里看结果和改代码

| 文件或目录 | 用途 |
| --- | --- |
| `<输出>/final.svg`、`final.png` | 可编辑图稿和预览；生成的小图标作为局部图像层嵌入 SVG。 |
| `<输出>/v10_result.json`、`run_outcome_v10.json` | 执行状态、交付与验收信息。计分前检查 `public_generation_success` 和 `strict_quality_accepted`。 |
| `<输出>/figure_contract.json`、`scene.json` | 图稿的区域、组件、连接关系和实际绘制图元。 |
| `src/scientific_fig_agent/_runtime/` | Full 的策略配置、各消融变体和工具接线。 |
| `src/scientific_fig_agent/automation/` | 主控制循环、候选图检查、修图、内部择优及交付。内部模块名沿用论文实验代码，便于跟踪。 |
| `src/scientific_fig_agent/assembly/` | 场景到 SVG、SVG 到 PNG，以及渲染诊断。 |
| `<输出>.gateway/` | 单题模型与图标调用记录，含可取得的 token 用量、返回状态和耗时。 |

修改工具或配置后，先跑 `figarchitect check` 和 `python -m pytest -q`。`sol_figure_agent_v3.py`、`sol_figure_agent_v10.py` 是 Full 仍在调用的底层，运行时对这两份源码有版本校验。修改它们时需要同步核对 `_runtime/` 中对应的适配和哈希，再跑相关回归。

`check` 失败时先核对 Python 环境和依赖。`smoke` 找不到 Sharp 时重新执行 `npm ci`。在线请求如果返回 401/404，请检查对应服务的 key、base URL、模型名和接口能力。运行产物默认放在 `runs/`，便于本地对照诊断。
