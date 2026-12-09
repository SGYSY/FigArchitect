<div align="center">
  <h1><img src="docs/assets/logo.webp" width="42" height="42" align="middle" alt=""> FigArchitect</h1>
  <p><strong>Multimodal Agent Policies for Native Editable Scientific Figure Generation</strong></p>
  <p>
    <strong>Siyu Yan<sup>2,1,*</sup></strong> &nbsp;
    <strong>Yifan Chang<sup>3,1,4,*</sup></strong> &nbsp;
    <strong>Jie Zhang<sup>2</sup></strong> &nbsp;
    <strong>Shuaiqi Cheng<sup>5</sup></strong> &nbsp;
    <strong>Jieying Li<sup>2</sup></strong> &nbsp;
    <strong>Kang He<sup>6</sup></strong><br>
    <strong>Kaipeng Zhang<sup>3</sup></strong> &nbsp;
    <strong>Bo Zhang<sup>1</sup></strong> &nbsp;
    <strong>Song Guo<sup>2,†</sup></strong> &nbsp;
    <strong>Yihao Liu<sup>1,†</sup></strong>
  </p>
  <p><sup>*</sup> Equal contribution &nbsp; <sup>†</sup> Corresponding authors</p>
  <p>
    <sup>1</sup>&nbsp;<img src="docs/assets/affiliations/shanghai-ai-lab.webp" width="190" align="middle" alt="Shanghai AI Laboratory"> &nbsp;
    <sup>2</sup>&nbsp;<img src="docs/assets/affiliations/hkust.webp" width="190" align="middle" alt="The Hong Kong University of Science and Technology"> &nbsp;
    <sup>3</sup>&nbsp;<img src="docs/assets/affiliations/sii.webp" width="156" align="middle" alt="Shanghai Innovation Institute">
  </p>
  <p>
    <sup>4</sup>&nbsp;<img src="docs/assets/affiliations/ustc.webp" width="190" align="middle" alt="University of Science and Technology of China"> &nbsp;
    <sup>5</sup>&nbsp;<img src="docs/assets/affiliations/hkust-gz.webp" width="190" align="middle" alt="The Hong Kong University of Science and Technology (Guangzhou)"> &nbsp;
    <sup>6</sup>&nbsp;<img src="docs/assets/affiliations/whu.webp" width="156" align="middle" alt="Wuhan University">
  </p>
  <p>
    <a href="https://sgysy.github.io/figarchitect/">Project page</a> ·
    <a href="#quickstart">Quickstart</a> ·
    <a href="#demo">Demo</a> ·
    <a href="#results">Results</a> ·
    <a href="#citation">Citation</a>
  </p>
</div>

FigArchitect turns scientific text into native editable SVG by planning a hierarchical figure, building it with specialized tools, and revising it from a rendered preview. Text, shapes, and connectors remain editable. Generated icons stay in individual image layers.

<p align="center">
  <a href="https://sgysy.github.io/figarchitect/#gallery"><img src="docs/assets/gallery.webp" width="780" alt="FigArchitect figure gallery featuring Slot-Guided Radiance Fields, Joint Audio Modeling, and other scientific diagrams"></a>
</p>

## Quickstart

Use Python 3.11+ and Node.js 22+ with npm on macOS or Linux. Online runs use model APIs, so the local machine does not need a GPU.

```bash
git clone https://github.com/SGYSY/FigArchitect.git
cd FigArchitect
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
npm ci --prefix src/scientific_fig_agent/assembly
```

Verify the workflow and render a sample before configuring any API keys.

```bash
figarchitect check
figarchitect smoke --output runs/smoke
python -m pytest -q
```

Open `runs/smoke/final.svg` or `runs/smoke/final.png` to inspect the offline sample.

To run with your model APIs, follow [Generate a figure](#generate-a-figure).

## Demo

<p align="center">
  <a href="https://sgysy.github.io/figarchitect/#film"><img src="docs/assets/demo-poster.webp" width="660" alt="Watch the 36-second FigArchitect demo, From Text to Editable SVG"></a>
  <br><a href="https://sgysy.github.io/figarchitect/#film">Watch the 36-second demo</a> · <a href="https://sgysy.github.io/figarchitect/#gallery">Explore editable examples</a>
</p>

## Results

FigArchitect–Qwen improves Overall scores over Qwen Direct SVG by **11.7% on CraftBench** and **14.1% on FigureBench**. The benchmarks contain 59 and 300 tasks, respectively. Each mean uses the available valid judgments.

| Method | CraftBench Overall ↑ | FigureBench Overall ↑ |
| :--- | ---: | ---: |
| **FigArchitect–Qwen** | **7.168** | **8.468** |
| GPT-6 Astra Direct | 6.810 | 8.007 |
| Codex–Astra | 6.758 | 7.960 |
| Qwen Direct SVG | 6.415 | 7.419 |

- **Generation cost.** Estimated generation API cost per delivered figure is **$0.121** for FigArchitect–Qwen and **$1.852** for Codex–Astra, about **93% lower**. This full-evaluation estimate uses available generation records and excludes external evaluation.
- **Human evaluation.** Three blinded reviewers ranked six systems on 120 tasks. FigArchitect–Qwen placed first by mean rank (**1.875**) and was in the top two in **76.9%** of rankings.

<p align="center">
  <a href="https://sgysy.github.io/figarchitect/#benchmark-v3"><img src="docs/assets/quality-cost.webp" width="900" alt="CraftBench and FigureBench Overall scores plotted against estimated generation API cost per figure on the shared 120-task subset"></a>
  <br><sub>Quality and cost on the same 120 tasks, with 20 from CraftBench and 100 from FigureBench.</sub>
</p>

[Full benchmark tables and interactive charts](https://sgysy.github.io/figarchitect/#results)

## How it works

**Plan** the regions, components, and relationships in a figure contract. **Build** the scene with SVG primitives, chart tools, and optional icon generation. **Revise** specific areas using the rendered figure, rule-based checks, and visual feedback.

<p align="center">
  <a href="https://sgysy.github.io/figarchitect/#method"><img src="docs/assets/method.png" width="900" alt="FigArchitect harness showing the figure contract, multimodal policy, construction tools, persistent scene, and local revisions"></a>
</p>

[Workflow and policies](src/scientific_fig_agent/_runtime) select the controller and available tools. [Automation](src/scientific_fig_agent/automation) runs the generation and revision loop. [Assembly](src/scientific_fig_agent/assembly) renders the SVG and PNG.

## Generate a figure

Copy [`.env.example`](.env.example), edit `.env` with your service settings, then load it in your current shell. Repeat the three export commands when opening a new terminal.

```bash
cp .env.example .env
# Fill in your service settings in .env before sourcing it.
set -a
source .env
set +a
```

| Variable | Value |
| --- | --- |
| `FIGARCHITECT_CONTROLLER_URL` | OpenAI-compatible `/v1` base URL or full `/chat/completions` URL. Use a route that supports image input, tool calls, and streaming. |
| `FIGARCHITECT_CONTROLLER_KEY` | Controller API key. Leave empty for a service without authentication. |
| `FIGARCHITECT_CONTROLLER_MODEL` | Optional override for the model name exposed by your provider. Profiles choose the default route. |
| `FIGARCHITECT_IMAGE_URL` | OpenAI-compatible `/v1` base URL or full `/images/generations` URL. The service must return PNG or JPEG image bytes in `b64_json`. |
| `FIGARCHITECT_IMAGE_KEY` | Independent image API key. Leave empty for a service without authentication. |
| `FIGARCHITECT_IMAGE_MODEL` | Image model route, which defaults to `Qwen/Qwen-Image-2.1`. |

Run the Full workflow with Qwen and on-demand icon generation. The input is a JSON object with a nonempty `prompt` and an optional `title`. Start from [`examples/encoder.json`](examples/encoder.json) and use a fresh output directory for each run.

```bash
figarchitect run --input examples/encoder.json --output runs/encoder-full
```

If you have only a controller API, use the native-build-only workflow.

```bash
figarchitect run --variant native_build_only \
  --input examples/encoder.json --output runs/encoder-native
```

## Batch runs and ablations

Pass a directory with one JSON file per task. Each file gets its own output folder, with a shared `batch_summary.json` at the root.

```bash
figarchitect batch --inputs examples --output runs/batch-full --jobs 2
figarchitect run --variant no_hierarchy \
  --input examples/encoder.json --output runs/encoder-flat
figarchitect run --profile deepseek \
  --input examples/encoder.json --output runs/encoder-deepseek
```

For DeepSeek, set the controller URL and key for that provider. If you set an explicit controller model override, change or unset it before switching profiles.

| `--variant` | Workflow |
| --- | --- |
| `full` | Plan, build, and revise with the complete tool set. Default. |
| `no_hierarchy` | Build from a flat contract. |
| `native_build_only` | Build with native SVG primitives. Also runs without an image endpoint. |
| `no_detailed_guidance` | Keep visual review and revision, and withhold the critic’s detailed guidance from the controller. |
| `no_local_model_repair` | Skip the model-driven local repair stage. |

Use `figarchitect check --variant NAME` to inspect a variant without API calls. The profiles are `qwen` (default) and `deepseek`. The `native_build_only` and `no_detailed_guidance` variants use the Qwen profile.

## Outputs

| Path | Contents |
| --- | --- |
| `<output>/final.svg`, `final.png` | Editable figure and rendered preview. |
| `<output>/figure_contract.json`, `scene.json` | Planned regions, components, and connections, plus the assembled scene. |
| `<output>/v10_result.json`, `run_outcome_v10.json` | Run status, including `public_generation_success` and `strict_quality_accepted`. |
| `<output>.gateway/` | Provider call status, latency, and token usage when reported. |

If rendering fails to load Sharp, run `npm ci --prefix src/scientific_fig_agent/assembly` again. For a provider error, check the endpoint, key, model name, and required capabilities in the configuration table.

## Citation

```bibtex
@misc{yan2026figarchitect,
  title  = {FigArchitect: Multimodal Agent Policies for Native Editable Scientific Figure Generation},
  author = {Yan, Siyu and Chang, Yifan and Zhang, Jie and Cheng, Shuaiqi and Li, Jieying and
            He, Kang and Zhang, Kaipeng and Zhang, Bo and Guo, Song and Liu, Yihao},
  year   = {2026},
  note   = {Preprint}
}
```
