<div align="center">
  <a href="https://sgysy.github.io/figarchitect/"><img src="docs/assets/logo.webp" width="90" alt="FigArchitect mascot"></a>
  <h1>FigArchitect</h1>
  <p><strong>Multimodal Agent Policies for Native Editable Scientific Figure Generation</strong></p>
  <p>
    <a href="https://sgysy.github.io/figarchitect/">Project page</a> ·
    <a href="#quickstart">Quickstart</a> ·
    <a href="#batch-runs-and-ablations">Experiments</a> ·
    <a href="#outputs">Outputs</a>
  </p>
</div>

FigArchitect turns a scientific brief into an editable SVG and a PNG preview. It plans the figure as a hierarchy of regions and components, builds it with SVG primitives and specialized tools, then uses rendered previews to guide local revisions. Text, shapes, and connectors remain editable. Generated icons are embedded as individual image layers.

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

## How it works

<p align="center">
  <a href="https://sgysy.github.io/figarchitect/#method"><img src="docs/assets/method.png" width="900" alt="FigArchitect method diagram showing the figure contract, construction tools, persistent scene, and local revision loop"></a>
</p>

[Workflow and policies](src/scientific_fig_agent/_runtime) select the controller and available tools. [Automation](src/scientific_fig_agent/automation) runs the generation and revision loop. [Assembly](src/scientific_fig_agent/assembly) renders the SVG and PNG.

See the [project page](https://sgysy.github.io/figarchitect/#citation) for the citation.
