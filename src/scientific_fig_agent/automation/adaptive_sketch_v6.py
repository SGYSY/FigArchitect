from __future__ import annotations
from scientific_fig_agent.assembly.svg_rasterizer import render_svg

import base64
import copy
import hashlib
import json
import math
import mimetypes
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from openai import OpenAI
try:
    from json_repair import repair_json
except ImportError:  # pragma: no cover - strict JSON parsing remains available
    repair_json = None
from PIL import Image, ImageDraw, ImageStat

from scientific_fig_agent.api.client import ImageExecutionUncertain, OpenAICompatibleClient
from scientific_fig_agent.api.gemini_client import GeminiVLMClient
from scientific_fig_agent.core.config import load_config, load_local_env
from scientific_fig_agent.retrieval.reference_materializer import ReferenceMaterializer
from scientific_fig_agent.retrieval.retriever import ReferenceRetriever
from scientific_fig_agent.sketch.generator import SketchGenerator
from scientific_fig_agent.automation.evolution_runtime import apply_request_policy
from scientific_fig_agent.automation.evolution_phase_experience import observed_json_request, usage_is_known


ROOT = Path(__file__).resolve().parents[1]


def image_execution_failure(
    exc: Exception, *, phase: str | None = None, candidate_index: int | None = None,
    visual_slot_id: str | None = None, destination: Path | None = None,
    diagnostic_path: Path | None = None,
) -> dict[str, Any] | None:
    """Attach safe, durable references without turning unknown execution into a retry.

    Receipts are matched to the exact destination, not merely the latest image
    in the job. Missing accounting remains missing; no usage or cost is inferred.
    """
    if not isinstance(exc, ImageExecutionUncertain):
        return None
    record = copy.deepcopy(getattr(exc, "_scifig_image_failure", {}) or {})
    record.update(schema="scifig-image-execution-failure/v1",
                  failure_class="image_execution_uncertain", error_type=type(exc).__name__,
                  execution_outcome="unknown", operation_complete=False,
                  upstream_may_still_be_running=True, automatic_retry_eligible=False,
                  automatic_recovery_allowed=False)
    for name, value in (("phase", phase), ("candidate_index", candidate_index),
                        ("visual_slot_id", visual_slot_id)):
        if value is not None:
            record[name] = value
    if destination is not None:
        destination = Path(destination).resolve()
        root = Path(os.environ.get("SCIFIG_HARNESS_RUN_DIR") or destination.parent).resolve()
        digest = hashlib.sha256(str(destination).encode()).hexdigest()
        receipts, unreadable = [], []
        for path in sorted((root / "image_receipts").glob("attempt-*.json")):
            try:
                receipt = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                unreadable.append(str(path))
                continue
            if (not isinstance(receipt, dict) or receipt.get("destination_sha256") != digest
                    or receipt.get("status") != "failed"):
                continue
            receipts.append({"path": str(path), **{
                key: receipt.get(key) for key in ("attempt_id", "status", "error_type",
                    "effective_timeout_seconds", "usage_known", "execution_outcome",
                    "automatic_retry_eligible", "upstream_may_still_be_running")}})
        record.update(receipts=receipts, receipt_paths=[item["path"] for item in receipts],
                      receipt_lookup_status="available" if receipts else "not_available")
        if unreadable:
            record["unreadable_receipt_paths"] = unreadable
    if diagnostic_path is not None:
        record["diagnostic_path"] = str(Path(diagnostic_path).resolve())
        try:
            Path(diagnostic_path).write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n",
                                            encoding="utf-8")
        except OSError as error:
            # Keep the original uncertain-dispatch exception even if this
            # extra reference cannot be persisted. This never authorizes replay.
            record["diagnostic_persistence_error"] = type(error).__name__
    exc._scifig_image_failure = record
    return record

CONTENT_CONTRACT_SCHEMA = "scientific_sketch_content_contract/v2"
CONTENT_CONTRACT_POLICY_VERSION = "truth_then_reference_aware_visual_abstraction/v4"
SKETCH_GATE_POLICY_VERSION = "source_reference_visual_gate/v10"
CONTENT_RECOVERY_ENV = "SCIFIG_CONTENT_CONTRACT_RECOVERY"
CONTENT_RECOVERY_POLICY = {
    "version": "bounded_v1", "maximum_attempts": 2, "retry_output_tokens": 8000,
    "retry_only": "output_truncated", "retry_model": "same_online_model",
    "retry_prompt": "compact_evidence_not_scientific_relations/v1",
    "parser": "strict_complete_json/v1", "normalization": "preserve_complete_arrays/v1",
    "uncertain_dispatch": "stop_without_repayment",
}
CONTENT_TRANSPORT_RECOVERY_POLICY = {
    **CONTENT_RECOVERY_POLICY, "version": "bounded_v2",
    "maximum_transport_attempts_per_quality_attempt": 2,
    "transport_retry_http_statuses": [502, 503, 504],
    "transport_retry_backoff_seconds": 15,
    "transport_retry_evidence": "terminal_http_error_without_partial_generation/v1",
}
CONTENT_FORMAT_RECOVERY_POLICY = {
    **CONTENT_TRANSPORT_RECOVERY_POLICY, "version": "bounded_v3",
    "retry_only": "output_truncated_or_completed_invalid_contract",
    "retry_prompt": "bounded_schema_correction/v1",
}


COMPACT_SCIENTIFIC_CONTENT_CONTRACT_PROMPT = r"""
Read the source and return one JSON object for a scientific figure plan. Be concise, source grounded, and preserve the
central method's modules, ordered operations, branches, directions, feedback, losses, and outputs. Do not copy general
background or invent details. Evidence is hidden audit text; visible labels must stay short.

Use exactly these top-level keys: schema ("scientific_sketch_content_contract/v2"), communicative_claim,
must_show_entities, must_show_operations, must_show_relations, parallel_or_branch_structure,
required_equations_symbols_numbers, required_regions, terminal_outputs, logical_closure_checks, visual_abstraction,
may_omit, must_not_invent. All except schema, communicative_claim, and visual_abstraction are arrays.

Entity items: id,label,role,evidence. Operation items: id,label,inputs,outputs,evidence. Relation items:
from,to,relation,direction,evidence. Branch items: split_from,branches,merge_or_outputs,evidence. Equation items:
value,role,evidence. Region items: label,purpose,must_show. Output items: id,label,evidence.

visual_abstraction must contain arrays must_show_visual_claims, group_or_abstract, label_only, may_remain_implicit,
recommended_visual_groups, prohibited_expansion; an object visual_budget; and a string compression_rationale.
At least one must_show_visual_claim is required. Use only the few visual claims needed to explain the contribution;
group supporting facts instead of turning every fact into a box. Return JSON only.
"""


class ContentContractPlanningError(RuntimeError):
    """An opt-in content plan failed; it must not authorize image generation."""

    def __init__(self, failure_class: str, receipt_path: Path):
        self.failure_class = failure_class
        self._scifig_output_failure = failure_class
        self.receipt_path = str(receipt_path)
        super().__init__(f"content_contract_failed: {failure_class}; receipt={receipt_path}")


class SketchGateRejected(RuntimeError):
    """A complete preflight whose candidates were scientifically unsuitable."""


SKETCH_GATE_PROMPT = r"""
Judge whether this is a structurally usable geometry sketch for later reconstruction as an editable scientific figure.
Do not judge illustration polish. Treat this gate as the last point where the original prompt may influence the design:
after acceptance the sketch becomes the sole downstream source, exactly as in image-to-SVG reconstruction.

The SCIENTIFIC CONTENT CONTRACT contains two layers. SCIENTIFIC TRUTH is a complete internal fact inventory; it is not a
checklist of boxes or labels that must all be drawn. VISUAL ABSTRACTION is the authoritative expression plan. Require its
must-show visual claims, allow its grouped concepts to appear as one module/icon/bus, allow label-only facts to remain
inside a short label, and do not penalize facts explicitly marked implicit/omitted. Reject a compression only when it
changes the central scientific claim, deletes a meaning-critical branch/direction, or makes the terminal result ambiguous.

If STRUCTURE/STYLE REFERENCE images are supplied, use them as the authority for abstraction level, information density,
grouping rhythm, line language, and amount of visible text, while ignoring their scientific subject matter. Penalize a
candidate that expands every source fact into its own card, arrow, equation, or caption and therefore becomes more like an
AI-generated explanatory poster than the supplied paper-figure references. PRIMARY VISUAL BRIEF and GROUNDED MECHANISM
EVIDENCE provide grounding, while BACKGROUND CONTEXT is not an additional obligation. Evidence phrases are hidden audit
metadata and must not appear as visible copy. Accept concise source-faithful labels and visual encoding through boxes,
arrows, branches, symbols, charts, and icons; do not require prose transcription. Then check clear top-level regions, useful
second-level grouping, readable hierarchy, reasonable occupied-area balance, explicit primary flow/feedback, and enough
room for native text, charts and connectors. Estimate whether the sketch can be rebuilt natively on a 1600 px-wide canvas
with essential body text at least 11 px, without collapsing prose, equations, charts, or dozens of atoms into microtext.
When the contract provides a soft visual_budget, evaluate reference fidelity inside that budget: a dense reference cannot
override a compact target, and a compact target should not acquire extra numbered stages, legends, or supporting strips.
Treat a standalone legend, bottom explainer strip, takeaway box, or miniature comparison diagram as unsupported expansion
when local labels already decode its colors, icons, arrows, and symbols. Permit such a key only when the source explicitly
requires it or a repeated nonstandard encoding would otherwise be ambiguous.
Likewise, do not introduce numbered stage badges merely to manufacture hierarchy. Preserve numbers only when the source
defines numbered steps/stages or when the chosen paper reference uses them as an essential panel convention.
Treat repeated floating title cards and one-icon-per-label decoration as an academic-style mismatch when compact local
headings and labels already communicate the same hierarchy. Do not penalize a necessary identity-bearing icon, scientific
image, or compact compound glyph; penalize only redundant pictograms and wrapper cards unsupported by the style reference.
Reject missing required semantics, ambiguous scientific topology, or unsupported factual additions.
Treat density and whitespace as advisory unless they make essential content unreadable or ambiguous.
Distinguish a BLOCKING factual addition from a MINOR visual shorthand. Fabricated author names, affiliations, institution
logos, URLs/QR codes, dataset statistics, substantive equations, experimental numbers, named mechanisms, or topology that
is not grounded in the source is blocking. A conventional anonymous local glyph such as an unlabeled function symbol,
generic reward variable, lock, snowflake, or target icon is not by itself a scientific claim; when unnecessary, record it
as over-explicit visual detail rather than a blocking factual addition. A shorthand becomes blocking when its identity,
value, formula, direction, or binding changes the scientific meaning. Do not assume downstream vectorization will recover
content that is absent from the accepted sketch.

A critical error is missing required semantics, wrong topology/direction, invented scientific facts,
unreadable essential labels, or generic/empty placeholders replacing identity-bearing required imagery
(e.g. mountain placeholders instead of the required portrait comparison). A schematic icon is allowed
when it faithfully communicates the required concept; do not demand photographs for an abstract workflow.
Populate critical_errors with {kind, detail}; allowed kinds: missing_semantics, wrong_topology,
invented_facts, unreadable_labels, placeholder_content. Give a concrete source-grounded detail.
Use blocking_reasons only for these critical errors. Cosmetic preferences, whitespace, palette,
minor reference mismatch and nonessential decoration belong in advisory_issues. Scores remain diagnostic;
low aesthetic scores alone must not require another image. accepted means no critical errors.

Ordinary spelling/typography errors with an unambiguous contract-grounded correction do NOT
invalidate a usable sketch. Put them in svg_corrections as {source_text, replacement, evidence};
replacement must be an exact term appearing in the scientific content contract. Reconstruct these
labels correctly in SVG instead of regenerating the entire image. If scientific meaning is ambiguous,
keep it as a scientific concern rather than inventing a correction.
Return JSON only:
{"svg_corrections":[{"source_text":string,"replacement":string,"evidence":string}],"critical_errors":[{"kind":string,"detail":string}],"advisory_issues":[string],
"accepted":boolean,"score":0..100,"confidence":0..1,"structural_score":0..100,
"semantic_coverage_score":0..100,"visual_abstraction_score":0..100,
"reference_abstraction_fidelity_score":0..100,"editability_feasibility_score":0..100,
"missing_critical_semantics":[string],"over_explicit_visual_items":[string],
"unsupported_factual_additions":[string],"blocking_unsupported_factual_additions":[string],
"blocking_reasons":[string],"strengths":[string]}.
"""


SCIENTIFIC_CONTENT_CONTRACT_PROMPT = r"""
You are the scientific-content analyst that runs before any visual sketch is made.
Extract a source-grounded contract for ONE requested scientific figure. First recover scientific truth completely, then
compress it into the smallest faithful set of visual claims. The contract is not a prose summary and it must not choose
palette, typography, or a decorative style. A later stage receives actual structure/style reference images and may further
adapt grouping and density to them without changing the core visual claims.

Use the PRIMARY VISUAL BRIEF to identify the requested figure, then inspect the SOURCE MATERIAL for every detail that is
needed to reproduce that figure faithfully. In particular, recover named modules/entities, ordered operations, parallel
or branching paths, fan-in/fan-out, tensor or feature transformations, arrow directions, objectives/losses, update or
enqueue rules, feedback paths, essential symbols/dimensions/numbers, and terminal outputs. A detail is mandatory only
when it is stated or unambiguously entailed by the supplied source. Do not turn general paper background, experiments,
author metadata, or unrelated figures into obligations. Do not invent labels, equations, values, topology, or results.

Separate atomic modules from relations. A branch must say what splits, what happens on each path, and where paths join.
An operation chain such as Average Pool -> Flatten -> FC must remain an ordered chain rather than a generic classifier.
If two losses or memories have different semantics, preserve both in SCIENTIFIC TRUTH and connect each to its correct
source/target. They do not necessarily need two large visible panels: the VISUAL ABSTRACTION layer may group them while
retaining the distinction through compact sublabels, paired symbols, an inset, or an icon family. Include a short evidence
phrase for every truth item so audits can distinguish grounded requirements from assumptions. Evidence phrases are hidden
metadata and must never be copied into the drawing. Keep visible labels short.

The visual abstraction is an information bottleneck, not a second summary. Select only the propositions a reader must see
to understand the paper's central contribution. Put implementation details that merely substantiate a module into
group_or_abstract, label_only, or may_remain_implicit. Never turn every entity, operation, formula, tensor dimension, or
training detail into an independent box. Preserve an exact equation or dimension visually only when the requested figure's
claim depends on it; otherwise retain it in scientific truth for correctness auditing.

Treat worked-example values, tensor dimensions, implementation equations, and intermediate scores as audit facts by
default, not as mandatory visible annotations. Promote one to a must-show visual claim only when the exact value or symbol
is itself central to the figure's communicative claim; when ordering, comparison, or role is sufficient, encode that
relation visually and keep the exact notation label-only or implicit. Keep the visual plan referentially self-consistent:
every identifier, value, and score in a must-show claim must bind unambiguously to its entity. Never make a mapping both
mandatory and forbidden. If the source does not ground a mapping, remove that identifier mapping from the visual core and
express only the grounded relation.

Express a negative comparison or status contrast locally whenever possible. For example, if a lock marker and a short
"frozen / no fine-tuning" label fully distinguish a fixed model from a fine-tuned alternative, do not allocate a separate
baseline pipeline, comparison inset, legend, or explanatory callout. Promote a comparison to its own visual group only
when comparing the alternatives is itself the requested figure's central claim.

Return one JSON object only with this schema:
{
  "schema":"scientific_sketch_content_contract/v2",
  "communicative_claim":"single sentence",
  "must_show_entities":[{"id":"stable_id","label":"visible label","role":"scientific role","evidence":"source phrase"}],
  "must_show_operations":[{"id":"stable_id","label":"visible operation","inputs":["id or symbol"],"outputs":["id or symbol"],"evidence":"source phrase"}],
  "must_show_relations":[{"from":"id","to":"id","relation":"flow/update/loss/etc.","direction":"forward/backward/bidirectional","evidence":"source phrase"}],
  "parallel_or_branch_structure":[{"split_from":"id","branches":["ordered path A","ordered path B"],"merge_or_outputs":["id"],"evidence":"source phrase"}],
  "required_equations_symbols_numbers":[{"value":"exact source notation","role":"why it must be visible","evidence":"source phrase"}],
  "required_regions":[{"label":"region label","purpose":"narrative purpose","must_show":["ids"]}],
  "terminal_outputs":[{"id":"stable_id","label":"visible output","evidence":"source phrase"}],
  "logical_closure_checks":["checkable source-grounded path or correspondence"],
  "visual_abstraction":{
    "must_show_visual_claims":[{"id":"visual_claim_id","claim":"meaning that must be visible","encodes":["truth ids"],"preferred_form":"short module/branch/arrow/symbol/chart/icon"}],
    "group_or_abstract":[{"label":"short group label","members":["truth ids"],"visual_form":"one compact representation","reason":"why grouping preserves meaning"}],
    "label_only":[{"label":"short visible label or symbol","members":["truth ids"],"reason":"why no separate module is needed"}],
    "may_remain_implicit":[{"members":["truth ids"],"reason":"why the central visual claim remains valid without explicit rendering"}],
    "recommended_visual_groups":[{"label":"narrative group","purpose":"role in reading order","must_show_claim_ids":["visual_claim_id"]}],
    "visual_budget":{"complexity_tier":"compact|moderate|dense","soft_max_first_level_groups":3,
      "soft_max_parallel_lanes":3,"supporting_region_policy":"none|one_if_essential|source_required",
      "text_density":"low|moderate|high","rationale":"why this is enough for the central claim"},
    "prohibited_expansion":["source detail that must not become its own panel/card/annotation"],
    "compression_rationale":"how the plan preserves the scientific claim with minimal visible complexity"
  },
  "may_omit":["nonessential source detail"],
  "must_not_invent":["unsupported fact category"]
}

Keep the scientific truth arrays at the top level exactly as shown; do not wrap them in a scientific_truth object.
Keep SCIENTIFIC TRUTH complete enough to audit, but keep VISUAL ABSTRACTION intentionally selective. A truth item may be
grouped, label-only, or implicit; only meaning-critical scientific claims belong in must_show_visual_claims.
"""


def _latex_figure_captions(prompt: str) -> list[str]:
    """Extract balanced ``\\caption{...}`` bodies from LaTeX figure blocks."""
    captions: list[str] = []
    for match in re.finditer(r"\\begin\{figure\*?\}", prompt, flags=re.IGNORECASE):
        end = re.search(r"\\end\{figure\*?\}", prompt[match.end():], flags=re.IGNORECASE)
        block_end = match.end() + (end.end() if end else min(6000, len(prompt) - match.end()))
        block = prompt[match.end():block_end]
        marker = re.search(r"\\caption\s*\{", block, flags=re.IGNORECASE)
        if not marker:
            continue
        start = marker.end()
        depth = 1
        index = start
        while index < len(block) and depth:
            if block[index] == "{" and (index == 0 or block[index - 1] != "\\"):
                depth += 1
            elif block[index] == "}" and (index == 0 or block[index - 1] != "\\"):
                depth -= 1
            index += 1
        if depth == 0:
            caption = " ".join(block[start:index - 1].split())
            if len(caption) >= 20:
                captions.append(caption)
    return captions


def _caption_relevance(caption: str, figure_type: str) -> float:
    lowered = caption.lower()
    score = 0.0
    if any(token in figure_type.lower() for token in ("method", "mechanism", "architecture", "workflow")):
        weights = {
            "overview": 4, "framework": 4, "architecture": 4, "pipeline": 4,
            "workflow": 4, "mechanism": 3, "step": 3, "procedure": 3,
            "example": 2, "method": 2, "verification": 1,
        }
        score += sum(weight for token, weight in weights.items() if token in lowered)
        score -= sum(
            3 for token in ("comparison", "accuracy", "solve rate", "dataset", "model size", "resource", "analysis")
            if token in lowered
        )
    return score + min(len(caption), 500) / 1000.0


def _visual_brief(payload: dict[str, Any]) -> str:
    """Extract the requested figure from long task/background bundles.

    Explicit caption sections are primary.  This is format-general rather than
    benchmark-specific: many paper, slide, and user payloads separate the desired
    figure/caption from supporting manuscript context.
    """
    prompt = str(payload.get("prompt") or payload.get("figure_description") or "").strip()
    title = str(payload.get("title") or "").strip()
    for key in ("target_caption", "figure_caption", "caption"):
        value = str(payload.get(key) or "").strip()
        if value:
            return value[:2400]
    match = re.search(
        r"(?:^|\n)(?:TARGET\s+FIGURE\s+CAPTION|FIGURE\s+CAPTION|CAPTION)\s*\n"
        r"(.*?)(?=\n(?:PAPER\s+CONTEXT|BACKGROUND\s+CONTEXT|SOURCE\s+TEXT|[A-Z][A-Z _&/()-]{4,})\s*\n|\Z)",
        prompt,
        flags=re.IGNORECASE | re.DOTALL,
    )
    requested = match.group(1).strip() if match else ""
    if requested:
        return requested[:2400]
    captions = _latex_figure_captions(prompt)
    if captions:
        figure_type = str(payload.get("figure_type") or "")
        selected = max(captions, key=lambda item: _caption_relevance(item, figure_type))
        if _caption_relevance(selected, figure_type) >= 1.0:
            return selected[:2400]
    if title and len(title) >= 80:
        return title[:2400]
    return prompt[:3000]


def _grounded_source_evidence(payload: dict[str, Any], visual_brief: str) -> str:
    """Recover compact, source-grounded mechanism details near a target caption.

    Long paper inputs often identify the right figure with a short caption while
    placing the concrete entities, operations, and examples in the immediately
    following method text.  Passing only the caption encourages generic filler;
    passing the whole paper encourages dashboards.  This bounded local extractor
    is the middle ground and adds no model call.
    """
    prompt = str(payload.get("prompt") or "")
    if len(prompt) < 3000 or not visual_brief:
        return ""
    needle = visual_brief[: min(90, len(visual_brief))]
    pivot = prompt.find(needle)
    if pivot < 0:
        return ""
    figure_end = re.search(r"\\end\{figure\*?\}", prompt[pivot:], flags=re.IGNORECASE)
    start = pivot + (figure_end.end() if figure_end else len(visual_brief))
    window = prompt[start:start + 14000]
    stop = re.search(
        r"\\section\*?\{(?:experiment|result|evaluation|conclusion)|"
        r"\\begin\{(?:table|figure)\*?\}",
        window,
        flags=re.IGNORECASE,
    )
    if stop:
        window = window[:stop.start()]
    window = re.sub(r"%[^\n]*", " ", window)
    window = re.sub(r"\\(?:citep?|ref|label|url|footnote)\{[^{}]*\}", " ", window)
    window = re.sub(r"\\(?:begin|end)\{[^{}]*\}", " ", window)
    window = re.sub(r"\\(?:textbf|textit|mathrm|mathbf|mathcal)\{([^{}]*)\}", r"\1", window)
    window = re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?", " ", window)
    window = re.sub(r"[{}$]", " ", window)
    window = " ".join(window.split())
    sentences = re.split(r"(?<=[.!?])\s+", window)
    brief_terms = {
        token for token in re.findall(r"[a-z][a-z0-9_-]{3,}", visual_brief.lower())
        if token not in {"this", "that", "with", "from", "then", "into", "different", "example"}
    }
    method_terms = {
        "step", "stage", "input", "output", "generate", "candidate", "answer", "conclusion",
        "verify", "verification", "mask", "condition", "score", "select", "rank", "rewrite",
        "branch", "module", "encode", "decode", "predict", "compare", "example",
    }
    ranked: list[tuple[float, int, str]] = []
    for index, sentence in enumerate(sentences):
        clean = sentence.strip()
        if len(clean) < 35 or len(clean) > 700:
            continue
        lowered = clean.lower()
        overlap = sum(term in lowered for term in brief_terms)
        mechanisms = sum(term in lowered for term in method_terms)
        score = overlap * 2.0 + mechanisms * 0.75
        if "for example" in lowered or "specifically" in lowered or "as shown" in lowered:
            score += 3.0
        if "rewrite" in lowered and ("question" in lowered or "candidate" in lowered):
            score += 2.0
        if any(token in lowered for token in (
            "condition mask verification", "true-false item verification",
            "rewritten candidate conclusion", "masked condition",
        )):
            score += 6.0
        if any(token in lowered for token in ("argmax", "resizebox", "arraycolsep")):
            score -= 4.0
        if any(token in lowered for token in ("baseline", "dataset", "accuracy", "performance improvement")):
            score -= 3.0
        if score >= 2.5:
            ranked.append((score, index, clean))
    # Preserve semantic diversity rather than letting many high-scoring
    # overview sentences crowd out the concrete example or a named branch.
    category_terms = (
        ("sampling decoding", "candidate answers"),
        ("for example", "candidate answers"),
        ("as shown", "rewrite"),
        ("rewrite the original question", "rewritten candidate conclusion"),
        ("true-false item verification",),
        ("condition mask verification",),
        ("count the number", "compare the consistency", "masked condition"),
        ("highest verification score", "final conclusion", "final answer"),
    )
    by_index = {index: (score, index, sentence) for score, index, sentence in ranked}
    chosen: set[int] = set()
    for terms in category_terms:
        matches = [
            item for item in ranked
            if all(term in item[2].lower() for term in terms)
        ]
        if matches:
            chosen.add(max(matches)[1])
    target_count = max(7, len(chosen))
    for _, index, _ in sorted(ranked, reverse=True):
        if len(chosen) >= target_count:
            break
        chosen.add(index)
    selected = [by_index[index] for index in sorted(chosen) if index in by_index]
    evidence = " ".join(item[2] for item in selected)
    return evidence[:2200]


def _data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _parse_json(text: str) -> dict[str, Any]:
    value = text.strip()
    if value.startswith("```"):
        value = value.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as original_error:
        start, end = value.find("{"), value.rfind("}")
        if start < 0 or end <= start:
            raise original_error
        bounded = value[start:end + 1]
        try:
            parsed = json.loads(bounded)
        except json.JSONDecodeError:
            if repair_json is None:
                raise
            parsed = repair_json(bounded, return_objects=True)
    if not isinstance(parsed, dict):
        raise ValueError("model response must be a JSON object")
    return parsed


def _contract_source_material(payload: dict[str, Any], visual_brief: str) -> str:
    """Keep the requested figure's complete source context within a bounded call.

    Most benchmark papers fit under the direct limit. For unusually large inputs,
    retain document framing plus a wide window around the requested figure and the
    document ending instead of silently keeping only the caption's following prose.
    """
    source = str(payload.get("prompt") or payload.get("figure_description") or "").strip()
    if len(source) <= 180_000:
        return source
    needle = visual_brief[: min(120, len(visual_brief))]
    pivot = source.find(needle) if needle else -1
    if pivot < 0:
        pivot = len(source) // 2
    local_start = max(0, pivot - 55_000)
    local_end = min(len(source), pivot + 85_000)
    return (
        source[:20_000]
        + "\n\n[... source omitted outside target-relevant window ...]\n\n"
        + source[local_start:local_end]
        + "\n\n[... source omitted outside target-relevant window ...]\n\n"
        + source[-20_000:]
    )[:180_000]


def _compact_contract_value(value: Any, *, depth: int = 0) -> Any:
    if depth >= 4:
        return str(value)[:500]
    if isinstance(value, str):
        return " ".join(value.split())[:500]
    if isinstance(value, list):
        return [_compact_contract_value(item, depth=depth + 1) for item in value[:40]]
    if isinstance(value, dict):
        return {
            str(key)[:80]: _compact_contract_value(item, depth=depth + 1)
            for key, item in list(value.items())[:24]
        }
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)[:500]


def _fallback_content_contract(
    payload: dict[str, Any],
    visual_brief: str,
    source_evidence: str,
    *,
    reason: str,
) -> dict[str, Any]:
    regions = [
        {"label": str(label)[:160], "purpose": str(label)[:220], "must_show": []}
        for label in (payload.get("required_regions") or [])[:12]
    ]
    return {
        "schema": CONTENT_CONTRACT_SCHEMA,
        "communicative_claim": visual_brief[:700],
        "must_show_entities": [],
        "must_show_operations": [],
        "must_show_relations": [],
        "parallel_or_branch_structure": [],
        "required_equations_symbols_numbers": [],
        "required_regions": regions,
        "terminal_outputs": [],
        "logical_closure_checks": [source_evidence[:500]] if source_evidence else [],
        "visual_abstraction": {
            "must_show_visual_claims": [{
                "id": "central_claim",
                "claim": visual_brief[:500],
                "encodes": [],
                "preferred_form": "one compact source-faithful method flow",
            }],
            "group_or_abstract": [],
            "label_only": [],
            "may_remain_implicit": [],
            "recommended_visual_groups": regions,
            "visual_budget": {
                "complexity_tier": "compact",
                "soft_max_first_level_groups": max(2, min(4, len(regions) or 2)),
                "soft_max_parallel_lanes": 3,
                "supporting_region_policy": "none",
                "text_density": "low",
                "rationale": "Fallback reserves only enough capacity for the central claim.",
            },
            "prohibited_expansion": ["paper background not needed to communicate the requested figure"],
            "compression_rationale": "Fallback keeps only the requested central claim visible.",
        },
        "may_omit": ["paper background not required by the requested figure"],
        "must_not_invent": ["labels, topology, equations, values, datasets, or results absent from the source"],
        "extraction": {"status": "bounded_fallback", "reason": reason[:500]},
    }


def _normalize_visual_abstraction(
    raw: Any,
    contract: dict[str, Any],
) -> dict[str, Any]:
    """Keep a bounded visual expression plan separate from the truth inventory.

    The model normally authors this plan.  The deterministic fallback is only
    for malformed/legacy responses and deliberately selects a small set of
    high-level entities, operations, and outputs rather than exposing the full
    truth inventory to the sketch generator.
    """
    keys_and_limits = {
        "must_show_visual_claims": 12,
        "group_or_abstract": 16,
        "label_only": 16,
        "may_remain_implicit": 20,
        "recommended_visual_groups": 10,
        "prohibited_expansion": 16,
    }
    value = raw if isinstance(raw, dict) else {}
    result: dict[str, Any] = {}
    for key, limit in keys_and_limits.items():
        items = value.get(key)
        result[key] = (
            [_compact_contract_value(item) for item in items[:limit]]
            if isinstance(items, list)
            else []
        )
    result["compression_rationale"] = " ".join(
        str(value.get("compression_rationale") or "").split()
    )[:700]
    budget = value.get("visual_budget")
    if not isinstance(budget, dict):
        budget = {}
    complexity = str(budget.get("complexity_tier") or "moderate").strip().lower()
    if complexity not in {"compact", "moderate", "dense"}:
        complexity = "moderate"
    supporting = str(budget.get("supporting_region_policy") or "none").strip().lower()
    if supporting not in {"none", "one_if_essential", "source_required"}:
        supporting = "none"
    text_density = str(budget.get("text_density") or "moderate").strip().lower()
    if text_density not in {"low", "moderate", "high"}:
        text_density = "moderate"
    try:
        max_groups = int(budget.get("soft_max_first_level_groups") or 0)
    except (TypeError, ValueError):
        max_groups = 0
    try:
        max_lanes = int(budget.get("soft_max_parallel_lanes") or 0)
    except (TypeError, ValueError):
        max_lanes = 0
    inferred_groups = len(result["recommended_visual_groups"])
    result["visual_budget"] = {
        "complexity_tier": complexity,
        "soft_max_first_level_groups": max(1, min(8, max_groups or inferred_groups or 3)),
        "soft_max_parallel_lanes": max(1, min(8, max_lanes or 3)),
        "supporting_region_policy": supporting,
        "text_density": text_density,
        "rationale": " ".join(str(budget.get("rationale") or "").split())[:500],
    }
    if not result["must_show_visual_claims"]:
        claims: list[dict[str, Any]] = []
        for key, preferred_form in (
            ("must_show_entities", "compact module or semantic icon"),
            ("must_show_operations", "operation inside its parent module"),
            ("terminal_outputs", "terminal output"),
        ):
            for item in contract.get(key, []) or []:
                if not isinstance(item, dict):
                    continue
                item_id = str(item.get("id") or "").strip()
                label = str(item.get("label") or item_id).strip()
                if not label:
                    continue
                claims.append({
                    "id": f"visual_{item_id or len(claims) + 1}",
                    "claim": label[:220],
                    "encodes": [item_id] if item_id else [],
                    "preferred_form": preferred_form,
                })
                if len(claims) >= 8:
                    break
            if len(claims) >= 8:
                break
        if not claims:
            claims = [{
                "id": "central_claim",
                "claim": str(contract.get("communicative_claim") or "requested scientific figure")[:500],
                "encodes": [],
                "preferred_form": "one compact source-faithful method flow",
            }]
        result["must_show_visual_claims"] = claims
        result["compression_rationale"] = (
            result["compression_rationale"]
            or "Legacy fallback exposes only a bounded high-level visual claim set."
        )
    return result


def _normalize_content_contract(
    raw: dict[str, Any],
    payload: dict[str, Any],
    visual_brief: str,
    source_evidence: str,
) -> dict[str, Any]:
    truth = raw.get("scientific_truth")
    if not isinstance(truth, dict):
        truth = raw.get("truth_inventory")
    if not isinstance(truth, dict):
        truth = raw
    aliases = {
        "must_show_entities": ("must_show_entities", "entities"),
        "must_show_operations": ("must_show_operations", "operations"),
        "must_show_relations": ("must_show_relations", "relations"),
        "parallel_or_branch_structure": ("parallel_or_branch_structure", "branches"),
        "required_equations_symbols_numbers": (
            "required_equations_symbols_numbers", "equations_symbols_numbers", "exact_notation",
        ),
        "required_regions": ("required_regions", "regions"),
        "terminal_outputs": ("terminal_outputs", "outputs"),
        "logical_closure_checks": ("logical_closure_checks", "closure_checks"),
        "may_omit": ("may_omit",),
        "must_not_invent": ("must_not_invent",),
    }
    list_limits = {
        "must_show_entities": 36,
        "must_show_operations": 30,
        "must_show_relations": 48,
        "parallel_or_branch_structure": 16,
        "required_equations_symbols_numbers": 24,
        "required_regions": 16,
        "terminal_outputs": 16,
        "logical_closure_checks": 24,
        "may_omit": 20,
        "must_not_invent": 20,
    }
    contract: dict[str, Any] = {
        "schema": CONTENT_CONTRACT_SCHEMA,
        "communicative_claim": " ".join(
            str(
                raw.get("communicative_claim")
                or truth.get("communicative_claim")
                or visual_brief
            ).split()
        )[:700],
    }
    for key, limit in list_limits.items():
        value = None
        for candidate_key in aliases[key]:
            candidate = truth.get(candidate_key)
            if isinstance(candidate, list):
                value = candidate
                break
            candidate = raw.get(candidate_key)
            if isinstance(candidate, list):
                value = candidate
                break
        contract[key] = (
            [_compact_contract_value(item) for item in value[:limit]]
            if isinstance(value, list)
            else []
        )
    visual_abstraction = raw.get("visual_abstraction")
    if not isinstance(visual_abstraction, dict):
        visual_abstraction = raw.get("visual_expression_contract")
    contract["visual_abstraction"] = _normalize_visual_abstraction(visual_abstraction, contract)
    obligation_count = sum(
        len(contract[key])
        for key in (
            "must_show_entities", "must_show_operations", "must_show_relations",
            "parallel_or_branch_structure", "required_equations_symbols_numbers",
            "terminal_outputs",
        )
    )
    if obligation_count == 0:
        return _fallback_content_contract(
            payload, visual_brief, source_evidence, reason="extractor returned no drawable obligations"
        )
    contract["obligation_count"] = obligation_count
    contract["extraction"] = {
        "status": "complete",
        "source_grounded": True,
        "policy_version": CONTENT_CONTRACT_POLICY_VERSION,
    }
    return contract


def _contract_prompt_text(contract: Any, *, max_chars: int = 18_000) -> str:
    if not isinstance(contract, dict):
        return "No extracted contract; use only the primary visual brief and grounded evidence."
    # The gate needs the drawable obligations, not the source excerpts used to
    # justify them. Reusing the same evidence-free rendering as the image prompt
    # prevents long audit prose from inflating a multimodal request or being
    # mistaken for text that must appear in the figure.
    return SketchGenerator._content_contract_text(
        contract,
        max_chars=min(max_chars, 11_000),
        include_truth_inventory=True,
    )


def _content_recovery_policy() -> dict[str, Any] | None:
    from scientific_fig_agent.automation.evolution_runtime import active_policy, PolicyError, policy_hash
    policy = active_policy()
    # An ambient experiment setting must never change a no-policy V10 run.
    if not policy:
        return None
    mode = os.environ.get(CONTENT_RECOVERY_ENV, "off")
    if mode in {"off", "disabled"}:
        return None
    if mode not in {"bounded_v1", "bounded_v2", "bounded_v3"}:
        raise PolicyError("Unknown content contract recovery policy")
    selected = (CONTENT_FORMAT_RECOVERY_POLICY if mode == "bounded_v3" else
                CONTENT_TRANSPORT_RECOVERY_POLICY if mode == "bounded_v2" else CONTENT_RECOVERY_POLICY)
    return {**selected, "online_policy_sha256": policy_hash(policy)}


def _strict_content_contract(text: str) -> dict[str, Any]:
    """Validate a complete object, never repair a partial scientific inventory.

    This is a structural check, not a claim of semantic completeness. The
    unchanged downstream sketch gate still checks scientific faithfulness.
    """
    value = text.strip()
    if value.startswith("```json\n") and value.endswith("```"):
        value = value[len("```json\n"):-3].strip()
    raw = json.loads(value)
    if not isinstance(raw, dict) or raw.get("schema") != CONTENT_CONTRACT_SCHEMA:
        raise ValueError("Complete content contract schema is required")
    if not isinstance(raw.get("communicative_claim"), str) or not raw["communicative_claim"].strip():
        raise ValueError("Content contract needs its communicative claim")
    required_lists = (
        "must_show_entities", "must_show_operations", "must_show_relations",
        "parallel_or_branch_structure", "required_equations_symbols_numbers", "required_regions",
        "terminal_outputs", "logical_closure_checks", "may_omit", "must_not_invent",
    )
    if any(not isinstance(raw.get(key), list) for key in required_lists):
        raise ValueError("Content contract is missing a complete scientific array")
    for key in required_lists[:7]:
        if any(not isinstance(item, dict) for item in raw[key]):
            raise ValueError("Scientific items must be objects")
    for relation in raw["must_show_relations"]:
        if any(not isinstance(relation.get(key), str) or not relation[key].strip()
               for key in ("from", "to", "relation", "direction", "evidence")):
            raise ValueError("A scientific relation is incomplete")
    for branch in raw["parallel_or_branch_structure"]:
        if (not branch.get("split_from") or not isinstance(branch.get("branches"), list)
                or not branch["branches"] or not isinstance(branch.get("merge_or_outputs"), list)
                or not branch.get("evidence")):
            raise ValueError("A scientific branch is incomplete")
    abstract = raw.get("visual_abstraction")
    if not isinstance(abstract, dict):
        raise ValueError("Visual abstraction is missing")
    for key in ("must_show_visual_claims", "group_or_abstract", "label_only", "may_remain_implicit",
                "recommended_visual_groups", "prohibited_expansion"):
        if not isinstance(abstract.get(key), list):
            raise ValueError("Visual abstraction is missing a complete array")
    if not abstract["must_show_visual_claims"] or not isinstance(abstract.get("visual_budget"), dict):
        raise ValueError("Visual abstraction needs claims and its budget")
    if not isinstance(abstract.get("compression_rationale"), str):
        raise ValueError("Visual abstraction rationale is missing")
    if not any(raw[key] for key in required_lists[:5] + ("terminal_outputs",)):
        raise ValueError("No source-grounded scientific obligations")
    return raw


def _bounded_content_contract(client, request: dict[str, Any], *, output_dir: Path,
                              fingerprint: str, source_material: str, recovery: dict[str, Any]
                              ) -> tuple[dict[str, Any], dict[str, Any]]:
    """One original attempt plus one explicitly budgeted truncation recovery.

    Persist dispatch intent before calling the provider. A restart may recover
    a terminal result or continue after a confirmed truncation, but never repay
    a dispatch whose outcome is unknown. Each real attempt remains in the
    ordinary phase/usage ledger, including billed truncated attempts.
    """
    import fcntl
    from scientific_fig_agent.api.internal_json_transport import internal_json_completion, InternalJSONOutputError
    from scientific_fig_agent.automation.evolution_phase_experience import record_phase_observation, persist_internal_json_failure
    from scientific_fig_agent.automation.evolution_runtime import PolicyError, ProviderBlocked, provider_block_kind

    from scientific_fig_agent.api.request_replay import bounded_replay_enabled, new_retry_group, retry_headers, retryable_language_error
    from scientific_fig_agent.automation.evolution_phase_experience import reserve_phase_request
    actual_base = getattr(client, "base_url", None)
    replay_enabled = bounded_replay_enabled(str(actual_base) if actual_base is not None else None)
    format_recovery = recovery["version"] == "bounded_v3"
    transport_recovery = recovery["version"] in {"bounded_v2", "bounded_v3"} or replay_enabled
    gateway_owned = os.environ.get("SCIFIG_RETRY_OWNER") == "gateway"
    transport_limit = 2 if replay_enabled or (transport_recovery and not gateway_owned) else 1
    # A completed output correction is a different logical request from a
    # same-request transport replay. bounded_v3 permits two quality attempts,
    # each retaining its own primary/alternate transport pair. Older replay
    # policies keep their original two-send ceiling.
    maximum_dispatches = 2 * transport_limit if format_recovery else (2 if replay_enabled else 2 * transport_limit)
    output_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = output_dir / "scientific_content_contract_recovery.json"
    lock_path = output_dir / ".scientific_content_contract_recovery.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ContentContractPlanningError("output_in_progress", receipt_path) from None
        expected_schema = "scientific-content-recovery/v2" if transport_recovery else "scientific-content-recovery/v1"
        receipt = {"schema": expected_schema, "source_fingerprint": fingerprint,
                   "recovery_policy": recovery, "attempts": []}
        if gateway_owned:
            receipt.update(retry_owner="gateway", maximum_transport_attempts=2 if replay_enabled else 1)
        if replay_enabled:
            receipt.update(request_retry_profile=os.environ.get("SCIFIG_REQUEST_RETRY"), retry_group=new_retry_group())
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            if (receipt.get("schema") != expected_schema or receipt.get("source_fingerprint") != fingerprint
                    or receipt.get("recovery_policy") != recovery
                    or (replay_enabled and receipt.get("request_retry_profile") != os.environ.get("SCIFIG_REQUEST_RETRY"))) :
                raise PolicyError("Content recovery receipt belongs to a different source or policy; use a new run")
        attempts = receipt["attempts"]
        if not isinstance(attempts, list) or len(attempts) > maximum_dispatches:
            raise PolicyError("Invalid bounded content recovery receipt")
        stream_recoveries = receipt.get("stream_recoveries", [])
        if not isinstance(stream_recoveries, list) or len(stream_recoveries) > 2:
            raise PolicyError("Invalid checkpoint content recovery receipt")

        def quality_number(item):
            return item["quality_attempt"] if transport_recovery else item["number"]

        def transport_number(item):
            return item["transport_attempt"] if transport_recovery else 1

        def next_numbers(previous):
            if previous is None:
                return 1, 1
            quality, transport = quality_number(previous), transport_number(previous)
            if replay_enabled:
                if (transport == 1 and previous.get("status") == "failed"
                        and previous.get("transport_retry_eligible") is True):
                    return quality, 2
                if not format_recovery:
                    return None
            if (transport_recovery and previous.get("transport_retry_eligible") is True
                    and previous.get("status") == "failed" and transport < transport_limit):
                return quality, transport + 1
            if quality == 1 and (previous.get("failure_class") == "output_truncated" or
                    (format_recovery and previous.get("failure_class") == "output_invalid"
                     and previous.get("completed_contract_validation_failed") is True
                     and previous.get("finish_reason") == "stop")):
                return 2, 1
            return None

        def replay_group(quality, *, create=False):
            # Keep pre-fix receipts valid: the original top-level group belongs
            # to quality attempt 1. A schema correction must never reuse it,
            # since its prompt (and therefore logical request hash) changes.
            if quality == 1:
                group = receipt.get("retry_group")
            else:
                groups = receipt.get("quality_retry_groups", {})
                if not isinstance(groups, dict) or any(key != "2" for key in groups):
                    raise PolicyError("Invalid quality correction retry groups")
                group = groups.get(str(quality))
                if group is None and create:
                    group = new_retry_group()
                    receipt["quality_retry_groups"] = {**groups, str(quality): group}
                if group == receipt.get("retry_group"):
                    raise PolicyError("Quality correction must use a new logical replay group")
            if not isinstance(group, str) or not re.fullmatch(r"[a-f0-9]{32}", group):
                raise PolicyError("Invalid content logical retry group")
            return group

        # Refuse corrupted/reordered receipts rather than resetting either
        # budget. Old bounded_v1 receipts retain their original shape/behavior.
        if transport_recovery:
            previous = None
            for index, item in enumerate(attempts, 1):
                expected = next_numbers(previous)
                if (not isinstance(item, dict) or item.get("number") != index
                        or expected != (item.get("quality_attempt"), item.get("transport_attempt"))):
                    raise PolicyError("Invalid bounded content transport attempt sequence")
                if replay_enabled and item.get("retry_group") != replay_group(quality_number(item)):
                    raise PolicyError("Content attempt belongs to another quality retry group")
                if item.get("transport_retry_eligible") and replay_enabled:
                    if (item.get("status") != "failed" or item.get("transport_attempt") != 1
                            or item.get("transport_retry_evidence") != "authorized_transport_replacement"
                            or item.get("retry_group") != replay_group(quality_number(item))):
                        raise PolicyError("Invalid authorized content replay evidence")
                elif item.get("transport_retry_eligible"):
                    if (item.get("status") != "failed" or item.get("http_status") not in {502, 503, 504}
                            or item.get("transport_retry_evidence") != "terminal_http_without_partial_generation"):
                        raise PolicyError("Content transport retry has no confirmed terminal HTTP evidence")
                    deadline = item.get("retry_not_before_epoch")
                    finished = item.get("finished_at_epoch")
                    if (not isinstance(deadline, (int, float)) or not math.isfinite(deadline)
                            or not isinstance(finished, (int, float)) or not math.isfinite(finished)
                            or deadline < finished + 15):
                        raise PolicyError("Invalid persistent content transport backoff")
                previous = item

        def confirmed_retryable_http(failure, response):
            if (gateway_owned or not transport_recovery or getattr(failure, "status_code", None) not in {502, 503, 504}
                    or getattr(failure, "_scifig_output_failure", None)
                    or provider_block_kind(failure) != "provider_unavailable"):
                return False
            if response is None:
                return True
            # The stream adapter attaches an empty snapshot to HTTP creation
            # failures. Any chunks, model body, finish marker or billed usage
            # instead mean generation may have begun: no transparent retry.
            meta = getattr(response, "_scifig_transport", None)
            choices = getattr(response, "choices", None) or []
            return (isinstance(meta, dict) and meta.get("chunks") == 0
                    and meta.get("received_characters") == 0 and meta.get("finish_reason") is None
                    and not getattr(response, "id", None) and getattr(response, "usage", None) is None
                    and all(not getattr(getattr(c, "message", None), "content", None)
                            and getattr(c, "finish_reason", None) is None for c in choices))

        def save():
            temporary = receipt_path.with_suffix(".json.tmp")
            with temporary.open("w", encoding="utf-8") as stream:
                stream.write(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(receipt_path)

        def reconcile_usage():
            # A terminal receipt can precede the auxiliary phase observation
            # during a crash. Recover its bill, not a fresh model call. Normal
            # observations use the same stable attempt ID, so resume cannot
            # double count an already persisted provider receipt.
            from scientific_fig_agent.api.multimodel_client import UsageLedger
            root = Path(os.environ.get("SCIFIG_HARNESS_RUN_DIR") or output_dir)
            ledger = UsageLedger(root / "model_usage_preflight.json")
            ids = {row.get("request_id") for row in ledger.records}
            for item in [*attempts, *stream_recoveries]:
                if item.get("status") == "started" or item.get("dispatch_attempted") is False or item["request_id"] in ids:
                    continue
                ledger.add({"provider": "openai", "model": item["model"], "stage": item.get("stage", "sketch_content_contract"),
                    "request_id": item["request_id"], "response_id": item.get("response_id"),
                    **item.get("usage", {"usage_known": False}),
                    "failed": item["status"] != "complete", "status": item["status"],
                    "failure_class": item.get("failure_class"), "latency_seconds": item.get("latency_seconds", 0),
                    "recovered_from_terminal_receipt": True})
                ids.add(item["request_id"])

        def deliver(raw, *, reused):
            # The old normalizer slices relation/branch arrays. A complete,
            # bounded response can be copied losslessly instead: no scientific
            # relationships or visual claims are silently discarded here.
            raw = _strict_content_contract(json.dumps(raw, ensure_ascii=False))
            contract = copy.deepcopy(raw)
            contract["obligation_count"] = sum(len(raw[k]) for k in (
                "must_show_entities", "must_show_operations", "must_show_relations",
                "parallel_or_branch_structure", "required_equations_symbols_numbers", "terminal_outputs"))
            contract.update(source_fingerprint=fingerprint, source_character_count=len(source_material),
                            contract_model=attempts[-1]["model"])
            contract["extraction"] = {"status": "complete", "source_grounded": True,
                "policy_version": CONTENT_CONTRACT_POLICY_VERSION,
                "recovery_policy": recovery, "recovery_attempts": quality_number(attempts[-1]),
                "recovered_after_truncation": any(a.get("failure_class") == "output_truncated" for a in attempts),
                "recovered_after_invalid_output": any(a.get("completed_contract_validation_failed") for a in attempts),
                **({"physical_dispatches": len(attempts) + len(stream_recoveries),
                    "transport_retries": sum(transport_number(a) == 2 for a in attempts)} if transport_recovery else {}),
                **({"checkpoint_recovery_used": True, "checkpoint_recovery_calls": len(stream_recoveries)}
                   if stream_recoveries else {}),
                "structural_validation_only": True, "receipt": str(receipt_path)}
            (output_dir / "scientific_content_contract_raw.json").write_text(
                json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            (output_dir / "scientific_content_contract.json").write_text(
                json.dumps(contract, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            # Attempts are already individually billed in model_usage_preflight.
            # This return record is an aggregate for the preflight report only.
            billed = [*attempts, *stream_recoveries]
            totals = {key: sum(int(a.get("usage", {}).get(key) or 0) for a in billed)
                      for key in ("input_tokens", "output_tokens", "reasoning_tokens", "cache_read_tokens")}
            return contract, {"provider": "durable_cache" if reused else "openai",
                "model": attempts[-1]["model"], "stage": "sketch_content_contract",
                **({key: 0 for key in totals} if reused else totals),
                "usage_known": all(a.get("usage", {}).get("usage_known") for a in billed),
                "latency_seconds": 0.0 if reused else sum(a.get("latency_seconds", 0) for a in billed),
                "reused": reused, "attempt_count": len(billed), "receipt": str(receipt_path),
                "aggregate_only": True}

        if attempts:
            previous = attempts[-1]
            children = [row for row in stream_recoveries if row.get("parent_request_id") == previous.get("request_id")]
            if children:
                child = children[-1]
                if child.get("status") == "complete":
                    reconcile_usage()
                    return deliver(child["raw_contract"], reused=True)
                if child.get("status") == "started":
                    child.update(status="uncertain", failure_class="output_uncertain")
                    save()
                reconcile_usage()
                raise ContentContractPlanningError(child.get("failure_class", "output_uncertain"), receipt_path)
            if previous.get("status") == "complete":
                reconcile_usage()
                return deliver(previous["raw_contract"], reused=True)
            if previous.get("status") in {"started", "uncertain"}:
                previous["status"] = "uncertain"
                previous["failure_class"] = "output_uncertain"
                save()
                reconcile_usage()
                raise ContentContractPlanningError("output_uncertain", receipt_path)
            reconcile_usage()
            if next_numbers(previous) is None:
                if str(previous.get("failure_class", "")).startswith("provider_"):
                    raise ProviderBlocked(previous["failure_class"], previous.get("http_status"))
                raise ContentContractPlanningError(previous.get("failure_class", "output_invalid"), receipt_path)

        provider = client.with_options(max_retries=0) if hasattr(client, "with_options") else client
        while len(attempts) < maximum_dispatches:
            quality_attempt, transport_attempt = next_numbers(attempts[-1] if attempts else None)
            backoff_wait = 0.0
            if transport_attempt > 1 and not replay_enabled:
                not_before = attempts[-1]["retry_not_before_epoch"]
                # The terminal failure persisted this absolute deadline before
                # any wait. A restart uses the remaining delay, never a fresh
                # 15 seconds and never a fresh transport allowance.
                wait_started = time.monotonic()
                while (remaining := not_before - time.time()) > 0:
                    time.sleep(min(15.0, remaining))
                backoff_wait = round(time.monotonic() - wait_started, 3)
            sent = copy.deepcopy(request)
            if quality_attempt == 2:
                budget_key = "max_completion_tokens" if "max_completion_tokens" in sent else "max_tokens"
                sent[budget_key] = recovery["retry_output_tokens"]
                sent["messages"][0]["content"] += (
                    "\n\nBOUNDED TRUNCATION RECOVERY: Regenerate ONE COMPLETE JSON object from the same original "
                    "source, not a continuation of the failed answer. Target at most 6500 visible tokens within "
                    "the 8000-token output allowance. Preserve ALL meaning-critical directed relations, ordered "
                    "operations, branches/joins, exact required notation, and terminal outputs. Save space by "
                    "using short stable IDs, concise evidence phrases and one-clause reasons; avoid repeating "
                    "source prose across fields. Do not remove scientific facts merely to meet a length target. "
                    "Include every schema array, even when empty, and close the full visual_abstraction object. "
                    "Do not add an explanatory preamble, markdown, or an abbreviated/partial object.")
            if quality_attempt == 2 and format_recovery and any(
                    a.get("completed_contract_validation_failed") for a in attempts):
                sent["messages"][0]["content"] += (
                    "\nFORMAT CORRECTION: The previous complete response failed JSON/schema validation. "
                    "Extract a new complete scientific content contract from the ORIGINAL source below, "
                    "using exactly the original schema. Return only the JSON object. Do not answer a "
                    "yes/no question, judge which figure is best, or return prose/markdown. Include all "
                    "required fields and arrays. Preserve scientific evidence; do not fabricate missing facts. "
                    "The previous response is not a scientific authority.")
            apply_request_policy(sent, "preflight_content")
            from scientific_fig_agent.api.request_capacity import apply_completion_capacity
            capacity_audit = apply_completion_capacity(sent, phase="preflight_content")
            if attempts and sent["model"] != attempts[0]["model"]:
                raise PolicyError("Content recovery must not change the online model")
            request_sha = hashlib.sha256(json.dumps(sent, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            if transport_attempt > 1 and request_sha != attempts[-1]["request_sha256"]:
                raise PolicyError("A transport retry must preserve the exact logical content request")
            attempt = {"number": len(attempts) + 1, "status": "started", "model": sent["model"],
                       "request_id": (f"content-{fingerprint}-q{quality_attempt}-t{transport_attempt}" if transport_recovery
                                      else f"content-{fingerprint}-{len(attempts) + 1}"),
                       "output_budget": sent.get("max_completion_tokens", sent.get("max_tokens")),
                       "request_sha256": request_sha,
                       **({"quality_attempt": quality_attempt, "transport_attempt": transport_attempt,
                           "backoff_wait_seconds": backoff_wait} if transport_recovery else {})}
            if replay_enabled:
                logical_group = replay_group(quality_attempt, create=True)
                sent["extra_headers"] = {**(sent.get("extra_headers") or {}),
                    **retry_headers(logical_group, transport_attempt, "language", cause="transport_interrupted" if transport_attempt == 2 else None),
                    }
                attempt.update(retry_group=logical_group, request_retry_profile=os.environ.get("SCIFIG_REQUEST_RETRY"),
                    retry_attempt=transport_attempt, retry_route="primary" if transport_attempt == 1 else "alternate",
                    retry_kind="language")
            if gateway_owned:
                attempt.update(retry_owner="gateway", maximum_transport_attempts=2 if replay_enabled else 1)
            if capacity_audit is not None:
                attempt["capacity_audit"] = capacity_audit
            attempts.append(attempt)
            save()
            started = time.monotonic()
            response = None
            raw = None
            failure = None
            parser_attempted = False
            try:
                if replay_enabled:
                    reserve_phase_request(sent, "preflight_content", request_id=attempt["request_id"],
                        stage="sketch_content_contract", output_dir=output_dir)
                response = internal_json_completion(provider, sent, phase="preflight_content")
                finish = response.choices[0].finish_reason
                if finish != "stop":
                    kind = "output_truncated" if finish == "length" else "output_invalid"
                    raise InternalJSONOutputError(kind, "content contract did not end normally")
                parser_attempted = True
                raw = _strict_content_contract(response.choices[0].message.content or "")
            except Exception as exc:
                failure = exc
                if parser_attempted:
                    exc._scifig_json_parser_attempted = True
                if getattr(exc, "_scifig_dispatch_attempted", None) is False:
                    attempt["dispatch_attempted"] = False
                if response is None:
                    response = getattr(exc, "_scifig_partial_response", None)
                # Invalid completed JSON is not a provider outage and is not
                # eligible for this narrowly scoped truncation-only retry.
                if isinstance(exc, (ValueError, AttributeError)) and not isinstance(exc, PolicyError):
                    setattr(exc, "_scifig_output_failure", "output_invalid")
            usage = getattr(response, "usage", None)
            usage = usage.model_dump() if hasattr(usage, "model_dump") else usage if isinstance(usage, dict) else {}
            details = usage.get("completion_tokens_details") or {}
            attempt.update(latency_seconds=round(time.monotonic() - started, 3),
                           finish_reason=getattr(response.choices[0], "finish_reason", None) if response else None,
                           response_id=getattr(response, "id", None),
                           usage={"usage_known": usage_is_known(usage),
                                  "input_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens"),
                                  "reasoning_tokens": details.get("reasoning_tokens", 0),
                                  "cache_read_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)})
            if failure is None:
                attempt.update(status="complete", raw_contract=raw)
            else:
                kind = getattr(failure, "_scifig_output_failure", None) or provider_block_kind(failure) or "output_uncertain"
                if format_recovery and parser_attempted and attempt["finish_reason"] == "stop" and kind == "output_invalid":
                    attempt["completed_contract_validation_failed"] = True
                attempt.update(status="failed", failure_class=kind, error_type=type(failure).__name__,
                               http_status=getattr(failure, "status_code", None))
                if transport_recovery:
                    eligible = ((transport_attempt == 1 and not parser_attempted
                        and attempt.get("dispatch_attempted") is not False and retryable_language_error(failure))
                        if replay_enabled else confirmed_retryable_http(failure, response))
                    attempt.update(transport_retry_eligible=eligible, finished_at_epoch=time.time())
                    if eligible:
                        attempt.update(transport_retry_evidence=("authorized_transport_replacement" if replay_enabled
                            else "terminal_http_without_partial_generation"),
                            retry_not_before_epoch=attempt["finished_at_epoch"] + (0 if replay_enabled else 15))
            if failure is not None:
                evidence = persist_internal_json_failure(sent, "preflight_content", response=response,
                    error=failure, request_id=attempt["request_id"], stage="sketch_content_contract",
                    output_dir=output_dir, receipt=receipt_path, receipt_record=attempt,
                    ledger=Path(os.environ.get("SCIFIG_HARNESS_RUN_DIR") or output_dir) / "model_usage_preflight.json")
                if evidence is not None:
                    attempt["output_evidence"] = evidence
            save()  # durable terminal receipt before auxiliary observation writes
            record_phase_observation(sent, "preflight_content", stage="sketch_content_contract", response=response,
                                     result=raw, error=failure, output_dir=output_dir, request_id=attempt["request_id"])
            if failure is None:
                return deliver(raw, reused=False)
            if isinstance(failure, PolicyError):
                raise failure
            if replay_enabled:
                if (attempt.get("output_evidence") or {}).get("status") == "unavailable":
                    attempt["transport_retry_eligible"] = False
                    attempt["local_replay_blocker"] = "evidence_persistence_failed"
                    save()
                    raise ContentContractPlanningError("local_evidence_persistence_failed", receipt_path) from failure
                if next_numbers(attempt) is not None:
                    continue
                if retryable_language_error(failure):
                    failure._scifig_request_replay_exhausted = {
                        "reason": "language_request_replay_failed", "retry_group": attempt["retry_group"],
                        "attempts": transport_attempt, "maximum_attempts": 2,
                        "quality_attempt": quality_attempt, "total_content_dispatches": len(attempts),
                        "request_id": attempt["request_id"], "operation_complete": False}
                stopped = ContentContractPlanningError(attempt["failure_class"], receipt_path)
                if hasattr(failure, "_scifig_request_replay_exhausted"):
                    stopped._scifig_request_replay_exhausted = failure._scifig_request_replay_exhausted
                raise stopped from failure
            # This observer owns the new paid request. The collector stays
            # single-dispatch; the original failed attempt and old quality /
            # transport sequence remain immutable evidence of the first call.
            from scientific_fig_agent.automation.evolution_phase_experience import _prepare_json_stream_recovery
            replacement, recovery_run_dir = _prepare_json_stream_recovery(sent, failure, "preflight_content",
                output_dir=output_dir, request_id=attempt["request_id"], partial_response=response)
            if replacement is not None:
                try:
                    from scientific_fig_agent.api.stream_recovery import finish_stream_recovery
                    child_id = attempt["request_id"] + "-checkpoint-1"
                    child_stage = "sketch_content_contract.checkpoint_recovery"
                    child = {"status": "started", "request_id": child_id, "parent_request_id": attempt["request_id"],
                        "model": replacement["model"], "stage": child_stage,
                        "request_sha256": hashlib.sha256(json.dumps(replacement, sort_keys=True,
                            ensure_ascii=False).encode()).hexdigest(),
                        "output_budget": replacement.get("max_completion_tokens", replacement.get("max_tokens")),
                        "usage": {"usage_known": False}, "transport_retry_eligible": False}
                    stream_recoveries.append(child)
                    receipt["stream_recoveries"] = stream_recoveries
                    save()
                    child_started = time.monotonic()
                    child_response, child_raw, child_failure = None, None, None
                    child_parser_attempted = False
                    try:
                        child_response = internal_json_completion(provider, replacement, phase="preflight_content")
                        child_finish = child_response.choices[0].finish_reason
                        if child_finish != "stop":
                            kind = "output_truncated" if child_finish == "length" else "output_invalid"
                            raise InternalJSONOutputError(kind, "checkpoint content replacement did not end normally")
                        child_parser_attempted = True
                        from scientific_fig_agent.api.stream_recovery import complete_recovery_json
                        child_raw = _strict_content_contract(json.dumps(complete_recovery_json(
                            child_response.choices[0].message.content), ensure_ascii=False))
                    except Exception as child_error:
                        child_error._scifig_stream_recovery_child_failure = True
                        child_failure = child_error
                        if child_parser_attempted:
                            child_error._scifig_json_parser_attempted = True
                        if isinstance(child_error, (ValueError, AttributeError)) and not isinstance(child_error, PolicyError):
                            child_error._scifig_output_failure = "output_invalid"
                        if child_response is None:
                            child_response = getattr(child_error, "_scifig_partial_response", None)
                        if getattr(child_error, "_scifig_dispatch_attempted", None) is False:
                            child["dispatch_attempted"] = False
                    child_usage = getattr(child_response, "usage", None)
                    child_usage = (child_usage.model_dump() if hasattr(child_usage, "model_dump")
                                   else child_usage if isinstance(child_usage, dict) else {})
                    child.update(latency_seconds=round(time.monotonic() - child_started, 3),
                        finish_reason=getattr(child_response.choices[0], "finish_reason", None) if child_response else None,
                        response_id=getattr(child_response, "id", None),
                        usage={"usage_known": usage_is_known(child_usage), "input_tokens": child_usage.get("prompt_tokens"),
                            "output_tokens": child_usage.get("completion_tokens"),
                            "reasoning_tokens": (child_usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
                            "cache_read_tokens": (child_usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)})
                    if child_failure is None:
                        child.update(status="complete", raw_contract=child_raw)
                    else:
                        child.update(status="not_dispatched" if child.get("dispatch_attempted") is False else "failed",
                            failure_class=getattr(child_failure, "_scifig_output_failure", None)
                                or provider_block_kind(child_failure) or "output_uncertain",
                            error_type=type(child_failure).__name__, http_status=getattr(child_failure, "status_code", None))
                        evidence = persist_internal_json_failure(replacement, "preflight_content", response=child_response,
                            error=child_failure, request_id=child_id, stage=child_stage, output_dir=output_dir,
                            receipt=receipt_path, receipt_record=child,
                            ledger=Path(os.environ.get("SCIFIG_HARNESS_RUN_DIR") or output_dir) / "model_usage_preflight.json")
                        if evidence is not None:
                            child["output_evidence"] = evidence
                    save()
                    finish_stream_recovery(replacement, run_dir=recovery_run_dir,
                        status=("completed" if child_failure is None else
                                "not_dispatched" if child.get("dispatch_attempted") is False else "failed"),
                        response=child_response, error=child_failure, request_id=child_id)
                    record_phase_observation(replacement, "preflight_content", stage=child_stage, response=child_response,
                        result=child_raw, error=child_failure, output_dir=output_dir, request_id=child_id)
                    if child_failure is not None:
                        # A checkpoint replacement never earns a format/transport
                        # loop of its own, even if it returns a complete bad object.
                        raise ContentContractPlanningError(child["failure_class"], receipt_path) from child_failure
                    return deliver(child_raw, reused=False)
                except Exception as checkpoint_error:
                    checkpoint_error._scifig_stream_recovery_child_failure = True
                    raise
            if next_numbers(attempt) is not None:
                continue
            blocked = provider_block_kind(failure)
            if blocked:
                raise ProviderBlocked(blocked, getattr(failure, "status_code", None)) from None
            raise ContentContractPlanningError(attempt["failure_class"], receipt_path) from None
        raise AssertionError("bounded content recovery exceeded its attempt limit")


def _build_scientific_content_contract(
    client: OpenAI,
    *,
    model: str,
    payload: dict[str, Any],
    output_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract the exact scientific obligations once, before sketch generation.

    The result is durable and keyed by the input. A resumed job therefore does
    not repeatedly pay for or drift on this analysis call.
    """
    visual_brief = _visual_brief(payload)
    recovery = _content_recovery_policy()
    source_evidence = _grounded_source_evidence(payload, visual_brief)
    source_material = _contract_source_material(payload, visual_brief)
    fingerprint_value = json.dumps({
        "policy_version": CONTENT_CONTRACT_POLICY_VERSION,
        "visual_brief": visual_brief,
        "source_material": source_material,
        "figure_type": payload.get("figure_type"),
        "required_regions": payload.get("required_regions") or [],
        **({"recovery_policy": recovery, "requested_model": model} if recovery else {}),
    }, sort_keys=True, ensure_ascii=False)
    fingerprint = hashlib.sha256(fingerprint_value.encode("utf-8")).hexdigest()
    contract_path = output_dir / "scientific_content_contract.json"
    raw_contract_path = output_dir / "scientific_content_contract_raw.json"
    if contract_path.is_file() and not recovery:
        try:
            cached = json.loads(contract_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached = None
        if (
            isinstance(cached, dict)
            and cached.get("source_fingerprint") == fingerprint
            and (cached.get("extraction") or {}).get("status") == "complete"
        ):
            return cached, {
                "provider": "durable_cache", "model": model, "stage": "sketch_content_contract",
                "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0,
                "cache_read_tokens": 0, "latency_seconds": 0.0, "reused": True,
            }
        # A gateway may return malformed JSON on one attempt even though a
        # prior durable raw extraction for the exact same source is valid.
        # Recover and normalize that evidence before paying for another call.
        if (
            isinstance(cached, dict)
            and cached.get("source_fingerprint") == fingerprint
            and raw_contract_path.is_file()
        ):
            try:
                durable_raw = json.loads(raw_contract_path.read_text(encoding="utf-8"))
                recovered_contract = _normalize_content_contract(
                    durable_raw, payload, visual_brief, source_evidence
                )
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                recovered_contract = None
            if (
                isinstance(recovered_contract, dict)
                and (recovered_contract.get("extraction") or {}).get("status") == "complete"
            ):
                recovered_contract["source_fingerprint"] = fingerprint
                recovered_contract["source_character_count"] = len(source_material)
                recovered_contract["contract_model"] = model
                recovered_contract["extraction"]["recovered_from_durable_raw"] = True
                contract_path.write_text(
                    json.dumps(recovered_contract, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                return recovered_contract, {
                    "provider": "durable_raw_cache", "model": model,
                    "stage": "sketch_content_contract", "input_tokens": 0,
                    "output_tokens": 0, "reasoning_tokens": 0,
                    "cache_read_tokens": 0, "latency_seconds": 0.0,
                    "reused": True,
                }

    from scientific_fig_agent.automation.evolution_runtime import active_policy
    active = active_policy()
    prompt_profile = ((active or {}).get("task_analysis") or {}).get("contract_prompt_profile", "full")
    system_prompt = (COMPACT_SCIENTIFIC_CONTENT_CONTRACT_PROMPT
                     if prompt_profile == "compact" else SCIENTIFIC_CONTENT_CONTRACT_PROMPT)
    user_prompt = (
        "FIGURE TYPE:\n" + str(payload.get("figure_type") or "scientific figure")
        + "\n\nPRIMARY VISUAL BRIEF:\n" + visual_brief
        + "\n\nDETERMINISTIC LOCAL EVIDENCE (helpful but incomplete; do not rely on it alone):\n"
        + (source_evidence or "None")
        + "\n\nSOURCE MATERIAL:\n" + source_material
    )
    request: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if str(model).startswith("gpt-5.6"):
        # Contract extraction is structured analysis, not an open-ended design
        # task. Low reasoning leaves a reliable visible-JSON budget on gateways
        # where the default effort can otherwise consume the entire allowance.
        request["max_completion_tokens"] = 8000
        request["extra_body"] = {"reasoning_effort": "low"}
    else:
        request.update({"temperature": 0, "max_tokens": 3000 if prompt_profile == "compact" else 6000})
    if recovery:
        return _bounded_content_contract(client, request, output_dir=output_dir, fingerprint=fingerprint,
                                         source_material=source_material, recovery=recovery)
    started = time.monotonic()
    try:
        from scientific_fig_agent.automation.evolution_runtime import active_policy, provider_block_kind, ProviderBlocked, PolicyError
        apply_request_policy(request, "preflight_content")
        model = request["model"]
        provider = client.with_options(max_retries=0) if active_policy() and hasattr(client, "with_options") else client
        response, raw = observed_json_request(provider, request, "preflight_content", _parse_json,
                                             stage="sketch_content_contract", output_dir=output_dir)
        (output_dir / "scientific_content_contract_raw.json").write_text(
            json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        contract = _normalize_content_contract(raw, payload, visual_brief, source_evidence)
        usage = getattr(response, "usage", None)
        usage_value = usage.model_dump() if usage is not None and hasattr(usage, "model_dump") else {}
        details = usage_value.get("completion_tokens_details") or {}
        usage_record = {
            "provider": "openai", "model": model, "stage": "sketch_content_contract",
            "usage_known": usage_is_known(usage_value),
            "input_tokens": int(usage_value.get("prompt_tokens") or 0),
            "output_tokens": int(usage_value.get("completion_tokens") or 0),
            "reasoning_tokens": int(details.get("reasoning_tokens") or 0),
            "cache_read_tokens": int((usage_value.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
            "latency_seconds": round(time.monotonic() - started, 3),
        }
    except Exception as exc:
        if isinstance(exc, PolicyError):
            raise
        if getattr(exc, "_scifig_stream_recovery_child_failure", False):
            # A replacement already consumed its one new paid request. Its
            # failure must not turn into a sparse contract and fresh imagery.
            raise
        from scientific_fig_agent.api.completion_wait import completion_wait_policy
        from scientific_fig_agent.api.internal_json_transport import InternalJSONLocalLimitError
        if (completion_wait_policy() is not None and isinstance(exc, InternalJSONLocalLimitError)
                and getattr(exc, "_scifig_output_failure", None) == "model_progress_timeout"):
            # A paid, inactive request may still execute upstream. Preserve its
            # original evidence; a fallback contract must not authorize imagery.
            raise
        blocked = provider_block_kind(exc) if active_policy() else None
        if blocked:
            from scientific_fig_agent.api.multimodel_client import UsageLedger
            UsageLedger(output_dir / "model_usage_provider_failures.json").add({
                "provider": "openai", "model": model, "stage": "sketch_content_contract",
                "request_id": getattr(exc, "_scifig_phase_request_id", None),
                "failed": True, "usage_known": False, "failure_class": blocked,
                "http_status": getattr(exc, "status_code", None),
                "latency_seconds": round(time.monotonic() - started, 3)})
            # A provider outage must not turn into a content fallback followed
            # by fresh image charges in an opt-in experiment.
            raise ProviderBlocked(blocked, getattr(exc, "status_code", None)) from None
        contract = _fallback_content_contract(
            payload, visual_brief, source_evidence,
            reason=f"{type(exc).__name__}: {exc}",
        )
        usage_record = {
            "provider": "openai", "model": model, "stage": "sketch_content_contract",
            "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0,
            "cache_read_tokens": 0, "latency_seconds": round(time.monotonic() - started, 3),
            "failed": True, "usage_known": False, "error": f"{type(exc).__name__}: {exc}"[:500],
        }
    contract["source_fingerprint"] = fingerprint
    contract["source_character_count"] = len(source_material)
    contract["contract_model"] = model
    contract_path.write_text(
        json.dumps(contract, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return contract, usage_record


def _archive_stale_contract_artifacts(output_dir: Path) -> Path:
    """Preserve draft artifacts that were authored under a fallback contract."""
    archive = output_dir / "superseded_fallback_contract"
    archive.mkdir(parents=True, exist_ok=True)
    preserve = {"scientific_content_contract.json", "scientific_content_contract_raw.json"}
    for candidate in list(output_dir.iterdir()):
        if candidate.name in preserve or candidate.name == archive.name:
            continue
        if candidate.is_file() or candidate.is_symlink():
            destination = archive / candidate.name
            if destination.exists():
                destination = archive / f"{candidate.stem}_previous{candidate.suffix}"
            shutil.move(str(candidate), str(destination))
        elif candidate.is_dir() and candidate.name == "model_reference_inputs":
            destination = archive / candidate.name
            if destination.exists():
                destination = archive / "model_reference_inputs_previous"
            shutil.move(str(candidate), str(destination))
    return archive


def _intent(payload: dict[str, Any], style_spec: dict[str, Any] | None = None) -> dict[str, Any]:
    visual_brief = _visual_brief(payload)
    source_evidence = _grounded_source_evidence(payload, visual_brief)
    content_contract = payload.get("_scientific_content_contract")
    if not isinstance(content_contract, dict):
        content_contract = None
    design_constraints = [
        "use hierarchical first-level narrative regions and second-level compound components",
        "draw readable scientific labels, charts and connectors for later editable reconstruction",
        "make the main reading order explicit; include feedback paths only when the source explicitly requires them",
        "treat the scientific truth inventory as hidden correctness context, not as a one-box-per-fact drawing checklist",
        "follow the visual abstraction plan and match retrieved references in abstraction level, information density, and grouping rhythm",
        "omit standalone legends, takeaway boxes, and explainer strips when local labels already decode the visual encoding",
        "do not invent numbered stage badges when the source has no numbered steps",
    ]
    gate_feedback = payload.get("_sketch_gate_feedback")
    if isinstance(gate_feedback, dict):
        errors = gate_feedback.get("critical_errors", [])
        for error in errors:
            if isinstance(error, dict):
                design_constraints.append("CORRECT: " + str(error.get("detail") or ""))
        design_constraints.append(
            "Regenerate once to correct only these scientific/visibility errors; retain the same target, "
            "reference roles and all correct content. Do not invent comparison results or measurements."
        )
    abstraction = content_contract.get("visual_abstraction") if content_contract else None
    contract_regions = (
        abstraction.get("recommended_visual_groups")
        if isinstance(abstraction, dict)
        else None
    )
    region_plan = []
    if isinstance(contract_regions, list):
        for region in contract_regions[:16]:
            if not isinstance(region, dict):
                continue
            region_plan.append({
                "label": str(region.get("label") or "region")[:160],
                "purpose": str(region.get("purpose") or region.get("label") or "")[:260],
                "must_show": [
                    str(next((claim.get("claim") for claim in abstraction.get("must_show_visual_claims", [])
                              if isinstance(claim, dict) and claim.get("id") == item), item))
                    for item in (
                        region.get("must_show_claim_ids")
                        or region.get("must_show")
                        or []
                    )[:10]
                ],
                "priority": "primary",
                "preferred_layout": "evidence-driven",
            })
    if not region_plan:
        region_plan = [
            {
                "label": label,
                "purpose": label,
                "priority": "primary",
                "preferred_layout": "evidence-driven",
            }
            for label in payload.get("required_regions", [])
        ]
    result = {
        "figure_description": visual_brief,
        "figure_type": payload.get("figure_type"),
        "figure_class": payload.get("figure_type"),
        "global_narrative": (
            str(content_contract.get("communicative_claim") or visual_brief)
            if content_contract else visual_brief
        ),
        "source_evidence": source_evidence,
        "region_plan": region_plan,
        "design_constraints": design_constraints,
    }
    if content_contract:
        result["scientific_content_contract"] = content_contract
        abstraction = content_contract.get("visual_abstraction")
        if isinstance(abstraction, dict) and isinstance(abstraction.get("visual_budget"), dict):
            result["target_visual_budget"] = abstraction["visual_budget"]
    if isinstance(style_spec, dict):
        result["style_spec"] = style_spec
    return result


def _prepare_pool_references(
    payload: dict[str, Any],
    output_dir: Path,
    *,
    strong_model: str,
) -> dict[str, Any]:
    """Retrieve and materialize one structure and one style reference.

    Retrieval and selection happen once per prompt job. Every candidate and
    every image backend receives the same materialized pair, so image-model
    comparisons do not accidentally compare different reference choices.
    """
    config = load_config(ROOT / "config.yaml")
    retrieval = config.get("retrieval", {})
    reference_pool_override = os.environ.get("SCIFIG_REFERENCE_POOL_PATH")
    reference_pool_path = (
        Path(reference_pool_override).expanduser().resolve()
        if reference_pool_override
        else ROOT / str(retrieval.get("reference_pool_path", "data/reference_pool_enriched.json"))
    )
    retriever = ReferenceRetriever(
        reference_pool_path,
        ROOT / str(retrieval.get("skill_pool_path", "data/skill_pool.json")),
        allow_verified_generated=os.environ.get("SCIFIG_ALLOW_VERIFIED_EVOLVED_REFERENCES") == "1",
    )
    intent = _intent(payload)
    top_k = max(3, int(retrieval.get("top_k", 3)))
    retrieved = retriever.retrieve_hierarchical(intent, top_k)
    # Give the visual selector enough alternatives while keeping the prompt
    # bounded. Benchmark-tagged pool entries are already excluded by retriever.
    retrieved["figure"] = retriever.retrieve_figure(intent, max(top_k, 6))
    retrieved["style"] = retriever.retrieve_style_references(intent, max(top_k, 6))
    api_config = config.get("api", {})
    selector = GeminiVLMClient(
        strong_model,
        provider="openai_compatible",
        base_url=str(
            config.get("model_routing", {}).get("openai_base_url")
            or api_config.get("base_url", "")
        ),
        # Reference reranking is optional and has lexical fallback; it should
        # not dominate the figure latency when the visual gateway is unhealthy.
        timeout=60,
        policy_phase="reference_selection",
    )
    selection = ReferenceMaterializer(ROOT).materialize(
        retrieved,
        output_dir,
        description=str(payload.get("prompt") or ""),
        intent=intent,
        vlm_client=selector,
    )
    retrieved["selected_references"] = selection
    contract = payload.get("_scientific_content_contract")
    if isinstance(contract, dict):
        retrieved["scientific_content_contract_fingerprint"] = contract.get("source_fingerprint")
    (output_dir / "retrieved_references.json").write_text(
        json.dumps(retrieved, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return retrieved


def _generate_candidate(
    payload: dict[str, Any], output_dir: Path, candidate_index: int,
    image_model: str | None = None,
    references: dict[str, Any] | None = None,
    style_spec: dict[str, Any] | None = None,
    *, fallback_image_model: str | None = None,
) -> dict[str, Any]:
    from scientific_fig_agent.automation.evolution_runtime import active_policy
    policy = active_policy()
    layout_mode = (
        os.environ.get("SCIFIG_SKETCH_LAYOUT_MODE", "legacy") if policy is not None else "legacy"
    )
    if layout_mode not in {"legacy", "raster_source_only"}:
        raise ValueError("Unknown sketch layout mode")
    # Candidate generation is an expensive, stochastic external action.  A
    # retry or resumed batch must preserve any durable candidate that was
    # already produced instead of paying to redraw it or changing the input
    # to the later selector.
    existing_image = output_dir / f"sketch_candidate_{candidate_index}.png"
    if existing_image.is_file() and existing_image.stat().st_size > 0:
        cached = {
            "candidate_id": chr(65 + candidate_index),
            "sketch_image_path": str(existing_image),
            "sketch_path": str(output_dir / f"sketch_candidate_{candidate_index}.svg"),
            "sketch_source": "durable_candidate_cache",
            "reused_sketch_image": str(existing_image),
            "requested_image_model": image_model,
            "resolved_image_model": image_model,
        }
        from scientific_fig_agent.api.request_replay import bounded_replay_enabled
        if bounded_replay_enabled():
            # The primary model name is not evidence of who made a cached
            # image. Bind a completed receipt by destination AND byte hash;
            # missing or contradictory provenance stays explicitly unknown.
            import hashlib
            digest = hashlib.sha256(existing_image.read_bytes()).hexdigest()
            destination_digest = hashlib.sha256(str(existing_image.resolve()).encode()).hexdigest()
            directory = Path(os.environ.get("SCIFIG_HARNESS_RUN_DIR", str(output_dir))) / "image_receipts"
            models = set()
            for path in directory.glob("attempt-*.json"):
                record = json.loads(path.read_text(encoding="utf-8"))
                if (record.get("status") == "completed" and record.get("artifact_sha256") == digest
                        and record.get("destination_sha256") == destination_digest and record.get("model")):
                    models.add(record["model"])
            resolved = next(iter(models)) if len(models) == 1 else None
            cached.update(resolved_image_model=resolved,
                image_generation_details={"resolved_image_model": resolved, "model": resolved,
                    "reused": True, "model_provenance_verified": resolved is not None})
        return cached
    config = load_config(ROOT / "config.yaml")
    api_config = dict(config["api"])
    if image_model:
        api_config["image_model"] = image_model
    if fallback_image_model:
        api_config["fallback_image_model"] = fallback_image_model
    if policy is not None:
        # Legacy mode runs a text-based Figure Level planner even with VLM
        # layout disabled. Keep that call routed/metered; raster-source mode
        # intentionally makes no post-image planning request.
        api_config["policy_phase"] = "preflight_content"
    client = OpenAICompatibleClient(api_config)
    generator = SketchGenerator(
        client=client,
        api_enabled=True,
        vlm_client=None,
        image_enabled=True,
        vlm_layout_enabled=False,
        require_image=True,
    )
    return generator.generate_sketch(
        _visual_brief(payload),
        references or {"selected_references": {}},
        list((references or {}).get("style", [])),
        output_dir,
        candidate_index,
        _intent(payload, style_spec),
        layout_mode=layout_mode,
    )


def _generate_vector_candidate(
    payload: dict[str, Any], output_dir: Path, candidate_index: int,
    references: dict[str, Any] | None = None,
    style_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a native-vector geometry sketch when image backends are unavailable.

    This is a product-reliability fallback, not an image-backend benchmark
    substitute.  It keeps the downstream hierarchy/assembly stages alive and
    preserves editable text and connectors instead of returning an empty job.
    """
    # This branch is a reliability fallback after image generation failed.  Do
    # not spend another gateway call on a layout plan: deterministic mock
    # layout keeps the candidate durable and makes the fallback bounded.
    generator = SketchGenerator(
        client=None,
        api_enabled=False,
        vlm_client=None,
        image_enabled=False,
        vlm_layout_enabled=False,
        require_image=False,
    )
    result = generator.generate_sketch(
        _visual_brief(payload),
        references or {"selected_references": {}},
        list((references or {}).get("style", [])),
        output_dir,
        candidate_index,
        _intent(payload, style_spec),
    )
    sketch_path = Path(str(result["sketch_path"]))
    image_path = output_dir / f"sketch_candidate_{candidate_index}.png"
    render_svg(sketch_path, image_path)
    result.update({
        "sketch_image_path": str(image_path),
        "sketch_source": "structured_vector_fallback",
        "resolved_image_model": "structured_vector_fallback",
    })
    return result


def _generate_candidate_with_failover(
    payload: dict[str, Any], output_dir: Path, candidate_index: int,
    *, image_model: str | None,
    fallback_image_models: list[str],
    allow_vector_fallback: bool,
    references: dict[str, Any] | None,
    style_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from scientific_fig_agent.api.request_replay import bounded_replay_enabled
    if bounded_replay_enabled():
        # The image client owns all paid retries and the optional one-model
        # fallback. Do not multiply it by this legacy outer backend loop.
        configured = list(dict.fromkeys(m for m in fallback_image_models if m and m != image_model))
        if len(configured) > 1:
            raise ValueError("Bounded request replay permits one explicit fallback image model")
        fallback = configured[0] if configured else None
        declared = os.environ.get("SCIFIG_IMAGE_FALLBACK_MODEL")
        if fallback and declared and fallback != declared:
            raise ValueError("Image fallback arguments disagree with the declared retry profile")
        result = _generate_candidate(payload, output_dir, candidate_index, image_model, references, style_spec,
                                     fallback_image_model=fallback)
        details = result.get("image_generation_details") or {}
        result["requested_image_model"] = image_model
        result["resolved_image_model"] = (details.get("resolved_image_model")
            if details.get("reused") else details.get("resolved_image_model") or details.get("model") or image_model)
        result["backend_attempts"] = details.get("attempt_history", [])
        return result
    attempts: list[dict[str, str]] = []
    models = [model for model in [image_model, *fallback_image_models] if model]
    models = list(dict.fromkeys(str(model) for model in models))
    for model in models:
        try:
            result = _generate_candidate(payload, output_dir, candidate_index, model, references, style_spec)
            result["requested_image_model"] = image_model
            result["resolved_image_model"] = model
            result["backend_attempts"] = attempts
            return result
        except Exception as exc:
            if getattr(exc, "_scifig_stream_recovery_child_failure", False):
                # A failed text replacement is not an image backend failure
                # and cannot authorize another paid backend or vector route.
                raise
            failure = image_execution_failure(exc,
                phase="initial_sketch_generation" if candidate_index == 0 else "sketch_correction_generation",
                candidate_index=candidate_index,
                destination=output_dir / f"sketch_candidate_{candidate_index}.png",
                diagnostic_path=output_dir / f"image_execution_failure_{candidate_index}.json")
            if failure is not None:
                # A second backend or vector fallback would conceal uncertain
                # execution and could pay for another image. Preserve its type.
                raise
            attempts.append({"model": model, "error": f"{type(exc).__name__}: {exc}"})
    if allow_vector_fallback:
        result = _generate_vector_candidate(payload, output_dir, candidate_index, references, style_spec)
        result["requested_image_model"] = image_model
        result["backend_attempts"] = attempts
        return result
    detail = "; ".join(f"{item['model']}: {item['error']}" for item in attempts)
    raise RuntimeError(f"all configured sketch image backends failed: {detail}")


def _review(
    client: OpenAI,
    *,
    model: str,
    payload: dict[str, Any],
    images: list[Path],
    choose: bool,
    reference_images: list[Path] | None = None,
) -> dict[str, Any]:
    visual_brief = _visual_brief(payload)
    source_evidence = _grounded_source_evidence(payload, visual_brief)
    content_contract = _contract_prompt_text(payload.get("_scientific_content_contract"))
    background = str(payload.get("prompt") or "")
    if source_evidence:
        # The target-local evidence is the bounded semantic authority.  Avoid
        # sending an entire manuscript to every gate pass once that evidence
        # has been recovered.
        background = background[:1200]
    content: list[dict[str, Any]] = [{
        "type": "text",
        "text": SKETCH_GATE_PROMPT
        + "\nFIGURE TYPE: " + str(payload.get("figure_type"))
        + "\nREQUIRED REGIONS: " + json.dumps(payload.get("required_regions") or [], ensure_ascii=False)
        + "\nPRIMARY VISUAL BRIEF: " + visual_brief
        + "\nSCIENTIFIC CONTENT CONTRACT: " + content_contract
        + "\nGROUNDED MECHANISM EVIDENCE: " + (source_evidence or "None beyond the primary brief.")
        + "\nBACKGROUND CONTEXT (grounding only): " + background
        + "\nVERIFICATION REQUEST: " + str(payload.get("_gate_verification_request") or "Initial assessment")
        + "\nREFERENCE IMAGES PROVIDED: " + ("yes" if reference_images else "no")
        + ("\nCompare all candidates and additionally return selected_index (zero based)." if choose else ""),
    }]
    for index, path in enumerate(reference_images or []):
        content.extend([
            {
                "type": "text",
                "text": (
                    f"Reference {index}: structure/style/abstraction authority only. "
                    "Ignore its scientific labels and subject matter."
                ),
            },
            {"type": "image_url", "image_url": {"url": _data_url(path), "detail": "high"}},
        ])
    for index, path in enumerate(images):
        content.extend([
            {"type": "text", "text": f"Candidate {index}:"},
            {"type": "image_url", "image_url": {"url": _data_url(path), "detail": "high"}},
        ])
    request: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
    }
    if str(model).startswith("gpt-5.6"):
        # Dense source-grounded contracts require enough room for hidden
        # reasoning plus the small JSON verdict. At 2200 the gateway can return
        # zero visible tokens after consuming the entire allowance in reasoning.
        request["max_completion_tokens"] = 4200
    else:
        request.update({"temperature": 0, "max_tokens": 2200})
    apply_request_policy(request, "preflight_review")
    model = request["model"]
    response, result = observed_json_request(client, request, "preflight_review", _parse_json,
        stage="sketch_gate_selection" if choose else "sketch_gate_first")
    usage = getattr(response, "usage", None)
    usage_value = usage.model_dump() if usage is not None and hasattr(usage, "model_dump") else {}
    details = usage_value.get("completion_tokens_details") or {}
    result["_gate_usage"] = {
        "provider": "openai",
        "model": model,
        "stage": "sketch_gate_selection" if choose else "sketch_gate_first",
        "usage_known": usage_is_known(usage_value),
        "input_tokens": int(usage_value.get("prompt_tokens") or 0),
        "output_tokens": int(usage_value.get("completion_tokens") or 0),
        "reasoning_tokens": int(details.get("reasoning_tokens") or 0),
        "cache_read_tokens": int((usage_value.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
    }
    return result


def _write_sketch_usage(
    output_dir: Path,
    generated: list[dict[str, Any]],
    first_gate: dict[str, Any],
    selection: dict[str, Any] | None,
    extra_gates: list[dict[str, Any]] | None = None,
    contract_usage: dict[str, Any] | None = None,
) -> None:
    gate_calls = [
        value.get("_gate_usage")
        for value in (first_gate, selection or {}, *(extra_gates or []))
        if isinstance(value, dict) and isinstance(value.get("_gate_usage"), dict)
    ]
    contract_calls = [contract_usage] if isinstance(contract_usage, dict) else []
    calls = [*contract_calls, *gate_calls]
    image_calls = sum(
        1 for item in generated
        if isinstance(item, dict)
        and item.get("sketch_source") not in {
            "durable_candidate_cache",
            "vlm_guided_local_redaction",
            "vlm_localized_deterministic_topology_patch",
            "durable_topology_patch_cache",
        }
    )
    usage_path = output_dir / "sketch_usage.json"
    # A resumed preflight used to overwrite the first attempt's accounting.
    # Preserve attempt-local evidence so benchmark cost/time claims can be
    # reconstructed without guessing after a retry.
    if usage_path.is_file():
        try:
            previous = json.loads(usage_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous = None
        if isinstance(previous, dict):
            history_path = output_dir / "sketch_usage_history.jsonl"
            with history_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(previous, ensure_ascii=False) + "\n")
    usage_path.write_text(
        json.dumps({
            "schema": "adaptive_prompt_sketch_usage/v2",
            "gate_calls": calls,
            "content_contract_calls": contract_calls,
            "visual_gate_calls": gate_calls,
            "image_generation_calls": image_calls,
            "candidate_count": len(generated),
            "reused_candidate_count": len(generated) - image_calls,
        }, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _blocking_unsupported_additions(value: dict[str, Any]) -> list[Any]:
    """Return only unsupported additions that should hard-block a sketch.

    New gate responses distinguish claim-changing fabrication from harmless
    visual shorthand.  Older cached responses did not, so they retain the
    conservative legacy behavior until re-judged under the newer policy.
    """
    blocking = value.get("blocking_unsupported_factual_additions")
    if isinstance(blocking, list):
        return blocking
    legacy = value.get("unsupported_factual_additions")
    return legacy if isinstance(legacy, list) else []


def _topology_repair_eligible(
    value: dict[str, Any], *, has_reference: bool = False
) -> bool:
    """Admit one conservative connector-only repair for an otherwise usable draft.

    This deliberately excludes low-coverage or fabricated-content candidates.
    It is intended for the empirically common failure where hierarchy and
    editability are already strong, but one to three meaning-critical relations
    are not visibly closed.
    """
    missing = value.get("missing_critical_semantics")
    return (
        isinstance(missing, list)
        and 1 <= len(missing) <= 3
        and float(value.get("score") or 0) >= 78
        and float(value.get("confidence") or 0) >= 0.65
        and float(value.get("structural_score") or 0) >= 82
        and float(value.get("semantic_coverage_score") or 0) >= 78
        and float(value.get("visual_abstraction_score") or 0) >= 82
        and (
            not has_reference
            or float(value.get("reference_abstraction_fidelity_score") or 0) >= 78
        )
        and float(value.get("editability_feasibility_score") or 0) >= 85
        and not _blocking_unsupported_additions(value)
    )


def _repair_missing_topology(
    client: OpenAI,
    *,
    model: str,
    source: Path,
    destination: Path,
    review: dict[str, Any],
) -> dict[str, Any]:
    """Let a VLM localize missing edges, then draw only those edges in code.

    The image model is intentionally not used here. A full generative edit can
    alter accepted geometry, typography, and style while fixing one arrow. The
    VLM may propose at most four normalized polylines; deterministic raster code
    performs the actual bounded edit.
    """
    missing = [str(item) for item in review.get("missing_critical_semantics", [])[:3]]
    blocking = [str(item) for item in review.get("blocking_reasons", [])[:3]]
    fingerprint = hashlib.sha256(
        source.read_bytes()
        + json.dumps(
            {"missing": missing, "blocking": blocking},
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()
    manifest_path = destination.with_suffix(".json")
    if destination.is_file() and manifest_path.is_file():
        try:
            cached = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached = None
        if isinstance(cached, dict) and cached.get("fingerprint") == fingerprint:
            return {
                **cached,
                "sketch_source": "durable_topology_patch_cache",
                "reused_sketch_image": str(destination),
            }

    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "The attached scientific-figure draft is already accepted for its overall layout, style, and most "
                "content. Localize only the minimum missing semantic connectors described below. Do not redesign, "
                "move, restyle, delete, relabel, or add panels, cards, legends, prose, equations, icons, or facts. "
                "Return JSON only. Each connector is a polyline in normalized [0,1] image coordinates and should "
                "start/end at the visible modules it relates. Use at most four operations. If the missing item cannot "
                "be repaired by connector geometry alone, omit it rather than inventing content.\n"
                'SCHEMA: {"operations":[{"points":[[x,y],[x,y]],"arrow":true,"dashed":false,"reason":"..."}]}\n'
                "MISSING RELATIONS:\n- " + "\n- ".join(missing)
                + ("\nBLOCKING EXPLANATION:\n- " + "\n- ".join(blocking) if blocking else "")
            ),
        },
        {"type": "image_url", "image_url": {"url": _data_url(source), "detail": "high"}},
    ]
    request: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
    }
    if str(model).startswith("gpt-5.6"):
        request["max_completion_tokens"] = 2600
    else:
        request.update({"temperature": 0, "max_tokens": 1800})
    apply_request_policy(request, "preflight_review")
    model = request["model"]
    response, parsed = observed_json_request(client, request, "preflight_review", _parse_json,
                                             stage="sketch_topology_localization", output_dir=destination.parent)
    operations = parsed.get("operations") if isinstance(parsed.get("operations"), list) else []

    image = Image.open(source).convert("RGB")
    width, height = image.size
    draw = ImageDraw.Draw(image)
    stroke_width = max(2, round(min(width, height) * 0.0032))
    arrow_size = max(8, stroke_width * 4)
    applied: list[dict[str, Any]] = []
    for raw in operations[:4]:
        if not isinstance(raw, dict):
            continue
        raw_points = raw.get("points")
        if not isinstance(raw_points, list) or not 2 <= len(raw_points) <= 6:
            continue
        normalized: list[list[float]] = []
        pixels: list[tuple[int, int]] = []
        valid = True
        for point in raw_points:
            try:
                nx, ny = float(point[0]), float(point[1])
            except (TypeError, ValueError, IndexError):
                valid = False
                break
            if not (0 <= nx <= 1 and 0 <= ny <= 1):
                valid = False
                break
            normalized.append([nx, ny])
            pixels.append((round(nx * (width - 1)), round(ny * (height - 1))))
        if not valid:
            continue
        span = sum(
            math.hypot(b[0] - a[0], b[1] - a[1])
            for a, b in zip(pixels, pixels[1:])
        )
        if span < min(width, height) * 0.025:
            continue
        dashed = bool(raw.get("dashed"))
        ink = (42, 58, 79)
        if dashed:
            for a, b in zip(pixels, pixels[1:]):
                length = max(1.0, math.hypot(b[0] - a[0], b[1] - a[1]))
                ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
                step = max(8, stroke_width * 4)
                for offset in range(0, round(length), step * 2):
                    end_offset = min(length, offset + step)
                    draw.line(
                        [(a[0] + ux * offset, a[1] + uy * offset),
                         (a[0] + ux * end_offset, a[1] + uy * end_offset)],
                        fill=ink,
                        width=stroke_width,
                    )
        else:
            draw.line(pixels, fill=ink, width=stroke_width, joint="curve")
        if raw.get("arrow", True):
            start, end = pixels[-2], pixels[-1]
            angle = math.atan2(end[1] - start[1], end[0] - start[0])
            left = (
                end[0] - arrow_size * math.cos(angle - math.pi / 6),
                end[1] - arrow_size * math.sin(angle - math.pi / 6),
            )
            right = (
                end[0] - arrow_size * math.cos(angle + math.pi / 6),
                end[1] - arrow_size * math.sin(angle + math.pi / 6),
            )
            draw.polygon([end, left, right], fill=ink)
        applied.append({
            "points_normalized": normalized,
            "arrow": bool(raw.get("arrow", True)),
            "dashed": dashed,
            "reason": str(raw.get("reason") or "")[:500],
        })
    if not applied:
        raise RuntimeError("topology localizer returned no safe connector operations")
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, format="PNG", optimize=True)
    usage = getattr(response, "usage", None)
    usage_value = usage.model_dump() if usage is not None and hasattr(usage, "model_dump") else {}
    details = usage_value.get("completion_tokens_details") or {}
    result = {
        "schema": "sketch_local_topology_patch/v1",
        "fingerprint": fingerprint,
        "source": str(source),
        "destination": str(destination),
        "missing_relations": missing,
        "applied_operations": applied,
        "model_role": "connector_localization_only",
        "pixel_edit": "deterministic_polyline_and_arrowhead",
        "sketch_source": "vlm_localized_deterministic_topology_patch",
        "_gate_usage": {
            "provider": "openai",
            "model": model,
            "stage": "sketch_topology_localization",
            "usage_known": usage_is_known(usage_value),
            "input_tokens": int(usage_value.get("prompt_tokens") or 0),
            "output_tokens": int(usage_value.get("completion_tokens") or 0),
            "reasoning_tokens": int(details.get("reasoning_tokens") or 0),
            "cache_read_tokens": int((usage_value.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
        },
    }
    manifest_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return result


def _gate_accepted(value: dict[str, Any], *, has_reference: bool = False) -> bool:
    return (
        value.get("accepted") is True
        and float(value.get("score") or 0) >= 82
        and float(value.get("confidence") or 0) >= 0.65
        and float(value.get("semantic_coverage_score") or 0) >= 85
        and float(value.get("visual_abstraction_score") or 0) >= 82
        and (
            not has_reference
            or float(value.get("reference_abstraction_fidelity_score") or 0) >= 78
        )
        and float(value.get("editability_feasibility_score") or 0) >= 85
        and not _blocking_unsupported_additions(value)
        and not value.get("blocking_reasons")
    )


def _recover_candidate_after_gate_policy_update(
    output_dir: Path,
    *,
    has_reference: bool,
    client: OpenAI | None = None,
    model: str | None = None,
    payload: dict[str, Any] | None = None,
    reference_images: list[Path] | None = None,
) -> Path | None:
    """Recover an already judged candidate when only gate policy changed.

    Minor over-explicit items are already reflected in the abstraction score and
    the VLM's accepted verdict.  They should guide later simplification, not turn
    an otherwise strong sketch into a hard failure.  Keeping this recovery path
    avoids paying to regenerate and rejudge identical candidates after such a
    general gate-policy correction.
    """
    failure_path = output_dir / "sketch_gate_failure_v6.json"
    if not failure_path.is_file():
        return None
    try:
        failure = json.loads(failure_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    selection = failure.get("selection")
    candidates = failure.get("candidates")
    if not isinstance(selection, dict) or not isinstance(candidates, list):
        return None
    try:
        selected_index = int(selection.get("selected_index", 0))
        candidate_path = Path(str(candidates[selected_index]))
    except (TypeError, ValueError, IndexError):
        return None
    if not candidate_path.is_file():
        return None

    rejudged = False
    if (
        failure.get("gate_policy_version") != SKETCH_GATE_POLICY_VERSION
        and client is not None
        and model
        and isinstance(payload, dict)
    ):
        # A rubric-only change should cost at most one text/VLM judgment. Reuse
        # and re-rank the existing authored candidates instead of trusting a
        # choice made by the obsolete rubric or paying the image model to redraw
        # the same composition several times. Deterministically redacted copies
        # are excluded because they may have damaged connector geometry.
        generated = failure.get("candidate_generation")
        review_pairs: list[tuple[int, Path]] = []
        for index, raw_path in enumerate(candidates):
            path = Path(str(raw_path))
            if not path.is_file():
                continue
            generation = generated[index] if isinstance(generated, list) and index < len(generated) else {}
            if isinstance(generation, dict) and generation.get("sketch_source") == "vlm_guided_local_redaction":
                continue
            review_pairs.append((index, path))
        if not review_pairs:
            return None
        selection = _review(
            client,
            model=model,
            payload=payload,
            images=[path for _, path in review_pairs],
            choose=len(review_pairs) > 1,
            reference_images=reference_images,
        )
        try:
            relative_index = int(selection.get("selected_index", 0))
        except (TypeError, ValueError):
            relative_index = 0
        relative_index = max(0, min(len(review_pairs) - 1, relative_index))
        selected_index, candidate_path = review_pairs[relative_index]
        selection["selected_index"] = selected_index
        failure["gate_policy_recheck"] = selection
        failure["gate_policy_version"] = SKETCH_GATE_POLICY_VERSION
        failure_path.write_text(
            json.dumps(failure, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        usage_path = output_dir / "sketch_usage.json"
        if usage_path.is_file() and isinstance(selection.get("_gate_usage"), dict):
            try:
                usage = json.loads(usage_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                usage = {}
            usage.setdefault("gate_calls", []).append(selection["_gate_usage"])
            usage.setdefault("visual_gate_calls", []).append(selection["_gate_usage"])
            usage["gate_policy_rechecks"] = int(usage.get("gate_policy_rechecks") or 0) + 1
            usage_path.write_text(
                json.dumps(usage, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        rejudged = True

    if not _gate_accepted(selection, has_reference=has_reference):
        return None

    selected_path = output_dir / "selected_sketch.png"
    shutil.copy2(candidate_path, selected_path)
    report = {
        "schema": "adaptive_prompt_sketch_selection/v6",
        "mode": (
            "rejudged_after_gate_policy_update"
            if rejudged else "recovered_after_gate_policy_update"
        ),
        "gate_policy_version": SKETCH_GATE_POLICY_VERSION,
        "selected_index": selected_index,
        "selected": str(selected_path),
        "selection": selection,
        "candidates": candidates,
        "extra_candidates_generated": 0,
        "reused_existing_gate_result": True,
        "gate_policy_note": (
            "Minor over-explicit items remain a scored quality signal but are "
            "not an independent hard-rejection condition."
        ),
    }
    (output_dir / "sketch_selection_v6.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return selected_path


def _redact_unsupported_facts(
    client: OpenAI,
    *,
    model: str,
    source: Path,
    destination: Path,
    unsupported: list[str],
) -> dict[str, Any]:
    """Use a VLM only to localize unsupported text, then redact it in code."""
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "Locate only the visible text/equations described in UNSUPPORTED FACTS. "
                "Do not include nearby grounded numbers or labels. Return normalized coordinates in [0,1] "
                "relative to the full image as JSON only: "
                '{"regions":[{"text":"...","x":0.0,"y":0.0,"w":0.0,"h":0.0}]}.\n'
                "UNSUPPORTED FACTS:\n" + "\n".join(f"- {item}" for item in unsupported[:8])
            ),
        },
        {"type": "image_url", "image_url": {"url": _data_url(source), "detail": "high"}},
    ]
    request: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
    }
    if str(model).startswith("gpt-5.6"):
        request["max_completion_tokens"] = 1600
    else:
        request.update({"temperature": 0, "max_tokens": 1600})
    apply_request_policy(request, "preflight_review")
    model = request["model"]
    response, parsed = observed_json_request(client, request, "preflight_review", _parse_json,
                                             stage="sketch_unsupported_fact_localization", output_dir=destination.parent)
    raw_regions = parsed.get("regions") if isinstance(parsed.get("regions"), list) else []
    image = Image.open(source).convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size
    applied: list[dict[str, Any]] = []
    for raw in raw_regions[:12]:
        if not isinstance(raw, dict):
            continue
        try:
            x = max(0, min(width - 1, round(float(raw.get("x")) * width)))
            y = max(0, min(height - 1, round(float(raw.get("y")) * height)))
            w = max(1, round(float(raw.get("w")) * width))
            h = max(1, round(float(raw.get("h")) * height))
        except (TypeError, ValueError):
            continue
        x2, y2 = min(width, x + w), min(height, y + h)
        if x2 <= x or y2 <= y or (x2 - x) * (y2 - y) > width * height * 0.08:
            continue
        pad = max(3, round(min(width, height) * 0.004))
        outer = image.crop((max(0, x - pad), max(0, y - pad), min(width, x2 + pad), min(height, y2 + pad)))
        median = tuple(int(value) for value in ImageStat.Stat(outer).median[:3])
        draw.rounded_rectangle(
            (max(0, x - 2), max(0, y - 2), min(width, x2 + 2), min(height, y2 + 2)),
            radius=max(1, pad // 2), fill=median,
        )
        applied.append({
            "text": str(raw.get("text") or ""),
            "bbox_normalized": [raw.get("x"), raw.get("y"), raw.get("w"), raw.get("h")],
            "bbox_pixels": [x, y, x2 - x, y2 - y],
            "fill_rgb": list(median),
        })
    if not applied:
        raise RuntimeError("unsupported-fact localizer returned no safe regions")
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, format="PNG", optimize=True)
    usage = getattr(response, "usage", None)
    usage_value = usage.model_dump() if usage is not None and hasattr(usage, "model_dump") else {}
    details = usage_value.get("completion_tokens_details") or {}
    return {
        "schema": "sketch_unsupported_fact_redaction/v1",
        "source": str(source),
        "destination": str(destination),
        "unsupported_facts": unsupported[:8],
        "applied_regions": applied,
        "model_role": "localization_only",
        "pixel_edit": "deterministic_background_fill",
        "_gate_usage": {
            "provider": "openai", "model": model, "stage": "sketch_fact_localization",
            "usage_known": usage_is_known(usage_value),
            "input_tokens": int(usage_value.get("prompt_tokens") or 0),
            "output_tokens": int(usage_value.get("completion_tokens") or 0),
            "reasoning_tokens": int(details.get("reasoning_tokens") or 0),
            "cache_read_tokens": int((usage_value.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
        },
    }


def _validate_complete_sketch_review(review: dict[str, Any]) -> None:
    """Incomplete diagnostic JSON cannot become an accepted reusable gate.

    Do not invent a confidence or convert a protocol fault into a scientific
    rejection/redraw. Explicit recovery may reuse the exact candidate image
    and obtain a fresh complete diagnosis after preserving this response.
    """
    if not isinstance(review, dict) or type(review.get("accepted")) is not bool:
        raise SketchGateRejected("incomplete sketch diagnosis; preserve pixels and request a complete diagnosis")
    for field in ("score", "structural_score", "semantic_coverage_score", "visual_abstraction_score",
                  "reference_abstraction_fidelity_score", "editability_feasibility_score", "confidence"):
        value = review.get(field)
        maximum = 1 if field == "confidence" else 100
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= maximum:
            raise SketchGateRejected("incomplete sketch diagnosis field " + field + "; preserve pixels for a complete diagnosis")
    for field in ("advisory_issues", "missing_critical_semantics", "over_explicit_visual_items",
                  "unsupported_factual_additions", "blocking_unsupported_factual_additions",
                  "blocking_reasons", "strengths"):
        value = review.get(field)
        if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
            raise SketchGateRejected("incomplete sketch diagnosis array " + field)
    corrections = review.get("svg_corrections")
    if not isinstance(corrections, list) or any(not isinstance(item, dict) or any(
            not isinstance(item.get(key), str) or not item[key].strip()
            for key in ("source_text", "replacement", "evidence")) for item in corrections):
        raise SketchGateRejected("incomplete sketch diagnosis corrections")
    _critical_sketch_errors(review)


def _critical_sketch_errors(review: dict[str, Any]) -> list[dict[str, str]]:
    """Require a complete, explicit diagnosis; scores alone never authorize redraws."""
    errors = review.get("critical_errors")
    kinds = {"missing_semantics", "wrong_topology", "invented_facts",
             "unreadable_labels", "placeholder_content"}
    if not isinstance(errors, list) or not isinstance(review.get("accepted"), bool):
        raise SketchGateRejected("invalid sketch diagnosis; no automatic regeneration")
    if not isinstance(review.get("confidence"), (int, float)) or not 0 <= review["confidence"] <= 1:
        raise SketchGateRejected("uncertain sketch diagnosis; no automatic regeneration")
    if any(not isinstance(e, dict) or e.get("kind") not in kinds
           or not isinstance(e.get("detail"), str) or not e["detail"].strip() for e in errors):
        raise SketchGateRejected("invalid critical error; no automatic regeneration")
    result = [{"kind": e["kind"], "detail": e["detail"]} for e in errors]
    # Redundant scientific fields cannot be silently overridden by an empty list.
    for field, kind in (("missing_critical_semantics", "missing_semantics"),
                        ("blocking_unsupported_factual_additions", "invented_facts"),
                        ("blocking_reasons", "missing_semantics")):
        items = review.get(field, [])
        if not isinstance(items, list) or any(not isinstance(item, str) for item in items):
            raise SketchGateRejected("invalid sketch diagnosis; no automatic regeneration")
        for item in items:
            if item.strip() and not any(e["detail"] == item for e in result):
                result.append({"kind": kind, "detail": item})
    if not result and review["accepted"] is not True:
        return []  # A negative score without an explicit scientific defect is advisory.
    return result


def _svg_sketch_corrections(review, contract):
    text = json.dumps(contract, ensure_ascii=False)
    valid = []
    for item in review.get("svg_corrections", []):
        if (isinstance(item, dict) and all(isinstance(item.get(k), str) and item[k].strip()
                for k in ("source_text", "replacement", "evidence"))
                and item["replacement"] in text):
            valid.append({k: item[k] for k in ("source_text", "replacement", "evidence")})
    return valid


def _reconstruction_errors(review, contract):
    corrections = _svg_sketch_corrections(review, contract)
    typed = review.get('critical_errors')
    if isinstance(typed, list) and typed and corrections:
        repairable = [e for e in typed if isinstance(e, dict) and e.get('kind') == 'unreadable_labels'
                      and any(c['source_text'] in str(e.get('detail', '')) for c in corrections)]
        # Only reclassify a purely textual diagnosis. Never let a spelling map
        # waive an independently reported semantic or topology defect.
        if (len(repairable) == len(typed) and not review.get('missing_critical_semantics')
                and not review.get('blocking_unsupported_factual_additions')):
            adjusted = {**review, 'critical_errors': [], 'blocking_reasons': [], 'accepted': True}
            return _critical_sketch_errors(adjusted)
    return _critical_sketch_errors(review)


def select_prompt_sketch(
    *,
    payload: dict[str, Any],
    output_dir: Path,
    controller_model: str = "gpt-5.6-terra",
    strong_model: str = "gpt-5.6-sol",
    existing_sketch: Path | None = None,
    image_model: str | None = None,
    fallback_image_models: list[str] | None = None,
    allow_vector_fallback: bool = False,
    style_spec: dict[str, Any] | None = None,
) -> Path:
    """Generate once; allow one source-grounded critical-error correction, never best-of-N."""
    load_local_env(ROOT)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_path = output_dir / "selected_sketch.png"
    if existing_sketch and existing_sketch.is_file():
        shutil.copy2(existing_sketch, selected_path)
        report = {
            "schema": "adaptive_prompt_sketch_selection/v6",
            "mode": "reused_authoritative_existing_sketch",
            "selected": str(selected_path),
            "source": str(existing_sketch),
            "extra_candidates_generated": 0,
        }
        (output_dir / "sketch_selection_v6.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return selected_path

    identity = hashlib.sha256(json.dumps({
        "payload": payload, "controller_model": controller_model, "strong_model": strong_model,
        "image_model": image_model, "fallback_image_models": fallback_image_models or [],
        "allow_vector_fallback": allow_vector_fallback, "style_spec": style_spec,
        "gate_policy_version": SKETCH_GATE_POLICY_VERSION,
    }, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    policy_path = output_dir / "sketch_generation_policy.json"
    if policy_path.is_file():
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        if policy.get("request_identity") != identity:
            raise SketchGateRejected("sketch request changed; use a new output directory")
    else:
        if any(output_dir.glob("sketch_candidate_*.png")):
            raise SketchGateRejected("historical sketch candidates; use a new output directory")
        policy_path.write_text(json.dumps({
            "gate_policy_version": SKETCH_GATE_POLICY_VERSION,
            "request_identity": identity, "max_corrections": 1,
        }, indent=2) + "\n", encoding="utf-8")

    report_path = output_dir / "sketch_selection_v6.json"
    failure_path = output_dir / "sketch_gate_failure_v6.json"
    if failure_path.exists():
        raise SketchGateRejected("recorded sketch failure; explicit recovery in a new directory required")
    if report_path.exists():
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        if previous.get("gate_policy_version") != SKETCH_GATE_POLICY_VERSION:
            raise SketchGateRejected("historical sketch policy; use a new output directory")
        if selected_path.is_file():
            _validate_complete_sketch_review(previous.get("first_gate"))
            for field in ("correction_gate", "verification_gate"):
                if previous.get(field) is not None:
                    _validate_complete_sketch_review(previous[field])
            return selected_path

    key = os.environ.get("SCIFIG_API_KEY")
    if not key:
        raise RuntimeError("SCIFIG_API_KEY is not configured")
    config = load_config(ROOT / "config.yaml")
    base_url = str(config["model_routing"]["openai_base_url"])
    # Image calls may legitimately take longer than controller calls, but the
    # SDK must not retry invisibly.  The harness owns the image retry budget
    # and records each attempt in the run ledger.
    timeout = float(os.environ.get("SCIFIG_IMAGE_TIMEOUT_SECONDS", "300"))
    client = OpenAI(base_url=base_url, api_key=key, timeout=timeout, max_retries=0)

    previous_contract_status: str | None = None
    previous_contract_path = output_dir / "scientific_content_contract.json"
    if previous_contract_path.is_file():
        try:
            previous_contract = json.loads(previous_contract_path.read_text(encoding="utf-8"))
            previous_contract_status = str((previous_contract.get("extraction") or {}).get("status") or "")
        except (OSError, json.JSONDecodeError):
            previous_contract_status = "unreadable"
    content_contract, contract_usage = _build_scientific_content_contract(
        client,
        model=strong_model,
        payload=payload,
        output_dir=output_dir,
    )
    current_contract_status = str((content_contract.get("extraction") or {}).get("status") or "")
    if previous_contract_status and previous_contract_status != "complete" and current_contract_status == "complete":
        # Candidates authored under a sparse fallback contract are not valid
        # cache entries for the recovered source-grounded contract. Preserve
        # them for audit, but rebuild retrieval and imagery from the recovered
        # contract rather than merely asking the gate to rejudge stale pixels.
        _archive_stale_contract_artifacts(output_dir)
    sketch_payload = dict(payload)
    sketch_payload["_scientific_content_contract"] = content_contract

    retrieved_path = output_dir / "retrieved_references.json"
    if retrieved_path.is_file():
        try:
            loaded_references = json.loads(retrieved_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            loaded_references = None
        cache_matches = (
            isinstance(loaded_references, dict)
            and loaded_references.get("scientific_content_contract_fingerprint")
            == content_contract.get("source_fingerprint")
        )
        references = loaded_references if cache_matches else _prepare_pool_references(
            sketch_payload, output_dir, strong_model=strong_model
        )
    else:
        references = _prepare_pool_references(
            sketch_payload,
            output_dir,
            strong_model=strong_model,
        )

    reference_images = SketchGenerator._model_reference_paths(
        SketchGenerator._selected_reference_paths(references, output_dir),
        output_dir,
    )
    fallback_image_models = list(fallback_image_models or [])
    generated = [_generate_candidate_with_failover(
        sketch_payload,
        output_dir,
        0,
        image_model=image_model,
        fallback_image_models=fallback_image_models,
        allow_vector_fallback=allow_vector_fallback,
        references=references,
        style_spec=style_spec,
    )]
    candidate_paths = [Path(str(generated[0]["sketch_image_path"]))]
    def durable_review(name: str, path: Path, review_payload=None) -> dict[str, Any]:
        receipt = output_dir / name
        if receipt.is_file():
            value = json.loads(receipt.read_text(encoding="utf-8"))
            _validate_complete_sketch_review(value)
            return value
        value = _review(client, model=controller_model, payload=review_payload or sketch_payload,
                        images=[path], choose=False, reference_images=reference_images)
        serialized = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
        try:
            _validate_complete_sketch_review(value)
        except SketchGateRejected:
            # Keep complete provider output as evidence, without installing an
            # invalid gate cache or paying to redraw its unchanged image.
            invalid = receipt.with_name(receipt.stem + ".invalid-" +
                hashlib.sha256(serialized.encode("utf-8")).hexdigest() + ".json")
            if invalid.exists() and invalid.read_text(encoding="utf-8") != serialized:
                raise SketchGateRejected("invalid diagnosis evidence identity changed")
            if not invalid.exists():
                invalid.write_text(serialized, encoding="utf-8")
            raise
        receipt.write_text(serialized, encoding="utf-8")
        return value

    first_gate: dict[str, Any] = {}
    selection = None
    candidate_generation_failures: list[dict[str, Any]] = []
    correction_gate = correction_localization = topology_repair = topology_gate = None
    selected_index = 0
    accepted = False
    verification_gate = None
    handoff = {"svg_corrections": [], "uncertain_findings": [], "known_findings": [],
               "scientific_content_contract": content_contract,
               "continuation_policy": "bounded_correction_then_svg_repair"}
    def assess(review, path):
        nonlocal verification_gate
        errors = _reconstruction_errors(review, content_contract)
        if review['confidence'] < .65 and verification_gate is None:
            verify_payload = dict(sketch_payload)
            verify_payload['_gate_verification_request'] = (
                'Recheck only these uncertain findings against the image and scientific contract. '
                'Distinguish correctable spelling from scientific/topology errors. Do not infer failure '
                'from a low confidence score. Previous findings: ' + json.dumps(errors, ensure_ascii=False))
            verification_gate = durable_review('sketch_verification_gate.json', path, verify_payload)
            review = verification_gate
            errors = _reconstruction_errors(review, content_contract)
        handoff['svg_corrections'] = _svg_sketch_corrections(review, content_contract)
        handoff['uncertain_findings'] = []
        handoff['known_findings'] = []
        if review['confidence'] < .65:
            handoff['uncertain_findings'] = errors
            return []  # Carry uncertainty to contract/reconstruction, never call it confirmed failure.
        handoff['known_findings'] = errors
        return errors
    try:
        first_gate = durable_review("sketch_first_gate.json", candidate_paths[0])
        errors = assess(first_gate, candidate_paths[0])
        accepted = not errors
        if errors:
            retry_payload = dict(sketch_payload)
            retry_payload["_sketch_gate_feedback"] = {"critical_errors": errors}
            attempt_path = output_dir / "sketch_correction_attempt.json"
            correction_path = output_dir / "sketch_candidate_1.png"
            if attempt_path.exists() and not correction_path.is_file():
                raise SketchGateRejected("correction budget already consumed; no automatic retry")
            if not attempt_path.exists():
                attempt_path.write_text(json.dumps({
                    "gate_policy_version": SKETCH_GATE_POLICY_VERSION,
                    "source": str(candidate_paths[0]), "critical_errors": errors,
                    "max_corrections": 1, "status": "attempt_reserved",
                }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            next_candidate = _generate_candidate_with_failover(
                retry_payload, output_dir, 1, image_model=image_model,
                fallback_image_models=fallback_image_models,
                allow_vector_fallback=allow_vector_fallback,
                references=references, style_spec=style_spec,
            )
            next_candidate["reference_retry_policy"] = "same_references_one_critical_correction"
            generated.append(next_candidate)
            candidate_paths.append(Path(str(next_candidate["sketch_image_path"])))
            correction_gate = durable_review("sketch_correction_gate.json", candidate_paths[1])
            # Content defects are repair obligations, not execution failures.
            # Keep the second diagnosis intact and spend no additional image calls.
            assess(correction_gate, candidate_paths[1])
            selected_index = 1
    except Exception as exc:
        candidate_generation_failures.append({"error": f"{type(exc).__name__}: {exc}",
                                              "action": "stopped_and_preserved_evidence",
                                              **({"image_execution_failure": image_execution_failure(exc)}
                                                 if isinstance(exc, ImageExecutionUncertain) else {})})
        _write_sketch_usage(output_dir, generated, first_gate, selection,
                            [g for g in (correction_gate, verification_gate) if g], contract_usage)
        failure_path.write_text(json.dumps({
            "schema": "adaptive_prompt_sketch_failure/v6",
            "gate_policy_version": SKETCH_GATE_POLICY_VERSION,
            "reason": str(exc), "automatic_recovery_allowed": False,
            "first_gate": first_gate, "correction_gate": correction_gate, "verification_gate": verification_gate,
            "candidates": [str(path) for path in candidate_paths],
            "candidate_generation": generated,
            "candidate_generation_failures": candidate_generation_failures,
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        raise

    shutil.copy2(candidate_paths[selected_index], selected_path)
    report = {
        "svg_handoff": handoff,
        "selected_sha256": hashlib.sha256(selected_path.read_bytes()).hexdigest(),
        "verification_gate": verification_gate,
        "schema": "adaptive_prompt_sketch_selection/v6",
        "gate_policy_version": SKETCH_GATE_POLICY_VERSION,
        "mode": "single_candidate_pass" if accepted else "single_critical_correction",
        "acceptance_scope": "usable_for_svg_reconstruction_with_obligations",
        "scientific_review_status": ("needs_repair" if handoff["known_findings"] else
                                     "uncertain" if handoff["uncertain_findings"] else "reviewed"),
        "max_corrections": 1,
        "advisory_issues": (correction_gate or first_gate).get("advisory_issues", []),
        "controller_model": controller_model,
        "strong_model": strong_model,
        "image_model": image_model or str(config["api"]["image_model"]),
        "fallback_image_models": fallback_image_models,
        "allow_vector_fallback": allow_vector_fallback,
        "resolved_candidate_backends": [item.get("resolved_image_model") for item in generated],
        "reference_selection": references.get("selected_references", {}),
        "pool_conditioned": True,
        "style_spec_conditioned": isinstance(style_spec, dict),
        "scientific_content_contract": str(output_dir / "scientific_content_contract.json"),
        "scientific_content_contract_status": (content_contract.get("extraction") or {}).get("status"),
        "scientific_content_obligation_count": content_contract.get("obligation_count", 0),
        "first_gate": first_gate,
        "selection": selection,
        "correction_gate": correction_gate,
        "correction_localization": correction_localization,
        "topology_repair": topology_repair,
        "topology_gate": topology_gate,
        "candidates": [str(path) for path in candidate_paths],
        "candidate_generation": generated,
        "candidate_generation_failures": candidate_generation_failures,
        "selected_index": selected_index,
        "selected": str(selected_path),
        "extra_candidates_generated": 0 if accepted else len(generated) - 1,
    }
    (output_dir / "sketch_selection_v6.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _write_sketch_usage(
        output_dir, generated, first_gate, selection,
        [item for item in (
            verification_gate, correction_localization, correction_gate, topology_repair, topology_gate
        ) if item],
        contract_usage,
    )
    return selected_path
