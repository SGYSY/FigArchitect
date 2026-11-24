import fs from "node:fs/promises";
import path from "node:path";
import { createPaintCompiler } from "./scene_paint.mjs";

const scriptChars = JSON.parse(await fs.readFile(new URL("./unicode_scripts.json", import.meta.url), "utf8"));

function editableText(value) {
  // Many standard fonts lack Unicode subscript letters (e.g. U+209C).
  // Ordinary glyphs plus native baseline shifts preserve the notation in both
  // browsers and librsvg without depending on a platform-specific font pool.
  const groups = [];
  for (const char of String(value ?? "")) {
    const entry = scriptChars[char];
    const shift = entry?.shift ?? "baseline";
    const previous = groups.at(-1);
    if (previous?.shift === shift) { previous.original += char; previous.text += entry?.text ?? char; }
    else groups.push({shift, original: char, text: entry?.text ?? char});
  }
  return groups.map(group => group.shift === "baseline" ? esc(group.text)
    : `<tspan data-unicode-script="${esc(group.original)}" font-size="0.7em" baseline-shift="${group.shift}">${esc(group.text)}</tspan>`).join("");
}

function esc(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

async function imageDataUri(filename, baseDir) {
  if (typeof filename !== "string" || !filename) throw new Error("Image asset src must be nonempty");
  if (/^data:image\//.test(filename)) return filename;
  const resolved = path.isAbsolute(filename) ? filename : path.resolve(baseDir, filename);
  const ext = path.extname(resolved).toLowerCase();
  const mime = ({".jpg":"image/jpeg", ".jpeg":"image/jpeg", ".png":"image/png", ".webp":"image/webp", ".svg":"image/svg+xml"})[ext];
  if (!mime) throw new Error(`Unsupported image asset type: ${ext}`);
  const bytes = await fs.readFile(resolved);
  return `data:${mime};base64,${bytes.toString("base64")}`;
}

function textSvg(item) {
  const lines = Array.isArray(item.lines) ? item.lines : String(item.text ?? "").split("\n");
  const x = Number(item.x); const y = Number(item.y);
  const w = Number(item.w ?? 0); const h = Number(item.h ?? 0);
  const size = Number(item.fontSize ?? 20);
  const lineHeight = Number(item.lineHeight ?? size * 1.12);
  const align = item.align ?? "middle";
  const anchor = align === "left" ? "start" : align === "right" ? "end" : "middle";
  const tx = align === "left" ? x : align === "right" ? x + w : x + w / 2;
  const total = lineHeight * lines.length;
  const top = y + (h > 0 ? (h - total) / 2 : 0) + lineHeight * 0.78;
  const rotation = Number(item.rotationDegrees ?? 0);
  const transform = Number.isFinite(rotation) && rotation !== 0
    ? ` transform="rotate(${rotation} ${x + w / 2} ${y + h / 2})"`
    : "";
  if (Array.isArray(item.runs) && item.runs.length > 0) {
    const runs = item.runs.map((run) => {
      const scale = Math.max(0.35, Math.min(2, Number(run.fontScale ?? 1)));
      const shift = ["sub", "super", "baseline"].includes(run.baselineShift) ? run.baselineShift : "baseline";
      return `<tspan font-size="${size * scale}" baseline-shift="${shift}" font-weight="${run.bold ? 700 : (item.bold ? 700 : 400)}"${run.italic ? ' font-style="italic"' : ""}${run.fill ? ` fill="${esc(run.fill)}"` : ""}>${editableText(run.text ?? "")}</tspan>`;
    }).join("");
    return `<g id="${esc(item.id)}"${transform}><text x="${tx}" y="${top}" text-anchor="${anchor}" font-family="${esc(item.fontFamily ?? "Arial, Helvetica, sans-serif")}" font-size="${size}" font-weight="${item.bold ? 700 : 400}" fill="${esc(item.fill ?? "#111")}" xml:space="preserve">${runs}</text></g>`;
  }
  return `<g id="${esc(item.id)}"${transform}>${lines.map((line, index) => `<text x="${tx}" y="${top + index * lineHeight}" text-anchor="${anchor}" font-family="${esc(item.fontFamily ?? "Arial, Helvetica, sans-serif")}" font-size="${size}" font-weight="${item.bold ? 700 : 400}" fill="${esc(item.fill ?? "#111")}" xml:space="preserve">${editableText(line)}</text>`).join("")}</g>`;
}

function pathFromPoints(points) {
  return points.map((point, index) => `${index ? "L" : "M"}${Number(point[0])},${Number(point[1])}`).join(" ");
}

function rectDashAttribute(value) {
  // The SceneSpec advertises `dash` on rectangles. Emit the requested SVG
  // pattern rather than silently dropping it. This narrow interface accepts
  // unitless SVG numbers only; it never guesses a pattern from "dashed".
  if (value === undefined) return "";
  if (typeof value !== "string") throw new Error("Invalid rect dash: expected a numeric SVG pattern string");
  const pattern = value.trim();
  if (pattern === "" || pattern === "none") return "";
  const number = "[+-]?(?:[0-9]+(?:\\.[0-9]*)?|\\.[0-9]+)(?:[eE][+-]?[0-9]+)?";
  const separator = "(?:[ \\t\\r\\n]+|[ \\t\\r\\n]*,[ \\t\\r\\n]*)";
  if (!new RegExp(`^${number}(?:${separator}${number})*$`).test(pattern)) {
    throw new Error("Invalid rect dash: use nonnegative finite unitless SVG numbers, not style names or CSS");
  }
  const values = pattern.split(/[ ,\t\r\n]+/);
  if (values.some(token => !Number.isFinite(Number(token)) || Number(token) < 0)) {
    throw new Error("Invalid rect dash: every value must be nonnegative and finite");
  }
  return ` stroke-dasharray="${values.join(" ")}"`;
}

export async function renderScene(specPath, outputPath) {
  const spec = JSON.parse(await fs.readFile(specPath, "utf8"));
  const baseDir = path.dirname(specPath);
  const width = Number(spec.canvas.width); const height = Number(spec.canvas.height);
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) throw new Error("Invalid canvas dimensions");
  // A connector is directional only when the SceneSpec says so explicitly.
  // Treating a missing `arrow` field as true made axes, table rules and plot
  // grids accidentally directional.  Conversely, many generated scenes used
  // an explicit arrow but omitted a matching marker color, leaving a dangling
  // `url(#arrow-default)` reference and therefore no visible arrowhead at all.
  // Materialize every marker that is actually referenced, using the connector
  // stroke as the authoritative color when the palette has no named entry.
  const markerColors = { ...(spec.markerColors ?? {}) };
  markerColors.default ??= markerColors.arrow ?? "#333";
  for (const item of spec.elements ?? []) {
    if (item.type !== "connector" || item.arrow !== true) continue;
    const markerId = String(item.marker ?? "default");
    markerColors[markerId] ??= item.stroke ?? markerColors.default;
  }
  const paints = createPaintCompiler(esc);
  const background = paints.paint(spec.canvas.background ?? "#fff", {x:0, y:0, w:width, h:height});
  const body = [];
  for (const item of [...spec.elements].sort((a, b) => Number(a.z ?? 0) - Number(b.z ?? 0))) {
    // Compile every supplied paint (including text runs); no invalid CSS fill leaks out.
    for (const key of ["fill", "stroke"]) {
      if (item[key] !== undefined) item[key] = paints.paint(item[key], item);
    }
    for (const run of item.runs ?? []) {
      if (run.fill !== undefined) run.fill = paints.paint(run.fill, item);
    }
    if (item.type === "rect") {
      body.push(`<rect id="${esc(item.id)}" x="${item.x}" y="${item.y}" width="${item.w}" height="${item.h}" rx="${item.rx ?? 0}" fill="${esc(item.fill ?? "none")}" stroke="${esc(item.stroke ?? "none")}" stroke-width="${item.strokeWidth ?? 0}"${rectDashAttribute(item.dash)}/>`);
    } else if (item.type === "ellipse") {
      body.push(`<ellipse id="${esc(item.id)}" cx="${Number(item.x) + Number(item.w) / 2}" cy="${Number(item.y) + Number(item.h) / 2}" rx="${Number(item.w) / 2}" ry="${Number(item.h) / 2}" fill="${esc(item.fill ?? "none")}" stroke="${esc(item.stroke ?? "none")}" stroke-width="${item.strokeWidth ?? 0}"/>`);
    } else if (item.type === "text") {
      body.push(textSvg(item));
    } else if (item.type === "image") {
      const href = await imageDataUri(item.src, baseDir);
      body.push(`<image id="${esc(item.id)}" href="${href}" x="${item.x}" y="${item.y}" width="${item.w}" height="${item.h}" preserveAspectRatio="${item.fit === "cover" ? "xMidYMid slice" : "xMidYMid meet"}"/>`);
    } else if (item.type === "connector") {
      body.push(`<path id="${esc(item.id)}" d="${pathFromPoints(item.points)}" fill="none" stroke="${esc(item.stroke ?? "#333")}" stroke-width="${item.strokeWidth ?? 3}" stroke-linejoin="round" stroke-linecap="round"${item.dash ? ` stroke-dasharray="${esc(item.dash)}"` : ""}${item.arrow === true ? ` marker-end="url(#arrow-${esc(item.marker ?? "default")})"` : ""}/>`);
    } else if (item.type === "tokenRow") {
      for (let index = 0; index < Number(item.count); index += 1) {
        const x = Number(item.x) + index * (Number(item.size) + Number(item.gap ?? 8));
        if (item.shape === "circle") {
          body.push(`<circle id="${esc(item.id)}-${index + 1}" cx="${x + Number(item.size) / 2}" cy="${Number(item.y) + Number(item.size) / 2}" r="${Number(item.size) / 2}" fill="${esc(item.fill)}" stroke="${esc(item.stroke ?? item.fill)}" stroke-width="${item.strokeWidth ?? 1}"/>`);
        } else {
          body.push(`<rect id="${esc(item.id)}-${index + 1}" x="${x}" y="${item.y}" width="${item.size}" height="${item.size}" rx="${item.rx ?? 4}" fill="${esc(item.fill)}" stroke="${esc(item.stroke ?? item.fill)}" stroke-width="${item.strokeWidth ?? 1}"/>`);
        }
      }
    } else if (item.type === "polygon") {
      body.push(`<polygon id="${esc(item.id)}" points="${item.points.map(point => point.join(",")).join(" ")}" fill="${esc(item.fill ?? "none")}" stroke="${esc(item.stroke ?? "none")}" stroke-width="${item.strokeWidth ?? 0}"/>`);
    } else {
      throw new Error(`Unsupported SceneSpec element type: ${item.type} (${item.id})`);
    }
  }
  const markers = Object.entries(markerColors).map(([id, color]) => `<marker id="arrow-${esc(id)}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="${esc(paints.paint(color))}"/></marker>`).join("");
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}"><defs>${markers}${paints.definitions.join("")}</defs><rect x="0" y="0" width="${width}" height="${height}" fill="${esc(background)}"/>${body.join("")}</svg>\n`;
  await fs.mkdir(path.dirname(outputPath), { recursive: true });
  const temporary = `${outputPath}.${process.pid}.tmp`;
  try {
    await fs.writeFile(temporary, svg, "utf8");
    await fs.rename(temporary, outputPath);
  } finally { await fs.rm(temporary, { force: true }); }
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const [, , specPath, outputPath] = process.argv;
  if (!specPath || !outputPath) throw new Error("Usage: node procedural_scene_renderer.mjs <scene.json> <output.svg>");
  await renderScene(path.resolve(specPath), path.resolve(outputPath));
}
