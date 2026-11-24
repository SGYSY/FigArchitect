// Scene paint values are compiled, never copied as CSS image functions into SVG fill.
function splitStops(value) {
  const parts = []; let depth = 0, start = 0;
  for (let i = 0; i < value.length; i++) {
    if (value[i] === '(') depth++;
    if (value[i] === ')') depth--;
    if (depth < 0) throw new Error('Unbalanced gradient');
    if (value[i] === ',' && depth === 0) { parts.push(value.slice(start, i).trim()); start = i + 1; }
  }
  if (depth !== 0) throw new Error('Unbalanced gradient');
  parts.push(value.slice(start).trim()); return parts;
}
export function parseGradient(value) {
  const match = /^linear-gradient\s*\((.*)\)$/i.exec(value.trim());
  if (!match) throw new Error(`Unsupported gradient paint: ${value}`);
  const parts = splitStops(match[1]);
  const directions = {'to top':0, 'to right':90, 'to bottom':180, 'to left':270};
  let angle = 180;
  if (parts[0] in directions) angle = directions[parts.shift()];
  else if (/^[+-]?(?:\d+\.?\d*|\.\d+)deg$/i.test(parts[0])) angle = parseFloat(parts.shift());
  // Deliberately bounded grammar: reject unsupported CSS rather than emit black panels.
  const stops = parts.map(part => {
    const m = /^(#[\da-f]{3,8}|[a-z]+|rgba?\([\d\s.,%]+\))(?:\s+([+-]?(?:\d+\.?\d*|\.\d+))%)?$/i.exec(part);
    if (!m || (m[1][0] === '#' && ![4,5,7,9].includes(m[1].length))) throw new Error(`Invalid gradient stop: ${part}`);
    if (/^[a-z]+$/i.test(m[1]) && !new Set(['black','silver','gray','white','maroon','red','purple','fuchsia','green','lime','olive','yellow','navy','blue','teal','aqua','orange','transparent']).has(m[1].toLowerCase())) throw new Error(`Unsupported gradient color: ${m[1]}; use hex or rgb`);
    return {color:m[1], offset:m[2] === undefined ? null : Number(m[2])/100};
  });
  if (stops.length < 2) throw new Error('A gradient requires at least two stops');
  stops[0].offset ??= 0; stops.at(-1).offset ??= 1;
  let previous = 0;
  for (const stop of stops) {
    if (stop.offset !== null) {
      if (stop.offset < 0 || stop.offset > 1 || !Number.isFinite(stop.offset)) throw new Error('Gradient offsets must be 0–100%');
      stop.offset = Math.max(previous, stop.offset); previous = stop.offset;
    }
  }
  for (let i = 1; i < stops.length - 1; i++) {
    if (stops[i].offset !== null) continue;
    let end = i; while (stops[end].offset === null) end++;
    const left = stops[i-1].offset, right = stops[end].offset, count = end-i+1;
    for (let j = i; j < end; j++) stops[j].offset = left + (right-left)*(j-i+1)/count;
    i = end;
  }
  return {angle, stops};
}
export function createPaintCompiler(escape) {
  const definitions = [];
  return {definitions, paint(value, bounds = {}) {
    const text = String(value);
    if (!/gradient|url\s*\(/i.test(text)) return text;
    const {angle, stops} = parseGradient(text);
    // Use user-space coordinates for non-square shapes to preserve CSS angles.
    const radians = angle * Math.PI / 180;
    const dx = Math.sin(radians), dy = -Math.cos(radians);
    const w = Number(bounds.w ?? 1), h = Number(bounds.h ?? 1);
    const x = Number(bounds.x ?? 0), y = Number(bounds.y ?? 0);
    const userSpace = [w,h,x,y].every(Number.isFinite) && w > 0 && h > 0 && bounds.w !== undefined && bounds.h !== undefined;
    const width = userSpace ? w : 1, height = userSpace ? h : 1;
    const cx = userSpace ? x+w/2 : .5, cy = userSpace ? y+h/2 : .5;
    const extent = Math.abs(dx)*width + Math.abs(dy)*height;
    const id = `scene-gradient-${definitions.length}`;
    definitions.push(`<linearGradient id="${id}" gradientUnits="${userSpace ? "userSpaceOnUse" : "objectBoundingBox"}" x1="${cx-dx*extent/2}" y1="${cy-dy*extent/2}" x2="${cx+dx*extent/2}" y2="${cy+dy*extent/2}">${stops.map(s => `<stop offset="${s.offset}" stop-color="${escape(s.color)}"/>`).join('')}</linearGradient>`);
    return `url(#${id})`;
  }};
}
