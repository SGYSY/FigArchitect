// Input is the exact SVG delivered to the user; never redraw from SceneSpec.
const fs = require('node:fs');
const sharp = require('sharp');

(async () => {
  const [source, output] = process.argv.slice(2);
  if (!source || !output) throw new Error('Usage: node rasterize_svg.cjs input.svg output.png');
  // 72 dpi preserves SVG pixel dimensions. Keep alpha; the observer may choose
  // its background without changing glyphs, markers, clipping or transforms.
  const result = await sharp(fs.readFileSync(source), {
    density: 72, limitInputPixels: 100000000,
  }).png().toFile(output);
  process.stdout.write(JSON.stringify({
    engine: 'sharp/librsvg', versions: sharp.versions,
    width: result.width, height: result.height, channels: result.channels,
  }) + '\n');
})().catch(error => { process.stderr.write(error.message + '\n'); process.exitCode = 1; });
