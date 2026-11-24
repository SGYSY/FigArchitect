"""Conservative, local background removal for a declared transparent icon.

No model calls, recolouring, inpainting, or interior-white deletion. The input
stays immutable and only pixels proven to be boundary-connected background
lose alpha. All other RGB values are preserved byte-for-byte.
"""
from collections import deque
import hashlib
from pathlib import Path
import statistics

from PIL import Image


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _runs(values):
    changes = [i for i in range(1, len(values)) if values[i] != values[i - 1]]
    widths = [b - a for a, b in zip(changes, changes[1:])]
    if len(changes) < 6 or not widths:
        raise ValueError("No repeated background grid is proven")
    width = statistics.median(widths)
    if width < 4 or max(abs(x - width) for x in widths) > 2:
        raise ValueError("Irregular background grid is ambiguous")
    return width


def recover_alpha(source, destination, *, allow_checkerboard=False):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or destination.exists():
        raise ValueError("Alpha recovery requires a fresh destination and immutable input")
    original_sha = _sha(source)
    with Image.open(source) as raw:
        image = raw.convert("RGBA")
    width, height = image.size
    if min(width, height) < 64 or width * height > 16_000_000:
        raise ValueError("Icon dimensions exceed local proof scope")
    pixels = list(image.getdata())
    if min(p[3] for p in pixels) < 255:
        raise ValueError("Existing alpha is not replaced by a guessed matte")
    border = [pixels[x] for x in range(width)] + [pixels[(height - 1) * width + x] for x in range(width)]
    border += [pixels[y * width] for y in range(height)] + [pixels[y * width + width - 1] for y in range(height)]
    if any(max(p[:3]) - min(p[:3]) > 3 or min(p[:3]) < 205 for p in border):
        raise ValueError("Foreground touches border or background is not neutral and light")
    brightness = lambda p: sum(p[:3]) / 3
    low, high = min(map(brightness, border)), max(map(brightness, border))
    mode = "uniform_light_boundary"
    if high - low <= 8:
        bg = tuple(round(statistics.median(p[c] for p in border)) for c in range(3))
        if any(p[:3] != bg for p in border):
            raise ValueError("Almost-uniform border could contain shading; exact flat background required")
        candidate = [p[:3] == bg for p in pixels]
        proof = {"background_rgb": list(bg), "background_rgb_tolerance": 0}
    else:
        if not allow_checkerboard or not 12 <= high - low <= 60:
            raise ValueError("Nonuniform background is not an authorized periodic checkerboard")
        midpoint = (low + high) / 2
        top = [int(brightness(pixels[x]) > midpoint) for x in range(width)]
        left = [int(brightness(pixels[y * width]) > midpoint) for y in range(height)]
        cell_x, cell_y = _runs(top), _runs(left)
        if abs(cell_x - cell_y) > 2:
            raise ValueError("Background cells are not a square periodic checkerboard")
        colors = [statistics.median(brightness(p) for p in border if int(brightness(p) > midpoint) == c)
                  for c in (0, 1)]
        candidate = []
        for index, p in enumerate(pixels):
            x, y = index % width, index // width
            expected = top[x] ^ left[y] ^ top[0]
            candidate.append(max(p[:3]) - min(p[:3]) <= 3 and abs(brightness(p) - colors[expected]) <= 8)
        # Every outer edge must obey the same two-dimensional lattice.
        edge_indices = set(range(width)) | set(range((height - 1) * width, height * width))
        edge_indices |= {y * width for y in range(height)} | {y * width + width - 1 for y in range(height)}
        if any(not candidate[i] for i in edge_indices):
            raise ValueError("Periodic background proof fails at an outer edge")
        mode = "periodic_checkerboard_boundary_only"
        proof = {"cell_width": cell_x, "cell_height": cell_y, "neutral_levels": colors}
    seen = bytearray(width * height)
    queue = deque()
    for index in range(width * height):
        x, y = index % width, index // width
        if (x in (0, width - 1) or y in (0, height - 1)) and candidate[index]:
            seen[index] = 1
            queue.append(index)
    while queue:
        index = queue.popleft()
        x, y = index % width, index // width
        for adjacent in ((index - 1 if x else -1), (index + 1 if x < width - 1 else -1),
                         (index - width if y else -1), (index + width if y < height - 1 else -1)):
            if adjacent >= 0 and candidate[adjacent] and not seen[adjacent]:
                seen[adjacent] = 1
                queue.append(adjacent)
    if mode.startswith("periodic") and sum(c and not s for c, s in zip(candidate, seen)) > 32:
        raise ValueError("Enclosed checkerboard pixels cannot be safely distinguished from white detail")
    output = [(r, g, b, 0 if seen[i] else a) for i, (r, g, b, a) in enumerate(pixels)]
    alpha = Image.new("RGBA", image.size)
    alpha.putdata(output)
    bbox = alpha.getchannel("A").getbbox()
    if not bbox or bbox[0] < 3 or bbox[1] < 3 or bbox[2] > width - 3 or bbox[3] > height - 3:
        raise ValueError("Foreground is empty or lacks a proven safe border")
    destination.parent.mkdir(parents=True, exist_ok=True)
    alpha.save(destination, format="PNG")
    if _sha(source) != original_sha:
        destination.unlink(missing_ok=True)
        raise ValueError("Original image changed during alpha proof")
    return {"schema": "scifig-local-alpha-proof/v1", "method": mode, **proof,
            "source_sha256": original_sha, "output_sha256": _sha(destination),
            "width": width, "height": height, "removed_boundary_pixels": sum(seen),
            "foreground_rgb_preserved": True, "enclosed_white_preserved": True,
            "crop_or_scale": False, "model_calls_added": 0,
            "requires_new_render_and_current_critic": True}
