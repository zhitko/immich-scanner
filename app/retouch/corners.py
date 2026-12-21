"""Opt-in border damage repair and texture-preserving edge tone correction."""

import cv2
import numpy as np

from app.imaging.io import as_byte_rgb, as_float_rgb


def _edge_views(image: np.ndarray) -> tuple[np.ndarray, ...]:
    """Rows follow the edge; columns point inward, in every orientation."""
    return image, image[:, ::-1], image.swapaxes(0, 1), image[::-1].swapaxes(0, 1)


def _sample(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(1.0, 1024 / max(h, w))
    if scale == 1:
        return as_float_rgb(image)
    return cv2.resize(
        as_float_rgb(image), (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )


def corner_context(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Mirror clean context and holes together so LaMa fills inside a tile.

    Without the mirrored holes, padding presents a copy of the damage as valid
    context. Without padding, border-only repairs can produce dark streaks.
    """
    # At scan resolution a tile may contain only damage and a sliver of sky.
    # Give the model a wider scene view; only masked pixels use its output.
    scale = min(1.0, 1536 / max(image.shape[:2]))
    if scale < 1:
        size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0
    pad = max(32, (512 - min(image.shape[:2]) + 1) // 2)
    return (
        cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REFLECT),
        cv2.copyMakeBorder(mask.astype(np.uint8), pad, pad, pad, pad,
                           cv2.BORDER_REFLECT).astype(bool),
        pad,
    )


def blend_corner_fill(image: np.ndarray, filled: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Restore source dimensions and use model pixels only inside the repair margin."""
    h, w = image.shape[:2]
    original_mask = mask
    mask = _validated_fill_mask(image, filled, mask)
    if not mask.any():
        return image.copy()
    filled = cv2.resize(np.nan_to_num(filled), (w, h), interpolation=cv2.INTER_LINEAR)
    radius = max(2, round(max(h, w) / 1536 * 2))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    expanded = cv2.dilate(mask.astype(np.uint8), kernel).astype(np.float32)
    soft = cv2.GaussianBlur(expanded, (0, 0), max(1, radius / 2))
    soft[mask] = 1
    soft[original_mask & ~mask] = 0
    return image * (1 - soft[..., None]) + filled * soft[..., None]


def _fill_features(rgb: np.ndarray) -> np.ndarray:
    """Brightness and chroma: a red blotch can have plausible luminance."""
    return np.column_stack((rgb.mean(1), rgb[:, 0] - rgb[:, 1], rgb[:, 2] - rgb[:, 1]))


def _validated_fill_mask(image: np.ndarray, filled: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Reject a bad fill as a unit, without vetoing repairs at other corners."""
    size = filled.shape[1], filled.shape[0]
    source = cv2.resize(image, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    holes = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8))
    keep = np.zeros(count, bool)
    radius = max(5, round(min(holes.shape) * .02))
    for label in range(1, count):
        x, y, w, h, _ = stats[label]
        roi = np.s_[max(0, y - radius):y + h + radius, max(0, x - radius):x + w + radius]
        region = labels[roi] == label
        distance = cv2.distanceTransform((~region).astype(np.uint8), cv2.DIST_L2, 3)
        ring = (distance > 1) & (distance <= radius) & ~holes[roi]
        if not ring.any():
            continue
        reference = source[roi][ring]
        proposal = filled[roi][region].astype(np.float32)
        low, high = np.percentile(_fill_features(reference), [1, 99], axis=0)
        values = _fill_features(proposal)
        tolerance = np.array([28, 18, 18])
        outlier = np.any((values < low - tolerance) | (values > high + tolerance), axis=1)
        if not np.isfinite(values).all() or outlier.mean() > .03:
            continue
        # A sharp new seam can still be inside the range of a busy scene.
        seam = (distance > 0) & (distance <= 1.5) & ~holes[roi]
        if seam.any():
            kernel = np.ones((3, 3), np.float32)
            weight = cv2.filter2D(region.astype(np.float32), -1, kernel)[seam]
            adjacent = cv2.filter2D(filled[roi] * region[..., None], -1, kernel)[seam]
            jump = np.abs(adjacent / weight[:, None] - source[roi][seam]).mean(1)
            if np.mean(jump > 42) > .2:
                continue
        keep[label] = True
    accepted = cv2.resize(
        keep[labels].astype(np.uint8), mask.shape[::-1], interpolation=cv2.INTER_NEAREST
    )
    return mask & accepted.astype(bool)


def _opaque_strip(view: np.ndarray, candidate: np.ndarray, short: int) -> np.ndarray:
    """A paper strip has a quiet surface and a distinct inner boundary.

    Measure the unsmoothed scene along the edge: averaging across columns
    first can make an arcade, a staircase or fur look like blank paper.
    """
    depth = min(view.shape[1], max(8, round(short * .1)))
    gray = view[:, :depth].mean(2)
    rows = np.arange(len(view))
    width = candidate[:, :depth].sum(1).astype(int)
    # Look for a step close to the proposed boundary, not at a distant object.
    pos = np.arange(depth - 1)[None, :]
    steps = gray[:, :-1] - gray[:, 1:]
    near = np.abs(pos - (width[:, None] - 2)) <= max(2, round(short * .006))
    jump = np.where(near, steps, 0).max(1)
    core = np.arange(depth)[None, :] < np.maximum(1, width[:, None] * .65)
    span = np.ptp(np.where(core, gray, gray[:, :1]), axis=1)
    level = gray[rows, np.minimum(width // 3, depth - 1)]
    window = max(5, round(short * .025))
    kernel = np.ones((window, 1), np.uint8)
    spread = cv2.morphologyEx(level[:, None], cv2.MORPH_GRADIENT, kernel).ravel()
    quiet = (span < 12) & (spread < 16)
    strong = (jump > 24) & quiet & (level > 205)
    # Near-uniform scanner stock can have a weak colour-only boundary.
    weak = (width <= max(3, short * .03)) & (span < 2) & (spread < 3) & (jump < 24)
    # Only bridge a gap when the surface is still uniform across its depth.
    weak = cv2.morphologyEx(weak.astype(np.uint8)[:, None], cv2.MORPH_CLOSE,
                            np.ones((2 * window + 1, 1), np.uint8)).ravel().astype(bool)
    supported = (strong | weak) & (width > 0)
    run = max(3, round(short * .045))
    support = cv2.blur(supported.astype(np.float32)[:, None], (1, run)).ravel()
    # A bright paper rim can taper to a few pixels or curve at a corner.
    # Require a consistent rim over a long run before relaxing the step test.
    rim = (gray[:, 0] > 185) & (gray[:, 0] - gray[:, -1] > 30) & (width > 0)
    accepted = (support > .55) & (quiet | (span < 2))
    # A short run of white fur or clothing may meet the local test but
    # cannot establish a scanner rim across the side on its own.
    if np.mean(supported) < .10:
        accepted[:] = False
    if rim.mean() > .55:
        flat_stock = (level > 225) & (span < 16) & (spread < 12)
        narrow = (width <= .025 * short) & (gray[:, 0] - gray[:, 6] > 30)
        accepted |= flat_stock | narrow | ((level > 200) & quiet & rim)
        # Follow a confirmed pale rim into a rounded worn corner. The
        # detector's width can include the entire soft transition there.
        reference = np.median(gray[rim, 0])
        if reference > 205:
            limit = np.minimum(width, round(short * .08))
            paper = (gray > reference - 20) & (np.arange(depth) < limit[:, None])
            contiguous = np.logical_and.accumulate(paper, axis=1)
            result = candidate & accepted[:, None]
            result[:, :depth] |= contiguous.astype(np.uint8)
            # A rounded rim can lose its reference band at the very end.
            # Do not leave a sliver of damaged paper as context for LaMa.
            reach = max(2, round(short * .025))
            for edge, tones in ((result, gray), (result[::-1], gray[::-1])):
                if np.mean(edge[:reach, 0]) < .5:
                    continue
                surface = tones[:reach] > reference - 35
                edge[:reach, :depth] |= np.logical_and.accumulate(surface, axis=1).astype(
                    np.uint8
                )
                # A broad curve with a soft transition needs clean context
                # beyond the halo. Do not expand a sharp, straight border.
                length = round(short * .23)
                widths = edge[:length, :depth].sum(1).astype(int)
                tip = np.median(widths[:reach])
                if tip < short * .04 or tip < 2 * np.median(widths[-reach:]):
                    continue
                outside = tones[np.arange(length), np.minimum(widths, depth - 1)]
                if np.mean((widths > 0) & (outside > reference - 40)) < .5:
                    continue
                pad = max(2, round(short * .018))
                kernel = np.ones((pad + 1, 2 * pad + 1), np.uint8)
                edge[:length, :depth] = cv2.dilate(edge[:length, :depth], kernel)
            return result
    return candidate & accepted[:, None]


def _frame_width(view: np.ndarray, short: int) -> int:
    """A scanner rim is thin, straight and consistent along almost the whole side."""
    limit = max(1, round(short * .012))
    depth = max(2, round(short * .03))
    reference = max(depth + 2, round(short * .06))
    gray = view[:, :reference].mean(2)
    baseline = np.median(gray[:, depth:], axis=1)
    band = gray[:, :limit]
    delta = band - baseline[:, None]
    dark = np.mean(delta < -22, axis=0) > .85
    white = (np.mean(delta > 30, axis=0) > .85) & (np.median(band, axis=0) > 210)
    # Ignore crossing borders at either end when estimating uniformity.
    low, high = np.percentile(band, [5, 95], axis=0)
    hits = np.flatnonzero((dark | white) & (high - low < 36))
    if not len(hits):
        return 0
    # Follow the antialiased transition until most lines have returned to
    # scene brightness. A pale chip behind a dark rim also counts as recovery.
    last = int(hits[-1])
    sign = -1 if dark[last] else 1
    for end in range(last + 1, limit + 2):
        # White paper that widens into a worn corner belongs to damage repair.
        if np.mean(sign * (gray[:, end] - baseline) > 18) < (.2 if sign < 0 else .05):
            # Skip the antialiased lip of a soft scanner line. Reflecting
            # that lip would turn it into a visible seam inside the photo.
            if high[last] - low[last] > 3:
                end += max(1, round(short * .0025))
            return end
    return 0  # Broad bright or dark scene content.


def remove_scanner_frame(image: np.ndarray) -> np.ndarray:
    """Reflect neighbouring scan pixels into the frame without cropping or LaMa."""
    if min(image.shape[:2]) < 64:
        return image.copy()
    sample = _sample(image)
    short = min(sample.shape[:2])
    result = image.copy()
    if short < 32:
        return result
    for view, target in zip(_edge_views(sample), _edge_views(result), strict=True):
        width = _frame_width(view, short)
        if width:
            size = round(width * target.shape[1] / view.shape[1])
            target[:, :size] = target[:, size:2 * size][:, ::-1]
    return result


def _border_mask(sample: np.ndarray, frames: list[int]) -> np.ndarray:
    """Select damaged paper strips, excluding straight scanner frames."""
    short = min(sample.shape[:2])
    result = np.zeros(sample.shape[:2], np.uint8)
    for view, target, frame in zip(_edge_views(sample), _edge_views(result), frames, strict=True):
        interior = view[:, frame:]
        strip = _bright_edge_strip(interior, short)
        target[:, frame:] |= _opaque_strip(interior, strip, short)
    return result


def _bright_edge_strip(view: np.ndarray, short: int) -> np.ndarray:
    """Follow a confirmed pale strip to its local return to interior tones.

    Wider reference bands avoid estimating the scene from damaged paper. Each
    row must start at the outer edge and stop at the first tonal recovery;
    disconnected highlights cannot extend the repair into the scene.
    """
    result = np.zeros(view.shape[:2], np.uint8)
    reach = max(4, round(short * 0.12))
    smooth = cv2.GaussianBlur(view[:, :reach], (1, 0), sigmaX=0,
                              sigmaY=max(1, short * 0.012))
    entry = max(2, round(short * 0.012))
    for fraction in (0.03, 0.05, 0.08):
        depth = max(3, round(short * fraction))
        stop = min(reach, max(depth + 2, round(depth * 1.5)))
        base = np.median(smooth[:, depth:stop], axis=1)
        excess = np.min(smooth[:, :depth] - base[:, None], axis=2)
        core = (excess > 14) & (smooth[:, :depth].mean(axis=2) > 165)
        weak = excess > 5
        strip = np.zeros_like(core, np.uint8)
        for y in range(len(view)):
            seeds = np.flatnonzero(core[y, :entry])
            if not len(seeds):
                continue
            start = int(seeds[0])
            gaps = np.flatnonzero(~weak[y, start:])
            if not len(gaps):
                continue  # Damage or scenery continues beyond the supported width.
            end = start + int(gaps[0])
            if end >= 2:
                strip[y, :end + 1] = 1
        count, labels, stats, _ = cv2.connectedComponentsWithStats(strip)
        for label in range(1, count):
            width = stats[label, cv2.CC_STAT_WIDTH]
            length = stats[label, cv2.CC_STAT_HEIGHT]
            # A snow wedge merely crossing an edge is not a sustained strip.
            if length >= max(short * 0.10, width * 4):
                result[:, :depth][labels == label] = 1
    # A pale scanner strip may raise channels unequally on a color-faded
    # print. Require a long continuous strip for this weaker, narrow test.
    depth = max(3, round(short * 0.03))
    base = np.median(smooth[:, depth:round(depth * 1.5)], axis=1)
    delta = smooth[:, :depth] - base[:, None]
    core = ((delta.mean(axis=2) > 6) & (delta.max(axis=2) > 12)
            & (delta.min(axis=2) > -4) & (smooth[:, :depth].mean(axis=2) > 155))
    weak = ((delta.mean(axis=2) > 3) & (delta.max(axis=2) > 6)
            & (delta.min(axis=2) > -6))
    strip = np.zeros_like(core, np.uint8)
    for y in range(len(view)):
        seeds = np.flatnonzero(core[y, :entry])
        if not len(seeds):
            continue
        start = int(seeds[0])
        gaps = np.flatnonzero(~weak[y, start:])
        if len(gaps):
            strip[y, :start + int(gaps[0]) + 1] = 1
    count, labels, stats, _ = cv2.connectedComponentsWithStats(strip)
    if np.mean(strip.any(axis=1)) >= 0.25:
        accepted = np.zeros_like(strip)
        for label in range(1, count):
            if stats[label, cv2.CC_STAT_HEIGHT] >= len(view) * 0.06:
                accepted[labels == label] = 1
        # The same physical strip can lose contrast over bright sky. Bridge
        # bounded gaps between confirmed segments using their measured widths,
        # never extrapolate a strip into an unsupported part of the edge.
        rows = np.flatnonzero(accepted.any(axis=1))
        widths = accepted.sum(axis=1)
        for left, right in zip(rows[:-1], rows[1:], strict=True):
            if 1 < right - left <= len(view) * 0.25:
                for y in range(left + 1, right):
                    width = round(float(np.interp(y, [left, right], widths[[left, right]])))
                    accepted[y, :width] = 1
        result[:, :depth] |= accepted
    return result


def normalize_edge_fade(image: np.ndarray, strength: int = 100) -> np.ndarray:
    """Subtract a bounded, smooth edge veil while retaining local texture.

    Fit RGB shadow/midtone profiles to a linear scene trend plus a decaying
    edge term. A linear sky gradient alone is insufficient evidence. The
    correction is additive, opt-in, and fades to zero in the image interior.
    """
    if min(image.shape[:2]) < 64:
        return image.copy()
    sample = _sample(image)
    short = min(sample.shape[:2])
    if short < 32:
        return image.copy()
    depth = max(12, round(short * 0.25))
    skip = max(2, round(short * 0.015))
    step = max(8, round(short * 0.08))
    field = np.zeros_like(sample)
    weight = np.zeros(sample.shape[:2], np.float32)
    for view, output, weights in zip(
        _edge_views(sample), _edge_views(field), _edge_views(weight), strict=True
    ):
        distance = np.arange(depth, dtype=np.float32) / short
        x = distance[skip:]
        linear = np.column_stack([np.ones_like(x), x])
        for y in range(0, len(view), step):
            lo, hi = max(0, y - step), min(len(view), y + 2 * step)
            profiles = np.percentile(view[lo:hi, :depth], [20, 50], axis=0).mean(axis=0)
            observed = profiles[skip:]
            trend = linear @ np.linalg.lstsq(linear, observed, rcond=None)[0]
            linear_error = float(np.mean((observed - trend) ** 2))
            best = None
            for decay in (0.025, 0.05, 0.08):
                design = np.column_stack([linear, np.exp(-x / decay)])
                coefficients = np.linalg.lstsq(design, observed, rcond=None)[0]
                amplitude = coefficients[2]
                error = float(np.mean((observed - design @ coefficients) ** 2))
                if (amplitude.min() < -3 or np.sum(amplitude > 6) < 2
                        or amplitude.max() > 65 or linear_error < 1
                        or error > linear_error * 0.65 or error > 16):
                    continue
                if best is None or error < best[0]:
                    best = error, decay, np.clip(amplitude, 0, 40)
            if best is None:
                continue
            _, decay, amplitude = best
            taper = np.exp(-distance / decay) * (1 - distance / distance[-1]) ** 2
            correction = taper[:, None] * amplitude[None] * 0.85
            rows = np.arange(lo, hi)
            ramp = np.maximum(0, 1 - np.abs(rows - (y + step / 2)) / (1.5 * step))
            output[lo:hi, :depth] += ramp[:, None, None] * correction[None]
            weights[lo:hi, :depth] += ramp[:, None]
    field /= np.maximum(weight[..., None], 1)
    field = cv2.GaussianBlur(field, (0, 0), max(1, short * 0.012))
    # Strongly red-faded prints can also have a broad loss of that cast along
    # one edge. Require both G and B to rise relative to R in most independent
    # edge segments. Shared scene brightness (snow/sky) cancels in these
    # differences. This is still a faded-print assumption, bounded below.
    field = np.maximum(field, _red_edge_veil(sample))
    field = np.maximum(field, _narrow_edge_veil(sample))
    field = np.maximum(field, _strip_veil(sample))
    field *= strength / 100
    h, w = image.shape[:2]
    correction = cv2.resize(field, (w, h), interpolation=cv2.INTER_LINEAR)
    result = np.clip(as_float_rgb(image) - correction, 0, 255)
    return as_byte_rgb(result) if image.dtype == np.uint8 else result


def _strip_veil(sample: np.ndarray) -> np.ndarray:
    """Estimate a shared RGB light leak, including peaks just inside the edge.

    Independent sections must agree on the excess. Subtract a smooth profile
    rather than replacing pixels; retain the scene's high-frequency detail.
    """
    short = min(sample.shape[:2])
    field = np.zeros_like(sample)
    depth = round(short * .20)
    if depth < 24:
        return field
    end = round(depth * .65)
    for view, target in zip(_edge_views(sample), _edge_views(field), strict=True):
        profiles = np.array([np.median(part, axis=0)
                             for part in np.array_split(view[:, :depth], 12)])
        delta = profiles - np.median(profiles[:, end:], axis=1, keepdims=True)
        profile = np.median(delta, axis=0)
        smooth = cv2.GaussianBlur(profile[None], (0, 1), max(1, short * .008))[0]
        light = smooth.mean(1)
        peak = int(light[:end].argmax())
        if peak > depth * .45 or light[peak] < 14:
            continue
        # Reject linear sky gradients, isolated highlights and staircase-like
        # profiles. A detached peak needs a sustained rise on its outer side.
        if light[end - 1] > .22 * light[peak] or np.diff(light[peak:end]).clip(0).sum() > 5:
            continue
        if np.mean(delta[:, peak].mean(1) > light[peak] * .45) < .83:
            continue
        colored = np.ptp(smooth[peak]) > 8 and np.min(smooth[peak]) > 5
        detached = peak > depth * .12 and light[peak] - light[0] > 3
        dark_print = light[peak] > 75 and np.median(profiles[:, end:]) < 95
        # A neutral leak should decay smoothly from the boundary and flatten
        # well before the reference strip. Reject linear sky and abrupt steps.
        neutral = (
            peak <= depth * .05 and light[peak] >= 20
            and light[end // 2] < .45 * light[peak]
            and light[end - 1] < .14 * light[peak]
            and np.mean(delta[:, peak].mean(1) > light[peak] * .45) >= .9
            and np.min(np.diff(light[:end])) > -.09 * light[peak]
        )
        if not (colored or detached or dark_print or neutral):
            continue
        # Avoid interpreting an abrupt paper boundary or a broad bright sky
        # as a veil. Limit the correction even for severely washed-out prints.
        if np.min(np.diff(light[:end])) < -light[peak] * .22:
            continue
        taper = np.clip((end - np.arange(end)) / (depth * .2), 0, 1)
        if neutral and not colored:
            correction = np.clip(light[:end, None] * .94, 0, 55) * taper[:, None]
        else:
            correction = np.clip(smooth[:end] * .8, 0, 40) * taper[:, None]
        # A dark silhouette crossing the band must not be clipped to black.
        floor = cv2.GaussianBlur(view[:, :end], (0, 0), max(1, short * .006))
        correction = np.minimum(correction[None], floor * .45)
        target[:, :end] = np.maximum(target[:, :end], correction)
    return field


def _narrow_edge_veil(sample: np.ndarray) -> np.ndarray:
    """Normalize faint strips too subtle for destructive inpainting.

    Use a near-edge exponential plus a linear scene trend. Require the same
    positive veil across at least a quarter of the edge; isolated bright scene
    objects and linear sky gradients do not qualify.
    """
    short = min(sample.shape[:2])
    depth = max(16, round(short * 0.08))
    skip = max(1, round(short * 0.004))
    step = max(8, round(short * 0.08))
    distance = np.arange(depth, dtype=np.float32) / short
    x = distance[skip:]
    linear = np.column_stack([np.ones_like(x), x])
    field = np.zeros_like(sample)
    for view, target in zip(_edge_views(sample), _edge_views(field), strict=True):
        estimates = []
        for y in range(0, len(view), step):
            lo, hi = max(0, y - step), min(len(view), y + 2 * step)
            observed = np.median(view[lo:hi, skip:depth], axis=0)
            error0 = np.mean((observed - linear @ np.linalg.lstsq(
                linear, observed, rcond=None)[0]) ** 2)
            best = None
            for decay in (0.006, 0.012, 0.02):
                design = np.column_stack([linear, np.exp(-x / decay)])
                coefficients = np.linalg.lstsq(design, observed, rcond=None)[0]
                amplitude = coefficients[2]
                error = float(np.mean((observed - design @ coefficients) ** 2))
                if (amplitude.min() < 2 or amplitude.max() > 60
                        or error0 < 0.5 or error > error0 * 0.5 or error > 5):
                    continue
                if best is None or error < best[0]:
                    best = error, decay, np.clip(amplitude, 0, 30)
            estimates.append((y, lo, hi, best))
        if sum(item[3] is not None for item in estimates) < len(estimates) * 0.25:
            continue
        weights = np.zeros(view.shape[:2], np.float32)
        correction = np.zeros_like(view)
        for y, lo, hi, best in estimates:
            rows = np.arange(lo, hi)
            ramp = np.maximum(0, 1 - np.abs(rows - (y + step / 2)) / (1.5 * step))
            weights[lo:hi, :depth] += ramp[:, None]
            if best is None:
                continue
            _, decay, amplitude = best
            taper = np.exp(-distance / decay) * (1 - distance / distance[-1]) ** 2
            correction[lo:hi, :depth] += ramp[:, None, None] * taper[None, :, None] * amplitude
        target[:] = np.maximum(target, correction / np.maximum(weights[..., None], 1))
    return cv2.GaussianBlur(field, (0, 0), max(1, short * 0.008))


def _red_edge_veil(sample: np.ndarray) -> np.ndarray:
    field = np.zeros_like(sample)
    short = min(sample.shape[:2])
    margin = max(1, round(short * 0.05))
    interior = sample[margin:-margin, margin:-margin]
    low, high = np.percentile(interior.reshape(-1, 3), [2, 98], axis=0)
    red = interior[..., 0] - interior[..., 1:].mean(axis=2)
    if (np.mean(high - low) > 110 or np.median(red) < 20
            or np.mean(red > 15) < 0.8):
        return field
    depth = max(12, round(short * 0.30))
    near = slice(max(1, round(short * 0.02)), max(2, round(short * 0.06)))
    far = slice(round(short * 0.22), depth)
    for view, target in zip(_edge_views(sample), _edge_views(field), strict=True):
        chroma = view[:, :depth, 1:] - view[:, :depth, :1]
        profiles = np.array([np.median(row, axis=0) for row in np.array_split(chroma, 10)])
        baseline = np.median(profiles[:, far], axis=1)
        shifts = np.median(profiles[:, near], axis=1) - baseline
        supported = np.all(shifts > 6, axis=1)
        if np.mean(supported) < 0.8:
            continue
        profile = np.median(profiles - baseline[:, None], axis=0)
        profile = cv2.GaussianBlur(profile[None].astype(np.float32), (0, 1),
                                   sigmaX=max(1, short * 0.025))[0]
        # Suppress texture in the estimate; a veil must decay toward the interior.
        profile = np.maximum.accumulate(np.maximum(profile, 0)[::-1], axis=0)[::-1]
        x = np.arange(depth, dtype=np.float32) / (depth - 1)
        taper = 1 - x * x * (3 - 2 * x)
        correction = np.clip(profile, 0, 28) * taper[:, None] * 0.9
        target[:, :depth, 1:] = np.maximum(target[:, :depth, 1:], correction[None])
    return field


def light_corner_mask(image: np.ndarray) -> np.ndarray:
    """Find locally brighter paper damage, leaving broad highlights alone.

    Work at a bounded resolution so the geometry is independent of scan DPI.
    Corner chips need a strong bright core and a small footprint. Sustained
    narrow bright strips are also included. Broad
    fading is handled by a separate tonal correction, never by this fill mask.
    """
    height, width = image.shape[:2]
    empty = np.zeros((height, width), dtype=bool)
    if min(height, width) < 32:
        return empty
    scale = min(1.0, 1024 / max(height, width))
    working = as_byte_rgb(image)
    if scale < 1:
        working = cv2.resize(
            working, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA
        )
    h, w = working.shape[:2]
    short = min(h, w)
    if short < 16:
        return empty
    extent = max(8, round(short * 0.12))
    radius = max(3, round(short * 0.04))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    smooth = cv2.GaussianBlur(working.astype(np.float32), (3, 3), 0.6)
    # Require a rise in every channel, not just a saturated colored object.
    background = cv2.morphologyEx(smooth, cv2.MORPH_OPEN, kernel)
    excess = np.min(smooth - background, axis=2)
    light = cv2.cvtColor(smooth, cv2.COLOR_RGB2GRAY)
    core = (excess >= 18) & (light >= 170)
    frames = [_frame_width(view, short) for view in _edge_views(working)]
    mask = _border_mask(working.astype(np.float32), frames)
    edge = max(1, round(short * 0.006))
    reach = max(extent + 1, round(short * 0.4))
    for flip_y, flip_x in ((False, False), (False, True), (True, False), (True, True)):
        ys = slice(None, None, -1) if flip_y else slice(None)
        xs = slice(None, None, -1) if flip_x else slice(None)
        corner_light = light[ys, xs][:extent, :extent]
        threshold = max(150, float(np.percentile(corner_light, 90)) - 8)
        corner = (
            (excess[ys, xs][:reach, :reach] >= 6)
            & (light[ys, xs][:reach, :reach] >= threshold)
        ).astype(np.uint8)
        seeds = core[ys, xs][:reach, :reach]
        target = mask[ys, xs][:reach, :reach]
        count, labels, stats, _ = cv2.connectedComponentsWithStats(corner, connectivity=8)
        for label in range(1, count):
            x, y, cw, ch, area = stats[label]
            # A narrow worn edge can continue beyond the corner, but never into
            # the scene. Reject components clipped by the search window.
            compact = x + cw < extent and y + ch < extent
            strip = x + cw < short * 0.04 or y + ch < short * 0.04
            if not (compact or strip) or x + cw >= reach or y + ch >= reach:
                continue
            if min(x, y) >= edge or max(x, y) >= extent or area > extent * extent * 0.35:
                continue
            component = labels == label
            if area < 2 or not np.any(seeds & component):
                continue
            if not (component[:edge].any() or component[:, :edge].any()):
                continue
            # Textured objects touching the frame are not missing paper. A
            # genuine chip has a bright, nearly uniform interior, even when
            # the antialiased perimeter blends into a much darker background.
            inside = cv2.erode(component.astype(np.uint8), np.ones((3, 3), np.uint8))
            values = light[ys, xs][:reach, :reach]
            pixels = values[inside.astype(bool)] if inside.any() else values[component]
            if np.median(pixels) < 210 or np.std(pixels) > 12:
                continue
            # A smooth sky gradient can be bright and flat too. Require a
            # real discontinuity between the component and its neighbours.
            local = values[max(0, y-2):y+ch+2, max(0, x-2):x+cw+2]
            gradient = cv2.morphologyEx(local, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
            if np.max(gradient) < 32:
                continue
            target[component] = 1
    if not mask.any():
        return empty
    # Include the pale transition around damaged paper, so it cannot become
    # the model's reference color. Scale this margin with the scan dimensions.
    radius = max(1, round(short * 0.005))
    margin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    for target, frame in zip(_edge_views(mask), frames, strict=True):
        target[:, :frame] = 0
    mask = cv2.dilate(mask, margin)
    for target, frame in zip(_edge_views(mask), frames, strict=True):
        target[:, :frame] = 0
    return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
