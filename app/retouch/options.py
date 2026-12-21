import re
from dataclasses import dataclass

from app.imaging.crop import crop_signature
from app.models import Region

# The denoise bit is optional. A saved token without it is the old combined
# "upscale and denoise" step, so that bit follows the upscale bit.
_TOKEN = re.compile(
    r"u([01])(?:d([01]))?f([01])c([01])s([01])(?:b([01])t([01]))?"
    r"(?:p([01])r([01])g([01])x([24]))?(?:m([01])e([01]))?(?:l(1)(?:a(50|125))?|l0)?$"
)
_RETOUCH_MARKER = "|retouch|"


@dataclass(frozen=True)
class RetouchOptions:
    upscale: bool = False
    denoise: bool = False
    faces: bool = False
    colorize: bool = False
    scratches: bool = False
    color_balance: bool = False
    contrast: bool = False
    dust: bool = False
    deblur: bool = False
    gentle_denoise: bool = False
    paper_mesh: bool = False
    paper_embossed: bool = False
    light_corners: bool = False
    output_scale: int = 4
    edge_strength: int = 100

    def any_selected(self) -> bool:
        return any(
            (
                self.upscale,
                self.denoise,
                self.faces,
                self.colorize,
                self.scratches,
                self.color_balance,
                self.contrast,
                self.dust,
                self.deblur,
                self.gentle_denoise,
                self.paper_mesh,
                self.paper_embossed,
                self.light_corners,
            )
        )


def options_from_region(region: Region) -> RetouchOptions:
    return RetouchOptions(
        upscale=bool(region.retouch_upscale),
        denoise=bool(region.retouch_denoise),
        faces=bool(region.retouch_faces),
        colorize=bool(region.retouch_colorize),
        scratches=bool(region.retouch_scratches),
        color_balance=bool(region.retouch_color_balance),
        contrast=bool(region.retouch_contrast),
        dust=bool(region.retouch_dust),
        deblur=bool(region.retouch_deblur),
        gentle_denoise=bool(region.retouch_gentle_denoise),
        paper_mesh=bool(region.retouch_paper_mesh),
        paper_embossed=bool(region.retouch_paper_embossed),
        light_corners=bool(region.retouch_light_corners),
        edge_strength=(region.retouch_edge_strength or 100)
        if region.retouch_light_corners else 100,
        output_scale=(region.retouch_output_scale or 4) if region.retouch_upscale else 4,
    )


def option_token(options: RetouchOptions) -> str:
    extra = ""
    if options.dust or options.deblur or options.gentle_denoise or (
        options.upscale and options.output_scale != 4
    ):
        extra = (
            f"p{int(options.dust)}r{int(options.deblur)}g{int(options.gentle_denoise)}"
            f"x{options.output_scale if options.upscale else 4}"
        )
    paper = (
        f"m{int(options.paper_mesh)}e{int(options.paper_embossed)}"
        if options.paper_mesh or options.paper_embossed else ""
    )
    corners = "l1" if options.light_corners else ""
    if corners and options.edge_strength != 100:
        corners += f"a{options.edge_strength}"
    return (
        f"u{int(options.upscale)}"
        f"d{int(options.denoise)}"
        f"f{int(options.faces)}"
        f"c{int(options.colorize)}"
        f"s{int(options.scratches)}"
        f"b{int(options.color_balance)}"
        f"t{int(options.contrast)}"
        f"{extra}"
        f"{paper}"
        f"{corners}"
    )


def options_from_token(token: str) -> RetouchOptions | None:
    match = _TOKEN.fullmatch(token)
    if match is None:
        return None
    upscale = match.group(1) == "1"
    denoise_bit = match.group(2)
    return RetouchOptions(
        upscale=upscale,
        denoise=upscale if denoise_bit is None else denoise_bit == "1",
        faces=match.group(3) == "1",
        colorize=match.group(4) == "1",
        scratches=match.group(5) == "1",
        color_balance=match.group(6) == "1",
        contrast=match.group(7) == "1",
        dust=match.group(8) == "1",
        deblur=match.group(9) == "1",
        gentle_denoise=match.group(10) == "1",
        output_scale=int(match.group(11) or 4),
        paper_mesh=match.group(12) == "1",
        paper_embossed=match.group(13) == "1",
        light_corners=match.group(14) == "1",
        edge_strength=int(match.group(15) or 100),
    )


def geometry_signature(region: Region) -> str:
    return crop_signature(
        region.center_x,
        region.center_y,
        region.width,
        region.height,
        region.angle_deg,
        region.quarter_turns,
    )


def expected_retouch_signature(region: Region) -> str:
    revision = "|scratch-v5" if region.retouch_scratches else ""
    if region.retouch_light_corners:
        revision += "|corners-v4"
    if region.retouch_contrast:
        revision += "|contrast-v3"
    if region.retouch_color_balance:
        revision += "|color-v4"
    if region.retouch_paper_mesh or region.retouch_paper_embossed:
        revision += "|paper-v1"
    return f"{geometry_signature(region)}{revision}|{option_token(options_from_region(region))}"


def content_signature(region: Region) -> str:
    base = geometry_signature(region)
    if region.upload_source == "retouch":
        return f"{base}{_RETOUCH_MARKER}{region.retouch_signature or ''}"
    return base


def stored_geometry(signature: str | None) -> str:
    if not signature:
        return ""
    if _RETOUCH_MARKER in signature:
        return signature.split(_RETOUCH_MARKER, 1)[0]
    return signature


def flags_restore_faces(signature: str | None) -> bool:
    if not signature:
        return False
    parsed = options_from_token(signature.rpartition("|")[2])
    return bool(parsed and parsed.faces)


def retouch_is_current(region: Region) -> bool:
    return region.retouch_status == "ready" and retouch_matches(region)


def sync_retouch_status(region: Region) -> None:
    """Mark a finished derivative stale when the crop or the switches no longer match."""

    if region.retouch_status in {"queued", "running"}:
        return
    if not region.retouch_signature and not region.retouch_path:
        return
    if retouch_matches(region):
        region.retouch_status = "ready"
        region.retouch_error = None
        return
    region.retouch_status = "stale"
    region.retouch_error = None
    if region.upload_source == "retouch":
        region.upload_source = "crop"


def retouch_matches(region: Region) -> bool:
    if not region.retouch_path or not region.retouch_signature:
        return False
    if region.retouch_signature == expected_retouch_signature(region):
        return True
    prefix, _separator, token = region.retouch_signature.rpartition("|")
    stored = options_from_token(token)
    geometry = geometry_signature(region)
    # A processing revision must not hide the derivative already sent to Immich.
    # Keep it usable only while that exact upload, crop, and selected steps match.
    if (
        region.immich_asset_id
        and region.uploaded_crop_signature
        == f"{geometry}{_RETOUCH_MARKER}{region.retouch_signature}"
        and prefix.split("|")[:6] == geometry.split("|")
        and stored == options_from_region(region)
    ):
        return True
    # Earlier masks either erased fabric or left crease edges unfilled. They
    # need regeneration even when the selected switches still match.
    if (region.retouch_scratches or region.retouch_contrast or region.retouch_color_balance
            or region.retouch_paper_mesh or region.retouch_paper_embossed
            or region.retouch_light_corners):
        return False
    # A derivative from before denoise was its own bit stays current when the
    # saved upscale bit still means both steps and the crop is unchanged.
    return stored == options_from_region(region) and prefix == geometry_signature(region)
