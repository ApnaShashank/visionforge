from __future__ import annotations

import hashlib
import io
import struct
import uuid
from pathlib import Path
from typing import Optional

from PIL import Image as PILImage
from PIL import ImageOps


# ---------------------------------------------------------------------------
# Magic bytes for image format detection
# ---------------------------------------------------------------------------
MAGIC_BYTES: dict[str, bytes] = {
    "jpeg": b"\xff\xd8\xff",
    "png":  b"\x89PNG",
    "webp": b"RIFF",
    "tiff": b"\x49\x49\x2A\x00",   # little-endian TIFF
    "bmp":  b"BM",
}

ALLOWED_FORMATS = set(MAGIC_BYTES.keys())
ALLOWED_MIME_TYPES = {
    "image/jpeg", "image/jpg", "image/png",
    "image/webp", "image/tiff", "image/bmp",
}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate_image_bytes(data: bytes) -> tuple[bool, str]:
    """
    Validate raw image bytes against magic bytes.
    Returns (is_valid, format_name).
    """
    for fmt, magic in MAGIC_BYTES.items():
        if data[:len(magic)] == magic:
            return True, fmt
    return False, "unknown"


def compute_md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


# ---------------------------------------------------------------------------
# EXIF orientation fix
# ---------------------------------------------------------------------------
def fix_exif_orientation(image: PILImage.Image) -> tuple[PILImage.Image, int]:
    """
    Apply EXIF orientation so the image is always upright.
    Returns (corrected_image, original_exif_code).
    Code 1 = no rotation needed.
    """
    exif_orientation = 1
    try:
        exif = image._getexif()  # type: ignore[attr-defined]
        if exif:
            # EXIF tag 0x0112 = Orientation
            exif_orientation = exif.get(0x0112, 1)
    except Exception:
        pass

    corrected = ImageOps.exif_transpose(image)
    return corrected, exif_orientation


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------
def normalize_image(image: PILImage.Image) -> tuple[PILImage.Image, str]:
    """
    Convert image to canonical RGB uint8.
    Returns (normalized_image, original_color_space).
    """
    color_space = image.mode
    if image.mode == "RGBA":
        background = PILImage.new("RGB", image.size, (255, 255, 255))
        background.paste(image, mask=image.split()[3])
        image = background
    elif image.mode != "RGB":
        image = image.convert("RGB")
    return image, color_space


# ---------------------------------------------------------------------------
# Thumbnail generation
# ---------------------------------------------------------------------------
def generate_thumbnail(image: PILImage.Image, size: int) -> bytes:
    """Generate a square-cropped WebP thumbnail."""
    thumb = image.copy()
    thumb.thumbnail((size, size), PILImage.LANCZOS)
    buf = io.BytesIO()
    thumb.save(buf, format="WEBP", quality=85, optimize=True)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Inference resize
# ---------------------------------------------------------------------------
def resize_for_inference(image: PILImage.Image, max_side: int = 1280) -> PILImage.Image:
    """Resize image so the longest side is max_side, preserving aspect ratio."""
    w, h = image.size
    if max(w, h) <= max_side:
        return image
    scale = max_side / max(w, h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    return image.resize((new_w, new_h), PILImage.LANCZOS)


# ---------------------------------------------------------------------------
# S3 key generation
# ---------------------------------------------------------------------------
def make_s3_key(prefix: str, dataset_id: uuid.UUID, image_id: uuid.UUID, filename: str) -> str:
    """Generate a deterministic S3 key for an image file."""
    suffix = Path(filename).suffix.lower() or ".jpg"
    return f"{prefix}/{dataset_id}/{image_id}/original{suffix}"


def make_thumbnail_s3_key(dataset_id: uuid.UUID, image_id: uuid.UUID, size: int) -> str:
    return f"thumbnails/{dataset_id}/{image_id}/thumb_{size}.webp"


def make_inference_s3_key(dataset_id: uuid.UUID, image_id: uuid.UUID) -> str:
    return f"inference/{dataset_id}/{image_id}/inference.jpg"


def make_mask_s3_key(dataset_id: uuid.UUID, image_id: uuid.UUID, annotation_id: uuid.UUID) -> str:
    return f"masks/{dataset_id}/{image_id}/mask_{annotation_id}.png"
