"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    xmin, ymin, xmax, ymax = map(float, box)
    return [
        max(0, min(img_w, int(round(xmin * img_w / 1000.0)))),
        max(0, min(img_h, int(round(ymin * img_h / 1000.0)))),
        max(0, min(img_w, int(round(xmax * img_w / 1000.0)))),
        max(0, min(img_h, int(round(ymax * img_h / 1000.0)))),
    ]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    with Image.open(image_path) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")

    w, h = img.size
    draw = ImageDraw.Draw(img)
    stroke = max(3, int(round(min(w, h) / 200)))
    font = ImageFont.load_default()

    for label, box, color in (("GOLD", gold_box, GOLD_COLOR), ("PRED", pred_box, PRED_COLOR)):
        if not box:
            continue
        x1, y1, x2, y2 = norm1000_to_pixels(box, w, h)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=stroke)
        tb = draw.textbbox((x1, y1), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0, y1 - th - 4)
        draw.rectangle([x1, ty, x1 + tw + 6, ty + th + 4], fill=color)
        draw.text((x1 + 3, ty + 2), label, fill=(255, 255, 255), font=font)

    if caption:
        tb = draw.textbbox((0, 0), caption, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        draw.rectangle([0, 0, tw + 10, th + 8], fill=(0, 0, 0))
        draw.text((5, 4), caption, fill=(255, 255, 255), font=font)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, format="PNG")
    return out
