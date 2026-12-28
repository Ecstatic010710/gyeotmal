"""AR glasses HUD subtitle overlay for Jetson Nano P3450 standalone pipeline.

Renders detected OCR polygons and a semi-transparent bottom subtitle bar
with wrapped English translation and on-device latency telemetry.
"""

from pathlib import Path
import textwrap

import cv2
import numpy as np


def _wrap_subtitle(text, max_chars_per_line=44, max_lines=3):
    text = (text or "").strip()
    if not text:
        return []
    lines = textwrap.wrap(text, width=max(16, int(max_chars_per_line)))
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1][: max(3, max_chars_per_line - 3)].rstrip() + "..."
    return lines


def _draw_outlined_text(canvas, text, origin, font_scale, color, thickness=2):
    x, y = int(origin[0]), int(origin[1])
    cv2.putText(
        canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness + 3, cv2.LINE_AA
    )
    cv2.putText(
        canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA
    )


def render_hud(image, result):
    """Return a copy of BGR `image` with OCR boxes and bottom AR HUD subtitles."""
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a non-empty BGR image for HUD rendering")

    canvas = image.copy()
    height, width = canvas.shape[:2]
    scale = max(0.45, min(1.15, width / 960.0))

    ocr_data = result.get("ocr") or {}
    blocks = ocr_data.get("blocks") or []
    for block in blocks:
        polygon = block.get("polygon")
        if polygon and len(polygon) >= 4:
            pts = np.asarray(polygon, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [pts], isClosed=True, color=(0, 230, 180), thickness=max(2, int(round(2 * scale))))

    status = result.get("status", "unknown")
    translation = result.get("translation") or {}
    translated_text = (translation.get("translated_text") or "").strip()

    if status == "ok" and translated_text:
        subtitle = translated_text
        accent_color = (0, 230, 180)
    elif status == "ocr_only":
        blocks_count = len(blocks)
        subtitle = "[OCR ONLY] Detected {} text block(s)".format(blocks_count)
        accent_color = (255, 200, 0)
    elif status == "no_text":
        subtitle = "[Waiting for Korean sign text in view...]"
        accent_color = (180, 180, 180)
    else:
        err = result.get("error") or "Translation unavailable"
        subtitle = "[ERROR] " + str(err)
        accent_color = (60, 80, 255)

    max_chars = max(22, int(width / (18.0 * scale)))
    subtitle_lines = _wrap_subtitle(subtitle, max_chars_per_line=max_chars, max_lines=3)
    line_height = int(round(30 * scale))
    header_height = int(round(26 * scale))
    padding_y = int(round(14 * scale))
    bar_height = min(
        int(height * 0.42),
        header_height + padding_y * 2 + max(1, len(subtitle_lines)) * line_height,
    )
    bar_top = max(0, height - bar_height)

    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, bar_top), (width, height), (18, 20, 24), thickness=-1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, dst=canvas)
    cv2.line(canvas, (0, bar_top), (width, bar_top), accent_color, thickness=max(2, int(round(2 * scale))))

    ocr_ms = ocr_data.get("ocr_ms", 0.0)
    trans_timings = translation.get("timings_ms") or {}
    trans_ms = trans_timings.get("translation", translation.get("round_trip_ms", 0.0))
    total_ms = result.get("edge_total_ms", 0.0)
    mode_tag = "P3450 ON-DEVICE" if result.get("mode", "standalone") == "standalone" else "SPLIT MODE"
    if translation.get("backend") == "pytorch":
        mode_tag = "{} {}".format(translation["device"].upper(), translation["precision"].upper())
    elif not translation:
        mode_tag = result.get("mode", "standalone").upper()
    if translation.get("cached"):
        mode_tag += " (CACHED)"

    telemetry = "{} | OCR: {:.0f}ms | MT: {:.0f}ms | TOTAL: {:.0f}ms".format(
        mode_tag, float(ocr_ms), float(trans_ms), float(total_ms)
    )
    margin_x = int(round(18 * scale))
    header_y = bar_top + int(round(20 * scale))
    _draw_outlined_text(
        canvas,
        telemetry,
        (margin_x, header_y),
        font_scale=0.48 * scale,
        color=accent_color,
        thickness=max(1, int(round(1.2 * scale))),
    )

    text_y = header_y + int(round(28 * scale))
    for line in subtitle_lines:
        _draw_outlined_text(
            canvas,
            line,
            (margin_x, text_y),
            font_scale=0.72 * scale,
            color=(255, 255, 255),
            thickness=max(2, int(round(2.0 * scale))),
        )
        text_y += line_height

    return canvas


def save_hud_image(hud_frame, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), hud_frame):
        raise OSError("Failed to write HUD image to {}".format(output_path))
    return output_path


def show_hud_window(hud_frame, window_name="Jetson Nano P3450 - AR HUD", wait_ms=1):
    """Display HUD frame in an OpenCV window. Returns True if user pressed q or ESC."""
    cv2.imshow(window_name, hud_frame)
    key = cv2.waitKey(max(1, int(wait_ms))) & 0xFF
    return key in (27, ord("q"), ord("Q"))
