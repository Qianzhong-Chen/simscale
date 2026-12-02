"""Export auditable final-state frames for saved interaction reports.

This selects evidence; it does not assign success labels. The source videos are
ignored by Git, so the manifest records their paths and frame timestamps.
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw


def probe_video(path: Path) -> tuple[int, float]:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=nb_frames,duration,r_frame_rate", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    stream = json.loads(result.stdout)["streams"][0]
    count = int(stream["nb_frames"])
    duration = float(stream["duration"])
    return count, duration


def extract_frame(path: Path, frame_index: int) -> Image.Image:
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path),
         "-vf", f"select=eq(n\\,{frame_index})", "-frames:v", "1", "-f",
         "image2pipe", "-vcodec", "png", "-"],
        check=True, capture_output=True,
    )
    return Image.open(io.BytesIO(result.stdout)).convert("RGB")


def render(root: Path, retest_path: Path, output: Path, statuses: set[str],
           keys: set[str] | None = None) -> dict:
    rows = json.loads(retest_path.read_text())["new_outcomes"]
    if keys is not None:
        missing = keys - {row["key"] for row in rows}
        if missing:
            raise ValueError(f"unknown report keys: {sorted(missing)}")
    chosen = [row for row in rows if row["key"] in keys] if keys is not None else [
        row for row in rows if row["status"] in statuses]
    output.mkdir(parents=True, exist_ok=True)
    manifest = []
    sheet_width, sheet_height = 800, 300
    sheet = Image.new("RGB", (sheet_width * 2, sheet_height * ((len(chosen) + 1) // 2)), "white")
    draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(chosen):
        video = root / row["key"]
        if not video.is_file():
            raise FileNotFoundError(video)
        frame_count, duration_s = probe_video(video)
        if frame_count < 2:
            raise ValueError(f"video has fewer than two frames: {video}")
        frame = extract_frame(video, frame_count - 1)
        filename = f"{index:03d}_{video.stem}.png"
        frame.save(output / filename)
        thumbnail = frame.copy()
        thumbnail.thumbnail((sheet_width - 10, sheet_height - 35))
        x, y = index % 2 * sheet_width, index // 2 * sheet_height
        sheet.paste(thumbnail, (x, y + 25))
        draw.text((x + 5, y + 4), f"{index}: {row['key']}", fill="black")
        manifest.append({"key": row["key"], "status_before_review": row["status"],
                         "frame": filename, "frame_index": frame_count - 1,
                         "time_s_approx": round(duration_s * (frame_count - 1) / frame_count, 3),
                         "duration_s": duration_s})
    sheet.save(output / "contact_sheet.jpg", quality=90)
    result = {"schema_version": 1, "source_retest": str(retest_path), "count": len(manifest),
              "frames": manifest}
    (output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ab-root", type=Path, required=True)
    parser.add_argument("--retest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--status", action="append", choices=["pass", "fail", "unknown"],
                        default=[])
    parser.add_argument("--key", action="append", default=[],
                        help="Exact report key; repeat to render a fixed review set across retests")
    args = parser.parse_args()
    result = render(args.ab_root, args.retest, args.output_dir, set(args.status or ["unknown"]),
                    set(args.key) if args.key else None)
    print(json.dumps({"count": result["count"], "output_dir": str(args.output_dir)}))


if __name__ == "__main__":
    main()
