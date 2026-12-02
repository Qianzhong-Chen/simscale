"""Render a bounded, source-linked review sheet from an episode index."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw


def extract(video: Path, seconds: float | None, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size > 0:
        return
    seek = ["-sseof", "-0.5"] if seconds is None else ["-ss", f"{seconds:.3f}"]
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", *seek,
         "-i", str(video), "-frames:v", "1", "-y", str(destination)],
        check=True,
    )
    if not destination.is_file():
        raise RuntimeError(f"frame extraction failed: {video} at {seconds}")


def render(index_path: Path, output_dir: Path, width: int = 360) -> list[Path]:
    index = json.loads(index_path.read_text())
    selected = set(index["summary"]["representative_episode_ids"])
    rows = [row for row in index["episodes"] if row["episode_id"] in selected]
    pages: list[Path] = []
    manifest: list[dict] = []
    for page_number, start in enumerate(range(0, len(rows), 6), 1):
        page_rows = rows[start:start + 6]
        canvas = Image.new("RGB", (width * 3, 290 * len(page_rows)), "white")
        draw = ImageDraw.Draw(canvas)
        for y_index, row in enumerate(page_rows):
            duration = row["duration_s"]
            # Same three calibrated camera views at the start and near the end.
            for x_index, camera in enumerate(("top", "left", "right")):
                video = Path(row["videos"][camera])
                first = output_dir / "frames" / row["episode_id"] / f"{camera}_start.png"
                last = output_dir / "frames" / row["episode_id"] / f"{camera}_end.png"
                extract(video, min(1.0, duration / 4), first)
                extract(video, None, last)
                # End states are the main contract evidence; start frames remain
                # available for comparison without crowding the sheet.
                image = Image.open(last).convert("RGB")
                image.thumbnail((width - 8, 260))
                x, y = x_index * width, y_index * 290
                canvas.paste(image, (x + 3, y + 24))
                draw.text((x + 3, y + 3), f"{row['episode_id'][-13:]} {camera} end", fill="black")
            manifest.append({
                "episode_id": row["episode_id"], "split": row["split"],
                "source_videos": row["videos"],
                "start_time_s": min(1.0, duration / 4),
                "end_time_s": "video_end_minus_0.5s",
                "surface": row["station_attributes"].get("manipulation_surface"),
            })
        page_path = output_dir / f"representative_final_states_{page_number:02d}.jpg"
        page_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(page_path, quality=88)
        pages.append(page_path)
    (output_dir / "review_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return pages


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    for page in render(args.index, args.output_dir):
        print(page)


if __name__ == "__main__":
    main()
