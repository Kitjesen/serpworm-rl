"""Build 7 compact, borderless PowerPoint-ready H.264 MP4 videos + poster PNGs for Slide 4.

Owned exclusively by @video-sync. Reads existing disk MP4s only (ZERO GPU re-simulation)
and writes strictly to `runs/advisor_keynote_2026/`:
  - s4_vid_utm.mp4     + s4_poster_utm.png
  - s4_vid_optical.mp4 + s4_poster_optical.png
  - s4_vid_squeeze.mp4 + s4_poster_squeeze.png
  - s4_vid_sand.mp4    + s4_poster_sand.png
  - s4_vid_soil.mp4    + s4_poster_soil.png
  - s4_vid_gravel.mp4  + s4_poster_gravel.png
  - s4_vid_grass.mp4   + s4_poster_grass.png
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import time

import imageio_ffmpeg
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "runs" / "advisor_keynote_2026"
SQUEEZE_SRC = Path(
    r"C:\Users\99563\.gemini\antigravity\brain\f73cac4e-e020-45f8-8260-4ef35ac584ad\serpworm_deformable_squeeze.mp4"
)


@dataclass(frozen=True)
class VideoJob:
    key: str
    src: Path
    vf: str
    poster_ts: float
    crf: int = 23
    maxrate: str | None = None


JOBS: tuple[VideoJob, ...] = (
    # Top 356 px strictly above y=360 white bottom plot; keeps full platen/robot/laser sensor & 实测|仿真 labels
    VideoJob(
        key="utm",
        src=REPO_ROOT / "runs" / "utm_validation" / "utm_real_vs_sim_comparison.mp4",
        vf="crop=1264:356:8:0,scale=896:252:flags=lanczos",
        poster_ts=5.45,  # ~48% of 11.37 s (peak ~45 mm axial compression)
        crf=22,
    ),
    VideoJob(
        key="optical",
        src=REPO_ROOT / "runs" / "bench_exp126_128" / "bench_126_128_real_vs_sim_comparison.mp4",
        vf="crop=1264:356:8:0,scale=896:252:flags=lanczos",
        poster_ts=6.35,  # peak dual-tendon contraction (实验 128)
        crf=22,
    ),
    # 1.25:1 crop (850x680 -> 640x512) keeping entire robot, foam walls & blue curtain inside across 0..7.5 s
    VideoJob(
        key="squeeze",
        src=SQUEEZE_SRC,
        vf="crop=850:680:190:40,scale=640:512:flags=lanczos",
        poster_ts=5.25,  # 70% of 7.50 s
        crf=22,
    ),
    # 1.524:1 crop (686x450 -> 640x420) centered on 6-segment robot + deformed terrain wake (y>=80 removes sky corners)
    VideoJob(
        key="sand",
        src=REPO_ROOT / "runs" / "demos" / "four_terrains_v2" / "terrain_sand_demo.mp4",
        vf="crop=686:450:147:80,scale=640:420:flags=lanczos",
        poster_ts=3.50,  # 70% of 5.00 s
        crf=23,
        maxrate="4500k",
    ),
    VideoJob(
        key="soil",
        src=REPO_ROOT / "runs" / "demos" / "four_terrains_v2" / "terrain_soil_demo.mp4",
        vf="crop=686:450:147:80,scale=640:420:flags=lanczos",
        poster_ts=3.50,
        crf=23,
        maxrate="4500k",
    ),
    VideoJob(
        key="gravel",
        src=REPO_ROOT / "runs" / "demos" / "four_terrains_v2" / "terrain_gravel_demo.mp4",
        vf="crop=686:450:147:80,scale=640:420:flags=lanczos",
        poster_ts=3.50,
        crf=23,
        maxrate="4800k",
    ),
    VideoJob(
        key="grass",
        src=REPO_ROOT / "runs" / "demos" / "four_terrains_v2" / "terrain_grass_demo.mp4",
        vf="crop=686:450:147:80,scale=640:420:flags=lanczos",
        poster_ts=3.50,
        crf=23,
        maxrate="4800k",
    ),
)


def _probe_duration_fps(ff: str, mp4_path: Path) -> tuple[float, str, str]:
    res = subprocess.run([ff, "-i", str(mp4_path)], capture_output=True, text=True)
    m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", res.stderr)
    dur = (
        int(m_dur.group(1)) * 3600 + int(m_dur.group(2)) * 60 + float(m_dur.group(3))
        if m_dur
        else 0.0
    )
    m_res = re.search(r"(\d{3,4}x\d{3,4})", res.stderr)
    m_fps = re.search(r"(\d+(?:\.\d+)?)\s*fps", res.stderr)
    return dur, (m_res.group(1) if m_res else "?"), (m_fps.group(1) if m_fps else "?")


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ff = imageio_ffmpeg.get_ffmpeg_exe()

    for job in JOBS:
        if not job.src.is_file():
            raise FileNotFoundError(f"Missing source video: {job.src}")
        out_mp4 = OUT_DIR / f"s4_vid_{job.key}.mp4"
        out_png = OUT_DIR / f"s4_poster_{job.key}.png"

        cmd = [
            ff,
            "-y",
            "-v",
            "error",
            "-i",
            str(job.src),
            "-an",
            "-vf",
            job.vf,
            "-r",
            "30",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            str(job.crf),
        ]
        if job.maxrate:
            cmd += ["-maxrate", job.maxrate, "-bufsize", "9600k"]
        cmd += [
            "-preset",
            "fast",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True)

        # Extract poster PNG directly from the encoded cropped MP4 so poster & video match pixel-for-pixel
        subprocess.run(
            [
                ff,
                "-y",
                "-v",
                "error",
                "-ss",
                f"{job.poster_ts:.3f}",
                "-i",
                str(out_mp4),
                "-frames:v",
                "1",
                "-update",
                "1",
                str(out_png),
            ],
            check=True,
        )

        dur, res_str, fps_str = _probe_duration_fps(ff, out_mp4)
        im_w, im_h = Image.open(out_png).size
        size_mb = out_mp4.stat().st_size / (1024.0 * 1024.0)
        print(
            f"{job.key:8s} | mp4={out_mp4.name} ({size_mb:.2f} MB, {dur:.2f}s, {res_str} @ {fps_str} fps) "
            f"| poster={out_png.name} ({im_w}x{im_h} @ t={job.poster_ts:.2f}s)"
        )

    print(f"ALL 7 SLIDE-4 VIDEOS & POSTERS COMPLETE in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
