"""Create a 60-second, degraded 360p MP4 copy of a source video."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

DEFAULT_SOURCE = Path(r"G:\Downloads\Road traffic video for object recognition.mp4")
OUTPUT_WIDTH = 640
OUTPUT_HEIGHT = 360
DURATION_SECONDS = 60
BRIGHTNESS_ALPHA = 0.65
MOTION_BLUR_KERNEL = np.ones((1, 9), dtype=np.float32) / 9


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        nargs="?",
        type=Path,
        default=DEFAULT_SOURCE,
        help=f"source video (default: {DEFAULT_SOURCE})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="destination MP4 (defaults to a new file beside the source)",
    )
    return parser.parse_args()


def resize_preserving_aspect(frame: np.ndarray) -> np.ndarray:
    source_height, source_width = frame.shape[:2]
    scale = min(OUTPUT_WIDTH / source_width, OUTPUT_HEIGHT / source_height)
    width = max(1, round(source_width * scale))
    height = max(1, round(source_height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (width, height), interpolation=interpolation)

    canvas = np.zeros((OUTPUT_HEIGHT, OUTPUT_WIDTH, 3), dtype=frame.dtype)
    left = (OUTPUT_WIDTH - width) // 2
    top = (OUTPUT_HEIGHT - height) // 2
    canvas[top:top + height, left:left + width] = resized
    return canvas


def verify_output(path: Path, fps: float, expected_frames: int) -> tuple[int, int, float, int]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"OpenCV could not reopen the generated video: {path}")

    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        output_fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        readable, _ = capture.read()
        if not readable:
            raise RuntimeError("The generated MP4 contains no readable frames.")
        if (width, height) != (OUTPUT_WIDTH, OUTPUT_HEIGHT):
            raise RuntimeError(f"Unexpected output dimensions: {width}x{height}.")
        if not math.isclose(output_fps, fps, rel_tol=1e-3):
            raise RuntimeError(f"Output FPS {output_fps} does not match source FPS {fps}.")
        if frame_count != expected_frames:
            raise RuntimeError(
                f"Output has {frame_count} frames; expected {expected_frames}."
            )
        return width, height, output_fps, frame_count
    finally:
        capture.release()


def create_degraded_clip(source: Path, output: Path) -> None:
    source_path = source.expanduser().resolve()
    output_path = output.expanduser().resolve()
    if source_path == output_path:
        raise ValueError("Output path must differ from the source video.")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")
    if output_path.suffix.lower() != ".mp4":
        raise ValueError("Output path must use the .mp4 extension.")

    capture: cv2.VideoCapture | None = None
    writer: cv2.VideoWriter | None = None
    output_started = False
    completed = False
    try:
        capture = cv2.VideoCapture(str(source_path))
        if not capture.isOpened():
            raise RuntimeError(f"OpenCV could not open the source video: {source_path}")

        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError(f"Source video has an invalid FPS value: {fps}")
        target_frames = round(DURATION_SECONDS * fps)
        if target_frames <= 0:
            raise RuntimeError("Source FPS is too low to produce a 60-second clip.")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_started = True
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (OUTPUT_WIDTH, OUTPUT_HEIGHT),
        )
        if not writer.isOpened():
            raise RuntimeError(f"OpenCV could not create the output video: {output_path}")

        for frame_index in range(target_frames):
            readable, frame = capture.read()
            if not readable:
                raise RuntimeError(
                    f"Source ended after {frame_index} frames; "
                    f"{target_frames} are needed for 60 seconds."
                )
            frame = resize_preserving_aspect(frame)
            frame = cv2.filter2D(frame, -1, MOTION_BLUR_KERNEL)
            frame = cv2.convertScaleAbs(frame, alpha=BRIGHTNESS_ALPHA, beta=0)
            writer.write(frame)

        writer.release()
        writer = None
        capture.release()
        capture = None

        dimensions = verify_output(output_path, fps, target_frames)
        completed = True
        width, height, output_fps, frame_count = dimensions
        print(f"Output: {output_path}")
        print(f"Dimensions: {width}x{height}")
        print(f"FPS: {output_fps:.6g}")
        print(f"Frame count: {frame_count}")
    finally:
        if writer is not None:
            writer.release()
        if capture is not None:
            capture.release()
        if output_started and not completed:
            output_path.unlink(missing_ok=True)


def main() -> None:
    args = parse_args()
    output = args.output or args.source.with_name(
        f"{args.source.stem}_degraded_60s_360p.mp4"
    )
    create_degraded_clip(args.source, output)


if __name__ == "__main__":
    main()
