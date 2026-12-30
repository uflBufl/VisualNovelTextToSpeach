"""Verify Media Foundation output on the WGC presentation clock."""

import math
from bisect import bisect_right
from collections.abc import Callable, Sequence
from itertools import pairwise
from pathlib import Path

from PIL import Image

from vntts.path_safety import contained_regular_file

FRAME_SECONDS = 1 / 30


def decode_video(
    path: Path,
    observe: Callable[[float, Image.Image], None] | None = None,
    *,
    max_frames: int | None = None,
) -> tuple[int, float]:
    import cv2

    video = cv2.VideoCapture(
        str(contained_regular_file(path.parent, path.name, "MP4")), cv2.CAP_FFMPEG
    )
    try:
        expected = video.get(cv2.CAP_PROP_FRAME_COUNT)
        if max_frames is not None and expected > max_frames:
            raise ValueError("MP4 exceeds the fixture recording budget")
        count = 0
        last_pts = -1.0
        while True:
            ok, frame = video.read()
            if not ok:
                break
            if max_frames is not None and count >= max_frames:
                raise ValueError("MP4 exceeds the fixture recording budget")
            pts = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(pts) or pts < 0 or pts <= last_pts:
                raise ValueError(f"Invalid MP4 presentation time at frame {count}")
            if observe is not None:
                observe(pts, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
            count += 1
            last_pts = pts
        if not count or count != expected:
            raise RuntimeError(f"MP4 decoded {count} of {expected:g} encoded frames")
        return count, last_pts
    finally:
        video.release()


def verify_span(source_pts: Sequence[float], end: float) -> None:
    # Media Foundation can repeat frames or omit redundant samples. Only the
    # presentation span is comparable across the journal and the 30 fps MP4.
    if len(source_pts) < 2 or abs(source_pts[-1] - source_pts[0] - end) > FRAME_SECONDS:
        raise RuntimeError("The saved MP4 did not cover the recorded window timeline")


def verify_coverage(source_pts: Sequence[float], decoded_pts: Sequence[float]) -> None:
    """Detect missing encoded samples even while a marker stays on screen."""
    verify_span(source_pts, decoded_pts[-1])
    # A variable-rate stream may hold a picture. Only reject an interior gap
    # if it straddles a WGC publication outside either frame's rounding range.
    half_frame = FRAME_SECONDS / 2 + 0.001
    if decoded_pts[0] > half_frame:
        raise ValueError("MP4 starts after the first WGC sample")
    for left, right in pairwise(decoded_pts):
        if right - left <= 2 * half_frame:
            continue
        i = bisect_right(source_pts, source_pts[0] + left + half_frame)
        if i < len(source_pts) and source_pts[i] < source_pts[0] + right - half_frame:
            raise ValueError(f"MP4 timing gap over WGC sample {i + 1}")
