# SPDX-License-Identifier: Apache-2.0
"""The dataset standard every SO-101 vials dataset follows, sim or real.

The sim recorder (``utils/lerobot_recorder.py``) and the real recorder (``source/so101_real``) both read these
constants, so a real dataset can be merged with a sim one (LeRobot only merges datasets whose features match).
:func:`info_problems` checks a dataset's ``meta/info.json`` against them.

Plain Python with no dependencies: it imports on a PC without Isaac Sim.

Units: LeRobot's range mode, -100..100 for the five arm joints and 0..100 for the gripper. LeRobot 0.4.3 (the sim
container's pin) records this by default. From LeRobot PR #2968 (Feb 2026, in 0.6.x) the SO follower and SO leader
default to degrees, so a real recorder must pass ``use_degrees=false`` to both arms. ``meta/info.json`` doesn't
record the unit mode, so the real recorder writes it into its run record.
"""
from __future__ import annotations

ROBOT_TYPE = "so101_follower"
FPS = 30
CODEBASE_VERSION = "v3.0"

# observation.state and action, in this order
JOINT_NAMES = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)

# range units, not degrees: pass use_degrees=false to the SO follower and SO leader on LeRobot >= 0.6
USE_DEGREES = False

# LeRobot's encoder name; info.json records the codec as "av1". vcodec=auto could pick a hardware h264/hevc encoder,
# and merging concatenates the mp4 files, so every dataset uses this one.
VCODEC = "libsvtav1"
INFO_CODEC = "av1"

# observation.images.<key>: height x width. "role" is the physical camera.
# ego: the hex-nut wrist camera of the NoWalls tasks (16:9, fitted to the real wrist camera). The older sim tasks
# render it at 480 x 640 and don't follow this standard.
CAMERAS = {
    "ego": {"role": "wrist", "height": 360, "width": 640},
    "external_D455": {"role": "front", "height": 480, "width": 640},
}


# LeRobot (0.6.1 configs/video.py) ignores these video info keys when it checks that datasets can be merged
VIDEO_ENCODER_INFO_KEYS = frozenset(
    f"video.{n}" for n in ("g", "crf", "preset", "fast_decode", "extra_options", "video_backend"))


def image_key(camera: str) -> str:
    return f"observation.images.{camera}"


def _norm(v):
    """Tuples as lists, recursively (info.json round trips turn tuples into lists)."""
    if isinstance(v, (list, tuple)):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    return v


def standard_features(features: dict) -> dict:
    """``features`` in the form of the sim datasets, which LeRobot's merge compares exactly.

    The sim datasets (recorded with LeRobot 0.4.3 by ``utils/lerobot_recorder.py``) carry ``"fps"`` in the
    ``observation.state`` and ``action`` features and the legacy ``video.is_depth_map`` in the video info. LeRobot
    0.6.1 writes neither, so its merge refuses real + sim ("Same features is expected"). Both forms load in 0.6.1.
    """
    out = {}
    for key, f in features.items():
        f = dict(f)
        if key in ("observation.state", "action"):
            f["fps"] = FPS
        if f.get("dtype") == "video" and isinstance(f.get("info"), dict):
            info = dict(f["info"])
            if "is_depth_map" in info:
                info["video.is_depth_map"] = info.pop("is_depth_map")
            f["info"] = info
        out[key] = f
    return out


def merge_problems(features: dict, reference: dict) -> list[str]:
    """Why LeRobot's merge would refuse these two ``features`` dicts (its ``features_equal_for_merge`` rule:
    non-video features equal, video features equal apart from the encoder info keys)."""
    problems = []
    for key in sorted(set(features) | set(reference)):
        a, b = features.get(key), reference.get(key)
        if a is None or b is None:
            problems.append(f"feature {key} only in {'the reference' if a is None else 'this dataset'}")
            continue
        a, b = _norm(a), _norm(b)
        if a.get("dtype") == "video" and b.get("dtype") == "video":
            a = dict(a, info={k: v for k, v in (a.get("info") or {}).items() if k not in VIDEO_ENCODER_INFO_KEYS})
            b = dict(b, info={k: v for k, v in (b.get("info") or {}).items() if k not in VIDEO_ENCODER_INFO_KEYS})
        if a != b:
            diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
            problems.append(f"feature {key} differs from the reference in {diff}: {[a.get(k) for k in diff]} vs "
                            f"{[b.get(k) for k in diff]}")
    return problems


def info_problems(info: dict, reference: dict | None = None) -> list[str]:
    """What in ``info`` (a dataset's meta/info.json) breaks the standard, and, if given, differs from
    ``reference`` (another dataset's info.json). An empty list means the dataset can be merged with sim data."""
    problems = []

    def want(name, got, expected):
        if got != expected:
            problems.append(f"{name}: {got!r}, expected {expected!r}")

    want("codebase_version", info.get("codebase_version"), CODEBASE_VERSION)
    want("robot_type", info.get("robot_type"), ROBOT_TYPE)
    want("fps", info.get("fps"), FPS)
    features = info.get("features") or {}
    for key in ("observation.state", "action"):
        f = features.get(key)
        if f is None:
            problems.append(f"feature {key} missing")
            continue
        want(f"{key} dtype", f.get("dtype"), "float32")
        want(f"{key} shape", _norm(f.get("shape")), [len(JOINT_NAMES)])
        want(f"{key} names", _norm(f.get("names")), list(JOINT_NAMES))
    images = {k for k in features if k.startswith("observation.images.")}
    want("camera keys", sorted(images), sorted(image_key(c) for c in CAMERAS))
    for cam, spec in CAMERAS.items():
        f = features.get(image_key(cam))
        if f is None:
            continue
        want(f"{image_key(cam)} dtype", f.get("dtype"), "video")
        want(f"{image_key(cam)} shape", _norm(f.get("shape")), [spec["height"], spec["width"], 3])
        want(f"{image_key(cam)} codec", (f.get("info") or {}).get("video.codec"), INFO_CODEC)
    extra = sorted(k for k in features if not k.startswith("observation.images.")
                   and k not in ("observation.state", "action", "timestamp", "frame_index", "episode_index", "index",
                                 "task_index"))
    if extra:
        problems.append(f"features outside the standard: {extra}")
    if reference is not None:
        problems += merge_problems(features, reference.get("features") or {})
        for field in ("fps", "robot_type", "codebase_version"):
            if info.get(field) != reference.get(field):
                problems.append(f"{field}: {info.get(field)!r}, reference {reference.get(field)!r}")
    return problems
