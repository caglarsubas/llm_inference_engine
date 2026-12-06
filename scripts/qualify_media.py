"""Run a fixed media case, or re-inspect a saved receipt and its original artifact offline."""

import argparse
import base64
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from statistics import mean

import httpx
from PIL import Image, ImageChops, ImageOps, ImageStat

IMAGE_MODEL = "Tongyi-MAI/Z-Image-Turbo"
VIDEO_MODEL = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
PRIMARY_CASES = ("text-to-image", "text-to-video", "image-to-video")
LOCAL_MOTION_CASES = {"flag-in-wind": "text-to-video", "boat-on-ripples": "image-to-video"}


def http_task(case):
    return "text-to-video" if case == "publisher-cat" else LOCAL_MOTION_CASES.get(case, case)


PROMPTS = {
    "publisher-cat": "a lovely cat",
    "text-to-image": (
        "A photograph of a single bright red origami sailboat, floating on calm blue water. "
        "The entire little paper boat is visible in profile in the center of the frame, "
        "with clear folded paper edges and a reflection on the water. No writing."
    ),
    "text-to-video": (
        "A single bright yellow tennis ball rolls slowly from left to right across a blue "
        "tabletop in a studio. Side view, stationary camera, continuous shot, soft shadows."
    ),
    "image-to-video": (
        "The same red origami sailboat slowly drifts to the right on the blue water. Small ripples "
        "spread beside the boat. Preserve its folded red paper and the blue water, steady camera."
    ),
    "flag-in-wind": (
        "A single bright red fabric flag flutters in the wind on its stationary flagpole "
        "against a clear blue sky. The entire flag and its pole stay in view. Locked camera, "
        "continuous shot."
    ),
    "boat-on-ripples": (
        "The same red origami sailboat stays centered and identifiable as it gently rocks on "
        "rippling blue water. Its folded paper edges stay visible. Locked camera, continuous shot."
    ),
}
WIDTH, HEIGHT, FRAMES, FPS = 512, 320, 25, 12
HTTP_CHECKS = (
    "auth_required",
    "discoverable",
    "correct_model",
    "correct_task",
    "correct_seed",
    "mime",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def mae(first, second):
    return round(sum(ImageStat.Stat(ImageChops.difference(first, second)).mean) / 3, 3)


def color_mask(frame, color):
    red, green, blue = frame.split()
    if color == "yellow":
        channels = [
            (red, 121),
            (green, 161),
            (ImageOps.invert(blue), 156),
            (ImageChops.subtract(green, blue), 81),
            (ImageChops.subtract(red, blue), 71),
        ]
    elif color == "red":
        channels = [
            (red, 110),
            (ImageChops.subtract(red, green), 45),
            (ImageChops.subtract(red, blue), 45),
        ]
    elif color == "blue":
        channels = [
            (blue, 70),
            (ImageChops.subtract(blue, red), 25),
            (ImageOps.invert(ImageChops.subtract(green, blue)), 245),
        ]
    else:
        raise ValueError(f"Unknown fixture color: {color}")
    mask = Image.new("L", frame.size, 255)
    for channel, threshold in channels:
        mask = ImageChops.darker(mask, channel.point([0] * threshold + [255] * (256 - threshold)))
    return mask


def subject_centroid(frame, case):
    mask = color_mask(frame, "yellow" if case == "text-to-video" else "red")
    pixels = mask.histogram()[255]
    # Discard a handful of compression speckles or a color cast filling the scene.
    if not 0.001 <= pixels / (frame.width * frame.height) <= 0.60:
        return None
    # The floating-point BOX reduction preserves fractional column and row weights.
    weights = mask.convert("F")
    position = []
    for shape in [(frame.width, 1), (1, frame.height)]:
        profile = weights.resize(shape, Image.Resampling.BOX).get_flattened_data()
        position.append(sum(i * weight for i, weight in enumerate(profile)) / sum(profile))
    return tuple(position)


def sailboat_colors(frame):
    width, height = frame.size
    side = max(1, width // 4)
    red = color_mask(frame, "red")
    blue = color_mask(frame, "blue")
    regions = {
        "center_red_fraction": red.crop((width // 4, 0, width - width // 4, height)),
        "left_blue_fraction": blue.crop((0, 0, side, height)),
        "right_blue_fraction": blue.crop((width - side, 0, width, height)),
    }
    fractions = {
        key: region.histogram()[255] / (region.width * region.height)
        for key, region in regions.items()
    }
    checks = {
        "red_subject_in_center": fractions["center_red_fraction"] >= 0.01,
        "surrounding_blue": min(fractions["left_blue_fraction"], fractions["right_blue_fraction"])
        >= 0.05,
    }
    return {key: round(value, 5) for key, value in fractions.items()}, checks


def direction_evidence(centroids, width, case):
    visible = [(i, point[0]) for i, point in enumerate(centroids) if point is not None]
    start, end = centroids[0], centroids[-1]
    displacement = end[0] - start[0] if start and end else None
    trend = None
    if len(visible) >= 2:
        mid_t = mean(t for t, _ in visible)
        mid_x = mean(x for _, x in visible)
        slope = sum((t - mid_t) * (x - mid_x) for t, x in visible) / sum(
            (t - mid_t) ** 2 for t, _ in visible
        )
        trend = slope * (len(centroids) - 1)
    # Require positive endpoint and fitted displacements beyond small centroid jitter.
    minimum = max(2, 0.015 * width)
    evidence = {
        "subject": "yellow ball" if case == "text-to-video" else "red boat",
        "expected_direction": "right",
        "color_centroids_px": [[round(v, 2) for v in p] if p else None for p in centroids],
        "detected_frames": len(visible),
        "minimum_detected_fraction": 0.8,
        "minimum_rightward_displacement_px": round(minimum, 2),
        "endpoint_dx_px": round(displacement, 2) if displacement is not None else None,
        "linear_fit_dx_px": round(trend, 2) if trend is not None else None,
    }
    passed = (
        len(visible) >= 0.8 * len(centroids)
        and displacement is not None
        and trend is not None
        and min(displacement, trend) >= minimum
    )
    return evidence, passed


def red_subject_sample(frame, case):
    red = color_mask(frame, "red")
    blue = color_mask(frame, "blue")
    area = frame.width * frame.height
    red_pixels = red.histogram()[255]
    red_fraction = red_pixels / area
    blue_fraction = blue.histogram()[255] / area
    centered = True
    if case == "boat-on-ripples":
        box = (frame.width // 4, frame.height // 5, frame.width * 3 // 4, frame.height * 4 // 5)
        centered = red.crop(box).histogram()[255] >= 0.5 * red_pixels
    visible = 0.003 <= red_fraction <= 0.6 and blue_fraction >= 0.1 and centered
    return red, visible


def red_subject_change(first, last, first_mask, last_mask):
    # The union includes the old and new silhouettes. Motion elsewhere cannot pass this test.
    mask = ImageChops.lighter(first_mask, last_mask)
    pixels = mask.histogram()[255]
    if not pixels:
        return 0.0
    r, g, b = ImageChops.difference(first, last).split()
    maximum = ImageChops.lighter(ImageChops.lighter(r, g), b)
    changed = maximum.point([0] * 12 + [255] * 244)
    return ImageChops.darker(changed, mask).histogram()[255] / pixels


def inspect_video(path, reference, request, case):
    info = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
        )
    )
    stream = next(s for s in info["streams"] if s["codec_type"] == "video")
    size = (stream["width"], stream["height"])
    stride = size[0] * size[1] * 3
    hashes, centroids, deltas = set(), [], []
    visibility, local_changes = [], []
    previous_mask = None
    first = previous = None
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-fps_mode",
        "passthrough",
        "-",
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
        with decoder.stdout:
            while data := decoder.stdout.read(stride):
                frame = Image.frombytes("RGB", size, data)
                hashes.add(sha(data))
                if case in LOCAL_MOTION_CASES:
                    mask, visible = red_subject_sample(frame, case)
                    if previous_mask is not None:
                        change = red_subject_change(previous, frame, previous_mask, mask)
                        local_changes.append(change if visible and visibility[-1] else 0.0)
                    visibility.append(visible)
                    previous_mask = mask
                elif case in ("text-to-video", "image-to-video"):
                    centroids.append(subject_centroid(frame, case))
                if first is None:
                    first = frame
                if previous is not None:
                    deltas.append(mae(previous, frame))
                previous = frame
        if decoder.wait() != 0 or first is None:
            raise ValueError(f"Could not decode {path}")
    first_last = mae(first, previous)
    frame_count = len(deltas) + 1
    if case in LOCAL_MOTION_CASES:
        moving_pairs = sum(fraction >= 0.01 for fraction in local_changes)
        evidence = {
            "subject": "red flag" if case == "flag-in-wind" else "centered red boat",
            "visible_frames": sum(visibility),
            "minimum_visible_fraction": 0.8,
            "adjacent_pairs_with_subject_motion": moving_pairs,
            "minimum_moving_pair_fraction": 0.25,
            "minimum_changed_subject_fraction_per_pair": 0.01,
            "minimum_rgb_channel_difference": 12,
            "changed_subject_fraction_per_pair": [round(x, 4) for x in local_changes],
        }
        semantics = {
            "red_subject_and_blue_surroundings": sum(visibility) >= 0.8 * frame_count,
            "subject_region_motion": bool(local_changes)
            and moving_pairs >= 0.25 * len(local_changes),
        }
    elif centroids:
        evidence, moves_right = direction_evidence(centroids, size[0], case)
        semantics = {"subject_moves_right": moves_right}
    else:
        evidence = None
        semantics = {}
    stats = {
        "codec": stream["codec_name"],
        "size": list(size),
        "duration_seconds": float(info["format"]["duration"]),
        "fps": stream["avg_frame_rate"],
        "decoded_frames": frame_count,
        "distinct_frames": len(hashes),
        "first_last_rgb_mae": first_last,
        "mean_adjacent_rgb_mae": round(mean(deltas), 3) if deltas else 0,
    }
    if evidence is not None:
        stats["subject_motion"] = evidence
    checks = {
        "mp4_h264": "mp4" in info["format"]["format_name"] and stream["codec_name"] == "h264",
        "requested_shape": list(size) == [request["width"], request["height"]],
        "frame_count": frame_count == request["frames"],
        "frame_rate": Fraction(stats["fps"]) == request["fps"],
        "motion": len(hashes) >= request["frames"] * 0.8 and first_last >= 2,
    }
    if reference is not None:
        with Image.open(BytesIO(reference)) as source:
            fitted = ImageOps.fit(
                ImageOps.exif_transpose(source).convert("RGB"),
                size,
                method=Image.Resampling.LANCZOS,
            )
            stats["source_to_first_frame_rgb_mae"] = mae(fitted, first)
        checks["conditioning"] = stats["source_to_first_frame_rgb_mae"] <= 25
    return stats, checks, semantics


def inspect_receipt(out, report):
    request = report["request"]
    case = next((key for key, prompt in PROMPTS.items() if request["prompt"] == prompt), None)
    if case is None:
        raise ValueError("Receipt prompt differs from the fixed qualification case")
    task = http_task(case)
    if report.get("qualification_case", case) != case or report.get("http_task", task) != task:
        raise ValueError("Recorded qualification case or HTTP task does not match the prompt")
    path = out / report["artifact"]
    if (
        sha(path.read_bytes()) != report["sha256"]
        or path.stat().st_size != report["artifact_bytes"]
    ):
        raise ValueError(f"Artifact digest or size differs from the receipt: {path}")
    review = report.get("visual_review")
    if review is not None:
        if not isinstance(review, dict) or review.get("artifact_sha256") != report["sha256"]:
            raise ValueError("Visual review digest differs from the receipt artifact")
        if not isinstance(review.get("passed"), bool):
            raise ValueError("Visual review requires a boolean passed decision")
    if task == "text-to-image":
        with Image.open(path) as img:
            img.load()
            rgb = img.convert("RGB")
            colors, semantics = sailboat_colors(rgb)
            stats = {
                "format": img.format,
                "size": list(img.size),
                "rgb_standard_deviation": ImageStat.Stat(rgb).stddev,
                "sailboat_colors": colors,
            }
        checks = {
            "png": stats["format"] == "PNG",
            "requested_shape": stats["size"] == [request["width"], request["height"]],
            "nonuniform": min(stats["rgb_standard_deviation"]) > 8,
        }
    else:
        reference = None
        if task == "image-to-video":
            reference = (out / request["image_file"]).read_bytes()
            if sha(reference) != request["image_sha256"]:
                raise ValueError("Conditioning image digest differs from the receipt")
        stats, checks, semantics = inspect_video(path, reference, request, case)
    # Network observations belong to the original request. Offline inspection only decodes files.
    checks.update({name: report["checks"][name] for name in HTTP_CHECKS})
    technical = all(checks.values())
    passed = technical and all(semantics.values())
    report.update(
        decoded=stats,
        checks=checks,
        technical_passed=technical,
        semantic_checks=semantics,
        passed=passed,
        qualified=None if review is None else passed and review["passed"],
    )


def save_inspected(path, report):
    inspect_receipt(path.parent, report)
    path.write_text(json.dumps(report, indent=2) + "\n")
    failed = [k for k, ok in (report["checks"] | report["semantic_checks"]).items() if not ok]
    print(
        f"{path}: passed={report['passed']}, qualified={report['qualified']}, failed={failed}",
        flush=True,
    )
    return report["passed"]


def run(case, base_url, out, token, args):
    task = http_task(case)
    video = task != "text-to-image"
    model = VIDEO_MODEL if video else IMAGE_MODEL
    endpoint = "/v1/videos/generations" if video else "/v1/images/generations"
    payload = dict(
        prompt=PROMPTS[case],
        width=WIDTH if args.width is None else args.width,
        height=HEIGHT if args.height is None else args.height,
        steps=(20 if video else 8) if args.steps is None else args.steps,
        seed=42 if args.seed is None else args.seed,
    )
    if video:
        payload.update(
            frames=FRAMES if args.frames is None else args.frames,
            fps=FPS if args.fps is None else args.fps,
        )
    reference = None
    if task == "image-to-video":
        reference = (out / "text-to-image.png").read_bytes()
        payload.update(image=base64.b64encode(reference).decode(), model=model)
    with httpx.Client(base_url=base_url, trust_env=False, timeout=7200) as client:
        unauthorized = client.get("/v1/models").status_code
        client.headers["Authorization"] = f"Bearer {token}"
        listing = client.get("/v1/models")
        listing.raise_for_status()
        started = time.perf_counter()
        response = client.post(endpoint, json=payload)
        elapsed = time.perf_counter() - started
        response.raise_for_status()
    result = response.json()
    media = result.pop("data")[0]
    data = base64.b64decode(media["b64_json"], validate=True)
    path = out / (case + (".mp4" if video else ".png"))
    path.write_bytes(data)
    checks = dict(
        auth_required=unauthorized == 401,
        discoverable=any(
            row["id"] == model and row["endpoint"] == endpoint and task in row["tasks"]
            for row in listing.json()["data"]
        ),
        correct_model=result["model"] == model,
        correct_task=result["task"] == task,
        correct_seed=result["seed"] == payload["seed"],
        mime=media["mime_type"] == ("video/mp4" if video else "image/png"),
    )
    if reference is not None:
        del payload["image"]
        payload["image_file"] = "text-to-image.png"
        payload["image_sha256"] = sha(reference)
    report = {
        "qualification_case": case,
        "http_task": task,
        "observed_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "request": payload,
        "status": response.status_code,
        "http_seconds": round(elapsed, 3),
        "result": result,
        "artifact": path.name,
        "artifact_bytes": len(data),
        "sha256": sha(data),
        "checks": checks,
    }
    return save_inspected(out / (case + ".json"), report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--case",
        choices=[*PROMPTS, "all"],
        default="all",
        help="'all' runs the original three tasks; select additional cases by name",
    )
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="Run inference and save the artifacts and receipts")
    mode.add_argument(
        "--reinspect",
        type=Path,
        metavar="RECEIPT",
        help="Update the decoded checks in an existing JSON receipt offline",
    )
    cli.add_argument("--image-url", default="http://127.0.0.1:8095")
    cli.add_argument("--video-url", default="http://127.0.0.1:8096")
    cli.add_argument("--width", type=int, help="Output width in pixels (default 512)")
    cli.add_argument("--height", type=int, help="Output height in pixels (default 320)")
    cli.add_argument("--frames", type=int, help="Video frame count (default 25)")
    cli.add_argument("--fps", type=int, help="Video frame rate (default 12)")
    cli.add_argument(
        "--steps", type=int, help="Denoiser steps (default 8 for images, 20 for videos)"
    )
    cli.add_argument("--seed", type=int, help="Generation seed (default 42)")
    args = cli.parse_args()
    if args.reinspect is not None:
        if args.case != "all" or any(
            getattr(args, k) is not None
            for k in ("width", "height", "frames", "fps", "steps", "seed")
        ):
            cli.error("--reinspect uses the task and settings recorded in the receipt")
        ok = save_inspected(args.reinspect, json.loads(args.reinspect.read_text()))
    else:
        if args.case == "text-to-image" and (args.frames is not None or args.fps is not None):
            cli.error("--frames and --fps apply to video cases")
        args.out.mkdir(exist_ok=True, parents=True)
        ok = True
        for case in PRIMARY_CASES if args.case == "all" else [args.case]:
            url = args.image_url if case == "text-to-image" else args.video_url
            if not run(case, url, args.out, os.environ["MEDIA_BENCH_TOKEN"], args):
                ok = False
    raise SystemExit(0 if ok else 1)
