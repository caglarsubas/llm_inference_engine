import json
from contextlib import nullcontext
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from scripts import qualify_media as qualification


def inspect_fixture(path, request):
    receipt = dict(
        request=request,
        artifact=path.name,
        artifact_bytes=path.stat().st_size,
        sha256=qualification.sha(path.read_bytes()),
        checks=dict.fromkeys(qualification.HTTP_CHECKS, True),
    )
    qualification.inspect_receipt(path.parent, receipt)
    return receipt


def mock_video_decoder(monkeypatch, frames):
    width, height = frames[0].size
    # Supply the decoder boundary so the assertions exercise the qualification logic on all hosts.
    probe = {
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": width,
                "height": height,
                "avg_frame_rate": "10/1",
            }
        ],
        "format": {"duration": "0.5", "format_name": "mov,mp4"},
    }
    monkeypatch.setattr(qualification.subprocess, "check_output", lambda args: json.dumps(probe))
    raw = b"".join(frame.tobytes() for frame in frames)
    decoder = SimpleNamespace(stdout=BytesIO(raw), wait=lambda: 0)
    monkeypatch.setattr(qualification.subprocess, "Popen", lambda *a, **kw: nullcontext(decoder))


@pytest.mark.parametrize(
    "case,dx,expected",
    [("text-to-video", -4, False), ("text-to-video", 4, True), ("image-to-video", 4, True)],
)
def test_motion_qualification_requires_the_prompted_direction(
    tmp_path, monkeypatch, case, dx, expected
):
    width, height = 80, 64
    frames = []
    for i in range(5):
        frame = Image.new("RGB", (width, height), "blue")
        x = 28 + i * dx
        if case == "text-to-video":
            ImageDraw.Draw(frame).ellipse((x, 20, x + 18, 38), fill="yellow")
        else:
            ImageDraw.Draw(frame).polygon([(x, 38), (x + 16, 16), (x + 16, 38)], fill="red")
        frames.append(frame)

    mock_video_decoder(monkeypatch, frames)
    artifact = tmp_path / "video.mp4"
    artifact.write_bytes(b"mock container")
    request = dict(prompt=qualification.PROMPTS[case], width=width, height=height, frames=5, fps=10)
    if case == "image-to-video":
        source = Image.new("RGB", (width * 2, height), "white")
        source.paste(frames[0], (width // 2, 0))
        source.save(tmp_path / "source.png")
        request.update(
            image_file="source.png",
            image_sha256=qualification.sha((tmp_path / "source.png").read_bytes()),
        )
    receipt = inspect_fixture(artifact, request)

    assert receipt["checks"]["motion"] and receipt["technical_passed"]
    assert receipt["decoded"]["subject_motion"]["endpoint_dx_px"] == pytest.approx(4 * dx)
    assert receipt["semantic_checks"]["subject_moves_right"] is expected
    assert receipt["passed"] is expected
    if case == "image-to-video":
        assert receipt["decoded"]["source_to_first_frame_rgb_mae"] == 0


@pytest.mark.parametrize(
    "subject,background,expected",
    [("red", "blue", True), ("green", "blue", False), ("red", "gray", False)],
)
def test_sailboat_requires_red_subject_and_blue_surroundings(
    tmp_path, subject, background, expected
):
    frame = Image.new("RGB", (80, 64), background)
    draw = ImageDraw.Draw(frame)
    draw.rectangle((0, 0, 9, 9), fill="white")
    draw.polygon([(27, 38), (50, 18), (50, 38)], fill=subject)
    path = tmp_path / "image.png"
    frame.save(path)
    request = dict(prompt=qualification.PROMPTS["text-to-image"], width=80, height=64)
    receipt = inspect_fixture(path, request)
    assert receipt["technical_passed"]
    assert receipt["semantic_checks"] == {
        "red_subject_in_center": subject == "red",
        "surrounding_blue": background == "blue",
    }
    assert receipt["passed"] is expected
    assert receipt["qualified"] is None


@pytest.mark.parametrize("automated,reviewed", [(True, False), (False, True), (True, True)])
def test_visual_review_qualifies_only_its_artifact(tmp_path, automated, reviewed):
    frame = Image.new("RGB", (80, 64), "blue")
    draw = ImageDraw.Draw(frame)
    draw.polygon([(27, 38), (50, 18), (50, 38)], fill="red")
    draw.rectangle((0, 0, 9, 9), fill="white")
    artifact = tmp_path / "image.png"
    frame.save(artifact)
    request = dict(prompt=qualification.PROMPTS["text-to-image"], width=80, height=64, seed=42)
    report = inspect_fixture(artifact, request)
    report["checks"]["correct_seed"] = automated
    review = {
        "artifact_sha256": report["sha256"],
        "passed": reviewed,
        "observations": "Synthetic case",
    }
    report.update(
        visual_review=review.copy(), observed_utc="2026-12-01T12:00:00Z", http_seconds=1.25
    )
    receipt = tmp_path / "image.json"
    assert qualification.save_inspected(receipt, report) is automated
    saved = json.loads(receipt.read_text())
    assert saved["passed"] is automated
    assert saved["qualified"] is (automated and reviewed)
    assert saved["visual_review"] == review
    assert saved["request"] == request
    assert saved["observed_utc"] == "2026-12-01T12:00:00Z" and saved["http_seconds"] == 1.25

    report["visual_review"]["artifact_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Visual review digest"):
        qualification.save_inspected(receipt, report)
    assert json.loads(receipt.read_text()) == saved


@pytest.mark.parametrize(
    ("case", "task"), [("flag-in-wind", "text-to-video"), ("boat-on-ripples", "image-to-video")]
)
@pytest.mark.parametrize(
    ("color", "moves", "expected"),
    [("red", True, True), ("red", False, False), ("yellow", True, False)],
)
def test_named_case_requires_red_subject_motion(
    tmp_path, monkeypatch, case, task, color, moves, expected
):
    frames = []
    for i in range(5):
        # The changing blue background always passes whole-frame motion.
        frame = Image.new("RGB", (80, 64), (0, 30, 150 + 15 * i))
        x = 38 - 2 * i if moves else 38
        ImageDraw.Draw(frame).rectangle((x, 24, x + 16, 37), fill=color)
        frames.append(frame)
    mock_video_decoder(monkeypatch, frames)
    artifact = tmp_path / (case + ".mp4")
    artifact.write_bytes(b"mock container")
    request = dict(prompt=qualification.PROMPTS[case], width=80, height=64, frames=5, fps=10)
    if task == "image-to-video":
        source = tmp_path / "text-to-image.png"
        frames[0].save(source)
        request.update(image_file=source.name, image_sha256=qualification.sha(source.read_bytes()))
    receipt = inspect_fixture(artifact, request)
    assert qualification.http_task(case) == task
    assert receipt["technical_passed"]
    assert receipt["semantic_checks"] == {
        "red_subject_and_blue_surroundings": color == "red",
        "subject_region_motion": expected,
    }
    assert receipt["passed"] is expected


def test_publisher_cat_uses_temporal_checks_and_reviewed_identity(tmp_path, monkeypatch):
    case = "publisher-cat"
    assert qualification.PROMPTS[case] == "a lovely cat"
    assert qualification.http_task(case) == "text-to-video"
    # Gray frames have distinct content, with no red/yellow subject or specified direction.
    frames = [Image.new("RGB", (80, 64), (i * 12,) * 3) for i in range(5)]
    mock_video_decoder(monkeypatch, frames)
    artifact = tmp_path / "publisher-cat.mp4"
    artifact.write_bytes(b"mock container")
    request = dict(prompt="a lovely cat", width=80, height=64, frames=5, fps=10)
    receipt = inspect_fixture(artifact, request)
    assert receipt["checks"]["motion"] and receipt["passed"]
    assert receipt["semantic_checks"] == {}
    assert "subject_motion" not in receipt["decoded"]
    assert receipt["qualified"] is None
    receipt["visual_review"] = {"artifact_sha256": receipt["sha256"], "passed": False}
    mock_video_decoder(monkeypatch, frames)
    qualification.inspect_receipt(tmp_path, receipt)
    assert receipt["qualified"] is False
