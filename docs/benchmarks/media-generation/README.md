# Local image and video generation

The qualification ran on an Apple M5 Max with 128 GiB unified memory, macOS 27.2.1 and FFmpeg 8.1.1. The client sent authenticated HTTP requests to two standalone loopback workers. It saved each returned media file, verified the model and effective seed, decoded the artifact, and recorded the client latency and rendering-process peak memory. The image-to-video fixture uses the exact PNG from the text-to-image request.

## Qualification results

| Task and case | Local build | HTTP time | Peak renderer RSS | Visual review |
| --- | --- | ---: | ---: | --- |
| [Text to image · red origami boat](text-to-image.png) | Z-Image-Turbo, MLX Q4 | 67.51 s first / 4.55 s warm | 5.94 GiB | Qualified. A centered red boat has defined folds and a reflection on blue water. |
| [Text to video · tabby cat](publisher-cat.mp4) | Wan 2.2 TI2V-5B, Q4_K_S + Q4_K_M UMT5, TAEHV | 178.91 s | 8.91 GiB | Qualified. The cat lifts and turns its head while its face and the scene remain coherent. |
| [Image to video · boat on ripples](boat-on-ripples.mp4) | Wan 2.2 TI2V-5B, Q4_K_S + Q4_K_M UMT5, TAEHV | 209.00 s | 8.92 GiB | Qualified. The boat and reflection stay recognizable as the boat rocks on moving water. |

![Selected decoded frames from the qualified cat and boat clips and the rejected Q4 flag clip](review-frames.jpg)

The final replay on the two local worker processes returned byte-identical artifacts for all three accepted cases. The image took 8.48 s, the cat clip 148.18 s, and the conditioned boat clip 220.65 s. Both workers required bearer authentication and advertised their own model and tasks. [Final loopback replay](live-replay.json)

The 832×480 Z-Image PNG was byte-identical in both requests with seed 42 and eight steps. The first request overlapped part of the full-autoencoder video control. The warm repeat ran with the GPU free of other qualification jobs. MLX reported peaks of 6.24 GiB and 6.34 GiB respectively. [First image receipt](text-to-image.json) · [Warm image receipt](text-to-image-warm.json)

The boat video contains 33 distinct H.264 frames at 12 fps (2.75 seconds). Its decoded first frame differs from the supplied PNG by a mean absolute error of 2.59 on the 0–255 RGB scale. The response and receipt include the conditioning PNG digest. Video timings include the native sampler process startup, model load, rendering and MP4 encoding. Peak RSS is the lifetime maximum for the image worker or the per-request native Wan renderer, measured in GiB. Each time describes one request at the named settings. [Boat video receipt](boat-on-ripples.json)

The published cat prompt produced 33 distinct portrait frames at 480×832 and 24 fps using 20 steps. FP16 with a Q8 encoder also qualified at 166.85 s and 23.72 GiB peak RSS. At Q4 the renderer used 8.91 GiB. Both used the TAEHV codec. [Q4 cat receipt](publisher-cat.json) · [FP16 cat receipt](wan-fp16/publisher-cat.json) · [FP16 cat clip](wan-fp16/publisher-cat.mp4)

The original qualification checkout included other pending portfolio work. Its isolated gateway returned 202 entries and 236 selected builds over authenticated HTTP. Applying the media additions to the main-branch catalog yields 182 entries and 232 selected builds. Task filters returned 10 text-to-image, 7 text-to-video and 7 image-to-video entries. Both local worker declarations matched the model IDs, generation paths and task lists that the running workers returned. [Portfolio and worker discovery](portfolio.json)

For the sailboat PNG, the automated prompt check requires red pixels in at least 1% of the central half of the frame and blue pixels in at least 5% of each outer quarter. A reviewer assesses whether the subject looks like folded paper, whether it floats on water and whether the reflection is convincing.

Each receipt’s `passed` field and the CLI exit status report the automated checks. `qualified` is `null` until a reviewer records a `visual_review` object with the artifact’s full `artifact_sha256` and a boolean `passed` decision. After `--reinspect`, qualification is true only when both automated and visual checks pass. An artifact can meet the numeric motion thresholds while showing a broken sky or implausible subject motion. Offline reinspection verifies the media and review hashes and preserves the review and original request timing.

`--case all` runs the original image, directional tennis-ball video and directional sailboat video. Additional cases can be selected individually. `--case flag-in-wind` uses a text prompt, and `--case boat-on-ripples` conditions on the exact `text-to-image.png` in the output directory. Each saves a receipt and MP4 under its own case name.

The flag and rocking-boat cases require a red subject covering 0.3–60% of the frame and blue covering at least 10% in at least 80% of decoded frames. For the boat, at least half of the red pixels must lie within the central half of the frame’s width and central 60% of its height. At least a quarter of adjacent frame pairs must show an RGB channel changing by 12 or more levels in at least 1% of the combined red silhouettes. A reviewer judges flag and pole identity, credible flutter or rocking, and camera continuity. The original directional cases retain their rightward displacement tests.

The separate `--case publisher-cat` text-to-video control uses the pinned runtime’s exact prompt, `a lovely cat`. Run it with `--width 480 --height 832 --frames 33 --steps 20` to match the upstream example and its default step count. The automated receipt verifies the route, model, seed, codec, dimensions, frame count, frame rate and motion. A checksum-bound visual review decides whether a recognizable cat persists across the clip with coherent anatomy, motion and scene continuity. [Pinned Wan TI2V example](https://github.com/leejet/stable-diffusion.cpp/blob/77b72a2efed78f55de26892c7e909cee001e8b83/docs/wan.md#wan22-ti2v-5b)

## Motion control and decoder comparison

The flag and boat-motion checks assess different behavior from a requested screen direction. For the directional fixtures, at least 80% of the frames must contain the tracked color. Both the endpoint displacement and the fitted horizontal displacement must exceed 1.5% of frame width to the right (minimum 2 px). Visual review also checks the object, action and scene continuity.

| 832×480 Q4 trial | Seed | HTTP time | Horizontal displacement | Visual result |
| --- | ---: | ---: | ---: | --- |
| [Tennis ball](seed-42/text-to-video.json) | 42 | 227.07 s | +11.45 px | The ball rises and approaches the camera. |
| [Tennis ball](text-to-video.json) | 7 | 210.42 s | −1.51 px | The ball stays near the same horizontal position. |
| [Paper boat](seed-42/image-to-video.json) | 42 | 242.84 s | −47.60 px | Folds and reflection persist as the boat drifts left. |
| [Paper boat](image-to-video.json) | 7 | 229.34 s | −38.42 px | Ripples appear and the requested rightward drift is absent. |

The smaller 512×320, 25-frame, 20-step tennis-ball control held the seed, Q4 weights, sampler, guidance and prompt fixed. TAEHV took 52.14 s. Wan’s full autoencoder took 391.47 s, including overlap with the first Z-Image request. Both produced an attached cyan patch, a disrupted background and roughly 42 px of leftward travel. The larger native-profile trials used 30 Euler steps, shift 3, CFG 6 and the runtime's recommended negative prompt. They produced a recognizable tennis ball. [TAEHV control](tiny-codec/text-to-video.json) · [Full autoencoder control](full-codec-baseline/text-to-video.json) · [Native runtime recipe](https://github.com/leejet/stable-diffusion.cpp/blob/77b72a2efed78f55de26892c7e909cee001e8b83/docs/wan.md#wan22-ti2v-5b)

The red-flag fixture passed the automated color and motion gates with all three settings below. Visual review rejected each clip because blocky gray patches spread through the requested clear sky. The resolution and precision comparisons used the same prompt, seed, 33 frames, 30 steps, sampler and TAEHV codec. A numeric pass on this scene did not establish visual continuity.

| Flag trial | HTTP time | Peak renderer RSS | Receipt |
| --- | ---: | ---: | --- |
| Q4, 832×480 | 210.28 s | 8.91 GiB | [Visual review](flag-in-wind.json) |
| Q4, 1280×704 | 569.01 s | 9.22 GiB | [Visual review](wan-1280/flag-in-wind.json) |
| FP16 and Q8 encoder, 832×480 | 226.22 s | 23.72 GiB | [Visual review](wan-fp16/flag-in-wind.json) |

## Run the local workers

To make the workers available through the gateway, configure `MEDIA_IMAGE_WORKER_PORT=8095`, `MEDIA_VIDEO_WORKER_PORT=8096`, and `MEDIA_WORKER_TOKEN_FILE` in its environment. The file holds one active worker bearer as plain text and should be readable only by the gateway operator. Restart the gateway after changing its environment. Clients use their regular gateway bearer on port 8080. Its authenticated `GET /v1/models` lists each reachable worker’s model, generation endpoint, and tasks. Requests go through the same generation paths documented below. The gateway enables media only on an authenticated unrestricted deployment.

Use Apple Silicon, Python 3.12, FFmpeg with libx264, and separate Python environments for MFLUX and the video worker. For a fresh installation, run these commands from the repository root. Set `AUTH_KEYS_FILE` to an operator-provisioned media-worker key file using the gateway's JSON key format. Use one Uvicorn process per worker. Run the image and video server commands in separate shells with the common environment settings below. Both workers require bearer authentication and an unrestricted standalone deployment. They reject gateway configurations that require signed routing, workload certification, runtime control or guardrail enforcement. The examples use ports 8095 and 8096. The production gateway on 8080 has its own registry and policies. The qualification host uses the owner-only `~/.config/inference_engine/media-worker-keys.json` for these workers.

```sh
image_env="$HOME/.cache/inference_engine/media-runtimes/z-image"
video_env="$HOME/.cache/inference_engine/media-runtimes/wan"
uv venv --python 3.12 "$image_env"
uv venv --python 3.12 "$video_env"
uv pip install --python "$image_env/bin/python" -r docs/benchmarks/media-generation/image-requirements.txt
uv pip install --python "$video_env/bin/python" -r docs/benchmarks/media-generation/video-requirements.txt
export PYTHONPATH=src AUTH_ENABLED=true AUTH_KEYS_FILE="$HOME/.config/inference_engine/media-worker-keys.json"
```

Stage the complete MLX snapshot, including its tokenizer, before starting the image worker.

```sh
"$image_env/bin/python" scripts/model_portfolio.py download mflux-community/z-image-turbo-mflux-q4 --variant Q4
HF_HUB_OFFLINE=1 "$image_env/bin/python" -m uvicorn inference_engine.media_worker:image_app --host 127.0.0.1 --port 8095
```

Build the video executable with Metal support. The worker checks its revision at startup. CMake and a C++ toolchain are required for this build. The denoiser, text encoder and video autoencoder are separately pinned and SHA-256 checked.

```sh
git clone https://github.com/leejet/stable-diffusion.cpp.git /tmp/local-wan-runtime
git -C /tmp/local-wan-runtime checkout 77b72a2efed78f55de26892c7e909cee001e8b83
git -C /tmp/local-wan-runtime submodule update --init --recursive
cmake -S /tmp/local-wan-runtime -B /tmp/local-wan-runtime/build -DSD_METAL=ON -DSD_BUILD_EXAMPLES=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/local-wan-runtime/build --target sd-cli -j
export WAN_SD_CLI=/tmp/local-wan-runtime/build/bin/sd-cli
export WAN_VIDEO_AUTOENCODER=taehv WAN_SAMPLING_PROFILE=native WAN_PRECISION=q4
"$video_env/bin/python" -m inference_engine.media_wan --stage
HF_HUB_OFFLINE=1 "$video_env/bin/python" -m uvicorn inference_engine.media_worker:video_app --host 127.0.0.1 --port 8096
```

For the FP16 comparison, set `WAN_PRECISION=fp16` for staging and serving. This loads the 9,999,658,848-byte FP16 denoiser and 6,043,068,256-byte Q8_0 UMT5 encoder. `WAN_VIDEO_AUTOENCODER=full` selects the original Wan VAE. `WAN_SAMPLING_PROFILE=baseline` selects CFG 5 with an empty negative prompt for the small codec controls. Startup verifies the selected artifacts and serves offline. [Pinned weights and runtime](../../../src/inference_engine/media_wan.py)

## Call and reproduce

Use `GET /v1/models` on the worker to discover its model ID, generation endpoint and tasks. Send JSON with a prompt. Omitting `model` uses that worker's pinned model. Supplying its ID explicitly reaches the same model. Optional fields include `width`, `height`, `steps` and `seed`. Video also accepts `frames` (4n+1), `fps`, and `image` (raw base64 of one PNG or JPEG, up to 4 MiB). Input frames are center-cropped and resized to the requested aspect ratio. Each worker admits one render at a time and returns HTTP 429 while occupied. The synchronous response includes the effective seed, model, task, generation time, backend details and one base64 artifact in `data[0].b64_json`.

```sh
curl --fail-with-body http://127.0.0.1:8095/v1/images/generations \
  -H "Authorization: Bearer ${MEDIA_BENCH_TOKEN}" -H 'Content-Type: application/json' \
  -d '{"prompt":"A red origami sailboat on calm blue water","seed":42}' > /tmp/image-response.json
```

With both workers running, the qualification client sends each request, saves the exact HTTP artifact, decodes it, and records separate JSON receipts. The image-to-video request uses the PNG returned by text-to-image. Set `MEDIA_BENCH_TOKEN` to an active worker token. Supply a new output directory to retain earlier measurements.

```sh
client="$video_env/bin/python"
out=/tmp/media-qualification
"$client" scripts/qualify_media.py --out "$out" --case text-to-image --width 832 --height 480 --steps 8 --seed 42
"$client" scripts/qualify_media.py --out "$out" --case publisher-cat --width 480 --height 832 --frames 33 --fps 24 --steps 20 --seed 42
for scene in boat-on-ripples flag-in-wind; do
  "$client" scripts/qualify_media.py --out "$out" --case "$scene" --width 832 --height 480 --frames 33 --fps 12 --steps 30 --seed 42
done
```


The direction-control trials use the same video settings with `--case text-to-video` and `--case image-to-video` at seeds 42 and 7. Use a separate output directory for each run, with the original `text-to-image.png` alongside it for conditioning. The client exits with status 1 when the automated gates fail. The `qualified` field records the combined automated and visual verdict. To rerun the checks on a saved artifact without invoking inference, use `--reinspect path/to/receipt.json`.
