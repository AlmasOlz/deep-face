"""Compare live-pipeline settings on a fixed user-supplied frame, in memory."""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--source", required=True)
parser.add_argument("--frame", required=True)
parser.add_argument("--det", type=int, choices=(160, 320, 640), required=True)
parser.add_argument("--size", type=int, choices=(64, 96, 128), default=128)
args = parser.parse_args()
os.environ["DLC_SWAP_SIZE"] = str(args.size)
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ["KERAS_HOME"] = str(ROOT / "models/keras")
os.environ["OPENNSFW2_HOME"] = str(ROOT / "models/opennsfw2")
os.environ["PATH"] = os.pathsep.join(str(p) for p in (ROOT / "tools/ffmpeg").glob("*/bin")) + os.pathsep + os.environ["PATH"]
sys.argv = [str(ROOT / "run.py"), "--execution-provider", "cuda",
            "--execution-threads", "2", "--max-memory", "8",
            "--det-size", str(args.det), "--nsfw-filter"]
import run
import cv2
import numpy as np
import torch
from modules import core, globals, imread_unicode
from modules.face_analyser import get_one_face, get_face_analyser, detect_one_face_fast
from modules.processors.frame import face_swapper

core.parse_args()
assert core.pre_check() and face_swapper.pre_check(), "Project pre-check failed"
core.limit_resources()
globals.sharpness = 0.4
globals.opacity = 1.0
globals.mouth_mask = False
globals.poisson_blend = False
globals.live_async_swap = False
globals.enable_interpolation = False
source_frame = imread_unicode(args.source)
frame = imread_unicode(args.frame)
assert source_frame is not None and frame is not None, "Input could not be read"
frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)
source = get_one_face(source_frame)
target = detect_one_face_fast(frame)
assert source is not None and target is not None, "Face not detected at this detector size"
assert get_face_analyser().det_model.session.get_providers()[0] == "CUDAExecutionProvider"
assert face_swapper.get_face_swapper().session.get_providers()[0] == "CUDAExecutionProvider"
if args.size != 128:
    assert not face_swapper._cuda_graph_session["recorded"], "Original model fallback"

times, detections, swaps, sharpening = [], [], [], []
for i in range(48):
    torch.cuda.synchronize()
    start = time.perf_counter()
    temp = frame.copy()
    # Same cadence as the live worker at a 30-fps camera: detect every 2 frames.
    if i % 2 == 0:
        target = detect_one_face_fast(temp)
    assert target is not None
    after_detection = time.perf_counter()
    temp = face_swapper.swap_face(source, target, temp)
    after_swap = time.perf_counter()
    temp = face_swapper.apply_post_processing(temp, [target.bbox.astype(int)])
    torch.cuda.synchronize()
    end = time.perf_counter()
    assert np.isfinite(temp).all() and np.any(temp != frame)
    if i >= 8:
        times.append(end - start)
        detections.append(after_detection - start)
        swaps.append(after_swap - after_detection)
        sharpening.append(end - after_swap)

free, total = torch.cuda.mem_get_info()
report = {
    "swap_size": args.size,
    "det_size": args.det, "frame_size": [640, 480], "measured_frames": len(times),
    "fixed_user_supplied_frame": True, "images_saved": False,
    "effective_processing_fps": round(len(times) / sum(times), 2),
    "median_frame_ms": round(statistics.median(times) * 1000, 2),
    "mean_detection_and_copy_ms_per_frame": round(statistics.mean(detections) * 1000, 2),
    "mean_swap_ms": round(statistics.mean(swaps) * 1000, 2),
    "mean_sharpening_ms": round(statistics.mean(sharpening) * 1000, 2),
    "cuda_graph": face_swapper._cuda_graph_session["recorded"],
    "vram_free_mib": round(free / 2**20), "vram_total_mib": round(total / 2**20),
    "limits": "Pipeline only: camera capture, Qt display and OBS are excluded. Face is stationary."
}
(ROOT / f"logs/fps-benchmark-{args.det}-{args.size}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report), flush=True)
