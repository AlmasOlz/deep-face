"""Open the project's actual webcam preview for setup, without a source photo.

No images are saved. Source selection remains the user's choice.
"""
import os
from pathlib import Path
import sys
import json
import statistics
import time

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ["KERAS_HOME"] = str(ROOT / "models/keras")
os.environ["OPENNSFW2_HOME"] = str(ROOT / "models/opennsfw2")
os.environ["PATH"] = os.pathsep.join(str(p) for p in (ROOT / "tools/ffmpeg").glob("*/bin")) + os.pathsep + os.environ["PATH"]
sys.argv = [str(ROOT / "run.py"), "--execution-provider", "cuda", "--execution-threads", "2", "--det-size", "320", "--max-memory", "8", "--nsfw-filter"]
import run
from modules import core, ui
from PySide6.QtCore import QTimer

core.parse_args()
if not core.pre_check():
    raise RuntimeError("Project pre-check failed")
for processor in core.get_frame_processors_modules(core.modules.globals.frame_processors):
    if not processor.pre_check():
        raise RuntimeError("Processor pre-check failed")
window = ui.init(core.start, core.destroy, "en")

def open_camera():
    import numpy as np
    import torch
    from insightface.app.common import Face
    from modules.face_analyser import get_face_analyser
    from modules.processors.frame import face_swapper
    analyser = get_face_analyser()
    assert analyser.det_model.session.get_providers()[0] == "CUDAExecutionProvider"
    swapper = face_swapper.get_face_swapper()
    assert swapper is not None and swapper.session.get_providers()[0] == "CUDAExecutionProvider"
    # Exercise alignment, CUDA graph inference and paste-back using synthetic
    # data only. This does not choose or store a photograph for the user.
    synthetic = np.full((480, 640, 3), 127, dtype=np.uint8)
    source = Face(embedding=np.ones(512, dtype=np.float32))
    target = Face(bbox=np.array([220, 120, 420, 350], dtype=np.float32),
                  kps=np.array([[270, 195], [370, 195], [320, 245], [280, 300], [360, 300]], dtype=np.float32))
    times = []
    for i in range(6):
        start = time.perf_counter()
        processed = face_swapper.swap_face(source, target, synthetic.copy())
        if i >= 2:
            times.append((time.perf_counter() - start) * 1000)
    assert np.isfinite(processed).all() and np.any(processed != synthetic), "Swap pipeline did not change synthetic frame"
    free, total = torch.cuda.mem_get_info()
    evidence = {"synthetic_input": True, "user_photo_selected": False,
                "changed_values": int(np.count_nonzero(processed != synthetic)),
                "median_pipeline_ms": round(statistics.median(times), 2),
                "cuda_graph": face_swapper._cuda_graph_session["recorded"],
                "vram_free_mib": round(free / 2**20), "vram_total_mib": round(total / 2**20)}
    (ROOT / "logs/pipeline-verification.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print("[SETUP] Pipeline verified:", evidence, flush=True)
    names = ui._MAIN._camera_names
    indices = ui._MAIN._camera_indices
    choices = [(idx, name) for idx, name in zip(indices, names) if "OBS" not in name.upper()]
    if not choices:
        raise RuntimeError("No physical camera found")
    index, name = choices[0]
    print("[SETUP] Testing physical camera:", name, "index", index, flush=True)
    ui._open_webcam_preview(index)
    ui.update_status("Camera test: select your source photo when ready. No frames are saved.")

QTimer.singleShot(500, open_camera)
window.mainloop()
