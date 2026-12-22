"""Execute the real ONNX networks; record node-level CUDA profiling evidence."""
import collections
import gc
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch  # Preload the matching CUDA 12.8 / cuDNN 9 DLLs.
import numpy as np
import onnx
import onnxruntime as ort

report = {"python": sys.version, "torch": torch.__version__,
          "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
          "gpu": torch.cuda.get_device_name(0), "ort": ort.__version__, "models": []}
models = [
    ("detection", ROOT / "models/insightface/models/buffalo_l/det_10g.onnx", (1, 3, 320, 320)),
    ("recognition", ROOT / "models/insightface/models/buffalo_l/w600k_r50.onnx", (1, 3, 112, 112)),
    ("swap", ROOT / "models/inswapper_128.onnx", (1, 3, 128, 128)),
]
for name, path, image_shape in models:
    onnx.checker.check_model(str(path))
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = str(ROOT / "logs" / (name + "-ort-profile"))
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CUDAExecutionProvider"])
    session.disable_fallback()
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError(name + ": CUDA provider failed to initialize")
    inputs = {}
    for inp in session.get_inputs():
        shape = image_shape if len(inp.shape) == 4 else (1, 512)
        inputs[inp.name] = np.zeros(shape, dtype=np.float32)
        if len(shape) == 2:
            inputs[inp.name][0, 0] = 1.0
    times = []
    for i in range(8):
        start = time.perf_counter()
        result = session.run(None, inputs)
        elapsed = (time.perf_counter() - start) * 1000
        if i >= 3:
            times.append(elapsed)
        if not all(np.isfinite(array).all() for array in result):
            raise RuntimeError(name + ": non-finite model output")
    profile_path = Path(session.end_profiling())
    events = json.loads(profile_path.read_text(encoding="utf-8"))
    providers = collections.Counter(e.get("args", {}).get("provider") for e in events
                                    if e.get("args", {}).get("provider"))
    cuda_nodes = [e for e in events if e.get("args", {}).get("provider") == "CUDAExecutionProvider"]
    if not cuda_nodes:
        raise RuntimeError(name + ": no actual CUDA kernels in profile")
    entry = {"model": name, "providers": dict(providers), "finite_outputs": True,
             "median_ms": round(statistics.median(times), 2),
             "cuda_kernel_ms": round(sum(e.get("dur", 0) for e in cuda_nodes) / 1000, 2),
             "profile": str(profile_path.relative_to(ROOT))}
    report["models"].append(entry)
    print(json.dumps(entry), flush=True)
    del session, result
    gc.collect()
(ROOT / "logs/gpu-verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("PASS: real detection, recognition and swap models executed CUDA kernels.", flush=True)
