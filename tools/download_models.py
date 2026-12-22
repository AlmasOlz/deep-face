"""Download project models and verify repository LFS SHA256/size metadata."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
META = json.loads((ROOT / "downloads/models-metadata.json").read_text(encoding="utf-8-sig"))
SELECTED = [m for m in META if m["path"] in ("inswapper_128.onnx", "gfpgan-1024.onnx")
            or (m["path"].startswith("buffalo_l/") and m["path"].endswith(".onnx"))]


def download(meta):
    name = meta["path"]
    target = ROOT / "models" / name
    if name.startswith("buffalo_l/"):
        target = ROOT / "models/insightface/models/buffalo_l" / Path(name).name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size == meta["size"]:
        digest = hashlib.file_digest(target.open("rb"), "sha256").hexdigest()
        if digest == meta["lfs"]["oid"]:
            return {"file": str(target.relative_to(ROOT)), "size": meta["size"], "sha256": digest}
    url = "https://huggingface.co/hacksider/deep-live-cam/resolve/main/" + name
    partial = target.with_suffix(".onnx.part")
    for attempt in range(4):
        try:
            print("Downloading", name, flush=True)
            request = urllib.request.Request(url, headers={"User-Agent": "Deep-Live-Cam-Setup"})
            with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as out:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
            with partial.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            if partial.stat().st_size != meta["size"] or digest != meta["lfs"]["oid"]:
                raise ValueError("Model size or SHA256 mismatch: " + name)
            partial.replace(target)
            print("Verified", name, meta["size"], digest, flush=True)
            return {"file": str(target.relative_to(ROOT)), "url": url, "size": meta["size"], "sha256": digest}
        except Exception as error:
            print(name, repr(error), flush=True)
            if attempt == 3:
                raise
            time.sleep(2)


if __name__ == "__main__":
    (ROOT / "logs").mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        result = list(pool.map(download, SELECTED))
    (ROOT / "logs/models-verified.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
