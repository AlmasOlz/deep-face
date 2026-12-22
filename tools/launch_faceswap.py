"""Start the project with local dependencies and a persistent console log."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ["KERAS_HOME"] = str(ROOT / "models/keras")
os.environ["OPENNSFW2_HOME"] = str(ROOT / "models/opennsfw2")
ffmpeg_dirs = list((ROOT / "tools/ffmpeg").glob("*/bin"))
os.environ["PATH"] = os.pathsep.join(map(str, ffmpeg_dirs)) + os.pathsep + os.environ.get("PATH", "")
(ROOT / "logs").mkdir(exist_ok=True)
command = [sys.executable, "-u", str(ROOT / "run.py"),
           "--execution-provider", "cuda", "--execution-threads", "2",
           "--max-memory", "8", "--det-size", "320", "--nsfw-filter", *sys.argv[1:]]
with (ROOT / "logs/faceswap-latest.log").open("w", encoding="utf-8") as log:
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace", bufsize=1) as process:
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
        except KeyboardInterrupt:
            process.terminate()
        code = process.wait()
sys.exit(code)
