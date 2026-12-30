"""Install CPU dependencies in the project venv and run EXP-000."""
import hashlib
import subprocess
import sys
import urllib.request
from pathlib import Path

from sam_sanity import EXPECTED_SHA, ROOT, WEIGHTS

SAM = "https://github.com/facebookresearch/segment-anything/archive/6fdee8f2727f4506cfbbe553e23b895e27956588.zip"


def main():
    if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        raise SystemExit("Use the VisionLab .venv Python interpreter")
    pip = [sys.executable, "-m", "pip", "install", "--timeout", "120"]
    subprocess.run(pip + ["torch==2.8.0", "torchvision==0.23.0", "--index-url",
                          "https://download.pytorch.org/whl/cpu"], check=True)
    subprocess.run(pip + [SAM], check=True)
    if not WEIGHTS.exists():
        WEIGHTS.parent.mkdir(exist_ok=True, parents=True)
        temp = WEIGHTS.with_suffix(".pth.part")
        print("Downloading ViT-B weights...", flush=True)
        urllib.request.urlretrieve("https://dl.fbaipublicfiles.com/segment_anything/" + WEIGHTS.name, temp)
        with temp.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != EXPECTED_SHA:
                raise ValueError("Unexpected checkpoint hash. Download kept as .part")
        temp.replace(WEIGHTS)
    subprocess.run([sys.executable, str(ROOT / "scripts/sam_sanity.py"), "--infer"], check=True)


if __name__ == "__main__":
    main()
