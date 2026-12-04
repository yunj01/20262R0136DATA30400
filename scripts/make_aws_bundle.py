"""Pack the code, data and pre-computed pools needed by src/aws_bigce.py for the SageMaker notebook.

Writes ../aws_upload/bda_bundle.zip and ../aws_upload/bda_bigce.ipynb (next to the repository).
"""
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT.parent / "aws_upload"


def notebook():
    cells = [
        ("markdown", "# DATA304 - large re-ranker (DeBERTa-v3-large)\n"
                     "Run the cells top to bottom every time the notebook is started (packages are lost on stop).\n"
                     "Cell 4 is long; while it runs the notebook is busy, so the 60-minute idle stop does not trigger."),
        ("code", "# 1. packages (re-run after every start)\n"
                 "%pip install -q sentence-transformers==5.1.0 transformers==4.57.6 datasets==4.7.0 accelerate "
                 "sentencepiece==0.2.0 protobuf\n"
                 "!nvidia-smi --query-gpu=name,memory.total --format=csv"),
        ("code", "# 2. unpack the bundle once (upload bda_bundle.zip to the top-level folder first)\n"
                 "import os, zipfile\n"
                 "os.chdir('/home/ec2-user/SageMaker')\n"
                 "import glob, hashlib\n"
                 "parts = sorted(glob.glob('bda_bundle.zip.part*'))  # uploads are size-limited: merge the parts\n"
                 "if parts and not os.path.exists('bda_bundle.zip'):\n"
                 "    with open('bda_bundle.zip', 'wb') as out:\n"
                 "        for p in parts:\n"
                 "            out.write(open(p, 'rb').read())\n"
                 "print('md5', hashlib.md5(open('bda_bundle.zip', 'rb').read()).hexdigest())\n"
                 "if not os.path.exists('bda/src'):\n"
                 "    zipfile.ZipFile('bda_bundle.zip').extractall('.')\n"
                 "os.makedirs('bda/models', exist_ok=True)\n"
                 "os.environ['HF_HOME'] = '/home/ec2-user/SageMaker/hf'\n"
                 "print(sorted(os.listdir('bda/outputs')))"),
        ("code", "# 3. quick check (a few minutes): tiny run of the whole script with a small model\n"
                 "!cd bda/src && python aws_bigce.py --model meta --base cross-encoder/ms-marco-MiniLM-L-6-v2 "
                 "--epochs 1 --max-train 64 --max-rows 20 2>&1 | grep -v Warning | tail -5\n"
                 "!rm -rf bda/models/bigce_meta bda/outputs/big_meta_*"),
        ("code", "# 4. main run: metadata re-ranker, then review-aware re-ranker (long; re-run this cell to resume)\n"
                 "!cd bda/src && PYTORCH_ALLOC_CONF=expandable_segments:True python aws_bigce.py --model meta 2>&1 | grep --line-buffered -v Warning "
                 "| tee -a ../outputs/log_big_meta.txt | grep --line-buffered -E 'training|saved|scoring|done|Error|loss|[0-9]/[0-9]'\n"
                 "!cd bda/src && PYTORCH_ALLOC_CONF=expandable_segments:True python aws_bigce.py --model rev 2>&1 | grep --line-buffered -v Warning "
                 "| tee -a ../outputs/log_big_rev.txt | grep --line-buffered -E 'training|saved|scoring|done|Error|loss|[0-9]/[0-9]'"),
        ("code", "# 5. pack the scores for download (file browser: right-click big_scores.zip -> Download)\n"
                 "import glob, zipfile\n"
                 "os.chdir('/home/ec2-user/SageMaker')\n"
                 "files = sorted(glob.glob('bda/outputs/big_*_v*_*.npy') + glob.glob('bda/outputs/log_big_*.txt'))\n"
                 "with zipfile.ZipFile('big_scores.zip', 'w') as z:\n"
                 "    for f in files:\n"
                 "        z.write(f, os.path.basename(f))\n"
                 "print(files)"),
    ]
    nb = {"cells": [], "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "conda_pytorch", "language": "python", "name": "conda_pytorch"}}}
    for kind, src in cells:
        c = {"cell_type": kind, "metadata": {}, "source": src}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        nb["cells"].append(c)
    return nb


def main():
    OUT.mkdir(exist_ok=True)
    files = sorted((ROOT / "src").glob("*.py"))
    files += [ROOT / "data" / f for f in ("catalog.json", "train_gold.json", "test_queries.json")]
    files += [ROOT / "outputs" / f for f in ("cand_train.npy", "pseudo_v8.json", "pseudo_v8_cand.npy")]
    files += [ROOT / "outputs" / f"{p}_{s}_{k}.npy" for p in ("v7", "v8") for s in ("valA", "valB", "valA3", "test")
              for k in ("cand", "top")]
    with zipfile.ZipFile(OUT / "bda_bundle.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, "bda/" + f.relative_to(ROOT).as_posix())
    json.dump(notebook(), open(OUT / "bda_bigce.ipynb", "w", encoding="utf-8"), indent=1)
    print(f"wrote {OUT / 'bda_bundle.zip'} ({(OUT / 'bda_bundle.zip').stat().st_size / 1e6:.0f} MB) and the notebook")


if __name__ == "__main__":
    main()
