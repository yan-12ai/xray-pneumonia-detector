"""Download hf-vision/chest-xray-pneumonia from the Hugging Face Hub and write it as image folders.

Usage:  python scripts/download_data.py            (needs: pip install huggingface_hub pyarrow)
Result: data/chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}/*.jpeg

Images are resized to 256x256 grayscale by default (the model uses 224x224), which makes
CPU training much faster. Use --size 0 to keep the original resolution.
"""
import argparse
import io
import sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as C

SPLITS = {"train": "train-*", "val": "validation-*", "test": "test-*"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(C.DATA_DIR))
    p.add_argument("--size", type=int, default=256, help="resize to SIZE x SIZE; 0 keeps originals")
    args = p.parse_args()

    repo = Path(snapshot_download("hf-vision/chest-xray-pneumonia", repo_type="dataset",
                                  allow_patterns="data/*.parquet"))
    out = Path(args.out)
    for split, pattern in SPLITS.items():
        n = 0
        for f in sorted((repo / "data").glob(pattern + ".parquet")):
            for row in pq.read_table(f).to_pylist():
                folder = out / split / C.CLASSES[row["label"]]
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / f"{split}_{n:05d}.jpeg"
                if args.size:
                    img = Image.open(io.BytesIO(row["image"]["bytes"])).convert("L")
                    img.resize((args.size, args.size), Image.BILINEAR).save(path, quality=95)
                else:
                    path.write_bytes(row["image"]["bytes"])
                n += 1
        print(f"{split}: {n} images")


if __name__ == "__main__":
    main()
