"""Creates a tiny fake dataset so you can check the pipeline runs before downloading the real one.
Usage:  python scripts/make_dummy_data.py  (writes to data/dummy/)
"""
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(__file__).resolve().parent.parent / "data" / "dummy"
rng = np.random.default_rng(0)
for split, n in [("train", 40), ("val", 4), ("test", 12)]:
    for cls in ["NORMAL", "PNEUMONIA"]:
        d = root / split / cls
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            arr = rng.normal(120, 30, (256, 256))
            if cls == "PNEUMONIA":  # a bright blob so there's something to learn
                arr[80:180, 60:140] += 70
            Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(d / f"{i}.png")
print(f"Dummy data written to {root}")
