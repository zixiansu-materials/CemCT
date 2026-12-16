"""Load the three published segmentation volumes in Z, Y, X order."""
from hashlib import sha256
from pathlib import Path

import tifffile

DATA = Path(__file__).resolve().parents[2] / "data/experimental/revision"
FILES = {'pore_016.tif': '6b1782a24e414d72c8c7450a0a6863d8f0158bb45eb0a80e370e32ac18dfc251', 'original_labels.tif': '82f6be5dc593fa0476784d327d7f2f63fc65bac639f0f157b129cd5a18ad2358', 'pore_084.tif': '3a6409cf0352423930eeea886b9a9b1b1bbc34280ff1ec1f0c6c2c242a6b8f42'}

def load_masks():
    arrays = []
    for name, digest in FILES.items():
        path = DATA / name
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected segmentation input: {path}")
        arrays.append(tifffile.imread(path))
    low, original, high = arrays
    return low.astype(bool), original == 2, high.astype(bool)
