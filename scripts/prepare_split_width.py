"""Prepare fixed language inputs from a cached WikiText-103 raw v1 Arrow directory."""

import argparse
import hashlib
import io
import json
from pathlib import Path

from scripts.split_width import ORIGINAL, REPO, protocol


def arrays(root):
    import numpy as np
    from pyarrow import ipc

    from scripts.prepare_split_data import wiki

    extra = protocol()["supplement"]
    raw = bytearray()
    for f in sorted(root.glob("wikitext-validation*.arrow")):
        with f.open("rb") as stream:
            for batch in ipc.open_stream(stream):
                for line in batch.column("text").to_pylist():
                    raw.extend(line.encode() + b"\n")
    if hashlib.sha256(raw).hexdigest() != extra["validation_sha256"]:
        raise ValueError("wrong validation corpus")
    v = wiki(root, "validation")
    start = extra["start_byte"]
    end = extra["end_byte_exclusive"]
    if start != len(v) or end != start + extra["block_targets"] * extra["blocks"] + 1:
        raise ValueError("inconsistent validation slices")
    return {
        "train": wiki(root, "train"),
        "validation": v,
        "tail": np.frombuffer(raw[start:end], dtype=np.uint8),
    }


def prepare(root, dest):
    import numpy as np

    expected = json.loads((REPO / ORIGINAL).read_text())["protocol"]["sha256"]
    expected["tail"] = protocol()["supplement"]["tail_npy_sha256"]
    data = {}
    for name, arr in arrays(root).items():
        buf = io.BytesIO()
        np.save(buf, arr, allow_pickle=False)
        if hashlib.sha256(buf.getvalue()).hexdigest() != expected[name]:
            raise ValueError(f"unexpected {name} array")
        data[name] = buf.getvalue()
    dest.mkdir(parents=True, exist_ok=False)
    for name, content in data.items():
        (dest / (name + ".npy")).write_bytes(content)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wiki", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    prepare(args.wiki, args.out)
