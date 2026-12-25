"""Make fixed local training and development inputs. Never load test data."""

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np

CIFAR = [
    "c99cafc152244af753f735de768cd75f",
    "d4bba439e000b95fd0a9bffe97cbabec",
    "54ebc095f3ab1f0389bbae665268c751",
    "634d18415352ddfa80567beed471001a",
    "482c414d41f54cd18b22e5b47cb7c3cb",
]
WIKI = {
    "train": (
        2**24 + 1,
        "022262609ccc0abbf48d0ccea85b9ceb80d15ce2a9e571aea63ae924f84216fc",
    ),
    "validation": (
        2**17 + 1,
        "5a45195ab14fd56593989671bc8d3277168c8cbb11798481d9ff604c5aa9c7eb",
    ),
}


def wiki(root, split):
    from pyarrow import ipc

    size, expected = WIKI[split]
    buf = bytearray()
    for f in sorted(root.glob(f"wikitext-{split}*.arrow")):
        with f.open("rb") as file:
            for batch in ipc.open_stream(file):
                for line in batch.column("text").to_pylist():
                    buf.extend(line.encode() + b"\n")
                    if len(buf) >= size:
                        data = buf[:size]
                        digest = hashlib.sha256(data).hexdigest()
                        if digest != expected:
                            raise ValueError(f"unexpected {split} prefix {digest}")
                        return np.frombuffer(data, dtype=np.uint8)
    raise ValueError(f"missing {split} prefix")


def cifar(root):
    images = []
    labels = []
    for i, expected in enumerate(CIFAR, 1):
        raw = (root / f"data_batch_{i}").read_bytes()
        if hashlib.md5(raw).hexdigest() != expected:
            raise ValueError(f"unrecognized CIFAR training batch {i}")
        batch = pickle.loads(raw, encoding="bytes")
        images.append(batch[b"data"])
        labels.extend(batch[b"labels"])
    return np.concatenate(images).reshape(50000, 3, 32, 32), np.array(
        labels, dtype=np.int64
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wiki", type=Path)
    p.add_argument("cifar", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    arrays = {k: wiki(a.wiki, k) for k in WIKI}
    arrays["images"], arrays["labels"] = cifar(a.cifar)
    a.out.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name, data in arrays.items():
        f = a.out / (name + ".npy")
        np.save(f, data, allow_pickle=False)
        hashes[name] = hashlib.sha256(f.read_bytes()).hexdigest()
    (a.out / "hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print(hashes)


if __name__ == "__main__":
    main()
