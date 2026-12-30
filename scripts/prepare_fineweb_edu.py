"""Stream and pre-tokenize HuggingFaceFW/fineweb-edu into uint16 .bin shards.

Produces:
  - val_000000.bin (disjoint held-out validation shard from the first documents)
  - train_000000.bin, train_000001.bin, ... (each shard_tokens uint16 tokens)
  - manifest.json (tokenizer, dataset config, token counts, SHA256 per shard)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def _write_shard(path: Path, buf: np.ndarray) -> dict:
    path.write_bytes(buf.tobytes())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"file": path.name, "tokens": int(buf.size), "sha256": digest}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--name", default="sample-10BT")
    parser.add_argument("--split", default="train")
    parser.add_argument("--val-tokens", type=int, default=10_000_000)
    parser.add_argument("--train-tokens", type=int, default=1_000_000_000)
    parser.add_argument("--shard-tokens", type=int, default=100_000_000)
    args = parser.parse_args()

    import tiktoken
    from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token  # 50256, fits cleanly in uint16 (< 65535)

    args.out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(args.dataset, name=args.name, split=args.split, streaming=True)

    val_buf = np.empty(args.val_tokens, dtype=np.uint16)
    val_pos = 0
    val_done = False

    train_buf = np.empty(args.shard_tokens, dtype=np.uint16)
    train_pos = 0
    train_written = 0
    shard_idx = 0
    manifest_val = []
    manifest_train = []

    for doc_idx, row in enumerate(ds):
        tokens = [eot] + enc.encode_ordinary(row["text"])
        arr = np.asarray(tokens, dtype=np.uint16)
        cursor = 0
        while cursor < arr.size:
            if not val_done:
                take = min(args.val_tokens - val_pos, arr.size - cursor)
                val_buf[val_pos : val_pos + take] = arr[cursor : cursor + take]
                val_pos += take
                cursor += take
                if val_pos == args.val_tokens:
                    info = _write_shard(args.out / "val_000000.bin", val_buf)
                    manifest_val.append(info)
                    val_done = True
                    print(f"[VAL] wrote {info['file']} tokens={info['tokens']:,}", flush=True)
                    # Drop the remainder of this document so train/val share zero documents.
                    break
            else:
                remaining_total = args.train_tokens - (train_written + train_pos)
                if remaining_total <= 0:
                    break
                take = min(args.shard_tokens - train_pos, arr.size - cursor, remaining_total)
                train_buf[train_pos : train_pos + take] = arr[cursor : cursor + take]
                train_pos += take
                cursor += take
                if train_pos == args.shard_tokens or (train_written + train_pos) >= args.train_tokens:
                    shard_arr = train_buf[:train_pos]
                    name = f"train_{shard_idx:06d}.bin"
                    info = _write_shard(args.out / name, shard_arr)
                    manifest_train.append(info)
                    train_written += train_pos
                    shard_idx += 1
                    train_pos = 0
                    print(
                        f"[TRAIN] wrote {name} total={train_written:,}/{args.train_tokens:,} (docs={doc_idx + 1:,})",
                        flush=True,
                    )
        if val_done and train_written >= args.train_tokens:
            break

    manifest = {
        "dataset": args.dataset,
        "name": args.name,
        "split": args.split,
        "tokenizer": "tiktoken:gpt2",
        "eot_token": eot,
        "dtype": "uint16",
        "val_shards": manifest_val,
        "train_shards": manifest_train,
        "val_tokens": sum(s["tokens"] for s in manifest_val),
        "train_tokens": sum(s["tokens"] for s in manifest_train),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("[DONE]", json.dumps({"val_tokens": manifest["val_tokens"], "train_tokens": manifest["train_tokens"]}), flush=True)


if __name__ == "__main__":
    main()
