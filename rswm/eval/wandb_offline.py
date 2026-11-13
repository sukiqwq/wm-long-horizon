"""Read the history rows of an offline wandb run file (run-*.wandb) without wandb-core / network.

The file is a LevelDB-style record log: 32 KiB blocks of records with a 7-byte header
(crc32 u32, length u16, type u8; type 1 = full, 2 = first, 3 = middle, 4 = last fragment); the file
starts with a 7-byte magic header. Each reassembled record is a wandb_internal_pb2.Record.

    rows = history("outputs/pusht/e0_dino/t1_unroll/0_r1000e10")   # run dir or .wandb file
    -> list of dicts (one per logged step; the rswm trainer logs one row per epoch with epoch-mean metrics)
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Dict, List

BLOCK = 32768
HEADER = 7


def _records(path: Path):
    from wandb.proto import wandb_internal_pb2 as pb

    data = path.read_bytes()
    pos = HEADER  # file header
    buf = b""
    while pos + HEADER <= len(data):
        if BLOCK - pos % BLOCK < HEADER:  # block trailer padding
            pos += BLOCK - pos % BLOCK
            continue
        _, length, rtype = struct.unpack("<IHB", data[pos : pos + HEADER])
        pos += HEADER
        chunk = data[pos : pos + length]
        pos += length
        if rtype == 0 and length == 0:
            continue
        if rtype == 1:
            buf = chunk
        elif rtype == 2:
            buf = chunk
            continue
        elif rtype == 3:
            buf += chunk
            continue
        elif rtype == 4:
            buf += chunk
        else:
            continue
        rec = pb.Record()
        try:
            rec.ParseFromString(buf)
        except Exception:
            continue
        yield rec


def find_file(run: str | Path) -> Path:
    p = Path(run)
    if p.suffix == ".wandb":
        return p
    files = sorted(p.glob("wandb/*run-*/run-*.wandb"))
    if not files:
        raise FileNotFoundError(f"no run-*.wandb under {p}/wandb")
    return files[-1]


def history(run: str | Path) -> List[Dict]:
    rows = []
    for rec in _records(find_file(run)):
        if rec.WhichOneof("record_type") == "history":
            rows.append({(it.key or ".".join(it.nested_key)): json.loads(it.value_json) for it in rec.history.item})
    return rows


if __name__ == "__main__":
    import sys

    rows = history(sys.argv[1])
    keys = sorted({k for r in rows for k in r})
    print(len(rows), "rows;", len(keys), "keys")
    for r in rows:
        print({k: r[k] for k in ("epoch", "train_loss", "val_loss") if k in r})
