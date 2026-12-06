"""Reference NNUE evaluation in numpy, to check the engine's integer inference.

python tools/nnue_check.py <net.nnue> <chunk.bin> [count]
Prints "<fen>\t<eval>" per position (eval in centipawns, side to move's view), computed like
cpp/src/nnue.cpp (exactly for networks without hidden layers). Compare with the engine's "eval" command.
"""
import struct
import sys

import numpy as np


def load_net(path):
    data = open(path, "rb").read()
    assert data[:4] == b"SNNU"
    version, n = struct.unpack_from("<ii", data, 4)
    off = 12
    net = {"n": n, "buckets": 1, "mirror": False, "table": np.zeros(64, np.int64), "l2": 0, "l3": 0}
    if version == 2:
        net["buckets"], mirror = struct.unpack_from("<ii", data, off)
        net["mirror"] = bool(mirror)
        net["table"] = np.frombuffer(data, np.uint8, 64, off + 8).astype(np.int64)
        net["l2"], net["l3"] = struct.unpack_from("<ii", data, off + 72)
        off += 80
    rows = net["buckets"] * 768

    def take(dtype, count, shape=None):
        nonlocal off
        a = np.frombuffer(data, dtype, count, off)
        off += a.nbytes
        return a.reshape(shape) if shape else a

    net["ftw"] = take("<i2", rows * n, (rows, n)).astype(np.int64)
    net["ftb"] = take("<i2", n).astype(np.int64)
    l2, l3 = net["l2"], net["l3"]
    if not l2:
        net["ow"] = take("<i2", 2 * n).astype(np.int64)
        net["ob"] = struct.unpack_from("<i", data, off)[0]
    else:
        net["l1w"] = take("<i2", l2 * 2 * n, (l2, 2 * n)).astype(np.int64)
        net["l1b"] = take("<f4", l2)
        if l3:
            net["l2w"], net["l2b"] = take("<f4", l3 * l2, (l3, l2)), take("<f4", l3)
        net["fow"], net["fob"] = take("<f4", l3 or l2), take("<f4", 1)[0]
    return net


def positions(path, count):
    raw = np.fromfile(path, np.uint8).reshape(-1, 32)[:count]
    for rec in raw:
        occ = int.from_bytes(rec[:8].tobytes(), "little")
        squares = [s for s in range(64) if occ >> s & 1]
        nibs = [(rec[8 + i // 2] >> (4 * (i & 1))) & 15 for i in range(len(squares))]
        yield {sq: (int(nb) >> 3, int(nb) & 7) for sq, nb in zip(squares, nibs)}, int(rec[27])


def fen(pieces, stm_black):
    rows = []
    for r in range(7, -1, -1):
        row, empty = "", 0
        for f in range(8):
            p = pieces.get(r * 8 + f)
            if p is None:
                empty += 1
                continue
            if empty:
                row += str(empty)
                empty = 0
            ch = "pnbrqk"[p[1]]
            row += ch if p[0] else ch.upper()
        rows.append(row + (str(empty) if empty else ""))
    return "/".join(rows) + (" b" if stm_black else " w") + " - - 0 1"


def evaluate(net, pieces, stm_black):
    n = net["n"]
    acc = []
    for persp in (0, 1):
        king = next(sq for sq, (color, ptype) in pieces.items() if color == persp and ptype == 5)
        k = king ^ 56 if persp else king
        flip = 7 if net["mirror"] and (k & 7) >= 4 else 0
        a = net["ftb"].copy()
        for sq, (color, ptype) in pieces.items():
            own = 0 if color == persp else 1
            a += net["ftw"][net["table"][k] * 768 + own * 384 + ptype * 64 + ((sq ^ 56 if persp else sq) ^ flip)]
        acc.append(a)
    us, them = (acc[1], acc[0]) if stm_black else (acc[0], acc[1])
    x = np.concatenate([np.clip(us, 0, 255), np.clip(them, 0, 255)])
    if not net["l2"]:
        total = int(x[:n] @ net["ow"][:n] + x[n:] @ net["ow"][n:]) + net["ob"]
        q = abs(total) * 400 // (255 * 64)  # C++ integer division truncates toward zero
        return q if total >= 0 else -q
    # Float layers: the engine's rounding differs slightly, so expect +-1 cp differences.
    h = np.clip((net["l1w"] @ x) / (255 * 64) + net["l1b"], 0, 1)
    if net["l3"]:
        h = np.clip(net["l2w"] @ h + net["l2b"], 0, 1)
    return int((net["fow"] @ h + net["fob"]) * 400)


def main():
    net = load_net(sys.argv[1])
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    for pieces, stm in positions(sys.argv[2], count):
        print(f"{fen(pieces, stm)}\t{max(-20000, min(20000, evaluate(net, pieces, stm)))}")


if __name__ == "__main__":
    main()
