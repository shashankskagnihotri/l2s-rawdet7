"""A shared integer RAW quantizer. Only bin boundaries cross the submission boundary."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np


NATIVE_BITS = (10, 12, 14, 24)
DEPTHS = (4, 6, 8)
MAX_BYTES = 64 * 1024
KEYS = {f"{n}-{b}" for n in NATIVE_BITS for b in DEPTHS}


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("Duplicate quantizer key")
    return obj


def validate(tables):
    """Entry k is the least native code mapped to level k or higher."""
    if type(tables) is not dict or set(tables) != KEYS:
        raise ValueError(f"Expected quantizer keys {sorted(KEYS)}")
    for key, starts in tables.items():
        n, b = map(int, key.split("-"))
        if (type(starts) is not list or len(starts) != 1 << b
                or any(type(v) is not int or not 0 <= v <= 1 << n for v in starts)
                or starts[0] != 0 or starts != sorted(starts)):
            raise ValueError(f"{key}: expected {1 << b} nondecreasing integer starts "
                             f"from 0 through {1 << n}, beginning with 0")
    return tables


def loads_quantizer(data):
    """Decode a bounded, data-only quantizer.json from a model bundle."""
    if len(data) > MAX_BYTES:
        raise ValueError("Quantizer exceeds 64 KiB")
    obj = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
    if type(obj) is not dict or set(obj) != {"first_code"}:
        raise ValueError("Expected exactly one first_code object")
    return validate(obj["first_code"])


def dumps_quantizer(tables):
    return (json.dumps({"first_code": validate(tables)}, sort_keys=True,
                       separators=(",", ":")) + "\n").encode("utf-8")


def load_quantizer(path=None):
    """Read custom thresholds or the exact frozen log + gamma baseline."""
    if path is not None:
        with Path(path).open("rb") as stream:
            return loads_quantizer(stream.read(MAX_BYTES + 1))
    data = Path(__file__).with_name("lut.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != "0c39b16238db7a08c691f903932c629442ac17b8cf1a89bbdda3cf6837f6f264":
        raise ValueError("Baseline lut.json differs from the released tables")
    return validate(json.loads(data)["first_code"])


def export_quantizer(fn, path):
    """Compile a local function fn(x, native_bits, bits) over every native code.

    x is a 1D NumPy int64 array of native codes. Return a same-shaped integer
    array of nondecreasing output codes. Repeated boundaries skip levels.
    """
    tables = {}
    chunk = 1 << 20
    for n in NATIVE_BITS:
        for b in DEPTHS:
            counts = np.zeros(1 << b, dtype=np.int64)
            last = 0
            for start in range(0, 1 << n, chunk):
                x = np.arange(start, min(start + chunk, 1 << n), dtype=np.int64)
                y = np.asarray(fn(x, n, b))
                if (y.shape != x.shape or y.dtype.kind not in "iu" or int(y[0]) < last
                        or int(y[-1]) >= 1 << b or np.any(y[1:] < y[:-1])):
                    raise ValueError(f"{n}-{b}: expected monotone integer codes in [0,{(1 << b)-1}]")
                last = int(y[-1])
                counts += np.bincount(y.astype(np.int64, copy=False), minlength=1 << b)
            tables[f"{n}-{b}"] = (counts.cumsum() - counts).tolist()
    payload = dumps_quantizer(tables)
    with Path(path).open("xb") as stream:
        stream.write(payload)


@lru_cache(maxsize=12)
def _expand(native_bits, starts):
    counts = np.diff((*starts, 1 << native_bits))
    return np.repeat(np.arange(len(starts), dtype=np.uint8), counts)


def lookup(tables, native_bits, bits):
    """Expand one set of validated bin boundaries to a code-indexed uint8 LUT."""
    if native_bits not in NATIVE_BITS or bits not in DEPTHS:
        raise ValueError("Unsupported native or target bit depth")
    return _expand(native_bits, tuple(tables[f"{native_bits}-{bits}"]))


def quantize(raw, native_bits, bits, tables):
    """Convert a visible RGGB mosaic to H/2 x W/2 x 3 uint8 RGB integer codes."""
    lut = lookup(tables, native_bits, bits)
    if (raw.ndim != 2 or raw.dtype.kind != "u" or not raw.size
            or any(d % 2 for d in raw.shape) or int(raw.max()) >= len(lut)):
        raise ValueError("Expected an even, unsigned RGGB mosaic in the native range")
    q = lut[raw]
    rgb = np.empty((q.shape[0] // 2, q.shape[1] // 2, 3), dtype=np.uint8)
    rgb[..., 0] = q[0::2, 0::2]
    rgb[..., 1] = np.add(q[0::2, 1::2], q[1::2, 0::2], dtype=np.uint16) // 2
    rgb[..., 2] = q[1::2, 1::2]
    return rgb
