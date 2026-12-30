"""
Minimal PLY reader/writer (NumPy only).

Open3D's file I/O fails on Windows when the path contains non-ASCII characters, so the maps
are written/read with this module (Open3D is still used for the in-memory filters).
Writes binary little-endian PLY with x, y, z (float32) and red, green, blue (uchar); reads
ascii / binary_little_endian / binary_big_endian vertex elements with any scalar properties.
"""
from __future__ import annotations

import numpy as np

_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
          "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
          "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def write_ply(path: str, points: np.ndarray, colors: np.ndarray = None):
    P = np.asarray(points, np.float32)
    n = len(P)
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if colors is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    arr = np.empty(n, dtype=fields)
    arr["x"], arr["y"], arr["z"] = P[:, 0], P[:, 1], P[:, 2]
    hdr = ["ply", "format binary_little_endian 1.0", f"element vertex {n}",
           "property float x", "property float y", "property float z"]
    if colors is not None:
        C = np.asarray(colors)
        if C.dtype != np.uint8:
            C = np.clip(np.round(255 * C), 0, 255).astype(np.uint8)
        if C.ndim == 1:
            C = np.repeat(C[:, None], 3, axis=1)
        arr["red"], arr["green"], arr["blue"] = C[:, 0], C[:, 1], C[:, 2]
        hdr += ["property uchar red", "property uchar green", "property uchar blue"]
    hdr.append("end_header")
    with open(path, "wb") as f:
        f.write(("\n".join(hdr) + "\n").encode("ascii"))
        f.write(arr.tobytes())


def read_ply(path: str):
    """Return (points (N,3) float64, colors (N,3) uint8 or None)."""
    with open(path, "rb") as f:
        fmt, n, props, in_vertex = None, 0, [], False
        while True:
            line = f.readline().decode("ascii", errors="replace").strip()
            if line.startswith("format"):
                fmt = line.split()[1]
            elif line.startswith("element"):
                _, name, cnt = line.split()
                in_vertex = name == "vertex"
                if in_vertex:
                    n = int(cnt)
                elif n and not props:
                    pass
            elif line.startswith("property") and in_vertex:
                parts = line.split()
                if parts[1] == "list":
                    raise ValueError("list properties in the vertex element are not supported")
                props.append((parts[2], _TYPES[parts[1]]))
            elif line == "end_header":
                break
        if fmt == "ascii":
            data = np.array(f.read().split()[:n * len(props)], dtype=np.float64).reshape(n, len(props))
            arr = {name: data[:, i] for i, (name, _) in enumerate(props)}
        else:
            end = "<" if fmt == "binary_little_endian" else ">"
            dt = np.dtype([(name, end + t) for name, t in props])
            raw = np.frombuffer(f.read(n * dt.itemsize), dtype=dt, count=n)
            arr = {name: raw[name] for name, _ in props}
    P = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)
    C = None
    if all(k in arr for k in ("red", "green", "blue")):
        C = np.column_stack([arr["red"], arr["green"], arr["blue"]]).astype(np.uint8)
    return P, C
