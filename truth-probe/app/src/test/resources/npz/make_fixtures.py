"""Writes the .npz fixtures for NpzTest with numpy, so the Kotlin reader is checked against real numpy output.

Run from this folder:  python make_fixtures.py
"""
import io
import zipfile

import numpy as np

# Every dtype the reader supports, in C order.
np.savez(
    "dtypes.npz",
    i8=np.array([-128, 0, 127], dtype=np.int8),
    u8=np.array([0, 200, 255], dtype=np.uint8),
    i16=np.array([-32768, 32767], dtype=np.int16),
    i32=np.arange(6, dtype=np.int32).reshape(2, 3) - 3,
    i64=np.array([-(2**40), 2**40], dtype=np.int64),
    u32=np.array([4294967295], dtype=np.uint32),
    f16=np.array([1.5, -2.0, np.inf, 0.0], dtype=np.float16),
    f32=np.array([[0.25, -1.0], [3.5, 1e-8]], dtype=np.float32),
    f64=np.array([1.0 / 3.0], dtype=np.float64),
    b=np.array([True, False, True]),
    scalar=np.float32(7.0),
)

# Deflate-compressed archive.
np.savez_compressed("compressed.npz", x=np.linspace(0, 1, 50, dtype=np.float32))

# A .npy written with format version 2.0 (4-byte header length).
buf = io.BytesIO()
np.lib.format.write_array(buf, np.array([1, 2, 3], dtype=np.int32), version=(2, 0))
with zipfile.ZipFile("version2.npz", "w") as z:
    z.writestr("v2.npy", buf.getvalue())

# Unsupported layouts and types: the reader must refuse them with a clear error.
np.savez("fortran.npz", x=np.asfortranarray(np.arange(6, dtype=np.float32).reshape(2, 3)))
np.savez("bigendian.npz", x=np.array([1, 2], dtype=">i4"))
np.savez("unicode.npz", x=np.array(["a", "b"]))
with zipfile.ZipFile("empty.npz", "w") as z:
    z.writestr("readme.txt", "no arrays here")
