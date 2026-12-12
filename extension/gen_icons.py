"""Generate missing extension icons (pure stdlib PNG writer + numpy)."""
import struct, zlib
import numpy as np

def write_png(path, arr):
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))
    def chunk(typ, data):
        return (struct.pack(">I", len(data)) + typ + data
                + struct.pack(">I", zlib.crc32(typ + data) & 0xFFFFFFFF))
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9))
           + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)
    print(f"wrote {path} ({w}x{h}, {len(png)} bytes)")

BG = (30, 41, 59)    # slate-800
FG = (248, 250, 252) # slate-50

def make_icon(size):
    arr = np.zeros((size, size, 3), np.uint8)
    arr[:] = BG
    # rounded-ish caption card in the middle
    m = max(1, size // 8)
    y0, y1 = int(size * 0.30), int(size * 0.72)
    x0, x1 = m, size - m
    arr[y0:y1, x0:x1] = FG
    if size >= 32:
        p = max(1, size // 12)
        arr[y0 + p:y1 - p, x0 + p:x1 - p] = BG          # inner dark
        # two "text lines"
        band = max(1, (y1 - y0) // 6)
        arr[y0 + 2 * p: y0 + 2 * p + band, x0 + 2 * p: x1 - 2 * p] = FG
        arr[y0 + 2 * p + 2 * band: y0 + 2 * p + 3 * band, x0 + 2 * p: x1 - 3 * p] = FG
    else:
        # tiny: just a thick bar reads better than a framed card
        arr[:] = BG
        arr[int(size*0.40):int(size*0.62), m:size - m] = FG
    return arr

for s in (16, 48, 128):
    write_png(f"icons/icon{s}.png", make_icon(s))