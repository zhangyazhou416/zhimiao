#!/usr/bin/env python3
# zhimiao/scripts/make_ohos_icon.py
#
# 生成鸿蒙应用图标（纯色 + 简单爪印形状的 PNG），不依赖 PIL：
#   python scripts/make_ohos_icon.py <输出路径> [尺寸]
# 用 zlib+struct 手写最小 PNG 编码器（stdlib 即可）。
import struct
import sys
import zlib


def png_chunk(chunk_type, payload):
    return (struct.pack(">I", len(payload)) + chunk_type + payload +
            struct.pack(">I", zlib.crc32(chunk_type + payload) & 0xFFFFFFFF))


def write_png(path, width, height, pixel_fn):
    """pixel_fn(x, y) -> (r, g, b)"""
    rows = bytearray()
    for y in range(height):
        rows.append(0)  # filter type: none
        for x in range(width):
            r, g, b = pixel_fn(x, y)
            rows += bytes((r, g, b))
    signature = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8bit RGB
    png = (signature + png_chunk(b"IHDR", ihdr) +
           png_chunk(b"IDAT", zlib.compress(bytes(rows), 9)) + png_chunk(b"IEND", b""))
    with open(path, "wb") as output_file:
        output_file.write(png)


def main():
    output_path = sys.argv[1]
    size = int(sys.argv[2]) if len(sys.argv) > 2 else 216
    center = size / 2.0
    # 米白底 + 墨绿圆角感主色 + 简化爪印（1 大掌 + 4 趾）
    background = (245, 244, 239)
    accent = (74, 124, 89)

    def pixel(x, y):
        dx = x - center
        dy = y - center
        # 大掌（中心圆）
        if dx * dx + dy * dy <= (size * 0.26) ** 2:
            return accent
        # 四趾（上方弧形分布）
        for angle_deg in (-52, -19, 19, 52):
            import math
            angle = math.radians(angle_deg)
            toe_dx = math.sin(angle) * size * 0.34
            toe_dy = -math.cos(angle) * size * 0.34
            if (x - (center + toe_dx)) ** 2 + (y - (center + toe_dy)) ** 2 <= (size * 0.085) ** 2:
                return accent
        return background

    write_png(output_path, size, size, pixel)
    print(f"图标已生成: {output_path} ({size}x{size})")


if __name__ == "__main__":
    main()
