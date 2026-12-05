#!/usr/bin/env python3
"""Generates high-resolution synthetic test images (2K & 4K) for GPU scaling benchmarks.

Creates deterministic, richly detailed PNG images with:
  1. High-frequency geometric edges & concentric rings (ideal for Sobel + NMS).
  2. High-dynamic-range gradients & simulated sensor noise (ideal for Bilateral + ACES HDR).
"""

import argparse
import math
import os
import struct
import zlib


def write_png_rgb(path: str, width: int, height: int, rgb_bytes: bytearray) -> None:
  """Writes an uncompressed/zlib-compressed 24-bit RGB PNG using pure Python stdlib."""
  def png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    chunk = chunk_type + data
    return (
        struct.pack(">I", len(data))
        + chunk
        + struct.pack(">I", zlib.crc32(chunk) & 0xFFFFFFFF)
    )

  raw = bytearray()
  stride = width * 3
  for y in range(height):
    raw.append(0)  # filter type 0 (None)
    start = y * stride
    raw.extend(rgb_bytes[start : start + stride])

  ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
  idat = zlib.compress(bytes(raw), level=6)

  with open(path, "wb") as f:
    f.write(b"\x89PNG\r\n\x1a\n")
    f.write(png_chunk(b"IHDR", ihdr))
    f.write(png_chunk(b"IDAT", idat))
    f.write(png_chunk(b"IEND", b""))


def generate_hdr_test_scene(width: int, height: int) -> bytearray:
  """Generates a high-contrast scene with geometric shapes, plasma waves, and noise."""
  buf = bytearray(width * height * 3)
  cx = width * 0.5
  cy = height * 0.5
  inv_w = 1.0 / width
  inv_h = 1.0 / height

  # Simple fast deterministic LCG for repeatable sensor noise.
  seed = 133742

  idx = 0
  for y in range(height):
    ny = y * inv_h
    dy = y - cy
    for x in range(width):
      nx = x * inv_w
      dx = x - cx
      dist = math.sqrt(dx * dx + dy * dy)

      # Smooth sky-to-horizon HDR gradient + sun glow
      r = 25.0 + 180.0 * (1.0 - ny) ** 1.5
      g = 40.0 + 130.0 * math.sin(ny * math.pi)
      b = 90.0 + 140.0 * ny

      # Concentric high-frequency rings in center
      if dist < min(width, height) * 0.35:
        ring = 0.5 + 0.5 * math.sin(dist * 0.18)
        r = 0.35 * r + 0.65 * (230.0 * ring)
        g = 0.35 * g + 0.65 * (180.0 * (1.0 - ring))
        b = 0.35 * b + 0.65 * (240.0 * ring)

      # Sharp architectural grid in lower half
      if ny > 0.58 and ((x // 48) % 2 == (y // 48) % 2):
        r *= 0.55
        g *= 0.65
        b *= 0.85

      # Diagonal sharp edge bar
      if abs((x - y * 1.4) - width * 0.15) < 18.0:
        r, g, b = 245.0, 215.0, 60.0

      # Deterministic mild Gaussian-like noise via sum of 2 LCGs
      seed = (1664525 * seed + 1013904223) & 0xFFFFFFFF
      n1 = ((seed >> 16) & 0xFF) / 255.0 - 0.5
      seed = (1664525 * seed + 1013904223) & 0xFFFFFFFF
      n2 = ((seed >> 16) & 0xFF) / 255.0 - 0.5
      noise = (n1 + n2) * 18.0

      buf[idx] = max(0, min(255, int(r + noise)))
      buf[idx + 1] = max(0, min(255, int(g + noise)))
      buf[idx + 2] = max(0, min(255, int(b + noise)))
      idx += 3
  return buf


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Generate high-res synthetic PNGs for GPU benchmarks."
  )
  parser.add_argument(
      "--output_dir",
      default="data/input",
      help="Directory to write generated PNG files.",
  )
  args = parser.parse_args()
  os.makedirs(args.output_dir, exist_ok=True)

  targets = [
      ("synthetic_2k_2048x2048.png", 2048, 2048),
      ("synthetic_4k_3840x2160.png", 3840, 2160),
  ]
  for filename, w, h in targets:
    out_path = os.path.join(args.output_dir, filename)
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
      print(f"[skip] {out_path} already exists")
      continue
    print(f"[generate] {out_path} ({w}x{h})...")
    rgb = generate_hdr_test_scene(w, h)
    write_png_rgb(out_path, w, h, rgb)
    print(f"  wrote {os.path.getsize(out_path) / (1024*1024):.2f} MiB")


if __name__ == "__main__":
  main()
