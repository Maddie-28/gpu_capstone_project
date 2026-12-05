#!/usr/bin/env bash
# Downloads standard test images from the USC-SIPI Image Database
# (https://sipi.usc.edu/database/) into data/input/.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
INPUT_DIR="${PROJECT_ROOT}/data/input"

mkdir -p "${INPUT_DIR}"

BASE_URL="https://sipi.usc.edu/database/misc"

# Diverse set of USC-SIPI Volume 3 (Misc) TIFF images:
#   4.1.01 - 256x256 RGB
#   4.1.04 - 256x256 RGB
#   4.1.05 - 256x256 RGB (House)
#   4.2.01 - 512x512 RGB (Splash)
#   4.2.03 - 512x512 RGB (Mandrill / Baboon - high frequency texture)
#   4.2.05 - 512x512 RGB (Airplane / F-16)
#   4.2.06 - 512x512 RGB (Sailboat on lake)
#   4.2.07 - 512x512 RGB (Peppers)
#   5.2.08 - 512x512 Grayscale (Couple)
#   5.3.01 - 1024x1024 Grayscale (Male)
#   7.1.01 - 512x512 Grayscale (San Diego)
IMAGES=(
  "4.1.01.tiff"
  "4.1.04.tiff"
  "4.1.05.tiff"
  "4.2.01.tiff"
  "4.2.03.tiff"
  "4.2.05.tiff"
  "4.2.06.tiff"
  "4.2.07.tiff"
  "5.2.08.tiff"
  "5.3.01.tiff"
)

echo "Downloading USC-SIPI test images to ${INPUT_DIR}..."
for img in "${IMAGES[@]}"; do
  dest="${INPUT_DIR}/${img}"
  if [[ -f "${dest}" && -s "${dest}" ]]; then
    echo "  [skip] ${img} already exists"
    continue
  fi
  echo "  [fetch] ${BASE_URL}/${img}"
  if ! curl -fsSL --retry 2 --connect-timeout 10 "${BASE_URL}/${img}" -o "${dest}"; then
    echo "  [warn] Failed to download ${img}, removing partial file"
    rm -f "${dest}"
  fi
done

echo "Done. Current input files:"
ls -lh "${INPUT_DIR}"
