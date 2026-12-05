#include "include/image_io.h"

#include <FreeImage.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>

#include "include/common.h"

namespace vision_flow {

namespace fs = std::filesystem;

namespace {

bool IsSupportedExtension(const std::string& ext_lower) {
  return ext_lower == ".tif" || ext_lower == ".tiff" || ext_lower == ".png" ||
         ext_lower == ".jpg" || ext_lower == ".jpeg" || ext_lower == ".bmp" ||
         ext_lower == ".ppm" || ext_lower == ".pgm";
}

std::string ToLower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

}  // namespace

PinnedBuffer::~PinnedBuffer() {
  if (ptr_ != nullptr) {
    cudaFreeHost(ptr_);
    ptr_ = nullptr;
    capacity_ = 0;
  }
}

void PinnedBuffer::EnsureCapacity(size_t bytes) {
  if (bytes <= capacity_ && ptr_ != nullptr) {
    return;
  }
  if (ptr_ != nullptr) {
    CUDA_CHECK(cudaFreeHost(ptr_));
    ptr_ = nullptr;
    capacity_ = 0;
  }
  if (bytes > 0) {
    CUDA_CHECK(cudaHostAlloc(&ptr_, bytes, cudaHostAllocDefault));
    capacity_ = bytes;
  }
}

ImageLibraryGuard::ImageLibraryGuard() { FreeImage_Initialise(FALSE); }

ImageLibraryGuard::~ImageLibraryGuard() { FreeImage_DeInitialise(); }

bool LoadImageRgb(const std::string& path, HostImage* out_image) {
  if (out_image == nullptr) {
    return false;
  }

  FREE_IMAGE_FORMAT fif = FreeImage_GetFileType(path.c_str(), 0);
  if (fif == FIF_UNKNOWN) {
    fif = FreeImage_GetFIFFromFilename(path.c_str());
  }
  if (fif == FIF_UNKNOWN || !FreeImage_FIFSupportsReading(fif)) {
    std::fprintf(stderr, "Unsupported image format: %s\n", path.c_str());
    return false;
  }

  FIBITMAP* raw = FreeImage_Load(fif, path.c_str(), 0);
  if (raw == nullptr) {
    std::fprintf(stderr, "Failed to load image: %s\n", path.c_str());
    return false;
  }

  const unsigned bpp = FreeImage_GetBPP(raw);
  const int source_channels = (bpp <= 8) ? 1 : (bpp == 32 ? 4 : 3);

  FIBITMAP* rgb24 = FreeImage_ConvertTo24Bits(raw);
  FreeImage_Unload(raw);
  if (rgb24 == nullptr) {
    std::fprintf(stderr, "Failed to convert image to 24-bit RGB: %s\n",
                 path.c_str());
    return false;
  }

  const int width = static_cast<int>(FreeImage_GetWidth(rgb24));
  const int height = static_cast<int>(FreeImage_GetHeight(rgb24));

  out_image->filename = fs::path(path).filename().string();
  out_image->width = width;
  out_image->height = height;
  out_image->source_channels = source_channels;
  out_image->rgb_data.resize(static_cast<size_t>(width) * height * 3);

  // FreeImage stores scanlines bottom-up in BGR order on little-endian hosts.
  // Convert to top-down packed RGB888 so GPU kernels operate in standard order.
  for (int y = 0; y < height; ++y) {
    const uint8_t* src_row = FreeImage_GetScanLine(rgb24, height - 1 - y);
    uint8_t* dst_row =
        out_image->rgb_data.data() + static_cast<size_t>(y) * width * 3;
    for (int x = 0; x < width; ++x) {
      const uint8_t* px = src_row + x * 3;
      dst_row[x * 3 + 0] = px[FI_RGBA_RED];
      dst_row[x * 3 + 1] = px[FI_RGBA_GREEN];
      dst_row[x * 3 + 2] = px[FI_RGBA_BLUE];
    }
  }

  FreeImage_Unload(rgb24);
  return true;
}

bool SaveImageRgb(const std::string& path, int width, int height,
                  const uint8_t* rgb_data) {
  if (rgb_data == nullptr || width <= 0 || height <= 0) {
    return false;
  }

  FIBITMAP* dib = FreeImage_Allocate(width, height, 24);
  if (dib == nullptr) {
    return false;
  }

  for (int y = 0; y < height; ++y) {
    const uint8_t* src_row = rgb_data + static_cast<size_t>(y) * width * 3;
    uint8_t* dst_row = FreeImage_GetScanLine(dib, height - 1 - y);
    for (int x = 0; x < width; ++x) {
      uint8_t* px = dst_row + x * 3;
      px[FI_RGBA_RED] = src_row[x * 3 + 0];
      px[FI_RGBA_GREEN] = src_row[x * 3 + 1];
      px[FI_RGBA_BLUE] = src_row[x * 3 + 2];
    }
  }

  FREE_IMAGE_FORMAT fif = FreeImage_GetFIFFromFilename(path.c_str());
  if (fif == FIF_UNKNOWN) {
    fif = FIF_PNG;
  }
  const BOOL ok = FreeImage_Save(fif, dib, path.c_str(), 0);
  FreeImage_Unload(dib);
  return ok == TRUE;
}

bool SaveImageGray(const std::string& path, int width, int height,
                   const uint8_t* gray_data) {
  if (gray_data == nullptr || width <= 0 || height <= 0) {
    return false;
  }

  FIBITMAP* dib = FreeImage_Allocate(width, height, 8);
  if (dib == nullptr) {
    return false;
  }

  RGBQUAD* palette = FreeImage_GetPalette(dib);
  for (int i = 0; i < 256; ++i) {
    palette[i].rgbRed = static_cast<BYTE>(i);
    palette[i].rgbGreen = static_cast<BYTE>(i);
    palette[i].rgbBlue = static_cast<BYTE>(i);
  }

  for (int y = 0; y < height; ++y) {
    const uint8_t* src_row = gray_data + static_cast<size_t>(y) * width;
    uint8_t* dst_row = FreeImage_GetScanLine(dib, height - 1 - y);
    std::memcpy(dst_row, src_row, static_cast<size_t>(width));
  }

  FREE_IMAGE_FORMAT fif = FreeImage_GetFIFFromFilename(path.c_str());
  if (fif == FIF_UNKNOWN) {
    fif = FIF_PNG;
  }
  const BOOL ok = FreeImage_Save(fif, dib, path.c_str(), 0);
  FreeImage_Unload(dib);
  return ok == TRUE;
}

std::vector<std::string> CollectInputImages(const std::string& dir_path) {
  std::vector<std::string> files;
  std::error_code ec;
  if (!fs::exists(dir_path, ec) || !fs::is_directory(dir_path, ec)) {
    return files;
  }
  for (const auto& entry : fs::directory_iterator(dir_path, ec)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    const std::string ext = ToLower(entry.path().extension().string());
    if (IsSupportedExtension(ext)) {
      files.push_back(entry.path().string());
    }
  }
  std::sort(files.begin(), files.end());
  return files;
}

}  // namespace vision_flow
