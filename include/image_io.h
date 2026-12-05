#ifndef VISION_FLOW_IMAGE_IO_H_
#define VISION_FLOW_IMAGE_IO_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vision_flow {

// CPU-side RGB image stored in packed top-down RGB888 order.
struct HostImage {
  std::string filename;
  int width = 0;
  int height = 0;
  int source_channels = 0;
  std::vector<uint8_t> rgb_data;

  size_t NumPixels() const {
    return static_cast<size_t>(width) * static_cast<size_t>(height);
  }
  size_t RgbBytes() const { return NumPixels() * 3; }
};

// Page-locked (pinned) host memory buffer for asynchronous CUDA DMA transfers.
class PinnedBuffer {
 public:
  PinnedBuffer() = default;
  ~PinnedBuffer();

  PinnedBuffer(const PinnedBuffer&) = delete;
  PinnedBuffer& operator=(const PinnedBuffer&) = delete;

  // Ensures at least `bytes` bytes of pinned host memory are allocated.
  void EnsureCapacity(size_t bytes);
  uint8_t* data() { return ptr_; }
  const uint8_t* data() const { return ptr_; }
  size_t capacity() const { return capacity_; }

 private:
  uint8_t* ptr_ = nullptr;
  size_t capacity_ = 0;
};

// Initializes and shuts down FreeImage cleanly (RAII guard).
class ImageLibraryGuard {
 public:
  ImageLibraryGuard();
  ~ImageLibraryGuard();

  ImageLibraryGuard(const ImageLibraryGuard&) = delete;
  ImageLibraryGuard& operator=(const ImageLibraryGuard&) = delete;
};

// Loads an image file (TIFF, PNG, JPEG, BMP, PPM) as top-down packed RGB888.
bool LoadImageRgb(const std::string& path, HostImage* out_image);

// Saves a top-down packed RGB888 buffer as PNG (or format inferred by path).
bool SaveImageRgb(const std::string& path, int width, int height,
                  const uint8_t* rgb_data);

// Saves a top-down 8-bit grayscale buffer as PNG.
bool SaveImageGray(const std::string& path, int width, int height,
                   const uint8_t* gray_data);

// Collects all supported image files from `dir_path`, sorted by filename.
std::vector<std::string> CollectInputImages(const std::string& dir_path);

}  // namespace vision_flow

#endif  // VISION_FLOW_IMAGE_IO_H_
