# Sukima

Sukima is a header-only Vulkan library. Use either header independently.

| Header | Purpose | Requirements |
| --- | --- | --- |
| [sukima.h](src/sukima.h) | Overlap uploads and compute with `StageRing` | C++11, Vulkan 1.0 |
| [sukima.glsl](src/sukima.glsl) | Prefetch 2D tiles and publish them to shared memory | GLSL compute shader |

Add [src/](src/) to your include path or copy the header you need with
[LICENSE](LICENSE). Your application supplies the Vulkan entry points.

## Host uploads

Record one upload command buffer per slot and one compute command buffer
per job. In this two-slot example, `work[i]` reads device slot `i % 2`.
Pass the same queue twice if uploads and compute share a queue.

```cpp
#include <sukima.h>

// The application fills and flushes the selected staging range.
void fill(uint32_t slot, uint32_t job);

VkResult stream(VkDevice device, VkQueue transfer, VkQueue compute,
                const VkCommandBuffer *upload, const VkCommandBuffer *work,
                uint32_t count)
{
  sukima::StageRing ring;
  VkResult ret = ring.init(device, transfer, compute, 2);

  for (uint32_t i = 0; ret == VK_SUCCESS && i < count; ++i)
    {
      uint32_t slot;
      ret = ring.acquire(slot);
      if (ret != VK_SUCCESS)
        {
          return ret;
        }

      fill(slot, i);
      ret = ring.submit(upload[slot], work[i]);
    }

  return ret == VK_SUCCESS ? ring.drain() : ret;
}
```

`acquire` lets the CPU reuse the staging range while the GPU may still be
reading the device slot. The ring waits for that read before overwriting
the slot. Serialize host access to the ring and queues, and keep consumer
resources alive through `drain`.

The default mode submits each job immediately. The [host guide](docs/sukima.md)
covers [batching](docs/sukima.md#submission-modes),
[timeouts](docs/sukima.md#timeouts-and-errors) and
[external producers](docs/sukima.md#external-producer).

## Shader includes

Pass `-Isrc` to the shader compiler, or use `-I<install-prefix>/include/sukima`
with the installed package.

```glsl
#version 450
#extension GL_GOOGLE_include_directive : require
#include "sukima.glsl"
```

The [transpose example](docs/shader.md) shows how to load a tile, handle
edges and synchronize the workgroup.

## CMake

For an existing target named `app` that uses the Vulkan loader, place
Sukima in `third_party/sukima` and add these lines to `CMakeLists.txt`.

```cmake
find_package(Vulkan REQUIRED)
add_subdirectory(third_party/sukima EXCLUDE_FROM_ALL)
target_link_libraries(app PRIVATE sukima::sukima Vulkan::Vulkan)
```

To install the headers and package configuration, use CMake 3.21 or newer.
This step needs no Vulkan SDK.

```sh
cmake -S . -B build
cmake --install build --prefix ./dist
```

Point `CMAKE_PREFIX_PATH` at `dist/` and replace `add_subdirectory(...)`
with `find_package(sukima CONFIG REQUIRED)`. The `sukima::sukima` target
provides the include path and C++11 requirement. See the
[shader build rule](test/CMakeLists.txt) for passing the same include path
to `glslangValidator`.

## Validation

With the Vulkan SDK, `glslangValidator` and `spirv-val` available, run

```sh
cmake -S . -B build-test -DSUKIMA_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-test --config Release
ctest --test-dir build-test -C Release --output-on-failure
```

[Ring tests](test/ring.cpp) simulate Vulkan calls and failures.
[GPU tests](test/vulkan.cpp) compare shader output with a CPU reference.
Add `-DSUKIMA_TEST_SPLIT=ON` to test the
[optional split barrier](docs/shader.md#optional-split-barrier).
Set `SUKIMA_GLSLANG` and `SUKIMA_SPIRV_VAL` if the tools are outside the
SDK and `PATH`.

## License

[MIT](LICENSE).
