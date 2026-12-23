# Sukima

Sukima is a header-only Vulkan library for staging data on the host and
prefetching tiles in compute shaders. Use either header independently.

| Header | Operation | Requirements |
| --- | --- | --- |
| [sukima.h](src/sukima.h) | Schedule uploads and consumers with binary semaphores and fences | C++11, Vulkan 1.0 |
| [sukima.glsl](src/sukima.glsl) | Prefetch a 2D tile and publish it to shared memory | GLSL compute shader |

## Use in another project

**Copy the headers.** Add [src/](src/) to your include path or copy the
header you use along with [LICENSE](LICENSE). The application provides
the Vulkan entry points. Sukima has no binary to build or ship.

**Embed with CMake.** Place the source tree under `third_party/sukima`.
For an existing target named `app` using the Vulkan loader, add

```cmake
find_package(Vulkan REQUIRED)
add_subdirectory(third_party/sukima EXCLUDE_FROM_ALL)
target_link_libraries(app PRIVATE sukima::sukima Vulkan::Vulkan)
```

**Distribute an installed package.** Use CMake 3.21 or newer to stage the
headers, license and package configuration. This step needs no Vulkan SDK.

```sh
cmake -S . -B build
cmake --install build --prefix ./dist
```

Ship the whole `dist/` tree. Point the consuming project's
`CMAKE_PREFIX_PATH` at the unpacked directory and use

```cmake
find_package(Vulkan REQUIRED)
find_package(sukima CONFIG REQUIRED)
target_link_libraries(app PRIVATE sukima::sukima Vulkan::Vulkan)
```

Both forms expose the same `sukima::sukima` interface target. It supplies
the include directory and C++11 requirement. Applications with their own
Vulkan loader can keep their existing Vulkan headers and dispatch setup.
With `VK_NO_PROTOTYPES`, provide the Vulkan 1.0 semaphore and fence
functions, `vkQueueSubmit` and `vkQueueWaitIdle` for error recovery.

## Shader includes

Give the shader compiler its own include path. Use `-Isrc` in this tree or
`-I<install-prefix>/include/sukima` with the package. For example, inside
a CMake `add_custom_command` the include argument works with either target
above.

```cmake
COMMAND glslangValidator -V
        "-I$<TARGET_PROPERTY:sukima::sukima,INTERFACE_INCLUDE_DIRECTORIES>"
        "${CMAKE_CURRENT_SOURCE_DIR}/copy.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/copy.spv"
```

Start the shader with

```glsl
#version 450
#extension GL_GOOGLE_include_directive : require
#include "sukima.glsl"
```

See the [complete shader, layout hooks and pipeline](docs/shader.md).

## Host uploads

The application supplies queues, buffers and recorded commands. The ring
owns binary semaphores and fences. Serialize host access to the ring and
queues.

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

Each `work[i]` reads device slot `i % 2`. After `acquire`, the CPU can reuse
the staging range and upload command. The transfer queue waits for the
previous consumer before overwriting the device slot. Keep consumer
commands and their resources alive through `drain`. The destructor also
drains outstanding work on an early return.

Start with `Immediate` (the default) and one or more slots. To use one
queue, pass the same handle for transfer and compute. With at least two
slots, `PairCompute` submits each upload immediately and groups two
consumers per call.

For mixed upload sizes, try `sukima::StageRing::Batch` with four slots.
A slow first host fill starts consumers sooner. A fast fill allows groups
of four. Separate queues keep per-slot synchronization. Call `drain()`
before waiting for a buffered group, even when it fills all slots.

If you know the [batch length](docs/sukima.md#known-batch-length), call
`ring.beginBatch(count)` before the first `acquire` and check its return
value. Count one job per `submit`. The ring can skip release signals for
slots that cannot be reused before `drain`.

See [slot lifetime and external producers](docs/sukima.md#stage-ring)
and [how to choose a submission mode](docs/sukima.md#submission-modes).

## Validation

Tests are opt-in. With a Vulkan SDK, `glslangValidator` and `spirv-val`
available, run

```sh
cmake -S . -B build-test -DSUKIMA_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-test --config Release
ctest --test-dir build-test -C Release --output-on-failure
```

[ring.cpp](test/ring.cpp) checks ticket order, timeouts, failed submissions
and external producers using simulated Vulkan calls. [vulkan.cpp](test/vulkan.cpp)
runs all three submission modes with [tile.comp](test/tile.comp), checking every
word against a CPU reference. It uses a shared queue and a separate transfer
queue when available.

Add `-DSUKIMA_TEST_SPLIT=ON` to test `VK_EXT_shader_split_barrier` on
supported devices. Set `SUKIMA_GLSLANG` and `SUKIMA_SPIRV_VAL` to the
executable paths if the test tools are outside the SDK and `PATH`.

## License

Sukima is available under the [MIT License](LICENSE).
