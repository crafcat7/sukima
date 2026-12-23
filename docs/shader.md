# Workgroup tile copies

Copy [sukima.glsl](../src/sukima.glsl) into your shader include path.
The default path targets Vulkan 1.0 (SPIR-V 1.0) and needs no host library or
extra device features. All barriers are explicit.

This example transposes a row-major float matrix into a separate, tightly
packed buffer. Dispatch `ceil(cols / 8)` by `ceil(rows / 8)` workgroups.

```glsl
#version 450
#extension GL_GOOGLE_include_directive : require
#include "sukima.glsl"

layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 0, std430) readonly buffer Input { float src[]; };
layout(binding = 1, std430) writeonly buffer Output { float dst[]; };
layout(push_constant) uniform Params { SukimaTensor2D tensor; };

shared float tile[8 * 9];

void main()
{
    uint row = gl_WorkGroupID.y * 8;
    uint col = gl_WorkGroupID.x * 8;
    SUKIMA_TILE(t, float, 8, 8);
    SUKIMA_PREFETCH(t, src, tensor, row, col);
    SUKIMA_COMMIT_STRIDED(t, tile, 9);
    barrier();

    uint x = gl_LocalInvocationID.x;
    uint y = gl_LocalInvocationID.y;
    if (row + x < tensor.rows && col + y < tensor.cols)
        dst[(col + y) * tensor.rows + row + x] = tile[x * 9 + y];
}
```

## Shader contract

- `SukimaTensor2D(offset, rows, cols, stride)` uses four unsigned 32-bit fields.
  Offsets, coordinates and row strides count **array elements**. For `uvec4`,
  one element covers 16 bytes. Use a scalar view for a partial vector.
  The caller must provide valid backing storage and keep address calculations
  within 32 bits.
- `SUKIMA_TILE(name, T, rows, cols)` declares a private array inside a function.
  Use a simple identifier, a numeric scalar or vector type and positive
  compile-time dimensions. Each invocation holds up to
  `ceil(rows * cols / workgroup_size)` elements.
- `SUKIMA_PREFETCH` zero-fills out-of-bounds elements, even at negative origins.
  `SUKIMA_PREFETCH_FULL` skips bounds checks. Only use it for complete tiles.
- `SUKIMA_COMMIT(t, dst)` writes consecutive rows.
  `SUKIMA_COMMIT_STRIDED(t, dst, pitch)` leaves padding untouched.
  Provide at least the tile width for the pitch.
  Both accept a shared array or a stage such as `tiles[next]`.
- `SUKIMA_COMMIT_AT(t, dst, base, pitch)` adds an element offset after the
  shared-index mapping. The caller owns the shared array and must keep the
  destination regions disjoint until their readers finish.
- Use the same tile, origin and destination across the workgroup. Pass
  side-effect-free arguments. Reserve the `sukima_` prefix for macro locals.
  Synchronize after all commits that other invocations will read.
  Before reusing a shared slot, make sure all readers have finished. A second
  barrier protects single-buffer reuse. With alternating slots the intervening
  publish barrier can serve that purpose.
- For device-specific variants, define `SUKIMA_LOAD(src, i)` or
  `SUKIMA_SHARED_INDEX(i, cols, stride)` before including the header. Use a
  one-to-one mapping and match it on reads. [tile.comp](../test/tile.comp)
  exercises both hooks.

## Pipelining two shared slots

One private tile per input is enough to keep three consecutive tiles in
different phases. Commit tile 0 to shared slot 0, prefetch tile 1 if it
exists, then call `barrier()`. Each loop iteration does the following.

| Step | Current tile i | Next tile i+1 | Tile i+2 |
| --- | --- | --- | --- |
| Read | Load fragments from slot `i & 1` | Held privately | |
| Refill | Keep working on fragments | Commit to the other slot | Prefetch into the freed private tile |
| Finish | Complete independent math | Wait at the workgroup barrier | Held privately |

Skip missing tiles at the end. The barrier makes the next slot readable and
protects the current slot from reuse. Every invocation must reach it, including
those with no elements to copy. A later commit consumes the prefetched values.
The barrier does not guarantee that the private loads have completed.

## Optional split barrier

Compile with `SUKIMA_USE_SPLIT_BARRIER=1` only when the device has enabled
[`VK_EXT_shader_split_barrier`](https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_shader_split_barrier.html)
and its `shaderSplitBarrier` feature. Subtract `splitBarrierReservedSharedMemory`
from the workgroup memory budget. For other devices, omit the define and use
the same two calls. Arrival then does nothing and wait becomes `barrier()`.

```glsl
// All reads of the current shared tile are complete for this invocation.
SUKIMA_BARRIER_ARRIVE();
// Compute on private fragments here.
SUKIMA_BARRIER_WAIT();
// The workgroup can now overwrite this shared tile.
```

All invocations must execute each pair in the same order in uniform control
flow. Keep the work between calls independent of the shared data being
synchronized. The pair synchronizes workgroup execution and shared memory.
It does not track completion of global loads.
