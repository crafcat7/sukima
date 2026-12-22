// Copyright (c) 2026 crafcat7
// SPDX-License-Identifier: MIT

#ifndef SUKIMA_GLSL
#define SUKIMA_GLSL

// Opt in only on a device created with shaderSplitBarrier enabled.
// All invocations must execute both calls. Keep independent work in between.
#if defined(SUKIMA_USE_SPLIT_BARRIER) && SUKIMA_USE_SPLIT_BARRIER
#extension GL_EXT_split_barrier : require
#  define SUKIMA_BARRIER_ARRIVE() controlBarrierArrive()
#  define SUKIMA_BARRIER_WAIT()   controlBarrierWait()
#else
#  define SUKIMA_BARRIER_ARRIVE()
#  define SUKIMA_BARRIER_WAIT()   barrier()
#endif

// All distances are in source array elements, including for vector types.
struct SukimaTensor2D
{
  uint offset;
  uint rows;
  uint cols;
  uint stride;
};

// Extra elements preceding i in a row-padded tile.
#define SUKIMA_ROW_PADDING(i, cols, stride)                                  \
  ((i) / (cols) * ((stride) - (cols)))

// Optional overrides for device-specific loads and shared memory layouts.
#ifndef SUKIMA_LOAD
#  define SUKIMA_LOAD(src, i) (src)[(i)]
#endif
#ifndef SUKIMA_SHARED_INDEX
#  define SUKIMA_SHARED_INDEX(i, cols, stride)                               \
    ((i) + SUKIMA_ROW_PADDING(i, cols, stride))
#endif

#define SUKIMA_THREADS                                                       \
  (gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z)

// Per-invocation storage for one pending tile. Declare inside the caller.
#define SUKIMA_TILE(name, T, rows, cols)                                     \
  const uint name##_cols = uint(cols);                                       \
  const uint name##_size = uint(rows) * name##_cols;                         \
  const T name##_zero = T(0);                                                \
  T name[(name##_size + SUKIMA_THREADS - 1u) / SUKIMA_THREADS]

// Keep a fixed loop count. Only a partial round needs a lane check.
#define SUKIMA_FOR_EACH(name)                                                \
  for (uint sukima_j = 0u, sukima_i = gl_LocalInvocationIndex;               \
       sukima_j < name.length(); ++sukima_j, sukima_i += SUKIMA_THREADS)     \
    if (name##_size % SUKIMA_THREADS == 0u || sukima_i < name##_size)

// Zero-fill the part outside the logical tensor.
#define SUKIMA_PREFETCH(name, src, tensor, row, col)                         \
  do                                                                         \
    {                                                                        \
      SukimaTensor2D sukima_t = (tensor);                                    \
      SUKIMA_FOR_EACH(name)                                                  \
        {                                                                    \
          uint sukima_r = uint(row) + sukima_i / name##_cols;                \
          uint sukima_c = uint(col) + sukima_i % name##_cols;                \
          name[sukima_j] = name##_zero;                                      \
          if (sukima_r < sukima_t.rows && sukima_c < sukima_t.cols)          \
            {                                                                \
              uint sukima_idx = sukima_t.offset                              \
                              + sukima_r * sukima_t.stride + sukima_c;       \
              name[sukima_j] = SUKIMA_LOAD(src, sukima_idx);                 \
            }                                                                \
        }                                                                    \
    } while (false)

// An in-bounds tile only needs a base address and a correction for row gaps.
#define SUKIMA_PREFETCH_FULL(name, src, tensor, row, col)                    \
  do                                                                         \
    {                                                                        \
      uint sukima_base = (tensor).offset                                     \
                       + uint(row) * (tensor).stride + uint(col);            \
      SUKIMA_FOR_EACH(name)                                                  \
        {                                                                    \
          uint sukima_idx = sukima_base + sukima_i                           \
            + SUKIMA_ROW_PADDING(sukima_i, name##_cols, (tensor).stride);    \
          name[sukima_j] = SUKIMA_LOAD(src, sukima_idx);                     \
        }                                                                    \
    } while (false)

// Apply the shared layout within the tile, then place it at an element offset.
// The caller synchronizes before other invocations read the shared array.
#define SUKIMA_COMMIT_AT(name, dst, base, stride)                            \
  do                                                                         \
    {                                                                        \
      SUKIMA_FOR_EACH(name)                                                  \
        {                                                                    \
          uint sukima_idx = SUKIMA_SHARED_INDEX(sukima_i, name##_cols,       \
                                                uint(stride));               \
          dst[uint(base) + sukima_idx] = name[sukima_j];                     \
        }                                                                    \
    } while (false)

#define SUKIMA_COMMIT_STRIDED(name, dst, stride)                             \
  SUKIMA_COMMIT_AT(name, dst, 0u, stride)
#define SUKIMA_COMMIT(name, dst)                                             \
  SUKIMA_COMMIT_AT(name, dst, 0u, name##_cols)

#endif
