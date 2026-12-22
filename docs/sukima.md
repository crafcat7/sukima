# Host uploads

[StageRing](../src/sukima.h) coordinates one producer and one consumer.
Use `init` for two timelines or [`initBinary`](#binary-synchronization) for
binary semaphores and fences. The caller supplies the Vulkan device,
buffers, queues and recorded command buffers. Start with the
[two-slot example](../README.md#host-uploads).

## Stage ring

Both queues can use the same handle. Ticket numbers start at 1.
Ticket `t` uses slot `(t - 1) % depth`. After the first lap, the prior
ticket for that slot is `t - depth`.

| Operation | Wait for | Signal |
| --- | --- | --- |
| CPU prepares the staging slot | Prior upload (timeline `ready` or upload fence) | |
| Transfer reads staging and overwrites the device slot | Prior `consumed` | `ready(t)` |
| Compute reads the device slot | `ready(t)` | `consumed(t)` |

The two reuse points matter even at depth one. The CPU can prepare the
next input while the GPU is still reading the previous device slot. A
second slot also allows the next transfer to overlap the previous compute.

- Serialize host calls and access to both queues. Record executable primary
  command buffers for their respective queue families. For different families,
  use concurrent sharing on the device slots or record the required
  [ownership transfers](https://docs.vulkan.org/guide/latest/synchronization_examples.html)
  in both directions.
- `acquire` reserves one slot. It releases the staging range and upload
  command for reuse. The previous consumer can still be running. Keep its
  command buffer, descriptors and output alive and unchanged until retired.
  Use separate staging and device storage. Flush noncoherent host writes.
- `submit` accepts one upload and its consumer. Put the final slot read
  in that consumer. The ring uses
  `ALL_COMMANDS` on both queues. It does not track unrelated GPU readers.
- `drain` cancels a bare acquisition, submits any unpaired job and waits
  for submitted jobs. Check its return value to catch a failed tail submit.
  Both `acquire` and `drain` accept a timeout in nanoseconds, defaulting to
  `UINT64_MAX`. A timed-out `acquire` leaves the slot unreserved. Retry a
  timed-out `drain` without resubmitting the final job. For host readback,
  record a shader-write to host-read barrier and invalidate noncoherent memory.
- After a submission error, drain and recreate the ring. If only the upload
  succeeded, the drain waits for that upload and the last successful consumer.
  The destructor drains outstanding work. Keep the device and the caller's
  resources alive until the ring is destroyed.

### Binary synchronization

Choose `initBinary` if either `timelineSemaphore` or `synchronization2` is
unavailable or disabled. The ring uses Vulkan 1.0 synchronization for its
entire lifetime.

```cpp
sukima::StageRing ring;
check(ring.initBinary(device, transferQueue, computeQueue, 2,
                      sukima::StageRing::PairCompute));
```

Each slot owns two binary semaphores and an upload fence. The upload
signals `ready`, the consumer waits for it and signals `consumed`, and
the next upload to that slot waits for `consumed`. This last wait still
applies after a drain. The CPU waits only on the slot's upload fence
when recycling staging memory. All per-slot storage is allocated at
initialization.

When consumers have been submitted, `drain` adds one empty submission
to the consumer queue with a shared completion fence. It waits for that
fence and outstanding upload fences in one `vkWaitForFences` call. After
a timeout, `drain` or the next `acquire` finishes the same wait. If the
final drain fails during destruction, the ring falls back to waiting for
its queues to idle.

With Vulkan 1.3 headers the default build includes both backends. To link
against a loader that lacks `vkQueueSubmit2` or `vkWaitSemaphores`, define
`SUKIMA_BINARY_ONLY` consistently in every translation unit before including
`sukima.h`. Headers older than Vulkan 1.3 select this configuration
automatically. Only `initBinary` is available in this configuration.
`initExternal` requires the caller's timeline semaphores.

If you use `VK_NO_PROTOTYPES`, declare the Vulkan entry points before
including the header. Both builds need `vkCreateSemaphore`,
`vkDestroySemaphore`, `vkCreateFence`, `vkDestroyFence`, `vkResetFences`,
`vkWaitForFences`, `vkQueueSubmit` and `vkQueueWaitIdle`. The default build
also uses `vkQueueSubmit2` and `vkWaitSemaphores`.

### Submission modes

`Immediate` submits each upload and its consumer right away. One slot
is sufficient. Two slots allow the next transfer to overlap the previous
computation on separate queues.

`PairCompute` submits each upload immediately and holds the first consumer
until its partner arrives. The two consumers keep separate waits and signals
in a single `vkQueueSubmit2` or `vkQueueSubmit` call. Use at least two slots.

```cpp
check(ring.init(device, transferQueue, computeQueue, 2,
                sukima::StageRing::PairCompute));
```

Call `drain()` at the end of each group to submit a lone final consumer
before waiting for its output. Do this before waiting on any other signal
that depends on the held command.

Pairing is useful when two consumers arrive close together and queue
calls are expensive. In an earlier replay of 2,831 jobs with two uploads
each, pairing reduced queue calls from 11,324 to 8,493. With identical
upload timing, median elapsed time changed by +0.22% on RTX 5070 Ti and
−0.12% on AMD Radeon Graphics. Measure elapsed time in your workload.

### External producer

Use `initExternal` to borrow two distinct timeline semaphores starting
at zero. Keep both alive until the ring and the producer finish. Both
submission modes work with an external producer.

```cpp
sukima::StageRing ring;
check(ring.initExternal(device, computeQueue, depth, ready, consumed));
uint64_t ticket = 0;
for (const auto& job : jobs)
  {
    uint32_t slot;
    check(ring.acquire(slot));
    ++ticket;
    uint64_t old = ticket > depth ? ticket - depth : 0;
    enqueue_external_write(job, slot, consumed, old, ready, ticket);
    check(ring.submit(nullptr, job.compute[slot]));
  }
check(ring.drain());
```

`enqueue_external_write` stands for application code. On this path
`acquire` only returns the slot. The producer must wait for `consumed`
to reach `old` before overwriting that slot, then signal `ready` at
`ticket` after the write. Queue that signal before calling `submit`.
The consumer waits on the same ticket and signals `consumed` on completion.

Keep producer signals in ticket order, including when multiple sources
supply data. Otherwise a higher signal could release an earlier consumer
before its write finishes. The application handles ownership transfers
and checks the producer's I/O status.
