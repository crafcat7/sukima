# Host uploads

[StageRing](../src/sukima.h) coordinates uploads and compute with Vulkan 1.0
binary semaphores and fences. Start with the
[two-slot example](../README.md#host-uploads). In the snippets below,
`check` stops on any result other than `VK_SUCCESS`.

## Stage ring

The caller owns the device, queues, buffers and recorded commands. Serialize
host access to the ring and queues. Both queues can use the same handle.

Each job pairs an upload with a consumer. Ticket numbers start at 1 and
continue across drains. Ticket `t` uses slot `(t - 1) % depth`. In the
default `Immediate` mode, the CPU can refill a staging slot as soon as its
upload finishes, even if compute is still reading the device slot.

| Operation | Wait for | Signal |
| --- | --- | --- |
| CPU fills staging slot | Previous `done[slot]` on reuse | |
| Upload writes device slot | Previous `consumed[slot]` on reuse | `ready[slot]`, `done[slot]` |
| Compute reads device slot | `ready[slot]` | `consumed[slot]` |

In this mode, each slot owns two semaphores and a fence. A separate fence
covers `drain`. Up to four slots fit in the ring. Larger rings allocate
storage at initialization. The ring makes no heap allocations on submit.

1. `acquire(slot)` reserves a slot and makes its staging range and upload
   command buffer reusable. Keep staging and device storage separate.
   Flush noncoherent host writes before submitting.
2. `submit(upload, work)` accepts two executable primary command buffers.
   Record each for its queue family. Put the last read of the device slot
   in `work`. Semaphore waits use `ALL_COMMANDS`. The caller handles
   dependencies between consumers and any other readers.
3. `drain()` cancels an unused reservation, submits buffered work and waits
   for completion. Keep consumer commands, descriptors and outputs alive
   and unchanged until then. For host readback, record a shader-write to
   host-read barrier and invalidate noncoherent memory.

For different queue families, use concurrent sharing on the device slots
or record [ownership transfers](https://docs.vulkan.org/guide/latest/synchronization_examples.html)
in both directions. With `VK_NO_PROTOTYPES`, supply the Vulkan 1.0 semaphore
and fence functions, `vkQueueSubmit` and `vkQueueWaitIdle`.

## Submission modes

Choose the mode in `init`. `Immediate` needs at least one slot. All other
modes need at least two.

- `Immediate` submits each upload and consumer immediately.
- `PairCompute` submits each upload immediately and queues two consumers
  on every second `submit`.
- `Batch` and `BatchEarly` submit a full group on the next `acquire`.
  With two or three slots both start uploads immediately and group
  consumers by slot count.

With four or more internal slots, choose `Batch` to reduce queue calls
or `BatchEarly` to start compute while the CPU prepares more input.

| Mode | Shared queue | Separate queues |
| --- | --- | --- |
| `Batch` | Group up to four uploads and their consumers in one call | Submit up to four consumers per call |
| `BatchEarly` | Submit consumers in pairs | Submit the first consumer alone, then up to three per call |

On a shared queue, `Batch` sends two records in one call. The uploads
signal one semaphore and the consumers wait on it. The first slot's
fence protects the group because slots are reused in order. Each slot
needs one semaphore and one fence, with no extra drain fence.

On separate queues, each consumer waits on its own upload. With exactly
four slots, `Batch` holds the fourth upload until `acquire` or `drain` so it
can share the final fence. `BatchEarly` always starts uploads immediately.

Call `drain` before waiting for buffered work, even when a group is full.
When `drain` submits the last group or an unpaired consumer, its fence
covers reuse of those slots. Only external producers still need a release
signal for each of them.

## Known batch length

For an idle internal `Batch` or `BatchEarly` ring, call `beginBatch(count)`
before the first `acquire` to limit the number of jobs. Omit it for an
open-ended stream.

```cpp
sukima::StageRing ring;
check(ring.init(device, transfer, compute, 4, sukima::StageRing::BatchEarly));
check(ring.beginBatch(count));
```

Use the [upload loop](../README.md#host-uploads) with four slots and record
`work[i]` for device slot `i % 4`. The bound must be positive and fit in the
remaining 64-bit ticket range. An extra `acquire` at the bound returns
`VK_ERROR_INITIALIZATION_FAILED`. A successful `drain` clears the bound,
even if you stop early. A timeout preserves it.

Only slots that can be overwritten within the bound need a `consumed`
signal. Once the remaining uploads fit in the ring, the drain fence can
also cover their staging ranges. For eight jobs on separate queues, the
example above submits consumers in groups of 1, 3 and 4. Only jobs 1–4
signal reuse. If you drain early, the next uploads to those slots wait
on any outstanding releases.

## External producer

Pass two arrays of `depth` binary semaphores to `initExternal`. All handles
must be distinct and initially unsignaled. The ring borrows the semaphores.
Keep them alive until both the ring and producer finish. All modes support
external uploads. Both batch modes group up to four consumers, limited by
the slot count. External rings do not support `beginBatch`.

```cpp
sukima::StageRing ring;
check(ring.initExternal(device, computeQueue, depth, available, released));
uint64_t ticket = 0;
for (const auto& job : jobs)
  {
    uint32_t slot;
    check(ring.acquire(slot));
    ++ticket;
    bool wait = ticket > depth;
    enqueue_external_write(job, slot, released[slot], wait, available[slot]);
    check(ring.submit(nullptr, job.compute[slot]));
  }
check(ring.drain());
```

`acquire` reserves a slot without waiting for a staging fence.
Implement `enqueue_external_write` to wait on `released[slot]` before
reuse and signal `available[slot]` after writing. Queue that signal before
`submit`. The consumer waits on `available[slot]` and always signals
`released[slot]`. Keep submissions in ticket order across all sources.

The host cannot wait directly on binary semaphores. The caller handles
ownership transfers, producer I/O errors and any external work left
without a consumer after a failed submission.

## Timeouts and errors

Check every return value. `acquire` and `drain` take a timeout in
nanoseconds, defaulting to `UINT64_MAX`. Zero polls the fences. Either
call can submit buffered work before waiting.

- After `acquire` returns `VK_TIMEOUT`, retry `acquire`. No slot was reserved.
- After `drain` returns `VK_TIMEOUT`, retry `drain`. It waits on the same
  fences without resubmitting work. Until it succeeds, `acquire`, `submit`
  and `beginBatch` return `VK_ERROR_INITIALIZATION_FAILED`.
- After a queue submission error, drain and recreate the ring. A buffered
  submission can fail during `acquire` or `drain`. Retrying `drain` waits
  only for successful submissions.

Keep the device and resources alive through destruction. The destructor
attempts to drain outstanding work and falls back to `vkQueueWaitIdle`
on error. If completion remains uncertain, it leaves potentially live
Vulkan objects allocated.
