# Host uploads

[StageRing](../src/sukima.h) coordinates one producer and one consumer
using Vulkan 1.0 core binary semaphores and fences. The caller supplies the
Vulkan device, buffers, queues and recorded command buffers. Start with the
[two-slot example](../README.md#host-uploads).

## Stage ring

Both queues can use the same handle. Ticket numbers start at 1.
Ticket `t` uses slot `(t - 1) % depth`. In the default mode each slot owns
two binary semaphores and a fence. One extra fence covers consumer work
on `drain`. Up to four slots fit in the ring itself. Larger rings allocate
storage during initialization. The submission path needs no heap allocation.

| Operation | Wait for | Signal |
| --- | --- | --- |
| CPU prepares the staging slot | Prior `done[slot]` | |
| Transfer reads staging and overwrites the device slot | Prior `consumed[slot]` (when `t > depth`) | `ready[slot]`, `done[slot]` |
| Compute reads the device slot | `ready[slot]` | `consumed[slot]` |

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
  in that consumer. Semaphore waits use `ALL_COMMANDS`. The caller handles
  dependencies between consumers and any unrelated GPU readers.
- `drain` cancels a bare acquisition, submits buffered work and waits
  for submitted jobs. Check the return value of all three operations.
  Both `acquire` and `drain` accept a timeout in nanoseconds, defaulting to
  `UINT64_MAX`. Zero polls the fences and can still submit buffered work.
  A timed-out `acquire` leaves the slot unreserved. Retry a timed-out
  `drain` without resubmitting the final job. For host readback, record a
  shader-write to host-read barrier and invalidate noncoherent memory.
- After a queue submission error, drain and recreate the ring. A failed
  batch can be reported by `acquire` or `drain`. Draining again waits for
  successful submissions only. It does not replay a failed batch.
- Keep the device and caller resources alive through destruction. The
  destructor tries to drain outstanding work. If that fails, it calls
  `vkQueueWaitIdle` on the affected queues. If completion still cannot be
  established, it leaves potentially live Vulkan objects allocated. Use
  explicit `drain` calls to handle errors before destroying the ring.

### Submission modes

| Mode | Minimum slots | When consumers start |
| --- | --- | --- |
| `Immediate` (default) | 1 | Each `submit` queues one upload and its consumer. |
| `PairCompute` | 2 | Each upload starts immediately. Every second `submit` queues both consumers in one call. |
| `Batch` | 2 | The next `acquire` queues a full group. A final `drain` can attach its fence directly to the last group. |

Call `drain` before waiting for results or signals from buffered work, even
if the final group is full. Keep the recorded commands and ranges valid
until reuse.

```cpp
check(ring.init(device, transfer, compute, 4, sukima::StageRing::Batch));
```

With two or three slots, `Batch` starts uploads immediately and groups
consumers by slot count. With four or more internal slots it times the
first host fill from `acquire` to `submit`. A successful `drain` allows a
new choice. A timeout preserves the current schedule.

| First fill | Shared queue | Separate queues |
| --- | --- | --- |
| Below threshold | Up to four uploads and their consumers in one queue call | Up to four consumers per call |
| At or above threshold | Immediate uploads, two consumers per call | Immediate uploads, first consumer alone, then up to three per call |

The default threshold is 16 µs. The measurement includes host scheduling
delays and has no information about GPU time or transfer size. Set
`ring.setBatchThreshold(ns)` before the first `acquire` to change it.
Use `0` to start uploads early or `UINT64_MAX` to favor groups of four.
Both settings skip the timing measurement.

On a shared queue a group of uploads signals one semaphore. The consumers
wait on it in the second record of the same submission. The first slot's
fence protects the whole group because slots are reacquired in order.

On separate queues each consumer waits on its own upload. Several staging
slots can share a host fence without delaying the first consumer until
the last upload finishes. With four slots and a fast fill, the first
three uploads start immediately. The fourth waits for `acquire` or `drain`
so a final group can use the drain fence. With a slow fill, the next
`acquire` submits the first consumer before the CPU fills the second slot.

The drain fence can cover an incomplete upload range and replace release
signals in the final internal group. After a timeout the ring checks the
pending fence before reusing those slots and uses individual upload fences
until that drain retires. External producers always receive their release
signals.

### Known batch length

Call `beginBatch(count)` on an idle internal `Batch` ring to bound the
number of jobs before the next successful `drain`. Each upload and consumer
pair counts as one job. Omit the call for streams of unknown length.

```cpp
check(ring.beginBatch(count));
for (uint32_t i = 0; i < count; ++i)
  {
    uint32_t slot;
    check(ring.acquire(slot));
    fill(slot, i);
    check(ring.submit(uploads[slot], jobs[i].compute[slot]));
  }
check(ring.drain());
```

The bound must be positive and fit in the remaining ticket range. An
extra `acquire` at the bound returns `VK_ERROR_INITIALIZATION_FAILED`.
You can drain early. A timeout keeps the bound in effect. A successful
drain clears it, even if no jobs were submitted.

Only slots that can be written again within the bound need a `consumed`
signal. Once all remaining uploads fit in the ring, the drain fence can
also cover their staging ranges. On separate queues the ring can submit
up to four final consumers together, each waiting on its own upload.
For eight jobs in four slots on the early-upload schedule, the consumer
calls cover job 1, jobs 2–4 and jobs 5–8. Only the first four jobs signal
reuse. If you drain early, the next individual uploads to those slots
consume any outstanding release signals.

### External producer

When migrating from timeline semaphores, replace the two handles passed
to `initExternal` with two arrays of `depth` distinct, initially unsignaled
binary semaphores. Keep them alive until the ring and producer finish.
All modes support external uploads. `Batch` groups only consumers and
does not accept a batch bound.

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

`enqueue_external_write` stands for application code. On this path
`acquire` reserves a slot without waiting on a staging fence. It may
submit a full consumer batch. When `ticket > depth`, the producer must wait
for `released[slot]` before overwriting that slot, then signal `available[slot]`
after the write. Queue that signal before calling `submit`. The consumer waits
on `available[slot]` and signals `released[slot]` on completion.

The host cannot wait on a binary semaphore directly. After a consumer
submission failure, `drain()` retires only successfully submitted consumers.
The caller must retire any unconsumed external producer work. Keep
producer submissions in ticket order, including when multiple sources
supply data. The application handles ownership transfers and checks the
producer's I/O status.
