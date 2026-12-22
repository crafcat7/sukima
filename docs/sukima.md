# Host uploads

[StageRing](../src/sukima.h) coordinates one producer and one consumer
using two timeline semaphores. The caller supplies the Vulkan device,
buffers, queues and recorded command buffers. Start with the
[two-slot example](../README.md#host-uploads).

## Stage ring

Both queues can use the same handle. Ticket numbers start at 1.
Ticket `t` uses slot `(t - 1) % depth`. After the first lap, the prior
ticket for that slot is `t - depth`.

| Operation | Wait for | Signal |
| --- | --- | --- |
| CPU prepares the staging slot | Prior `ready` | |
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

### Submission modes

`Immediate` submits each upload and its consumer right away. One slot
is sufficient. Two slots allow the next transfer to overlap the previous
computation on separate queues.

`PairCompute` submits each upload immediately and holds the first consumer
until its partner arrives. The two consumers keep separate wait and signal
tickets in a single `vkQueueSubmit2` call. Use at least two slots.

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
