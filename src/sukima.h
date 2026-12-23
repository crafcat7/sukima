// Copyright (c) 2026 crafcat7
// SPDX-License-Identifier: MIT

#ifndef SUKIMA_H
#define SUKIMA_H

#include <chrono>
#include <new>
#include <vulkan/vulkan.h>

namespace sukima
{

// Single host producer. The caller owns commands, buffers and queues.
// Uses Vulkan 1.0 core semaphores, fences and queue submissions.

class StageRing
{
public:
  enum Mode : uint8_t { Immediate, PairCompute, Batch };

  StageRing() = default;
  StageRing(const StageRing&) = delete;
  StageRing& operator=(const StageRing&) = delete;

  ~StageRing()
  {
    if (!device)
      {
        return;
      }

    // A failed drain marker may leave consumers in flight. Only fall back
    // to queue-wide waits on error. Never destroy unretired Vulkan objects.
    bool safe = drain() == VK_SUCCESS;
    if (!safe)
      {
        safe = idle(consumer) && (!producer || producer == consumer || idle(producer));
      }

    destroy(safe);
  }

  VkResult init(VkDevice dev, VkQueue copy, VkQueue compute,
                uint32_t count, Mode mode = Immediate)
  {
    if (device || !dev || !copy || !compute || !validMode(mode, count))
      {
        return VK_ERROR_INITIALIZATION_FAILED;
      }

    return create(dev, copy, compute, count, mode, nullptr, nullptr);
  }

  // Borrows unsignaled binary semaphore pairs. Before submit(nullptr, work),
  // the producer must wait on released[slot] on reuse (ticket > slots), then
  // signal available[slot] after the write. Tickets start at one.
  VkResult initExternal(VkDevice dev, VkQueue compute, uint32_t count,
                        const VkSemaphore *available,
                        const VkSemaphore *released,
                        Mode mode = Immediate)
  {
    if (device || !dev || !compute || !validMode(mode, count) ||
        !available || !released)
      {
        return VK_ERROR_INITIALIZATION_FAILED;
      }

    for (uint32_t i = 0; i < count; ++i)
      {
        if (!available[i] || !released[i] || available[i] == released[i])
          {
            return VK_ERROR_INITIALIZATION_FAILED;
          }

        for (uint32_t j = 0; j < i; ++j)
          {
            if (available[i] == available[j] || available[i] == released[j] ||
                released[i] == available[j] || released[i] == released[j])
              {
                return VK_ERROR_INITIALIZATION_FAILED;
              }
          }
      }

    return create(dev, VK_NULL_HANDLE, compute, count, mode, available, released);
  }

  // For Batch with four or more internal slots, set the first slot's
  // preparation threshold in nanoseconds before acquire().
  // Zero always starts uploads early. UINT64_MAX always favors full batches.
  void setBatchThreshold(uint64_t ns)
  {
    threshold = ns;
  }

  // Optional upper bound for an internal Batch. Drain may finish it early.
  // Slots that cannot be reused before drain need no release signal.
  VkResult beginBatch(uint64_t count)
  {
    if (!device || !producer || !batch || acquired || limit ||
        sent != retired || !count || count > UINT64_MAX - sent)
      {
        return VK_ERROR_INITIALIZATION_FAILED;
      }

    limit = sent + count;
    return VK_SUCCESS;
  }

  // Reserves a staging slot. The consumer may still be reading device memory.
  VkResult acquire(uint32_t& slot, uint64_t timeout = UINT64_MAX)
  {
    // A gap without buffered work means a previous submission failed.
    if (!device || acquired || sent == UINT64_MAX ||
        (limit && sent == limit) || (sent != queued && !pending))
      {
        return VK_ERROR_INITIALIZATION_FAILED;
      }

    // Defer a full batch until the next reservation so drain can attach
    // its fence to the last real submission, including an even tail.
    if (pending == width)
      {
        VkResult ret = flush(VK_NULL_HANDLE);
        if (ret != VK_SUCCESS)
          {
            return ret;
          }

        // Start one consumer early, then group the rest. The final
        // group can use all four entries when the bound is known.
        if (adaptive && producer != consumer && width < kBatch)
          {
            width = limit && limit - sent <= kBatch ? kBatch : kBatch - 1;
          }
      }

    Slot& s = slots[next];
    if (next == unfenced)
      {
        // A partial group has no upload fence. Its consumer waits on
        // every upload, so a timed-out drain still protects the group.
        VkResult ret = vkWaitForFences(device, 1, &drain_fence, VK_TRUE, timeout);
        if (ret != VK_SUCCESS)
          {
            return ret;
          }

        unfenced = UINT32_MAX;
      }
    else if (s.busy)
      {
        // After a timed-out drain the tail may have only a host fence.
        // Leave that fence intact for the next drain.
        const VkFence fences[] = {s.done, drain_fence};
        const bool tail = target && !s.released;
        VkResult ret = wait(fences, tail ? 2 : 1, timeout, tail);
        if (ret != VK_SUCCESS)
          {
            return ret;
          }

        s.busy = false;
      }

    if (adaptive && sent == retired && threshold && threshold != UINT64_MAX)
      {
        start = Clock::now();
      }

    slot = next;
    acquired = true;
    return VK_SUCCESS;
  }

  VkResult submit(VkCommandBuffer upload, VkCommandBuffer work)
  {
    if (!acquired || !work || bool(upload) != bool(producer))
      {
        return VK_ERROR_INITIALIZATION_FAILED;
      }

    // Keep the schedule stable until drain retires all work.
    if (adaptive && sent == retired)
      {
        uint64_t elapsed = 0;
        if (threshold && threshold != UINT64_MAX)
          {
            elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                Clock::now() - start).count();
          }

        const bool shared = producer == consumer;
        const bool early = elapsed >= threshold;
        grouped = shared && !early;
        if (shared)
          {
            width = early ? 2 : kBatch;
          }
        else
          {
            // Separate queues group only the host waits.
            width = early ? 1 : kBatch;
            split = early ? 0 : 2;
            if (depth == kBatch)
              {
                split = early ? 1 : 3;
              }
          }
      }

    // Hold the fourth upload until we know whether its consumers will
    // carry the drain fence. Each upload still has its own ready signal.
    if (grouped || holdLast(pending + 1))
      {
        uploads[pending] = upload;
      }
    else if (producer)
      {
        VkResult ret = post(next, upload);
        if (ret != VK_SUCCESS)
          {
            return ret;
          }
      }

    ++sent;
    if (++next == depth)
      {
        next = 0;
      }

    acquired = false;
    jobs[pending++] = work;
    if (!batch && pending == width)
      {
        return flush(VK_NULL_HANDLE);
      }

    return VK_SUCCESS;
  }

  // Cancels the reservation, flushes buffered jobs and waits for completion.
  VkResult drain(uint64_t timeout = UINT64_MAX)
  {
    if (!device)
      {
        return VK_ERROR_INITIALIZATION_FAILED;
      }

    acquired = false;
    if (sent == retired)
      {
        limit = 0;
        return VK_SUCCESS;
      }

    VkResult tail = VK_SUCCESS;
    if (pending)
      {
        const VkFence fence = grouped || target ? VK_NULL_HANDLE : drain_fence;
        tail = flush(fence);
        if (tail == VK_SUCCESS && fence)
          {
            target = queued;
          }
      }

    // A failed consumer submission leaves a partial upload group without
    // its drain fence. Mark just the producer queue, retrying on failure.
    if (unfenced != UINT32_MAX && !target)
      {
        Slot& first = slots[unfenced];
        VkResult mark = vkQueueSubmit(producer, 0, nullptr, first.done);
        if (mark != VK_SUCCESS)
          {
            return tail == VK_SUCCESS ? mark : tail;
          }

        first.busy = true;
        unfenced = UINT32_MAX;
      }

    // Retire a prior timed-out drain marker before covering newer consumers.
    if (target && target < queued)
      {
        const bool finite = timeout && timeout != UINT64_MAX;
        const auto before = finite ? Clock::now() : Clock::time_point();
        VkResult old = wait(&drain_fence, 1, timeout);
        if (old != VK_SUCCESS)
          {
            return tail == VK_SUCCESS ? old : tail;
          }

        retired = target;
        target = 0;
        unfenced = UINT32_MAX;
        if (finite)
          {
            const uint64_t elapsed = std::chrono::duration_cast<
                std::chrono::nanoseconds>(Clock::now() - before).count();
            timeout = elapsed < timeout ? timeout - elapsed : 0;
          }
      }

    if (!grouped && queued > retired && !target)
      {
        VkResult mark = vkQueueSubmit(consumer, 0, nullptr, drain_fence);
        if (mark == VK_SUCCESS)
          {
            target = queued;
          }
        else if (tail == VK_SUCCESS)
          {
            tail = mark;
          }
      }

    VkFence local[kBatch + 1];
    VkFence *fences = waits ? waits : local;
    uint32_t count = 0;
    if (target)
      {
        fences[count++] = drain_fence;
      }

    const uint32_t nslots = producer ? depth : 0;
    for (uint32_t i = 0; i < nslots; ++i)
      {
        if (slots[i].busy)
          {
            fences[count++] = slots[i].done;
          }
      }

    VkResult ret = count ? wait(fences, count, timeout) : VK_SUCCESS;
    if (ret != VK_SUCCESS)
      {
        return tail == VK_SUCCESS ? ret : tail;
      }

    if (grouped || target)
      {
        retired = queued;
        limit = 0;
        target = 0;
        unfenced = UINT32_MAX;
      }

    for (uint32_t i = 0; i < nslots; ++i)
      {
        slots[i].busy = false;
      }

    return tail;
  }

private:
  using Clock = std::chrono::steady_clock;

  struct Slot
  {
    VkSemaphore ready = VK_NULL_HANDLE;
    VkSemaphore consumed = VK_NULL_HANDLE;
    VkFence done = VK_NULL_HANDLE;
    bool busy = false;
    bool released = false;  // The next upload must wait on consumed.
  };

  static constexpr uint8_t kBatch = 4;

  static bool validMode(Mode mode, uint32_t count)
  {
    return (mode == Immediate && count >= 1) ||
           ((mode == PairCompute || mode == Batch) && count >= 2);
  }

  static bool idle(VkQueue queue)
  {
    VkResult ret = vkQueueWaitIdle(queue);
    return ret == VK_SUCCESS || ret == VK_ERROR_DEVICE_LOST;
  }

  void destroy(bool safe)
  {
    if (safe)
      {
        vkDestroyFence(device, drain_fence, nullptr);
        const uint32_t nslots = producer ? depth : 0;
        for (uint32_t i = 0; i < nslots; ++i)
          {
            vkDestroyFence(device, slots[i].done, nullptr);
            vkDestroySemaphore(device, slots[i].consumed, nullptr);
            vkDestroySemaphore(device, slots[i].ready, nullptr);
          }
      }

    if (slots != storage)
      {
        delete[] slots;
      }

    delete[] waits;
    waits = nullptr;
    device = VK_NULL_HANDLE;
    depth = 0;
  }

  VkResult create(VkDevice dev, VkQueue copy, VkQueue compute,
                  uint32_t count, Mode mode, const VkSemaphore *available,
                  const VkSemaphore *released)
  {
    if (copy && count == UINT32_MAX)
      {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
      }

    VkFenceCreateInfo fence = {};
    fence.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkResult ret = vkCreateFence(dev, &fence, nullptr, &drain_fence);
    if (ret != VK_SUCCESS)
      {
        return ret;
      }

    device = dev;
    producer = copy;
    consumer = compute;
    batch = mode == Batch;
    adaptive = batch && copy && count >= kBatch;
    width = count < kBatch ? uint8_t(count) : kBatch;
    if (!batch)
      {
        width = mode == Immediate ? 1 : 2;
      }

    slots = storage;
    if (count > kBatch)
      {
        slots = new (std::nothrow) Slot[count];
        waits = copy ? new (std::nothrow) VkFence[count + 1] : nullptr;
        if (!slots || (copy && !waits))
          {
            ret = VK_ERROR_OUT_OF_HOST_MEMORY;
          }
      }

    // Only complete slots enter [0, depth). Never inspect a failed output.
    VkSemaphoreCreateInfo sem = {};
    sem.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    for (; ret == VK_SUCCESS && depth < count; ++depth)
      {
        Slot& s = slots[depth];
        if (!copy)
          {
            s.ready = available[depth];
            s.consumed = released[depth];
            continue;
          }

        ret = vkCreateSemaphore(dev, &sem, nullptr, &s.ready);
        if (ret != VK_SUCCESS)
          {
            break;
          }

        ret = vkCreateSemaphore(dev, &sem, nullptr, &s.consumed);
        if (ret != VK_SUCCESS)
          {
            vkDestroySemaphore(dev, s.ready, nullptr);
            break;
          }

        ret = vkCreateFence(dev, &fence, nullptr, &s.done);
        if (ret != VK_SUCCESS)
          {
            vkDestroySemaphore(dev, s.consumed, nullptr);
            vkDestroySemaphore(dev, s.ready, nullptr);
            break;
          }
      }

    if (ret != VK_SUCCESS)
      {
        destroy(true);
      }

    return ret;
  }

  VkResult wait(const VkFence *fences, uint32_t count, uint64_t timeout,
                bool keep_last = false) const
  {
    VkResult ret = vkWaitForFences(device, count, fences, VK_TRUE, timeout);
    return ret == VK_SUCCESS ? vkResetFences(device, count - keep_last, fences) : ret;
  }

  static VkSubmitInfo submitInfo(const VkCommandBuffer *cmd,
                                 const VkSemaphore *wait,
                                 const VkSemaphore *signal,
                                 uint32_t count = 1)
  {
    static const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    info.waitSemaphoreCount = wait ? 1 : 0;
    info.pWaitSemaphores = wait;
    info.pWaitDstStageMask = &stage;
    info.commandBufferCount = count;
    info.pCommandBuffers = cmd;
    info.signalSemaphoreCount = signal ? 1 : 0;
    info.pSignalSemaphores = signal;
    return info;
  }

  bool holdLast(uint32_t count) const
  {
    return split == 3 && count == kBatch && !target;
  }

  VkResult post(uint32_t index, VkCommandBuffer upload, bool mark = true)
  {
    // A pending drain owns its unfenced range. Otherwise, once all
    // remaining uploads fit in the ring, drain covers staging reuse.
    const bool combine = (split || limit) && !target;
    if (combine && limit && limit - queued <= depth)
      {
        mark = false;
      }
    else if (combine && split && pending < kBatch)
      {
        // Early groups retire the first pair together.
        mark = split == 1 ? width == 1 || pending != 0
                          : sent - retired + 1 == split || pending + 1 == kBatch;
      }

    const uint32_t first = combine && unfenced != UINT32_MAX ? unfenced : index;
    Slot& s = slots[index];
    const VkSemaphore *wait = s.released ? &s.consumed : nullptr;
    VkSubmitInfo info = submitInfo(&upload, wait, &s.ready);
    VkFence fence = mark ? slots[first].done : VK_NULL_HANDLE;
    VkResult ret = vkQueueSubmit(producer, 1, &info, fence);
    if (ret == VK_SUCCESS)
      {
        slots[first].busy = mark;
        if (combine)
          {
            unfenced = mark ? UINT32_MAX : first;
          }
      }

    return ret;
  }

  VkResult flush(VkFence fence)
  {
    if (holdLast(pending))
      {
        // A terminal consumer waits on this upload and signals the host.
        const uint32_t last = next ? next - 1 : depth - 1;
        VkResult ret = post(last, uploads[kBatch - 1], !fence);
        if (ret != VK_SUCCESS)
          {
            pending = 0;
            return ret;
          }
      }

    uint32_t slot = next >= pending ? next - pending : depth - (pending - next);
    VkSubmitInfo info[kBatch];
    uint32_t count = pending;
    if (grouped)
      {
        // Slots are reacquired in order. The first slot's fence protects
        // both the staging and device ranges of the entire group.
        Slot& first = slots[slot];
        info[0] = submitInfo(uploads, nullptr, &first.ready, pending);
        info[1] = submitInfo(jobs, &first.ready, nullptr, pending);
        count = 2;
        fence = first.done;
      }
    else
      {
        // External producers always need a release. An internal batch
        // needs one only for slots that can be overwritten before drain.
        const bool last = fence && producer && batch;
        uint64_t releases = last ? 0 : pending;
        if (limit && !last)
          {
            const uint64_t left = limit - queued;
            releases = left > depth ? left - depth : 0;
          }

        for (uint32_t i = 0; i < pending; ++i)
          {
            Slot& s = slots[slot];
            s.released = i < releases;
            info[i] = submitInfo(&jobs[i], &s.ready, s.released ? &s.consumed : nullptr);
            if (++slot == depth)
              {
                slot = 0;
              }
          }
      }

    VkResult ret = vkQueueSubmit(consumer, count, info, fence);
    if (ret == VK_SUCCESS)
      {
        queued = sent;
        if (grouped)
          {
            slots[slot].busy = true;
          }
      }

    pending = 0;
    return ret;
  }

  VkDevice device = VK_NULL_HANDLE;
  VkQueue producer = VK_NULL_HANDLE;
  VkQueue consumer = VK_NULL_HANDLE;
  Slot storage[kBatch];
  Slot *slots = nullptr;
  VkFence *waits = nullptr;
  VkFence drain_fence = VK_NULL_HANDLE;
  VkCommandBuffer uploads[kBatch];
  VkCommandBuffer jobs[kBatch];
  uint64_t sent = 0;           // Last accepted ticket, including buffered work.
  uint64_t queued = 0;         // Last consumer ticket submitted successfully.
  uint64_t retired = 0;        // Last consumer ticket completed by drain.
  uint64_t limit = 0;          // Last allowed ticket, or zero for an open stream.
  uint64_t target = 0;         // Consumer ticket covered by pending drain_fence.
  uint64_t threshold = 16000;  // Host fill time in nanoseconds.
  Clock::time_point start;
  uint32_t depth = 0;
  uint32_t next = 0;
  uint32_t pending = 0;
  uint32_t unfenced = UINT32_MAX;  // First upload still needing a fence.
  uint8_t width = kBatch;  // Consumers per submission.
  uint8_t split = 0;  // First fence span, or zero for individual fences.
  bool batch = false;
  bool adaptive = false;
  bool acquired = false;
  bool grouped = false;
};

}  // namespace sukima

#endif  // SUKIMA_H
