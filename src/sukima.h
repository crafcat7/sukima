// Copyright (c) 2026 crafcat7
// SPDX-License-Identifier: MIT

#ifndef SUKIMA_H
#define SUKIMA_H

#include <new>
#include <vulkan/vulkan.h>

namespace sukima
{

// Single host producer. The caller owns commands, buffers and queues.
// Uses Vulkan 1.0 core semaphores, fences and queue submissions.

class StageRing
{
public:
  enum Mode : uint8_t { Immediate, PairCompute, Batch, BatchEarly };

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
    if (!copy || !valid(dev, compute, count, mode))
      {
        return VK_ERROR_INITIALIZATION_FAILED;
      }

    return create(dev, copy, compute, count, mode);
  }

  // Borrows unsignaled binary semaphore pairs. Before submit(nullptr, work),
  // the producer must wait on released[slot] on reuse (ticket > slots), then
  // signal available[slot] after the write. Tickets start at one.
  VkResult initExternal(VkDevice dev, VkQueue compute, uint32_t count,
                        const VkSemaphore *available,
                        const VkSemaphore *released,
                        Mode mode = Immediate)
  {
    if (!available || !released || !valid(dev, compute, count, mode))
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

    VkResult ret = create(dev, VK_NULL_HANDLE, compute, count, mode);
    if (ret == VK_SUCCESS)
      {
        for (; depth < count; ++depth)
          {
            Slot& s = slots[depth];
            s = {};
            s.ready = available[depth];
            s.consumed = released[depth];
          }
      }

    return ret;
  }

  // Bounds an internal Batch or BatchEarly stream until the next drain.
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
    if (!device || acquired || draining || sent == UINT64_MAX ||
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
        if (early)
          {
            width = limit && limit - sent <= kBatch ? kBatch : kBatch - 1;
          }
      }

    Slot& s = slots[next];
    if (s.busy)
      {
        VkResult ret = wait(&s.done, 1, timeout);
        if (ret != VK_SUCCESS)
          {
            return ret;
          }

        s.busy = false;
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

    // Group shared uploads or defer the fourth until the tail is known.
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

  // Cancels a reservation and waits for all submitted jobs. After a timeout,
  // retry drain() before acquiring another slot.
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

    const bool need_marker = !pending && !draining;
    const VkResult tail = pending ? flush(drain_fence) : VK_SUCCESS;

    // If a consumer submission failed, its uploads may have no fence.
    if (sent != queued && unfenced != UINT32_MAX)
      {
        Slot& first = slots[unfenced];
        VkResult ret = vkQueueSubmit(producer, 0, nullptr, first.done);
        if (ret != VK_SUCCESS)
          {
            return tail == VK_SUCCESS ? ret : tail;
          }

        first.busy = true;
        unfenced = UINT32_MAX;
      }

    // The tail normally carries the consumer fence. A retry reuses it.
    const bool consumers = drain_fence && queued > retired;
    VkResult marker = VK_SUCCESS;
    if (consumers && (need_marker || tail != VK_SUCCESS))
      {
        marker = vkQueueSubmit(consumer, 0, nullptr, drain_fence);
      }

    VkFence local[kBatch + 1];
    VkFence *fences = waits ? waits : local;
    uint32_t count = 0;
    if (consumers && marker == VK_SUCCESS)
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

    // Wait once, even when a failed marker leaves only uploads to retire.
    const VkResult ret = count ? wait(fences, count, timeout) : VK_SUCCESS;
    const VkResult error = tail != VK_SUCCESS ? tail : marker;
    if (ret != VK_SUCCESS)
      {
        draining = marker == VK_SUCCESS;
        return error != VK_SUCCESS ? error : ret;
      }

    for (uint32_t i = 0; i < nslots; ++i)
      {
        slots[i].busy = false;
      }

    if (marker != VK_SUCCESS)
      {
        return error;
      }

    draining = false;
    retired = queued;
    limit = 0;
    unfenced = UINT32_MAX;
    if (early)
      {
        width = 1;
      }

    return tail;
  }

private:
  struct Slot
  {
    VkSemaphore ready;
    VkSemaphore consumed;
    VkFence done;
    bool busy;
    bool released;  // The next upload must wait on consumed.
  };

  static constexpr uint8_t kBatch = 4;

  bool valid(VkDevice dev, VkQueue compute, uint32_t count, Mode mode) const
  {
    return !device && dev && compute && mode <= BatchEarly &&
           count >= (mode == Immediate ? 1u : 2u);
  }

  static bool idle(VkQueue queue)
  {
    VkResult ret = vkQueueWaitIdle(queue);
    return ret == VK_SUCCESS || ret == VK_ERROR_DEVICE_LOST;
  }

  void destroy(bool safe)
  {
    if (safe && drain_fence)
      {
        vkDestroyFence(device, drain_fence, nullptr);
      }

    const uint32_t nslots = safe && producer ? depth : 0;
    for (uint32_t i = 0; i < nslots; ++i)
      {
        Slot& s = slots[i];
        if (s.done)
          {
            vkDestroyFence(device, s.done, nullptr);
          }

        if (s.consumed)
          {
            vkDestroySemaphore(device, s.consumed, nullptr);
          }

        vkDestroySemaphore(device, s.ready, nullptr);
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
                  uint32_t count, Mode mode)
  {
    if (copy && count == UINT32_MAX)
      {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
      }

    // Smaller rings and external producers group consumers by slot count.
    const bool full = copy && count >= kBatch;
    batch = mode >= Batch;
    grouped = full && copy == compute && mode == Batch;
    early = full && copy != compute && mode == BatchEarly;
    width = count < kBatch ? uint8_t(count) : kBatch;
    if (!batch || (full && mode == BatchEarly))
      {
        width = mode == Immediate || early ? 1 : 2;
      }

    split = 0;
    if (full && copy != compute && mode == Batch)
      {
        split = count == kBatch ? kBatch - 1 : 2;
      }
    else if (early && count == kBatch)
      {
        split = 1;
      }

    VkFenceCreateInfo fence = {};
    fence.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkResult ret = VK_SUCCESS;
    drain_fence = VK_NULL_HANDLE;
    if (!grouped)
      {
        ret = vkCreateFence(dev, &fence, nullptr, &drain_fence);
        if (ret != VK_SUCCESS)
          {
            return ret;
          }
      }

    device = dev;
    producer = copy;
    consumer = compute;
    slots = storage;
    if (count > kBatch)
      {
        slots = new (std::nothrow) Slot[count];
        waits = copy ? new (std::nothrow) VkFence[count + 1] : nullptr;
        if (!slots || (copy && !waits))
          {
            destroy(true);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
          }
      }

    VkSemaphoreCreateInfo sem = {};
    sem.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    while (copy && depth < count)
      {
        Slot& s = slots[depth];
        s = {};
        ret = vkCreateSemaphore(dev, &sem, nullptr, &s.ready);
        if (ret != VK_SUCCESS)
          {
            break;
          }

        // Track the slot as soon as we own ready. Discard failed outputs.
        ++depth;
        if (!grouped)
          {
            ret = vkCreateSemaphore(dev, &sem, nullptr, &s.consumed);
            if (ret != VK_SUCCESS)
              {
                s.consumed = VK_NULL_HANDLE;
                break;
              }
          }

        ret = vkCreateFence(dev, &fence, nullptr, &s.done);
        if (ret != VK_SUCCESS)
          {
            s.done = VK_NULL_HANDLE;
            break;
          }
      }

    if (ret != VK_SUCCESS)
      {
        destroy(true);
      }

    return ret;
  }

  VkResult wait(const VkFence *fences, uint32_t count, uint64_t timeout) const
  {
    VkResult ret = vkWaitForFences(device, count, fences, VK_TRUE, timeout);
    return ret == VK_SUCCESS ? vkResetFences(device, count, fences) : ret;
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
    return split == kBatch - 1 && count == kBatch;
  }

  VkResult post(uint32_t index, VkCommandBuffer upload, bool mark = true)
  {
    // The drain fence covers the final uploads when they fit in the ring.
    if (limit && limit - queued <= depth)
      {
        mark = false;
      }
    else if (split && pending < kBatch)
      {
        // Early groups retire the first pair together.
        mark = early ? width == 1 || pending != 0
                     : sent - retired + 1 == split || pending + 1 == kBatch;
      }

    const uint32_t first = unfenced == UINT32_MAX ? index : unfenced;
    Slot& s = slots[index];
    const VkSemaphore *wait = s.released ? &s.consumed : nullptr;
    VkSubmitInfo info = submitInfo(&upload, wait, &s.ready);
    VkFence fence = mark ? slots[first].done : VK_NULL_HANDLE;
    VkResult ret = vkQueueSubmit(producer, 1, &info, fence);
    if (ret == VK_SUCCESS)
      {
        slots[first].busy = mark;
        unfenced = mark ? UINT32_MAX : first;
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
        // The drain fence covers every internal tail. External producers
        // still need a release for each slot.
        uint64_t releases = fence && producer ? 0 : pending;
        if (limit && releases)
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
  uint64_t sent = 0;     // Last accepted ticket, including buffered work.
  uint64_t queued = 0;   // Last consumer ticket submitted successfully.
  uint64_t retired = 0;  // Last consumer ticket completed by drain.
  uint64_t limit = 0;    // Last allowed ticket, or zero for an open stream.
  uint32_t depth = 0;
  uint32_t next = 0;
  uint32_t pending = 0;
  uint32_t unfenced = UINT32_MAX;  // First upload still needing a fence.
  uint8_t width = kBatch;  // Consumers per submission.
  uint8_t split = 0;  // First fence span, or zero for individual fences.
  bool batch = false;
  bool early = false;    // Start one consumer alone on separate queues.
  bool grouped = false;  // Submit uploads and consumers on a shared queue.
  bool acquired = false;
  bool draining = false;
};

}  // namespace sukima

#endif  // SUKIMA_H
