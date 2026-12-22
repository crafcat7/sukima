// Copyright (c) 2026 crafcat7
// SPDX-License-Identifier: MIT

#ifndef SUKIMA_H
#define SUKIMA_H

#include <vulkan/vulkan.h>
#include <new>

#if defined(VK_VERSION_1_3) && !defined(SUKIMA_BINARY_ONLY)
#  define SUKIMA_DETAIL_TIMELINE
#endif

namespace sukima
{

// Single host producer. The caller owns commands, buffers and queues.
// init and initExternal need Vulkan 1.3 timelines and synchronization2.
// initBinary uses only Vulkan 1.0 synchronization.

class StageRing
{
public:
  // Uploads always start immediately. PairCompute holds one consumer.
  enum Mode : uint8_t { Immediate, PairCompute };

  StageRing() = default;
  StageRing(const StageRing&) = delete;
  StageRing& operator=(const StageRing&) = delete;

  ~StageRing()
  {
    if (device)
      {
        VkResult ret = drain();
        if (binary && ret != VK_SUCCESS && sent != drained)
          {
            // Even the final fence submission can fail during teardown.
            vkQueueWaitIdle(producer);
            if (producer != consumer)
              {
                vkQueueWaitIdle(consumer);
              }
          }
      }

    if (binary)
      {
        destroyBinary(device);
      }
    else if (producer)
      {
        vkDestroySemaphore(device, consumed, nullptr);
        vkDestroySemaphore(device, ready, nullptr);
      }
  }

#ifdef SUKIMA_DETAIL_TIMELINE
  VkResult init(VkDevice dev, VkQueue copy, VkQueue compute,
                uint32_t slots, Mode mode = Immediate)
  {
    if (device || !dev || !copy || !compute || !validMode(mode, slots))
      {
        return VK_ERROR_INITIALIZATION_FAILED;
      }

    VkSemaphoreTypeCreateInfo type = {};
    VkSemaphoreCreateInfo info = {};
    type.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    info.pNext = &type;

    VkSemaphore first;
    VkResult ret = vkCreateSemaphore(dev, &info, nullptr, &first);
    if (ret != VK_SUCCESS)
      {
        return ret;
      }

    ret = vkCreateSemaphore(dev, &info, nullptr, &consumed);
    if (ret != VK_SUCCESS)
      {
        vkDestroySemaphore(dev, first, nullptr);
        return ret;
      }

    device = dev;
    producer = copy;
    consumer = compute;
    depth = slots;
    policy = mode;
    ready = first;
    return VK_SUCCESS;
  }

  // Borrow two zero-valued timelines. Before submit(nullptr, work), the
  // producer must wait for released[t - slots] on reuse, then signal
  // available[t] after the write. Tickets start at one.

  VkResult initExternal(VkDevice dev, VkQueue compute, uint32_t slots,
                        VkSemaphore available, VkSemaphore released,
                        Mode mode = Immediate)
  {
    if (device || !dev || !compute || !validMode(mode, slots) ||
        !available || !released || available == released)
      {
        return VK_ERROR_INITIALIZATION_FAILED;
      }

    device = dev;
    consumer = compute;
    depth = slots;
    policy = mode;
    ready = available;
    consumed = released;
    return VK_SUCCESS;
  }
#endif

  // Each slot has its own GPU handshake and host upload fence.
  VkResult initBinary(VkDevice dev, VkQueue copy, VkQueue compute,
                      uint32_t slots, Mode mode = Immediate)
  {
    if (device || !dev || !copy || !compute || !validMode(mode, slots) ||
        slots == UINT32_MAX)
      {
        return VK_ERROR_INITIALIZATION_FAILED;
      }

    depth = slots;
    binary = new (std::nothrow) BinarySlot[depth]();
    if (!binary)
      {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
    wait_fences = new (std::nothrow) VkFence[depth + 1];
    if (!wait_fences)
      {
        delete[] binary;
        binary = nullptr;
        return VK_ERROR_OUT_OF_HOST_MEMORY;
      }

    VkResult ret = createBinary(dev);
    if (ret != VK_SUCCESS)
      {
        destroyBinary(dev);
        return ret;
      }

    device = dev;
    producer = copy;
    consumer = compute;
    policy = mode;
    return VK_SUCCESS;
  }

  // Only the staging range is reusable here. The consumer may still be
  // reading the device slot. External producers handle their own reuse.

  VkResult acquire(uint32_t& slot, uint64_t timeout = UINT64_MAX)
  {
    // A gap without a held consumer means a previous submit failed.
    if (!device || acquired || sent == UINT64_MAX ||
        (sent != queued && !held_work))
      {
        return VK_ERROR_INITIALIZATION_FAILED;
      }

    const uint32_t next = uint32_t(sent % depth);
    const bool pending = binary ? binary[next].pending
                                : producer && sent - drained >= depth;
    if (drain_pending || pending)
      {
        // Complete a timed-out drain before starting another group.
        VkResult ret = drain_pending ? drain(timeout) : waitUpload(next, timeout);
        if (ret != VK_SUCCESS)
          {
            return ret;
          }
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

    if (producer)
      {
        VkResult ret = post(Upload, upload);
        if (ret != VK_SUCCESS)
          {
            return ret;
          }
      }
    else
      {
        // The external producer has already queued this signal.
        ++sent;
      }

    acquired = false;
    if (policy == Immediate)
      {
        return post(Compute, work);
      }

    if (!held_work)
      {
        held_work = work;
        return VK_SUCCESS;
      }

    const VkCommandBuffer first = held_work;
    held_work = VK_NULL_HANDLE;
    return post(Compute, first, work);
  }

  // Cancel a reservation, flush an odd tail once and retire real signals.

  VkResult drain(uint64_t timeout = UINT64_MAX)
  {
    if (!device)
      {
        return VK_ERROR_INITIALIZATION_FAILED;
      }

    acquired = false;
    if (sent == drained)
      {
        return VK_SUCCESS;
      }

    VkResult tail = VK_SUCCESS;
    if (held_work)
      {
        tail = post(Compute, held_work);
        held_work = VK_NULL_HANDLE;
      }

    // A failed consumer leaves an upload that must also be retired.
    VkResult ret = waitAll(timeout);
    if (ret == VK_SUCCESS)
      {
        drained = sent;
      }

    return tail == VK_SUCCESS ? ret : tail;
  }

private:
  enum QueueRole { Upload, Compute };

  struct BinarySlot
  {
    VkSemaphore ready;
    VkSemaphore consumed;
    VkFence uploaded;
    bool pending;
  };

  static bool validMode(Mode mode, uint32_t slots)
  {
    return (mode == Immediate && slots >= 1) ||
           (mode == PairCompute && slots >= 2);
  }

  VkResult createBinary(VkDevice dev)
  {
    VkSemaphoreCreateInfo sem = {};
    sem.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkFenceCreateInfo fence = {};
    fence.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;

    // Only keep handles from successful calls for partial cleanup.
    for (uint32_t i = 0; i < depth; ++i)
      {
        VkSemaphore handle;
        VkResult ret = vkCreateSemaphore(dev, &sem, nullptr, &handle);
        if (ret != VK_SUCCESS)
          {
            return ret;
          }
        binary[i].ready = handle;

        ret = vkCreateSemaphore(dev, &sem, nullptr, &handle);
        if (ret != VK_SUCCESS)
          {
            return ret;
          }
        binary[i].consumed = handle;

        VkFence uploaded;
        ret = vkCreateFence(dev, &fence, nullptr, &uploaded);
        if (ret != VK_SUCCESS)
          {
            return ret;
          }
        binary[i].uploaded = uploaded;
      }

    VkFence done;
    VkResult ret = vkCreateFence(dev, &fence, nullptr, &done);
    if (ret == VK_SUCCESS)
      {
        drain_fence = done;
      }
    return ret;
  }

  void destroyBinary(VkDevice dev)
  {
    vkDestroyFence(dev, drain_fence, nullptr);
    for (uint32_t i = 0; i < depth; ++i)
      {
        vkDestroyFence(dev, binary[i].uploaded, nullptr);
        vkDestroySemaphore(dev, binary[i].consumed, nullptr);
        vkDestroySemaphore(dev, binary[i].ready, nullptr);
      }
    delete[] binary;
    delete[] wait_fences;
    binary = nullptr;
    wait_fences = nullptr;
  }

  VkResult waitUpload(uint32_t next, uint64_t timeout)
  {
#ifdef SUKIMA_DETAIL_TIMELINE
    if (!binary)
      {
        const uint64_t old = sent + 1 - depth;
        return wait(&ready, &old, 1, timeout);
      }
#endif
    BinarySlot& slot = binary[next];
    VkResult ret = vkWaitForFences(device, 1, &slot.uploaded, VK_TRUE, timeout);
    if (ret == VK_SUCCESS)
      {
        slot.pending = false;
      }
    return ret;
  }

  VkResult waitAll(uint64_t timeout)
  {
#ifdef SUKIMA_DETAIL_TIMELINE
    if (!binary)
      {
        const VkSemaphore semaphores[] = {consumed, ready};
        const uint64_t values[] = {queued, sent};
        return wait(semaphores, values, sent == queued ? 1 : 2, timeout);
      }
#endif
    // A single fence covers the consumer queue, including paired batches.
    // Leave consumed signaled for the next lap, even across drains.
    if (queued > drained && !drain_pending)
      {
        VkResult ret = vkResetFences(device, 1, &drain_fence);
        if (ret != VK_SUCCESS)
          {
            return ret;
          }
        ret = vkQueueSubmit(consumer, 0, nullptr, drain_fence);
        if (ret != VK_SUCCESS)
          {
            return ret;
          }
        drain_pending = true;
      }

    // Wait once so all fences share the caller's timeout. A failed upload
    // may have reset its fence without submitting it.
    uint32_t count = 0;
    if (drain_pending)
      {
        wait_fences[count++] = drain_fence;
      }
    for (uint32_t i = 0; i < depth; ++i)
      {
        if (binary[i].pending)
          {
            wait_fences[count++] = binary[i].uploaded;
          }
      }

    VkResult ret = vkWaitForFences(device, count, wait_fences, VK_TRUE, timeout);
    if (ret == VK_SUCCESS)
      {
        drain_pending = false;
        for (uint32_t i = 0; i < depth; ++i)
          {
            binary[i].pending = false;
          }
      }
    return ret;
  }

  // Deduce one or two records without reserving a pair for every upload.
  template<typename... Buffers>
  VkResult post(QueueRole role, Buffers... buffers)
  {
    constexpr uint32_t count = sizeof...(buffers);
    const VkCommandBuffer handles[] = {buffers...};
    const bool copy = role == Upload;
    uint64_t& submitted = copy ? sent : queued;
    VkResult ret;
#ifdef SUKIMA_DETAIL_TIMELINE
    if (!binary)
      {
        ret = postTimeline<count>(copy, submitted, handles);
      }
    else
#endif
      {
        ret = postBinary<count>(copy, submitted, handles);
      }
    if (ret == VK_SUCCESS)
      {
        submitted += count;
      }
    return ret;
  }

  template<uint32_t count>
  VkResult postBinary(bool copy, uint64_t submitted,
                      const VkCommandBuffer *handles)
  {
    const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo info[count] = {};
    for (uint32_t i = 0; i < count; ++i)
      {
        const uint64_t index = submitted + i;
        const BinarySlot& slot = binary[index % depth];
        info[i].sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        info[i].waitSemaphoreCount = !copy || index >= depth ? 1 : 0;
        info[i].pWaitSemaphores = copy ? &slot.consumed : &slot.ready;
        info[i].pWaitDstStageMask = &stage;
        info[i].commandBufferCount = 1;
        info[i].pCommandBuffers = &handles[i];
        info[i].signalSemaphoreCount = 1;
        info[i].pSignalSemaphores = copy ? &slot.ready : &slot.consumed;
      }

    if (!copy)
      {
        return vkQueueSubmit(consumer, count, info, VK_NULL_HANDLE);
      }

    BinarySlot& slot = binary[submitted % depth];
    VkResult ret = vkResetFences(device, 1, &slot.uploaded);
    if (ret == VK_SUCCESS)
      {
        ret = vkQueueSubmit(producer, count, info, slot.uploaded);
        slot.pending = ret == VK_SUCCESS;
      }
    return ret;
  }

#ifdef SUKIMA_DETAIL_TIMELINE
  VkResult wait(const VkSemaphore *semaphores, const uint64_t *values,
                uint32_t count, uint64_t timeout) const
  {
    VkSemaphoreWaitInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    info.semaphoreCount = count;
    info.pSemaphores = semaphores;
    info.pValues = values;
    return vkWaitSemaphores(device, &info, timeout);
  }

  template<uint32_t count>
  VkResult postTimeline(bool copy, uint64_t submitted,
                        const VkCommandBuffer *handles)
  {
    VkCommandBufferSubmitInfo commands[count] = {};
    VkSemaphoreSubmitInfo waits[count] = {};
    VkSemaphoreSubmitInfo signals[count] = {};
    VkSubmitInfo2 info[count] = {};

    for (uint32_t i = 0; i < count; ++i)
      {
        const uint64_t ticket = submitted + i + 1;
        commands[i].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
        commands[i].commandBuffer = handles[i];

        signals[i].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        signals[i].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        signals[i].semaphore = copy ? ready : consumed;
        signals[i].value = ticket;

        waits[i] = signals[i];
        waits[i].semaphore = copy ? consumed : ready;
        if (copy)
          {
            waits[i].value = ticket > depth ? ticket - depth : 0;
          }

        info[i].sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        info[i].waitSemaphoreInfoCount = waits[i].value ? 1 : 0;
        info[i].pWaitSemaphoreInfos = &waits[i];
        info[i].commandBufferInfoCount = 1;
        info[i].pCommandBufferInfos = &commands[i];
        info[i].signalSemaphoreInfoCount = 1;
        info[i].pSignalSemaphoreInfos = &signals[i];
      }

    return vkQueueSubmit2(copy ? producer : consumer, count, info, VK_NULL_HANDLE);
  }
#endif

  VkDevice device = VK_NULL_HANDLE;
  VkQueue producer = VK_NULL_HANDLE;
  VkQueue consumer = VK_NULL_HANDLE;
  VkSemaphore ready = VK_NULL_HANDLE;
  VkSemaphore consumed = VK_NULL_HANDLE;
  BinarySlot *binary = nullptr;
  VkFence *wait_fences = nullptr; // Scratch space for one wait-all call.
  VkFence drain_fence = VK_NULL_HANDLE;
  VkCommandBuffer held_work = VK_NULL_HANDLE;
  uint64_t sent = 0;     // Last upload ticket, including external signals.
  uint64_t queued = 0;   // Last consumer ticket submitted successfully.
  uint64_t drained = 0;  // Last upload covered by a completed drain.
  uint32_t depth = 0;
  Mode policy = Immediate;
  bool acquired = false;
  bool drain_pending = false;
};

} // namespace sukima

#undef SUKIMA_DETAIL_TIMELINE

#endif
