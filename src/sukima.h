// Copyright (c) 2026 crafcat7
// SPDX-License-Identifier: MIT

#ifndef SUKIMA_H
#define SUKIMA_H

#include <vulkan/vulkan.h>

namespace sukima
{

// Single host producer. The caller owns commands, buffers and queues.
// Enable timelineSemaphore and synchronization2 on a Vulkan 1.3 device.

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
    if (ready)
      {
        drain();
      }

    if (producer)
      {
        vkDestroySemaphore(device, consumed, nullptr);
        vkDestroySemaphore(device, ready, nullptr);
      }
  }

  VkResult init(VkDevice dev, VkQueue copy, VkQueue compute,
                uint32_t slots, Mode mode = Immediate)
  {
    if (ready || !dev || !copy || !compute || !validMode(mode, slots))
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
    if (ready || !dev || !compute || !validMode(mode, slots) ||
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

  // Only the staging range is reusable here. The consumer may still be
  // reading the device slot. External producers handle their own reuse.

  VkResult acquire(uint32_t& slot, uint64_t timeout = UINT64_MAX)
  {
    // A gap without a held consumer means a previous submit failed.
    if (!ready || acquired || sent == UINT64_MAX ||
        (sent != queued && !held_work))
      {
        return VK_ERROR_INITIALIZATION_FAILED;
      }

    if (producer && sent - drained >= depth)
      {
        const uint64_t old = sent + 1 - depth;
        VkResult ret = wait(&ready, &old, 1, timeout);
        if (ret != VK_SUCCESS)
          {
            return ret;
          }
      }

    slot = uint32_t(sent % depth);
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
        VkResult ret = post(ready, upload);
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
        return post(consumed, work);
      }

    if (!held_work)
      {
        held_work = work;
        return VK_SUCCESS;
      }

    const VkCommandBuffer first = held_work;
    held_work = VK_NULL_HANDLE;
    return post(consumed, first, work);
  }

  // Cancel a reservation, flush an odd tail once and retire real signals.

  VkResult drain(uint64_t timeout = UINT64_MAX)
  {
    if (!ready)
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
        tail = post(consumed, held_work);
        held_work = VK_NULL_HANDLE;
      }

    // A failed consumer leaves an upload that must also be retired.
    const VkSemaphore semaphores[] = {consumed, ready};
    const uint64_t values[] = {queued, sent};
    VkResult ret = wait(semaphores, values, sent == queued ? 1 : 2, timeout);
    if (ret == VK_SUCCESS)
      {
        drained = sent;
      }

    return tail == VK_SUCCESS ? ret : tail;
  }

private:
  static bool validMode(Mode mode, uint32_t slots)
  {
    return (mode == Immediate && slots >= 1) ||
           (mode == PairCompute && slots >= 2);
  }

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

  // Deduce one or two records without reserving a pair for every upload.

  template<typename... Buffers>
  VkResult post(VkSemaphore signal, Buffers... buffers)
  {
    constexpr uint32_t count = sizeof...(buffers);
    const VkCommandBuffer handles[] = {buffers...};
    const bool copy = signal == ready;
    uint64_t& submitted = copy ? sent : queued;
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
        signals[i].semaphore = signal;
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

    VkResult ret = vkQueueSubmit2(copy ? producer : consumer, count, info,
                                  VK_NULL_HANDLE);
    if (ret == VK_SUCCESS)
      {
        submitted += count;
      }

    return ret;
  }

  VkDevice device = VK_NULL_HANDLE;
  VkQueue producer = VK_NULL_HANDLE;
  VkQueue consumer = VK_NULL_HANDLE;
  VkSemaphore ready = VK_NULL_HANDLE;
  VkSemaphore consumed = VK_NULL_HANDLE;
  VkCommandBuffer held_work = VK_NULL_HANDLE;
  uint64_t sent = 0;     // Last upload ticket, including external signals.
  uint64_t queued = 0;   // Last consumer ticket submitted successfully.
  uint64_t drained = 0;  // Last upload covered by a completed drain.
  uint32_t depth = 0;
  Mode policy = Immediate;
  bool acquired = false;
};

} // namespace sukima

#endif
