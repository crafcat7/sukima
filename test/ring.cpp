// Deterministic submission failures and timeouts without inducing a device loss.
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>

static void require(bool ok, int line)
{
    if (!ok)
    {
        fprintf(stderr, "Ring check failed at line %d\n", line);
        std::exit(1);
    }
}
#define CHECK(x) require((x), __LINE__)

static const VkDevice device = VkDevice(uintptr_t(1));
static const VkQueue tx = VkQueue(uintptr_t(2)), compute = VkQueue(uintptr_t(3));
static const VkCommandBuffer cmd = VkCommandBuffer(uintptr_t(4));
static const VkSemaphore ready = VkSemaphore(uintptr_t(5)), consumed = VkSemaphore(uintptr_t(6));
static int live = 0;
static int fail_create = -1;
static VkQueue fail_submit = VK_NULL_HANDLE;
static uint64_t sent = 0, queued = 0, waited_ready = 0, waited_consumed = 0;
static uint32_t calls = 0;
static uint32_t batches = 0;
static uint32_t depth = 2;
static bool check_order;
static bool binary;
static VkQueue producer_queue;
static bool fail_reset, fail_marker;
static uint32_t markers, idle_calls;

// A binary wait consumes exactly one signal. Fences stay pending until
// a successful host wait, even if a later queue submission uses the slot.
struct Fence
{
    uint64_t ticket;
    bool reset;
};
static Fence fences[4];
static uint64_t signals[6];
static unsigned num_fences, num_semaphores;

static VkSemaphore semaphore(unsigned index)
{
    return VkSemaphore(uintptr_t(100 + index));
}

static VkFence fence(unsigned index)
{
    return VkFence(uintptr_t(200 + index));
}

static Fence& state(VkFence handle)
{
    uintptr_t index = uintptr_t(handle) - 200;
    CHECK(index < num_fences);
    return fences[index];
}

static VkCommandBuffer command(uint64_t ticket, bool copy)
{
    return VkCommandBuffer(uintptr_t(16 + 2 * ticket + (copy ? 0 : 1)));
}

static VkResult vkCreateSemaphore(VkDevice, const VkSemaphoreCreateInfo* info,
                                  const VkAllocationCallbacks*, VkSemaphore* out)
{
    if (live == fail_create)
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    if (!live)
    {
        sent = queued = waited_ready = waited_consumed = 0;
        calls = batches = markers = idle_calls = 0;
        num_fences = num_semaphores = 0;
    }
    if (binary)
    {
        CHECK(!info->pNext && num_semaphores < 6);
        signals[num_semaphores] = 0;
        *out = semaphore(num_semaphores++);
    }
    else
    {
        const auto* type = static_cast<const VkSemaphoreTypeCreateInfo*>(info->pNext);
        CHECK(type && type->semaphoreType == VK_SEMAPHORE_TYPE_TIMELINE && !type->initialValue);
        *out = live ? consumed : ready;
    }
    ++live;
    return VK_SUCCESS;
}

static void vkDestroySemaphore(VkDevice, VkSemaphore sem, const VkAllocationCallbacks*)
{
    if (sem)
        --live;
}

static VkResult vkCreateFence(VkDevice, const VkFenceCreateInfo* info,
                              const VkAllocationCallbacks*, VkFence* out)
{
    CHECK(binary && !info->flags && num_fences < 4);
    if (live == fail_create)
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    fences[num_fences] = {};
    *out = fence(num_fences++);
    ++live;
    return VK_SUCCESS;
}

static void vkDestroyFence(VkDevice, VkFence handle, const VkAllocationCallbacks*)
{
    if (handle)
    {
        CHECK(!state(handle).ticket);
        --live;
    }
}

static VkResult vkResetFences(VkDevice, uint32_t count, const VkFence* handles)
{
    CHECK(count == 1 && !state(*handles).ticket);
    if (fail_reset)
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    state(*handles).reset = true;
    return VK_SUCCESS;
}

static VkResult vkWaitForFences(VkDevice, uint32_t count, const VkFence* handles,
                                VkBool32 all, uint64_t timeout)
{
    CHECK(count && all);
    for (uint32_t i = 0; i < count; ++i)
    {
        Fence& f = state(handles[i]);
        CHECK(f.ticket);
        if (timeout)
        {
            uint64_t& last = handles[i] == fence(depth) ? waited_consumed : waited_ready;
            if (f.ticket > last)
                last = f.ticket;
            f.ticket = 0;
        }
    }
    return timeout ? VK_SUCCESS : VK_TIMEOUT;
}

static VkResult vkQueueWaitIdle(VkQueue queue)
{
    CHECK(binary && fail_marker);
    ++idle_calls;
    if (queue == producer_queue)
        for (unsigned i = 0; i < depth; ++i)
            fences[i].ticket = 0;
    return VK_SUCCESS;
}

static VkResult vkQueueSubmit(VkQueue queue, uint32_t count, const VkSubmitInfo* info,
                              VkFence completion)
{
    CHECK(binary);
    if (completion)
        CHECK(state(completion).reset && !state(completion).ticket);
    if (!count)
    {
        CHECK(queue == compute && completion == fence(depth) && queued);
        if (fail_marker)
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        ++markers;
        state(completion) = {queued, false};
        return VK_SUCCESS;
    }

    ++calls;
    batches += count;
    const bool copy = bool(completion);
    CHECK(queue == (copy ? producer_queue : compute));
    CHECK(count == 1 || (!copy && count == 2));
    if (queue == fail_submit)
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    for (uint32_t i = 0; i < count; ++i, ++info)
    {
        uint64_t ticket = ++(copy ? sent : queued);
        uint32_t slot = uint32_t((ticket - 1) % depth);
        uint32_t signal = 2 * slot + (copy ? 0 : 1);
        uint32_t wait = signal ^ 1;
        CHECK(!info->pNext && info->commandBufferCount == 1);
        CHECK(*info->pCommandBuffers == (check_order ? command(ticket, copy) : cmd));
        CHECK(info->signalSemaphoreCount == 1 && *info->pSignalSemaphores == semaphore(signal));
        CHECK(!signals[signal]);
        signals[signal] = ticket;
        CHECK(info->waitSemaphoreCount == (!copy || ticket > depth ? 1u : 0u));
        if (info->waitSemaphoreCount)
        {
            CHECK(*info->pWaitSemaphores == semaphore(wait));
            CHECK(*info->pWaitDstStageMask == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            CHECK(signals[wait] == (copy ? ticket - depth : ticket));
            signals[wait] = 0;
        }
        if (copy)
        {
            CHECK(completion == fence(slot));
            state(completion) = {ticket, false};
        }
    }
    return VK_SUCCESS;
}

static VkResult vkQueueSubmit2(VkQueue queue, uint32_t count, const VkSubmitInfo2* info, VkFence)
{
    CHECK(!binary);
    CHECK(count == 1 || count == 2);
    ++calls;
    batches += count;
    uint64_t uploads = sent, consumers = queued;
    for (uint32_t i = 0; i < count; ++i, ++info)
    {
        CHECK(info->commandBufferInfoCount == 1 && info->signalSemaphoreInfoCount == 1);
        const auto& signal = *info->pSignalSemaphoreInfos;
        const bool copy = signal.semaphore == ready;
        CHECK(!copy || count == 1);
        CHECK(copy || (signal.semaphore == consumed && queue == compute));
        uint64_t& ticket = copy ? uploads : consumers;
        ++ticket;
        const auto expected = check_order ? command(ticket, copy) : cmd;
        CHECK(info->pCommandBufferInfos->commandBuffer == expected);
        CHECK(consumers <= uploads && uploads <= consumers + depth);
        const uint64_t before = copy ? (ticket > depth ? ticket - depth : 0) : ticket;
        CHECK(info->waitSemaphoreInfoCount == (before ? 1u : 0u));
        if (before)
        {
            CHECK(info->pWaitSemaphoreInfos->semaphore == (copy ? consumed : ready));
            CHECK(info->pWaitSemaphoreInfos->value == before);
        }
        CHECK(signal.value == ticket);
    }
    if (fail_submit == queue)
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    sent = uploads;
    queued = consumers;
    return VK_SUCCESS;
}

static VkResult vkWaitSemaphores(VkDevice, const VkSemaphoreWaitInfo* info, uint64_t timeout)
{
    CHECK(!binary);
    CHECK(!info->flags && info->semaphoreCount);
    for (uint32_t i = 0; i < info->semaphoreCount; ++i)
    {
        bool copy = info->pSemaphores[i] == ready;
        CHECK(info->pValues[i] <= (copy ? sent : queued));
        if (!timeout)
            return VK_TIMEOUT;
        (copy ? waited_ready : waited_consumed) = info->pValues[i];
    }
    return VK_SUCCESS;
}

#include "sukima.h"
using Ring = sukima::StageRing;

static VkResult init(Ring& ring, VkQueue producer, uint32_t slots, Ring::Mode mode)
{
    producer_queue = producer;
    depth = slots;
    return binary ? ring.initBinary(device, producer, compute, slots, mode)
                  : ring.init(device, producer, compute, slots, mode);
}

// Distinct handles expose a swapped pair, a dropped tail or a replayed job.
static void ordered(Ring::Mode mode, uint32_t slots, VkQueue producer)
{
    Ring ring;
    check_order = true;
    CHECK(init(ring, producer, slots, mode) == VK_SUCCESS);
    uint64_t drained = 0;
    for (uint64_t i = 1; i <= 11; ++i)
    {
        uint32_t slot;
        if (i - drained > slots)
        {
            CHECK(ring.acquire(slot, 0) == VK_TIMEOUT);
            CHECK(ring.acquire(slot) == VK_SUCCESS && waited_ready == i - slots);
        }
        else
            CHECK(ring.acquire(slot, 0) == VK_SUCCESS);
        CHECK(slot == (i - 1) % slots);
        CHECK(ring.submit(command(i, true), command(i, false)) == VK_SUCCESS);
        CHECK(sent == i);
        if (i == 3 || i == 11)
        {
            CHECK(ring.drain() == VK_SUCCESS && waited_consumed == i);
            CHECK(ring.drain(0) == VK_SUCCESS);
            drained = i;
        }
    }
    check_order = false;
}

static void pairs()
{
    Ring ring;
    CHECK(init(ring, tx, 1, Ring::PairCompute) != VK_SUCCESS);
    CHECK(init(ring, tx, 2, Ring::PairCompute) == VK_SUCCESS);
    uint32_t slot;
    for (unsigned i = 0; i < 5; ++i)
    {
        CHECK(ring.acquire(slot) == VK_SUCCESS && slot == i % 2);
        CHECK(ring.submit(cmd, cmd) == VK_SUCCESS);
        CHECK(sent == i + 1 && queued == sent / 2 * 2);
    }
    CHECK(ring.acquire(slot) == VK_SUCCESS && slot == 1);
    CHECK(ring.drain(0) == VK_TIMEOUT); // Cancel the empty reservation and flush job 5 once.
    CHECK(ring.drain() == VK_SUCCESS && waited_consumed == 5);
    CHECK(calls == 8 && batches == 10);
    CHECK(markers == (binary ? 1u : 0u));
    CHECK(ring.acquire(slot, 0) == VK_SUCCESS && slot == 1);
    CHECK(ring.submit(cmd, cmd) == VK_SUCCESS);
    CHECK(ring.drain() == VK_SUCCESS && waited_consumed == 6);
}

static void failed_pair()
{
    Ring ring;
    uint32_t slot;
    CHECK(init(ring, tx, 2, Ring::PairCompute) == VK_SUCCESS);
    CHECK(ring.acquire(slot) == VK_SUCCESS && ring.submit(cmd, cmd) == VK_SUCCESS);
    CHECK(ring.acquire(slot) == VK_SUCCESS);
    fail_submit = tx;
    CHECK(ring.submit(cmd, cmd) == VK_ERROR_OUT_OF_HOST_MEMORY);
    CHECK(sent == 1 && queued == 0);
    fail_submit = compute;
    CHECK(ring.submit(cmd, cmd) == VK_ERROR_OUT_OF_HOST_MEMORY);
    fail_submit = VK_NULL_HANDLE;
    CHECK(ring.drain() == VK_SUCCESS && waited_ready == 2 && !waited_consumed);
    CHECK(ring.acquire(slot) != VK_SUCCESS);
}

// Cancelling the second upload must still release the first slot.
static void cancelled_pair()
{
    Ring ring;
    uint32_t slot;
    CHECK(init(ring, tx, 2, Ring::PairCompute) == VK_SUCCESS);
    CHECK(ring.acquire(slot) == VK_SUCCESS && ring.submit(cmd, cmd) == VK_SUCCESS);
    CHECK(ring.acquire(slot) == VK_SUCCESS && slot == 1);
    fail_submit = tx;
    CHECK(ring.submit(cmd, cmd) == VK_ERROR_OUT_OF_HOST_MEMORY);
    fail_submit = VK_NULL_HANDLE;
    CHECK(ring.drain() == VK_SUCCESS && waited_consumed == 1 && calls == 3);
    CHECK(ring.acquire(slot, 0) == VK_SUCCESS && slot == 1);
}

static void failed_tail()
{
    {
        Ring ring;
        uint32_t slot;
        CHECK(init(ring, tx, 2, Ring::PairCompute) == VK_SUCCESS);
        for (int i = 0; i < 3; ++i)
            CHECK(ring.acquire(slot) == VK_SUCCESS && ring.submit(cmd, cmd) == VK_SUCCESS);
        fail_submit = compute;
        CHECK(ring.drain(0) == VK_ERROR_OUT_OF_HOST_MEMORY);
        fail_submit = VK_NULL_HANDLE;
    }
    CHECK(calls == 5 && waited_ready == 3 && waited_consumed == 2);
}

static void external(Ring::Mode mode)
{
    sent = queued = waited_ready = waited_consumed = 0;
    calls = batches = 0;
    Ring ring;
    CHECK(ring.initExternal(device, compute, 2, ready, ready) != VK_SUCCESS);
    CHECK(ring.initExternal(device, compute, 2, VK_NULL_HANDLE, consumed) != VK_SUCCESS);
    CHECK(ring.initExternal(device, compute, 1, ready, consumed, Ring::PairCompute) != VK_SUCCESS);
    CHECK(ring.initExternal(device, compute, 2, ready, consumed, Ring::Mode(255)) != VK_SUCCESS);
    CHECK(ring.initExternal(device, compute, 2, ready, consumed, mode) == VK_SUCCESS);
    CHECK(ring.init(device, tx, compute, 2) != VK_SUCCESS);
    CHECK(ring.initBinary(device, tx, compute, 2) != VK_SUCCESS);
    CHECK(!live);
    uint32_t slot;
    for (unsigned i = 0; i < 5; ++i)
    {
        // No host staging to retire, even after wrapping the ring.
        CHECK(ring.acquire(slot, 0) == VK_SUCCESS && slot == i % 2);
        CHECK(ring.submit(cmd, cmd) != VK_SUCCESS);
        ++sent; // The caller has queued the external signal.
        CHECK(ring.submit(nullptr, cmd) == VK_SUCCESS);
    }
    CHECK(ring.drain(0) == VK_TIMEOUT);
    CHECK(ring.drain() == VK_SUCCESS && waited_consumed == 5 && !waited_ready);
    CHECK(calls == (mode == Ring::Immediate ? 5u : 3u) && batches == 5);
    CHECK(ring.acquire(slot) == VK_SUCCESS && slot == 1);
    ++sent;
    fail_submit = compute;
    VkResult result = ring.submit(nullptr, cmd);
    if (mode == Ring::PairCompute)
    {
        CHECK(result == VK_SUCCESS);
        result = ring.drain();
    }
    CHECK(result == VK_ERROR_OUT_OF_HOST_MEMORY);
    fail_submit = VK_NULL_HANDLE;
    CHECK(ring.drain() == VK_SUCCESS && waited_consumed == 5 && waited_ready == 6);
    CHECK(ring.acquire(slot) != VK_SUCCESS);
}

static void exercise()
{
    sukima::StageRing ring;
    uint32_t slot = 99;
    CHECK(ring.acquire(slot) != VK_SUCCESS);
    CHECK(init(ring, tx, 0, Ring::Immediate) != VK_SUCCESS);
    CHECK(init(ring, tx, 2, Ring::Mode(255)) != VK_SUCCESS);
    const int objects = binary ? 7 : 2;
    for (fail_create = 0; fail_create < objects; ++fail_create)
    {
        CHECK(init(ring, tx, 2, Ring::Immediate) == VK_ERROR_OUT_OF_HOST_MEMORY);
        CHECK(!live && ring.acquire(slot) != VK_SUCCESS);
    }
    fail_create = -1;
    CHECK(init(ring, tx, 2, Ring::Immediate) == VK_SUCCESS && live == objects);
    CHECK(ring.initBinary(device, tx, compute, 2) != VK_SUCCESS);
    CHECK(ring.init(device, tx, compute, 2) != VK_SUCCESS);
    CHECK(ring.initExternal(device, compute, 2, ready, consumed) != VK_SUCCESS);
    CHECK(ring.submit(cmd, cmd) != VK_SUCCESS);
    for (uint32_t i = 0; i < 2; ++i)
    {
        CHECK(ring.acquire(slot, 0) == VK_SUCCESS && slot == i);
        CHECK(ring.acquire(slot) != VK_SUCCESS);
        CHECK(ring.submit(cmd, cmd) == VK_SUCCESS);
    }
    CHECK(ring.acquire(slot, 0) == VK_TIMEOUT);
    CHECK(ring.acquire(slot) == VK_SUCCESS && slot == 0);
    CHECK(waited_ready == 1 && !waited_consumed);
    fail_submit = tx;
    CHECK(ring.submit(cmd, cmd) == VK_ERROR_OUT_OF_HOST_MEMORY);
    fail_submit = compute;
    CHECK(ring.submit(cmd, cmd) == VK_ERROR_OUT_OF_HOST_MEMORY);
    fail_submit = VK_NULL_HANDLE;
    CHECK(ring.drain(0) == VK_TIMEOUT);
    CHECK(ring.drain() == VK_SUCCESS && waited_ready == 3 && waited_consumed == 2);
    CHECK(ring.acquire(slot) != VK_SUCCESS);
}

static void internal()
{
    exercise();
    ordered(Ring::Immediate, 1, tx);
    ordered(Ring::Immediate, 1, compute);
    ordered(Ring::PairCompute, 3, tx);
    ordered(Ring::PairCompute, 3, compute);
    pairs();
    failed_pair();
    cancelled_pair();
    failed_tail();
    CHECK(!live);
}

static void binary_failures()
{
    uint32_t slot;
    {
        Ring ring;
        CHECK(init(ring, tx, 1, Ring::Immediate) == VK_SUCCESS);
        CHECK(ring.acquire(slot) == VK_SUCCESS);
        fail_reset = true;
        CHECK(ring.submit(cmd, cmd) == VK_ERROR_OUT_OF_HOST_MEMORY && !sent);
        fail_reset = false;
        CHECK(ring.submit(cmd, cmd) == VK_SUCCESS);
        CHECK(ring.acquire(slot) == VK_SUCCESS);
        fail_submit = tx;
        CHECK(ring.submit(cmd, cmd) == VK_ERROR_OUT_OF_HOST_MEMORY);
        fail_submit = VK_NULL_HANDLE;
        // The failed upload left a reset fence with no pending submission.
        fail_marker = true;
        CHECK(ring.drain() == VK_ERROR_OUT_OF_HOST_MEMORY);
        fail_marker = false;
        CHECK(ring.acquire(slot, 0) == VK_SUCCESS && slot == 0);
        CHECK(ring.drain(0) == VK_TIMEOUT);
        CHECK(ring.acquire(slot, 0) == VK_TIMEOUT);
        CHECK(ring.acquire(slot) == VK_SUCCESS && markers == 1);
        CHECK(ring.submit(cmd, cmd) == VK_SUCCESS);
        fail_marker = true; // Destruction must still wait before freeing handles.
    }
    CHECK(!live && idle_calls == 2);
    fail_marker = false;
}

int main()
{
    internal();
    external(Ring::Immediate);
    external(Ring::PairCompute);
    CHECK(!live);
    binary = true;
    internal();
    binary_failures();
    return 0;
}
