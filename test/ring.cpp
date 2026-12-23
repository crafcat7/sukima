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

static const int kMaxHandles = 64;

struct SemState
{
    bool alive = false;
    bool signaled = false;
};

struct FenceState
{
    bool alive = false;
    bool pending = false;
    bool is_consumer = false;
    uint64_t ticket = 0;
};

static SemState sems[kMaxHandles];
static FenceState fences[kMaxHandles];
static int live_semaphores = 0;
static int live_fences = 0;
static int fail_sem_at = -1;
static int fail_fence_at = -1;
static VkQueue fail_submit = VK_NULL_HANDLE;
static bool fail_marker = false;
static uint64_t sent = 0, queued = 0, waited_ready = 0, waited_consumed = 0;
static uint64_t batch_limit = 0;
static uint32_t calls = 0;
static uint32_t batches = 0;
static VkResult wait_result = VK_SUCCESS;
static uint32_t depth = 2;
static bool check_order = false;
static bool external_mode = false;

static void reset_counters(uint32_t slots = 2, bool ordered = false)
{
    CHECK(!live_semaphores && !live_fences);
    depth = slots;
    check_order = ordered;
    external_mode = false;
    sent = queued = waited_ready = waited_consumed = 0;
    batch_limit = 0;
    calls = batches = 0;
}

template<typename T>
static uint32_t index_of(T handle)
{
    const uintptr_t v = uintptr_t(handle);
    CHECK(v >= 1 && v <= kMaxHandles);
    return uint32_t(v - 1);
}

static VkCommandBuffer command(uint64_t ticket, bool copy)
{
    return VkCommandBuffer(uintptr_t(16 + 2 * ticket + (copy ? 0 : 1)));
}

static VkResult vkCreateSemaphore(VkDevice, const VkSemaphoreCreateInfo* info,
                                  const VkAllocationCallbacks*, VkSemaphore* out)
{
    CHECK(info && info->sType == VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO && !info->pNext);
    if (live_semaphores == fail_sem_at)
    {
        *out = VkSemaphore(uintptr_t(kMaxHandles + 1));
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }

    // Each slot owns two consecutive handles, ready then consumed.
    CHECK(live_semaphores < kMaxHandles && !sems[live_semaphores].alive);
    sems[live_semaphores++].alive = true;
    *out = VkSemaphore(uintptr_t(live_semaphores));
    return VK_SUCCESS;
}

static void vkDestroySemaphore(VkDevice, VkSemaphore s, const VkAllocationCallbacks*)
{
    const uint32_t idx = index_of(s);
    CHECK(sems[idx].alive);
    sems[idx] = {};
    --live_semaphores;
}

static VkResult vkCreateFence(VkDevice, const VkFenceCreateInfo* info,
                              const VkAllocationCallbacks*, VkFence* out)
{
    CHECK(info && info->sType == VK_STRUCTURE_TYPE_FENCE_CREATE_INFO &&
          !info->pNext && !info->flags);
    if (live_fences == fail_fence_at)
    {
        *out = VkFence(uintptr_t(kMaxHandles + 1));
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }

    CHECK(live_fences < kMaxHandles && !fences[live_fences].alive);
    fences[live_fences++].alive = true;
    *out = VkFence(uintptr_t(live_fences));
    return VK_SUCCESS;
}

static void vkDestroyFence(VkDevice, VkFence f, const VkAllocationCallbacks*)
{
    const uint32_t idx = index_of(f);
    CHECK(fences[idx].alive && !fences[idx].pending);
    fences[idx] = {};
    --live_fences;
}

static VkResult vkQueueSubmit(VkQueue queue, uint32_t count, const VkSubmitInfo* info,
                              VkFence fence)
{
    FenceState* f = fence ? &fences[index_of(fence)] : nullptr;
    CHECK(!f || (f->alive && !f->pending));
    CHECK(queue == compute || queue == tx);
    CHECK(count ? count <= 4 && info : f && !info);
    ++calls;
    batches += count;
    if (fail_submit == queue || (!count && fail_marker))
        return VK_ERROR_OUT_OF_HOST_MEMORY;

    if (f)
    {
        f->pending = true;
        f->is_consumer = queue == compute;
        f->ticket = f->is_consumer ? queued : sent;
    }
    if (!count)
        return VK_SUCCESS;

    if (count == 2 && !info[0].waitSemaphoreCount && !info[1].signalSemaphoreCount)
    {
        const VkSubmitInfo& copy = info[0];
        const VkSubmitInfo& work = info[1];
        CHECK(queue == compute && fence != VK_NULL_HANDLE && sent == queued);
        CHECK(copy.sType == VK_STRUCTURE_TYPE_SUBMIT_INFO && !copy.pNext);
        CHECK(work.sType == VK_STRUCTURE_TYPE_SUBMIT_INFO && !work.pNext);
        CHECK(!copy.waitSemaphoreCount && copy.signalSemaphoreCount == 1);
        CHECK(work.waitSemaphoreCount == 1 && work.pWaitDstStageMask &&
              *work.pWaitDstStageMask == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        CHECK(*copy.pSignalSemaphores == *work.pWaitSemaphores);
        const uint32_t first = uint32_t(sent % depth);
        const uint32_t ready = index_of(*copy.pSignalSemaphores);
        CHECK(ready == 2 * first && sems[ready].alive && !sems[ready].signaled);
        CHECK(f == &fences[first + 1]);
        CHECK(copy.commandBufferCount && copy.commandBufferCount <= 4 &&
              copy.commandBufferCount <= depth);
        CHECK(copy.commandBufferCount == work.commandBufferCount);
        for (uint32_t i = 0; i < copy.commandBufferCount; ++i)
        {
            CHECK(copy.pCommandBuffers[i] == command(sent + i + 1, true));
            CHECK(work.pCommandBuffers[i] == command(sent + i + 1, false));
        }
        sent += copy.commandBufferCount;
        queued = sent;
        f->ticket = queued;
        return VK_SUCCESS;
    }

    for (uint32_t i = 0; i < count; ++i, ++info)
    {
        CHECK(info->sType == VK_STRUCTURE_TYPE_SUBMIT_INFO && !info->pNext);
        CHECK(info->commandBufferCount == 1 && info->signalSemaphoreCount <= 1);
        const bool signal = info->signalSemaphoreCount != 0;
        const uint32_t si = signal ? index_of(*info->pSignalSemaphores) : 0;
        const bool copy = signal && si % 2 == 0;
        CHECK(!copy || count == 1);
        CHECK(copy || queue == compute);
        uint64_t& ticket = copy ? sent : queued;
        ++ticket;
        if (batch_limit && !copy)
            CHECK(ticket <= batch_limit && signal == (!fence && batch_limit - ticket >= depth));
        else
            CHECK(signal || (!external_mode && fence && queue == compute));
        const uint32_t slot = uint32_t((ticket - 1) % depth);
        if (signal)
            CHECK(sems[si].alive && !sems[si].signaled && si / 2 == slot);
        const auto expected = check_order ? command(ticket, copy) : cmd;
        CHECK(info->pCommandBuffers[0] == expected);
        CHECK(queued <= sent && sent <= queued + depth);
        const bool need_wait = !copy || sems[2 * slot + 1].signaled;
        if (copy && ticket > depth && !need_wait)
            CHECK(waited_consumed >= ticket - depth);
        CHECK(info->waitSemaphoreCount == (need_wait ? 1u : 0u));
        if (need_wait)
        {
            CHECK(info->pWaitDstStageMask &&
                  info->pWaitDstStageMask[0] == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            const uint32_t wi = index_of(info->pWaitSemaphores[0]);
            CHECK(wi == 2 * slot + copy && sems[wi].alive && sems[wi].signaled);
            sems[wi].signaled = false;
        }
        if (signal)
            sems[si].signaled = true;
        if (f)
        {
            f->ticket = ticket;
            f->is_consumer = !copy;
        }
    }
    return VK_SUCCESS;
}

static VkResult vkWaitForFences(VkDevice, uint32_t count, const VkFence* list,
                                VkBool32 waitAll, uint64_t timeout)
{
    CHECK(waitAll == VK_TRUE && count > 0 && list != nullptr);
    for (uint32_t i = 0; i < count; ++i)
    {
        const uint32_t fi = index_of(list[i]);
        CHECK(fences[fi].alive && fences[fi].pending);
    }
    if (!timeout)
        return VK_TIMEOUT;
    if (wait_result != VK_SUCCESS)
        return wait_result;
    for (uint32_t i = 0; i < count; ++i)
    {
        const FenceState& f = fences[index_of(list[i])];
        uint64_t& dst = f.is_consumer ? waited_consumed : waited_ready;
        if (f.ticket > dst)
            dst = f.ticket;
    }
    return VK_SUCCESS;
}

static VkResult vkResetFences(VkDevice, uint32_t count, const VkFence* list)
{
    CHECK(count > 0 && list != nullptr);
    for (uint32_t i = 0; i < count; ++i)
    {
        const uint32_t fi = index_of(list[i]);
        CHECK(fences[fi].alive && fences[fi].pending);
        fences[fi].pending = false;
        fences[fi].ticket = 0;
    }
    return VK_SUCCESS;
}

static VkResult vkQueueWaitIdle(VkQueue queue)
{
    CHECK(fail_submit == compute);
    if (queue == compute)
        waited_consumed = queued;
    if (queue == tx)
        waited_ready = sent;
    return VK_SUCCESS;
}

#include "sukima.h"
using Ring = sukima::StageRing;

// Distinct handles expose a swapped pair, a dropped tail or a replayed job.
static void test_order(Ring::Mode mode, uint32_t slots, VkQueue producer)
{
    reset_counters(slots, true);
    Ring ring;
    CHECK(ring.init(device, producer, compute, slots, mode) == VK_SUCCESS);
    ring.setBatchThreshold(UINT64_MAX);
    uint64_t drained = 0;
    for (uint64_t i = 1; i <= 11; ++i)
    {
        uint32_t slot;
        if (i - drained > slots && waited_ready < i - slots)
        {
            CHECK(ring.acquire(slot, 0) == VK_TIMEOUT);
            CHECK(ring.acquire(slot) == VK_SUCCESS && waited_ready >= i - slots);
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
}

static void test_pairs()
{
    reset_counters();
    Ring ring;
    CHECK(ring.init(device, tx, compute, 1, Ring::PairCompute) != VK_SUCCESS);
    CHECK(ring.init(device, tx, compute, 2, Ring::PairCompute) == VK_SUCCESS);
    CHECK(ring.beginBatch(2) == VK_ERROR_INITIALIZATION_FAILED);
    uint32_t slot;
    for (unsigned i = 0; i < 5; ++i)
    {
        CHECK(ring.acquire(slot) == VK_SUCCESS && slot == i % 2);
        CHECK(ring.submit(cmd, cmd) == VK_SUCCESS);
        CHECK(sent == i + 1 && queued == sent / 2 * 2);
    }
    CHECK(ring.acquire(slot) == VK_SUCCESS && slot == 1);
    CHECK(ring.drain(0) == VK_TIMEOUT);  // Cancel the empty reservation and flush job 5 once.
    CHECK(ring.drain() == VK_SUCCESS && waited_consumed == 5);
    CHECK(calls == 8 && batches == 10);
    CHECK(ring.acquire(slot, 0) == VK_SUCCESS && slot == 1);
    CHECK(ring.submit(cmd, cmd) == VK_SUCCESS);
    CHECK(ring.drain() == VK_SUCCESS && waited_consumed == 6);
}

static void test_failed_pair(bool cancel)
{
    reset_counters();
    Ring ring;
    uint32_t slot;
    CHECK(ring.init(device, tx, compute, 2, Ring::PairCompute) == VK_SUCCESS);
    CHECK(ring.acquire(slot) == VK_SUCCESS && ring.submit(cmd, cmd) == VK_SUCCESS);
    CHECK(ring.acquire(slot) == VK_SUCCESS);
    fail_submit = tx;
    CHECK(ring.submit(cmd, cmd) == VK_ERROR_OUT_OF_HOST_MEMORY);
    CHECK(sent == 1 && queued == 0);
    if (cancel)
    {
        // Cancelling the second upload must still release the first slot.
        fail_submit = VK_NULL_HANDLE;
        CHECK(ring.drain() == VK_SUCCESS && waited_consumed == 1 && calls == 3);
        CHECK(ring.acquire(slot, 0) == VK_SUCCESS && slot == 1);
        return;
    }

    fail_submit = compute;
    CHECK(ring.submit(cmd, cmd) == VK_ERROR_OUT_OF_HOST_MEMORY);
    fail_submit = VK_NULL_HANDLE;
    CHECK(ring.drain() == VK_SUCCESS && waited_ready == 2 && !waited_consumed);
    CHECK(ring.acquire(slot) != VK_SUCCESS);
}

// A full batch stays buffered until acquire or drain identifies its end.
static void test_batch()
{
    reset_counters(4);
    Ring ring;
    uint32_t slot;
    CHECK(ring.init(device, tx, compute, 1, Ring::Batch) != VK_SUCCESS);
    CHECK(ring.init(device, tx, compute, depth, Ring::Batch) == VK_SUCCESS);
    ring.setBatchThreshold(UINT64_MAX);
    for (unsigned i = 0; i < depth; ++i)
    {
        CHECK(ring.acquire(slot) == VK_SUCCESS && slot == i);
        CHECK(ring.submit(cmd, cmd) == VK_SUCCESS);
        CHECK(sent == (i == 3 ? 3 : i + 1) && queued == 0);
    }
    CHECK(ring.drain(0) == VK_TIMEOUT && queued == depth && calls == 5);
    CHECK(fences[1].ticket == 3 && !fences[4].pending);
    for (uint32_t i = 0; i < 2 * depth; ++i)
        CHECK(!sems[i].signaled);
    CHECK(ring.drain() == VK_SUCCESS && calls == 5 && waited_consumed == depth);
    for (unsigned i = 0; i < depth; ++i)
        CHECK(ring.acquire(slot) == VK_SUCCESS && ring.submit(cmd, cmd) == VK_SUCCESS);
    CHECK(ring.acquire(slot, 0) == VK_TIMEOUT && queued == 8);
    CHECK(ring.acquire(slot) == VK_SUCCESS && slot == 0 && calls == 10);
    CHECK(ring.submit(cmd, cmd) == VK_SUCCESS);
    CHECK(ring.drain() == VK_SUCCESS && waited_consumed == 9 && calls == 12);
}

static void test_failed_batch()
{
    reset_counters();
    Ring ring;
    uint32_t slot;
    CHECK(ring.init(device, tx, compute, 2, Ring::Batch) == VK_SUCCESS);
    for (int i = 0; i < 2; ++i)
        CHECK(ring.acquire(slot) == VK_SUCCESS && ring.submit(cmd, cmd) == VK_SUCCESS);
    fail_submit = compute;
    CHECK(ring.acquire(slot) == VK_ERROR_OUT_OF_HOST_MEMORY && queued == 0);
    fail_submit = VK_NULL_HANDLE;
    CHECK(ring.drain() == VK_SUCCESS && waited_ready == 2 && calls == 3);
    CHECK(ring.acquire(slot) != VK_SUCCESS);
}

// The fence on the last upload covers earlier commands on the same queue.
// The first slot in each range must wait before its neighbors are reused.
static void test_upload_fences()
{
    reset_counters(4);
    Ring ring;
    uint32_t slot;
    CHECK(ring.init(device, tx, compute, depth, Ring::Batch) == VK_SUCCESS);
    ring.setBatchThreshold(UINT64_MAX);
    for (unsigned i = 0; i < 12; ++i)
    {
        const bool wait = i == 4 || i == 7 || i == 8;
        if (wait)
            CHECK(ring.acquire(slot, 0) == VK_TIMEOUT);
        if (i == 4)
            CHECK(fences[1].ticket == 3 && fences[4].ticket == 4);
        if (i == 8)
            CHECK(fences[1].ticket == 8 && !fences[4].pending);
        CHECK(ring.acquire(slot, wait ? UINT64_MAX : 0) == VK_SUCCESS && slot == i % depth);
        CHECK(i < depth || waited_ready >= i + 1 - depth);
        CHECK(ring.submit(cmd, cmd) == VK_SUCCESS);
        CHECK(sent == (i % depth == 3 ? i : i + 1));
    }
    // No upload fence for the last four. A timeout must preserve the
    // consumer fence until we can safely reuse these staging ranges.
    CHECK(ring.drain(0) == VK_TIMEOUT && queued == 12 && calls == 15);
    CHECK(!fences[1].pending && fences[0].ticket == 12);
    CHECK(ring.acquire(slot, 0) == VK_TIMEOUT);
    CHECK(ring.acquire(slot) == VK_SUCCESS && slot == 0);
    CHECK(waited_ready == 8 && waited_consumed == 12);
    CHECK(ring.drain() == VK_SUCCESS && calls == 15);
}

// The first upload has its own fence. Each group of three then uses two
// fences, one for its first pair and one for its last upload.
static void test_early_fences()
{
    reset_counters(4, true);
    Ring ring;
    uint32_t slot;
    CHECK(ring.init(device, tx, compute, depth, Ring::Batch) == VK_SUCCESS);
    ring.setBatchThreshold(0);
    const uint64_t ready[] = {0, 0, 0, 0, 1, 3, 3, 4, 6, 6, 7};
    for (uint64_t i = 0; i < 11; ++i)
    {
        const bool wait = waited_ready < ready[i];
        if (wait)
            CHECK(ring.acquire(slot, 0) == VK_TIMEOUT);
        CHECK(ring.acquire(slot, wait ? UINT64_MAX : 0) == VK_SUCCESS && slot == i % depth);
        CHECK(waited_ready == ready[i]);
        CHECK(ring.submit(command(i + 1, true), command(i + 1, false)) == VK_SUCCESS);
        CHECK(sent == i + 1 && queued == (i ? 1 + (i - 1) / 3 * 3 : 0));
    }
    // Upload 11 starts a new consumer group. Upload 10's release
    // cannot protect its device slot after a timed-out drain.
    CHECK(ring.drain(0) == VK_TIMEOUT && queued == 11);
    CHECK(!fences[3].pending && fences[0].ticket == 11);
    for (uint64_t i = 12; i <= 14; ++i)
    {
        CHECK(ring.acquire(slot) == VK_SUCCESS);
        CHECK(ring.submit(command(i, true), command(i, false)) == VK_SUCCESS);
    }
    CHECK(ring.acquire(slot, 0) == VK_TIMEOUT);
    CHECK(ring.acquire(slot) == VK_SUCCESS && slot == 2 && waited_consumed == 11);
    CHECK(ring.submit(command(15, true), command(15, false)) == VK_SUCCESS);
    CHECK(ring.drain() == VK_SUCCESS && waited_consumed == 15);
}

// Only slots that will be overwritten within the bound need a release.
// Change both the length and the starting slot across drains.
static void test_bound(uint32_t slots, VkQueue producer)
{
    reset_counters(slots, true);
    Ring ring;
    uint32_t slot;
    CHECK(ring.beginBatch(1) == VK_ERROR_INITIALIZATION_FAILED);
    CHECK(ring.init(device, producer, compute, slots, Ring::Batch) == VK_SUCCESS);
    CHECK(ring.beginBatch(0) == VK_ERROR_INITIALIZATION_FAILED);
    CHECK(ring.beginBatch(1) == VK_SUCCESS && ring.drain() == VK_SUCCESS);
    uint64_t done = 0;
    const uint32_t sizes[] = {1, slots, slots + 1, 2 * slots, 2 * slots + 1};
    for (uint32_t count : sizes)
    {
        ring.setBatchThreshold(count & 1 ? UINT64_MAX : 0);
        batch_limit = done + count;
        CHECK(ring.beginBatch(count) == VK_SUCCESS);
        CHECK(ring.beginBatch(count + 1) == VK_ERROR_INITIALIZATION_FAILED);
        while (done < batch_limit)
        {
            CHECK(ring.acquire(slot) == VK_SUCCESS && slot == done % slots);
            CHECK(done < slots || waited_ready >= done + 1 - slots ||
                  waited_consumed >= done + 1 - slots);
            ++done;
            CHECK(ring.submit(command(done, true), command(done, false)) == VK_SUCCESS);
        }
        if (slots == 4 && count == 8 && producer == tx)
            CHECK(queued == done - 4);  // Four final consumers share the drain call.
        CHECK(ring.acquire(slot) == VK_ERROR_INITIALIZATION_FAILED);
        CHECK(ring.drain(0) == VK_TIMEOUT);
        CHECK(ring.acquire(slot) == VK_ERROR_INITIALIZATION_FAILED);
        CHECK(ring.drain() == VK_SUCCESS && waited_consumed == done);
        for (uint32_t i = 0; i < 2 * slots; ++i)
            CHECK(!sems[i].signaled);
    }
    CHECK(ring.beginBatch(UINT64_MAX) == VK_ERROR_INITIALIZATION_FAILED);
}

// Stop early, then wrap through slots released by the shorter batch.
// A timed-out drain keeps the bound until the work is retired.
static void test_short_batch()
{
    reset_counters(4);
    Ring ring;
    uint32_t slot;
    CHECK(ring.init(device, tx, compute, depth, Ring::Batch) == VK_SUCCESS);
    ring.setBatchThreshold(0);
    batch_limit = 8;
    CHECK(ring.beginBatch(8) == VK_SUCCESS);
    for (uint32_t i = 0; i < 5; ++i)
        CHECK(ring.acquire(slot) == VK_SUCCESS && ring.submit(cmd, cmd) == VK_SUCCESS);
    CHECK(ring.drain(0) == VK_TIMEOUT && ring.beginBatch(4) == VK_ERROR_INITIALIZATION_FAILED);
    CHECK(ring.drain() == VK_SUCCESS && waited_consumed == 5);
    CHECK(!sems[1].signaled && sems[3].signaled && sems[5].signaled && sems[7].signaled);

    batch_limit = 9;
    CHECK(ring.beginBatch(4) == VK_SUCCESS);
    for (uint32_t i = 0; i < 4; ++i)
    {
        CHECK(ring.acquire(slot) == VK_SUCCESS && ring.submit(cmd, cmd) == VK_SUCCESS);
        CHECK(fences[slot + 1].pending == (i >= 2));  // Individual fences after timeout.
        if (i == 1)
            CHECK(ring.drain(0) == VK_TIMEOUT);
    }
    CHECK(ring.drain() == VK_SUCCESS && waited_consumed == 9);
    for (uint32_t i = 0; i < 2 * depth; ++i)
        CHECK(!sems[i].signaled);

    batch_limit = 0;
    CHECK(ring.acquire(slot) == VK_SUCCESS);
    CHECK(ring.beginBatch(1) == VK_ERROR_INITIALIZATION_FAILED);
    CHECK(ring.submit(cmd, cmd) == VK_SUCCESS && ring.drain() == VK_SUCCESS);

    // A failed consumer leaves the last upload without either fence.
    CHECK(ring.beginBatch(1) == VK_SUCCESS);
    CHECK(ring.acquire(slot) == VK_SUCCESS && ring.submit(cmd, cmd) == VK_SUCCESS);
    fail_submit = compute;
    CHECK(ring.drain() == VK_ERROR_OUT_OF_HOST_MEMORY && waited_ready == 11);
    fail_submit = VK_NULL_HANDLE;
    CHECK(ring.drain() == VK_SUCCESS && queued == 10);
}

// A failed fourth upload must not submit its consumers or replay the
// upload on retry. The first three uploads still have to retire.
static void test_failed_upload(bool draining)
{
    reset_counters(4);
    Ring ring;
    uint32_t slot;
    CHECK(ring.init(device, tx, compute, depth, Ring::Batch) == VK_SUCCESS);
    ring.setBatchThreshold(UINT64_MAX);
    for (unsigned i = 0; i < 8; ++i)
        CHECK(ring.acquire(slot) == VK_SUCCESS && ring.submit(cmd, cmd) == VK_SUCCESS);
    CHECK(sent == 7 && queued == 4);
    fail_submit = tx;
    CHECK((draining ? ring.drain() : ring.acquire(slot)) == VK_ERROR_OUT_OF_HOST_MEMORY);
    fail_submit = VK_NULL_HANDLE;
    CHECK(ring.drain() == VK_SUCCESS && sent == 7 && queued == 4);
    CHECK(waited_ready == 7 && waited_consumed == 4);
    CHECK(ring.acquire(slot) != VK_SUCCESS);
}

// A one-upload tail has only the consumer fence. Keep that fence available
// to drain even when another acquisition has already waited for it.
static void test_partial_batch(bool fail)
{
    reset_counters(4);
    Ring ring;
    uint32_t slot;
    CHECK(ring.init(device, tx, compute, depth, Ring::Batch) == VK_SUCCESS);
    ring.setBatchThreshold(UINT64_MAX);
    CHECK(ring.acquire(slot) == VK_SUCCESS && ring.submit(cmd, cmd) == VK_SUCCESS);
    CHECK(!fences[1].pending);
    if (fail)
    {
        fail_submit = compute;
        fail_marker = true;
        CHECK(ring.drain() == VK_ERROR_OUT_OF_HOST_MEMORY && calls == 3);
        fail_submit = VK_NULL_HANDLE;
        fail_marker = false;
        CHECK(ring.drain(0) == VK_TIMEOUT && calls == 4 && fences[1].pending);
        CHECK(ring.drain() == VK_SUCCESS && calls == 4 && waited_ready == 1 && !queued);
        CHECK(ring.acquire(slot) != VK_SUCCESS);
    }
    else
    {
        CHECK(ring.drain(0) == VK_TIMEOUT && calls == 2);
        for (uint32_t i = 1; i < depth; ++i)
        {
            CHECK(ring.acquire(slot, 0) == VK_SUCCESS && slot == i);
            CHECK(ring.submit(cmd, cmd) == VK_SUCCESS);
        }
        CHECK(ring.acquire(slot, 0) == VK_TIMEOUT);
        CHECK(ring.acquire(slot) == VK_SUCCESS && slot == 0 && waited_consumed == 1);
        CHECK(ring.submit(cmd, cmd) == VK_SUCCESS);
        CHECK(ring.drain(0) == VK_TIMEOUT && queued == 5);
        CHECK(ring.drain() == VK_SUCCESS && waited_consumed == 5 && calls == 8);
    }
}

// A group keeps its schedule until a successful drain. Early consumers'
// release signals must survive a whole intervening shared-queue batch.
static void test_switch(VkQueue producer)
{
    reset_counters(4, true);
    Ring ring;
    CHECK(ring.init(device, producer, compute, depth, Ring::Batch) == VK_SUCCESS);
    const uint32_t early = producer == compute ? 2u : 1u;
    ring.setBatchThreshold(0);
    for (uint64_t i = 1; i <= 13; ++i)
    {
        uint32_t slot;
        CHECK(ring.acquire(slot) == VK_SUCCESS && slot == (i - 1) % depth);
        CHECK(ring.submit(command(i, true), command(i, false)) == VK_SUCCESS);
        if (i == 1)
            ring.setBatchThreshold(UINT64_MAX);
        if (i <= 4)
            CHECK(sent == i && queued == (i <= early ? 0u : early));
        if (i == 4)
        {
            CHECK(ring.drain() == VK_SUCCESS && calls == 6);
            CHECK(sems[1].signaled && sems[3].signaled == (early == 2));
            CHECK(!sems[5].signaled && !sems[7].signaled);
        }
        if (i == 8)
        {
            CHECK(sent == (producer == compute ? 4u : 7u) && queued == 4);
            CHECK(ring.drain() == VK_SUCCESS && waited_consumed == 8);
            ring.setBatchThreshold(0);
        }
        if (i == 8 + early)
            CHECK(sent == i && queued == 8 && !sems[1].signaled && !sems[3].signaled);
        if (i == 12)
            CHECK(sent == i && queued == 8 + early);
    }
    CHECK(ring.drain() == VK_SUCCESS && waited_consumed == 13);
}

// A shared queue retires all ranges in a group through its first slot.
static void test_shared_batch(uint32_t slots)
{
    reset_counters(slots);
    Ring ring;
    uint32_t slot;
    CHECK(ring.init(device, compute, compute, slots, Ring::Batch) == VK_SUCCESS);
    ring.setBatchThreshold(UINT64_MAX);
    CHECK(live_semaphores == int(2 * slots) && live_fences == int(slots + 1));
    for (uint64_t i = 1; i <= 3 * slots + 1; ++i)
    {
        VkResult ret = ring.acquire(slot, 0);
        if (ret == VK_TIMEOUT)
            ret = ring.acquire(slot);
        CHECK(ret == VK_SUCCESS && slot == (i - 1) % slots);
        CHECK(i <= slots || waited_consumed >= i - slots);
        CHECK(ring.submit(command(i, true), command(i, false)) == VK_SUCCESS);
        if (i == 2)
            CHECK(ring.drain(0) == VK_TIMEOUT && calls == 1 && queued == 2);
    }
    CHECK(ring.drain(0) == VK_TIMEOUT);
    CHECK(ring.drain() == VK_SUCCESS && waited_consumed == 3 * slots + 1);
    // The first call drains two jobs. The remaining groups hold up to four.
    CHECK(calls == 1 + (3 * slots - 1 + 3) / 4 && batches == 2 * calls);
    CHECK(ring.acquire(slot) == VK_SUCCESS);
    CHECK(ring.submit(command(sent + 1, true), command(sent + 1, false)) == VK_SUCCESS);
    fail_submit = compute;
    CHECK(ring.drain() == VK_ERROR_OUT_OF_HOST_MEMORY);
    fail_submit = VK_NULL_HANDLE;
    CHECK(ring.drain() == VK_SUCCESS && ring.acquire(slot) != VK_SUCCESS);
}

static void test_failed_tail()
{
    reset_counters();
    {
        Ring ring;
        uint32_t slot;
        CHECK(ring.init(device, tx, compute, 2, Ring::PairCompute) == VK_SUCCESS);
        for (int i = 0; i < 3; ++i)
            CHECK(ring.acquire(slot) == VK_SUCCESS && ring.submit(cmd, cmd) == VK_SUCCESS);
        fail_submit = compute;
        CHECK(ring.drain(0) == VK_ERROR_OUT_OF_HOST_MEMORY);
        fail_submit = VK_NULL_HANDLE;
    }
    // 3 uploads + 1 pair + failed tail + failed drain marker + retry marker in destructor.
    CHECK(calls == 7 && waited_ready == 3 && waited_consumed == 2);
}

static void test_failed_wait()
{
    reset_counters();
    Ring ring;
    uint32_t slot;
    CHECK(ring.init(device, tx, compute, 2, Ring::Batch) == VK_SUCCESS);
    for (int i = 0; i < 2; ++i)
        CHECK(ring.acquire(slot) == VK_SUCCESS && ring.submit(cmd, cmd) == VK_SUCCESS);

    // Keep the fences pending across errors without repeating any submissions.
    wait_result = VK_ERROR_OUT_OF_HOST_MEMORY;
    CHECK(ring.acquire(slot, 10) == wait_result && calls == 3);
    CHECK(ring.drain() == wait_result && calls == 4);
    wait_result = VK_SUCCESS;
    CHECK(ring.drain() == VK_SUCCESS && calls == 4);
    CHECK(waited_consumed == 2 && waited_ready == 2);
}

static void test_abandoned_drain(Ring::Mode mode)
{
    reset_counters();
    Ring ring;
    uint32_t slot;
    CHECK(ring.init(device, tx, compute, 2, mode) == VK_SUCCESS);
    for (int i = 0; i < 2; ++i)
        CHECK(ring.acquire(slot) == VK_SUCCESS && ring.submit(cmd, cmd) == VK_SUCCESS);
    CHECK(ring.drain(0) == VK_TIMEOUT);
    // Submit another job while the previous drain marker is still pending.
    CHECK(ring.acquire(slot, 0) == VK_TIMEOUT);
    CHECK(ring.acquire(slot) == VK_SUCCESS && slot == 0);
    CHECK(waited_consumed == (mode == Ring::Batch ? 2u : 0u));
    CHECK(ring.submit(cmd, cmd) == VK_SUCCESS);
    CHECK(ring.drain() == VK_SUCCESS && waited_consumed == 3 && waited_ready == 3);
}

static void test_external(Ring::Mode mode)
{
    reset_counters();
    external_mode = true;
    VkSemaphoreCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkSemaphore ready[2] = {};
    VkSemaphore released[2] = {};
    for (uint32_t i = 0; i < 2; ++i)
    {
        CHECK(vkCreateSemaphore(device, &info, nullptr, &ready[i]) == VK_SUCCESS);
        CHECK(vkCreateSemaphore(device, &info, nullptr, &released[i]) == VK_SUCCESS);
    }

    {
        Ring ring;
        const VkSemaphore dup[2] = {ready[0], ready[0]};
        const VkSemaphore cross_dup[2] = {released[0], ready[0]};
        const VkSemaphore with_null[2] = {ready[0], VK_NULL_HANDLE};
        CHECK(ring.initExternal(device, compute, 2, dup, released) != VK_SUCCESS);
        CHECK(ring.initExternal(device, compute, 2, ready, cross_dup) != VK_SUCCESS);
        CHECK(ring.initExternal(device, compute, 2, with_null, released) != VK_SUCCESS);
        CHECK(ring.initExternal(device, compute, 2, ready, ready) != VK_SUCCESS);
        CHECK(ring.initExternal(device, compute, 2, nullptr, released) != VK_SUCCESS);
        CHECK(ring.initExternal(device, compute, 2, ready, released, mode) == VK_SUCCESS);
        CHECK(ring.beginBatch(2) == VK_ERROR_INITIALIZATION_FAILED);
        CHECK(ring.init(device, tx, compute, 2) != VK_SUCCESS);
        CHECK(live_semaphores == 4 && live_fences == 1);

        uint32_t slot;
        for (unsigned i = 0; i < 5; ++i)
        {
            // No host staging to retire, even after wrapping the ring.
            CHECK(ring.acquire(slot, 0) == VK_SUCCESS && slot == i % 2);
            CHECK(ring.submit(cmd, cmd) != VK_SUCCESS);
            // Simulate the external producer waiting on released[slot] on reuse,
            // then signaling available[slot].
            if (i >= 2)
            {
                const uint32_t ci = index_of(released[slot]);
                CHECK(sems[ci].signaled);
                sems[ci].signaled = false;
            }
            const uint32_t ri = index_of(ready[slot]);
            CHECK(!sems[ri].signaled);
            sems[ri].signaled = true;
            ++sent;
            CHECK(ring.submit(nullptr, cmd) == VK_SUCCESS);
        }
        CHECK(ring.drain(0) == VK_TIMEOUT);
        CHECK(ring.drain() == VK_SUCCESS && waited_consumed == 5 && !waited_ready);
        // Only Immediate needs a separate drain marker for five jobs.
        CHECK(calls == (mode == Ring::Immediate ? 6u : 3u) && batches == 5);

        CHECK(ring.acquire(slot) == VK_SUCCESS && slot == 1);
        const uint32_t ci = index_of(released[slot]);
        CHECK(sems[ci].signaled);
        sems[ci].signaled = false;
        sems[index_of(ready[slot])].signaled = true;
        ++sent;
        fail_submit = compute;
        VkResult result = ring.submit(nullptr, cmd);
        if (mode != Ring::Immediate)
        {
            CHECK(result == VK_SUCCESS);
            result = ring.drain();
        }
        CHECK(result == VK_ERROR_OUT_OF_HOST_MEMORY);
        fail_submit = VK_NULL_HANDLE;
        CHECK(ring.drain() == VK_SUCCESS && waited_consumed == 5 && !waited_ready);
        CHECK(ring.acquire(slot) != VK_SUCCESS);
    }

    for (uint32_t i = 0; i < 2; ++i)
    {
        vkDestroySemaphore(device, released[i], nullptr);
        vkDestroySemaphore(device, ready[i], nullptr);
    }
}

static void test_immediate()
{
    reset_counters();
    Ring ring;
    uint32_t slot = 99;
    CHECK(ring.acquire(slot) != VK_SUCCESS);
    CHECK(ring.init(device, tx, compute, 0) != VK_SUCCESS);
    CHECK(ring.init(device, tx, compute, UINT32_MAX) != VK_SUCCESS);
    CHECK(ring.init(device, tx, compute, 2, Ring::Mode(255)) != VK_SUCCESS);

    CHECK(ring.init(device, tx, compute, 2) == VK_SUCCESS &&
          live_semaphores == 4 && live_fences == 3);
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

static void test_failed_marker()
{
    reset_counters();
    {
        Ring ring;
        uint32_t slot;
        CHECK(ring.init(device, tx, compute, 2) == VK_SUCCESS);
        CHECK(ring.acquire(slot) == VK_SUCCESS && ring.submit(cmd, cmd) == VK_SUCCESS);
        fail_submit = compute;
    }
    fail_submit = VK_NULL_HANDLE;
    CHECK(waited_consumed == 1 && waited_ready == 1);
}

// Fail each allocation once, then reinitialize the same ring.
static void test_failed_init(int slots)
{
    Ring ring;
    for (fail_sem_at = 2 * slots - 1; fail_sem_at >= 0; --fail_sem_at)
    {
        CHECK(ring.init(device, tx, compute, slots) == VK_ERROR_OUT_OF_HOST_MEMORY);
        CHECK(!live_fences && !live_semaphores);
    }
    for (fail_fence_at = slots; fail_fence_at >= 0; --fail_fence_at)
    {
        CHECK(ring.init(device, tx, compute, slots) == VK_ERROR_OUT_OF_HOST_MEMORY);
        CHECK(!live_fences && !live_semaphores);
    }
    CHECK(ring.init(device, tx, compute, slots) == VK_SUCCESS);
}

int main()
{
    test_failed_init(2);
    test_failed_init(6);
    test_failed_marker();
    test_immediate();
    test_pairs();
    test_failed_pair(false);
    test_failed_pair(true);
    test_failed_tail();
    test_failed_wait();
    test_abandoned_drain(Ring::Immediate);
    test_abandoned_drain(Ring::Batch);

    test_order(Ring::Immediate, 1, tx);
    test_order(Ring::PairCompute, 3, tx);
    test_order(Ring::PairCompute, 6, compute);
    test_order(Ring::Batch, 3, tx);
    test_order(Ring::Batch, 6, tx);
    test_batch();
    test_upload_fences();
    test_early_fences();
    test_bound(2, tx);
    test_bound(4, tx);
    test_bound(6, tx);
    test_bound(4, compute);
    test_short_batch();
    test_failed_upload(false);
    test_failed_upload(true);
    test_partial_batch(false);
    test_partial_batch(true);
    test_switch(compute);
    test_switch(tx);
    test_shared_batch(4);
    test_shared_batch(6);
    test_failed_batch();

    test_external(Ring::Immediate);
    test_external(Ring::PairCompute);
    test_external(Ring::Batch);
    CHECK(!live_semaphores && !live_fences);
    return 0;
}
