// Submit five different tiles through two slots, then check every output.
#include <vulkan/vulkan.hpp>
#include <sukima.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using Ring = sukima::StageRing;

#ifdef SUKIMA_BINARY_ONLY
static const uint32_t api = VK_API_VERSION_1_0;
#else
static const uint32_t api = VK_API_VERSION_1_3;
#endif

struct SukimaTensor2D
{
  uint32_t offset;
  uint32_t rows;
  uint32_t cols;
  uint32_t stride;
};

static const SukimaTensor2D cases[] =
{
  {5, 17, 29, 37},
  {0, 25, 50, 50},
  {1, 3, 1, 8},
  {0, 0, 0, 0},
  {3, 26, 50, 55}
};

static const uint32_t jobs = sizeof(cases) / sizeof(cases[0]);
static const uint32_t words = 2048;
static const uint32_t bytes = words * sizeof(uint32_t);

static void check(VkResult result)
{
  if (result != VK_SUCCESS)
    {
      throw std::runtime_error("StageRing failed " + std::to_string(result));
    }
}

static void replay(vk::Device device, vk::Queue copy, vk::Queue compute,
                   const std::vector<vk::CommandBuffer>& uploads,
                   const std::vector<vk::CommandBuffer>& work,
                   uint32_t *data, Ring::Mode mode)
{
  Ring ring;
#ifdef SUKIMA_BINARY_ONLY
  check(ring.initBinary(device, copy, compute, 2, mode));
#else
  check(ring.init(device, copy, compute, 2, mode));
#endif

  // Two staging slots, two device slots and a separate output per job.
  uint32_t *out = data + 4 * words;
  memset(out, 0xff, jobs * bytes);
  for (uint32_t job = 0; job < jobs; ++job)
    {
      uint32_t slot;
      check(ring.acquire(slot));
      for (uint32_t i = 0; i < words; ++i)
        {
          data[slot * words + i] = ((job * words + i + 1) << 8) | 0x5a;
        }

      check(ring.submit(uploads[slot], work[job]));
      if (api == VK_API_VERSION_1_0 && job == 2)
        {
          // Flush an odd tail, then reuse both slots across the drain.
          check(ring.drain());
        }
    }

  check(ring.drain());
  for (uint32_t job = 0; job < jobs; ++job)
    {
      const SukimaTensor2D& t = cases[job];
      for (uint32_t i = 0; i < 4 * 3 * 117; ++i)
        {
          uint32_t row = (i / 117 / 4) * 9 + (i % 117) / 13 - 1;
          uint32_t col = (i / 117 % 4) * 13 + i % 13 - 2;
          uint32_t ref = 0;
          if (row < t.rows && col < t.cols)
            {
              ref = job * words + t.offset + row * t.stride + col + 1;
            }

          if (out[job * words + i] != ref)
            {
              throw std::runtime_error("Mismatch in job " + std::to_string(job)
                                       + " at word " + std::to_string(i));
            }
        }
    }
}

static bool run(vk::PhysicalDevice gpu, const std::vector<uint32_t>& code,
                bool split)
{
  if (gpu.getProperties().apiVersion < api)
    {
      return false;
    }

#ifndef SUKIMA_BINARY_ONLY
  auto features = gpu.getFeatures2<vk::PhysicalDeviceFeatures2,
                                   vk::PhysicalDeviceVulkan12Features,
                                   vk::PhysicalDeviceVulkan13Features>();
  if (!features.get<vk::PhysicalDeviceVulkan12Features>().timelineSemaphore ||
      !features.get<vk::PhysicalDeviceVulkan13Features>().synchronization2)
    {
      return false;
    }
#endif

  const auto families = gpu.getQueueFamilyProperties();
  uint32_t compute = UINT32_MAX;
  uint32_t copy = UINT32_MAX;
  for (uint32_t i = 0; i < families.size(); ++i)
    {
      auto flags = families[i].queueFlags;
      if (flags & vk::QueueFlagBits::eCompute)
        {
          compute = i;
        }
      else if (flags & vk::QueueFlagBits::eTransfer)
        {
          copy = i;
        }
    }

  if (compute == UINT32_MAX)
    {
      return false;
    }

  float priority = 1.f;
  vk::DeviceQueueCreateInfo queues[] =
  {
    {{}, compute, 1, &priority}, {{}, copy, 1, &priority}
  };
  vk::DeviceCreateInfo info({}, copy == UINT32_MAX ? 1 : 2, queues);
#ifndef SUKIMA_BINARY_ONLY
  vk::PhysicalDeviceVulkan12Features f12;
  vk::PhysicalDeviceVulkan13Features f13;
  f12.setTimelineSemaphore(true).setPNext(&f13);
  f13.setSynchronization2(true);
  info.pNext = &f12;
#endif
#ifdef SUKIMA_TEST_SPLIT
  vk::PhysicalDeviceShaderSplitBarrierFeaturesEXT barrier;
  const char *extension = VK_EXT_SHADER_SPLIT_BARRIER_EXTENSION_NAME;
  if (split)
    {
      using Feature = vk::PhysicalDeviceShaderSplitBarrierFeaturesEXT;
      using Props = vk::PhysicalDeviceShaderSplitBarrierPropertiesEXT;
      auto support = gpu.getFeatures2<vk::PhysicalDeviceFeatures2, Feature>();
      if (!support.get<Feature>().shaderSplitBarrier)
        {
          return false;
        }

      auto props = gpu.getProperties2<vk::PhysicalDeviceProperties2, Props>();
      auto limit = gpu.getProperties().limits.maxComputeSharedMemorySize;
      if (props.get<Props>().splitBarrierReservedSharedMemory > limit - 147 * 4)
        {
          return false;
        }

      barrier.shaderSplitBarrier = true;
      f13.pNext = &barrier;
      info.setEnabledExtensionCount(1).setPpEnabledExtensionNames(&extension);
    }
#else
  if (split)
    {
      return false;
    }
#endif

  auto device = gpu.createDeviceUnique(info);
  auto queue = device->getQueue(compute, 0);
  vk::UniqueDeviceMemory memory;
  const auto usage = vk::BufferUsageFlagBits::eStorageBuffer |
                     vk::BufferUsageFlagBits::eTransferSrc |
                     vk::BufferUsageFlagBits::eTransferDst;
  vk::BufferCreateInfo buffer_info({}, (4 + jobs) * bytes, usage);
  uint32_t indices[] = {compute, copy};
  if (copy != UINT32_MAX)
    {
      buffer_info.setSharingMode(vk::SharingMode::eConcurrent)
                 .setQueueFamilyIndexCount(2).setPQueueFamilyIndices(indices);
    }

  auto buffer = device->createBufferUnique(buffer_info);
  auto req = device->getBufferMemoryRequirements(*buffer);
  auto props = gpu.getMemoryProperties();
  const auto flags = vk::MemoryPropertyFlagBits::eHostVisible |
                     vk::MemoryPropertyFlagBits::eHostCoherent;
  for (uint32_t i = 0; i < props.memoryTypeCount; ++i)
    {
      if ((req.memoryTypeBits & (1u << i)) &&
          (props.memoryTypes[i].propertyFlags & flags) == flags)
        {
          memory = device->allocateMemoryUnique({req.size, i});
          break;
        }
    }

  if (!memory)
    {
      throw std::runtime_error("No coherent host-visible buffer memory");
    }

  device->bindBufferMemory(*buffer, *memory, 0);
  const auto storage = vk::DescriptorType::eStorageBufferDynamic;
  const auto shader = vk::ShaderStageFlagBits::eCompute;
  vk::DescriptorSetLayoutBinding bindings[] =
  {
    {0, storage, 1, shader}, {1, storage, 1, shader}
  };
  auto sets = device->createDescriptorSetLayoutUnique({{}, 2, bindings});
  vk::DescriptorPoolSize size(storage, 2);
  auto pool = device->createDescriptorPoolUnique({{}, 1, 1, &size});
  auto set = device->allocateDescriptorSets({*pool, 1, &*sets})[0];
  vk::DescriptorBufferInfo range(*buffer, 0, bytes);
  for (uint32_t i = 0; i < 2; ++i)
    {
      vk::WriteDescriptorSet write(set, i, 0, 1, storage, nullptr, &range);
      device->updateDescriptorSets(write, {});
    }

  vk::PushConstantRange push(shader, 0, sizeof(SukimaTensor2D));
  auto layout = device->createPipelineLayoutUnique({{}, 1, &*sets, 1, &push});
  auto module = device->createShaderModuleUnique({{}, code.size() * 4, code.data()});
  vk::PipelineShaderStageCreateInfo stage({}, shader, *module, "main");
  auto pipeline = device->createComputePipelineUnique({}, {{}, stage, *layout}).value;

  auto commands = device->createCommandPoolUnique({{}, compute});
  const auto primary = vk::CommandBufferLevel::ePrimary;
  auto work = device->allocateCommandBuffers({*commands, primary, jobs});
  const auto bind = vk::PipelineBindPoint::eCompute;
  vk::MemoryBarrier read(vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eHostRead);
  for (uint32_t i = 0; i < jobs; ++i)
    {
      std::array<uint32_t, 2> offsets = {{(2 + i % 2) * bytes, (4 + i) * bytes}};
      auto cmd = work[i];
      cmd.begin(vk::CommandBufferBeginInfo{});
      cmd.bindPipeline(bind, *pipeline);
      cmd.bindDescriptorSets(bind, *layout, 0, set, offsets);
      cmd.pushConstants(*layout, shader, 0, sizeof(SukimaTensor2D), &cases[i]);
      cmd.dispatch(4, 3, 1);
      cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                          vk::PipelineStageFlagBits::eHost, {}, read, {}, {});
      cmd.end();
    }

  auto data = static_cast<uint32_t *>(device->mapMemory(*memory, 0, req.size));
  for (uint32_t family : indices)
    {
      if (family == UINT32_MAX)
        {
          continue;
        }

      auto transfers = device->createCommandPoolUnique({{}, family});
      auto uploads = device->allocateCommandBuffers({*transfers, primary, 2});
      for (uint32_t i = 0; i < 2; ++i)
        {
          vk::BufferCopy region(i * bytes, (2 + i) * bytes, bytes);
          uploads[i].begin(vk::CommandBufferBeginInfo{});
          uploads[i].copyBuffer(*buffer, *buffer, region);
          uploads[i].end();
        }

      auto producer = device->getQueue(family, 0);
      replay(*device, producer, queue, uploads, work, data, Ring::Immediate);
      replay(*device, producer, queue, uploads, work, data, Ring::PairCompute);
      printf("%s  copy %u  compute %u  OK\n",
             gpu.getProperties().deviceName.data(), family, compute);
    }

  device->unmapMemory(*memory);
  return true;
}

int main(int argc, char **argv)
try
{
  if (argc != 3)
    {
      return 1;
    }

  std::ifstream file(argv[1], std::ios::binary | std::ios::ate);
  if (!file || file.tellg() <= 0 || file.tellg() % 4)
    {
      throw std::runtime_error("Invalid SPIR-V file");
    }

  std::vector<uint32_t> code(size_t(file.tellg()) / 4);
  file.seekg(0);
  if (!file.read(reinterpret_cast<char *>(code.data()), code.size() * 4))
    {
      throw std::runtime_error("Truncated SPIR-V file");
    }

  vk::ApplicationInfo app("sukima", 1, nullptr, 0, api);
  auto instance = vk::createInstanceUnique({{}, &app});
  bool tested = false;
  for (auto gpu : instance->enumeratePhysicalDevices())
    {
      if (run(gpu, code, strcmp(argv[2], "split") == 0))
        {
          tested = true;
        }
    }

  return tested ? 0 : 77;
}
catch (const std::exception& e)
{
  fprintf(stderr, "%s\n", e.what());
  return 1;
}
