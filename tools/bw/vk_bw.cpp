// Standalone Vulkan host->device and device->host copy bandwidth probe.
// Independent of llama/ggml: measures the raw transfer path that expert
// uploads use. Usage: vk_bw.exe [device_index]
#include <vulkan/vulkan.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s failed: %d (line %d)\n", #x, (int) r_, __LINE__); std::exit(1); } } while (0)

static uint32_t find_mem(VkPhysicalDevice pd, uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags not_want = 0) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if (!(bits & (1u << i))) continue;
        VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
        if ((f & want) == want && (f & not_want) == 0) return i;
    }
    return UINT32_MAX;
}

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char ** argv) {
    int dev_idx = argc > 1 ? std::atoi(argv[1]) : 1;

    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ici.pApplicationInfo = &app;
    VkInstance inst;
    CHECK(vkCreateInstance(&ici, nullptr, &inst));

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> pds(n);
    vkEnumeratePhysicalDevices(inst, &n, pds.data());
    if (dev_idx >= (int) n) { fprintf(stderr, "only %u devices\n", n); return 1; }
    VkPhysicalDevice pd = pds[dev_idx];

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(pd, &props);
    printf("device: %s\n", props.deviceName);

    // queue family with transfer capability
    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qf(qn);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qf.data());
    uint32_t qi = 0;
    for (uint32_t i = 0; i < qn; i++) {
        if (qf[i].queueFlags & VK_QUEUE_TRANSFER_BIT) { qi = i; break; }
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = qi;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice dev;
    CHECK(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue q;
    vkGetDeviceQueue(dev, qi, 0, &q);

    VkCommandPoolCreateInfo cpci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    cpci.queueFamilyIndex = qi;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool pool;
    CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &pool));

    // Buffer must hold one full trial; the trial moves n*chunk <= max_size.
    const size_t max_size = (size_t) 256 << 20; // 256 MiB

    // device-local buffer
    VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bci.size = max_size;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer dbuf;
    CHECK(vkCreateBuffer(dev, &bci, nullptr, &dbuf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, dbuf, &mr);
    uint32_t dmt = find_mem(pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    if (dmt == UINT32_MAX) dmt = find_mem(pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = dmt;
    VkDeviceMemory dmem;
    CHECK(vkAllocateMemory(dev, &mai, nullptr, &dmem));
    CHECK(vkBindBufferMemory(dev, dbuf, dmem, 0));

    // host-visible staging buffer, same size
    VkBufferCreateInfo sbci = bci;
    sbci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer sbuf;
    CHECK(vkCreateBuffer(dev, &sbci, nullptr, &sbuf));
    VkMemoryRequirements smr;
    vkGetBufferMemoryRequirements(dev, sbuf, &smr);
    uint32_t smt = find_mem(pd, smr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkMemoryAllocateInfo smai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    smai.allocationSize = smr.size;
    smai.memoryTypeIndex = smt;
    VkDeviceMemory smem;
    CHECK(vkAllocateMemory(dev, &smai, nullptr, &smem));
    CHECK(vkBindBufferMemory(dev, sbuf, smem, 0));
    void * sptr;
    CHECK(vkMapMemory(dev, smem, 0, VK_WHOLE_SIZE, 0, &sptr));
    std::memset(sptr, 1, max_size);

    printf("device-local heap: type %u   staging: type %u (host-visible coherent)\n", dmt, smt);

    // enumerate memory types and heaps: is there a non-device-local host-visible
    // type (system RAM the GPU can DMA from directly, zero VRAM cost)?
    {
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
            VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
            uint32_t heap = mp.memoryTypes[i].heapIndex;
            VkDeviceSize hsz = mp.memoryHeaps[heap].size;
            char flags[128] = "";
            auto add = [&](const char * s) { strncat(flags, s, sizeof(flags) - strlen(flags) - 1); };
            if (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)     add(" DEVICE_LOCAL");
            if (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)     add(" HOST_VISIBLE");
            if (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)    add(" COHERENT");
            if (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)      add(" CACHED");
            if (f & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT) add(" LAZY");
            printf("  type %u heap %u (%llu MiB):%s\n", i, heap, (unsigned long long) (hsz >> 20), flags);
        }
    }
    printf("\n%-12s %-10s %-14s %-14s\n", "chunk", "mode", "GiB/s", "ms/copy");

    // memcpy rates: the expert-upload staging path memcpy's pageable RAM into the
    // mapped staging buffer (uncached BAR writes on discrete cards). Measure that
    // rate, the pageable->pageable reference, and the mapped->pageable read-back.
    {
        const size_t n = max_size;
        char * src = (char *) malloc(n);
        char * dst = (char *) malloc(n);
        if (!src || !dst) { fprintf(stderr, "malloc failed\n"); return 1; }
        std::memset(src, 2, n);
        std::memset(dst, 3, n);

        auto bench = [&](const char * name, void * d, const void * s) {
            std::memcpy(d, s, 1 << 20); // warm
            double best = 1e30;
            for (int r = 0; r < 5; r++) {
                double t0 = now_s();
                std::memcpy(d, s, n);
                double dt = now_s() - t0;
                if (dt < best) best = dt;
            }
            printf("%-12s %-10s %-14.2f %-14.3f\n", name, "memcpy", (double) n / (1024.0 * 1024.0 * 1024.0) / best, best * 1000.0);
            fflush(stdout);
        };

        printf("\nmemcpy rates (256 MiB, best of 5):\n");
        bench("page->page", dst, src);
        bench("page->BAR", sptr, src);
        bench("BAR->page", dst, sptr);

        free(src);
        free(dst);
    }

    // Sweep chunk sizes. Each measurement: N copies in one submit, timed end-to-end.
    const size_t chunks[] = { 64u << 10, 256u << 10, 1u << 20, 4u << 20, 9u << 20, 32u << 20, 128u << 20, 512u << 20 };
    for (size_t chunk : chunks) {
        if (chunk > max_size) continue; // trial must fit the buffer
        for (int dir = 0; dir < 2; dir++) {
            const char * mode = dir == 0 ? "H->D" : "D->H";
            // one trial moves at most max_size bytes (buffer size) in n copies
            int n = (int) (max_size / chunk);
            if (n < 1) n = 1;
            if (n > 4096) n = 4096;
            size_t moved = (size_t) n * chunk;
            if (moved > max_size) { fprintf(stderr, "internal: trial exceeds buffer\n"); return 1; }

            VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
            cbai.commandPool = pool;
            cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbai.commandBufferCount = 1;
            VkCommandBuffer cb;
            CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));

            VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
            VkFence fence;
            CHECK(vkCreateFence(dev, &fci, nullptr, &fence));

            // warm-up
            auto record = [&]() {
                vkResetCommandBuffer(cb, 0);
                VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vkBeginCommandBuffer(cb, &bi);
                std::vector<VkBufferCopy> regions(n);
                for (int i = 0; i < n; i++) {
                    regions[i] = { (VkDeviceSize) i * chunk, (VkDeviceSize) i * chunk, (VkDeviceSize) chunk };
                }
                if (dir == 0) vkCmdCopyBuffer(cb, sbuf, dbuf, n, regions.data());
                else          vkCmdCopyBuffer(cb, dbuf, sbuf, n, regions.data());
                vkEndCommandBuffer(cb);
            };

            record();
            VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cb;
            CHECK(vkQueueSubmit(q, 1, &si, fence));
            CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
            vkResetFences(dev, 1, &fence);

            const int reps = 3;
            double best = 1e30;
            for (int r = 0; r < reps; r++) {
                record();
                double t0 = now_s();
                CHECK(vkQueueSubmit(q, 1, &si, fence));
                CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
                double dt = now_s() - t0;
                vkResetFences(dev, 1, &fence);
                if (dt < best) best = dt;
            }
            double gib = (double) moved / (1024.0 * 1024.0 * 1024.0);
            printf("%-12zu %-10s %-14.2f %-14.3f\n", chunk, mode, gib / best, best * 1000.0 / n);
            fflush(stdout);

            vkDestroyFence(dev, fence, nullptr);
            vkFreeCommandBuffers(dev, pool, 1, &cb);
        }
    }

    vkUnmapMemory(dev, smem);
    vkDestroyBuffer(dev, sbuf, nullptr);
    vkFreeMemory(dev, smem, nullptr);
    vkDestroyBuffer(dev, dbuf, nullptr);
    vkFreeMemory(dev, dmem, nullptr);
    vkDestroyCommandPool(dev, pool, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    return 0;
}
