#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#include "eit2d_engine.h"
#include "eit2d_embedded.h"

static_assert(sizeof(EitPhilox) == 24 && sizeof(EitPoint) == 8 && sizeof(EitEdge) == 24);
static_assert(sizeof(EitProblem) == 172 && sizeof(EitBatch) == 32 && sizeof(EitStats) == 24);

namespace {

thread_local std::string last_error;

int fail(const char *message) {
    last_error = message;
    return 1;
}

int fail(NSError *error, const char *fallback) {
    return fail(error ? error.localizedDescription.UTF8String : fallback);
}

struct Metal {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
    std::mutex mutex;
    std::mutex table_mutex;
    id<MTLBuffer> robin_table;
    std::string error;

    Metal() {
        device = MTLCreateSystemDefaultDevice();
        if (!device || ![device.name hasPrefix:@"Apple "]) {
            error = "KTC 2023 EIT Metal engine requires an Apple Metal GPU";
            return;
        }
        queue = [device newCommandQueue];
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.fastMathEnabled = NO;
        NSError *failure = nil;
        library = [device newLibraryWithSource:[NSString stringWithUTF8String:eit_msl]
                                        options:options error:&failure];
        if (failure || !library || !queue) {
            error = failure ? failure.localizedDescription.UTF8String : "Metal initialization failed";
            return;
        }
        pipelines = [NSMutableDictionary new];
    }

    id<MTLComputePipelineState> pipeline(NSString *name, int specialization = -1) {
        if (!error.empty()) {
            fail(error.c_str());
            return nil;
        }
        const std::lock_guard<std::mutex> lock(mutex);
        NSString *key = [name stringByAppendingFormat:@"_%d", specialization];
        auto state = pipelines[key];
        if (state) return state;
        NSError *failure = nil;
        id<MTLFunction> fn;
        if (specialization >= 0) {
            MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
            const EitUInt mask = EitUInt(specialization);
            [values setConstantValue:&mask type:MTLDataTypeUInt atIndex:0];
            fn = [library newFunctionWithName:name constantValues:values error:&failure];
        } else {
            fn = [library newFunctionWithName:name];
        }
        if (fn && !failure) state = [device newComputePipelineStateWithFunction:fn error:&failure];
        if (state && !failure) {
            pipelines[key] = state;
            return state;
        }
        fail(failure, name.UTF8String);
        return nil;
    }

    id<MTLBuffer> buffer(size_t bytes, const void *src = nullptr) {
        if (src && bytes)
            return [device newBufferWithBytes:src length:bytes options:MTLResourceStorageModeShared];
        return [device newBufferWithLength:std::max<size_t>(16, bytes) options:MTLResourceStorageModeShared];
    }
};

Metal &metal() {
    static Metal context;
    return context;
}

// The GPU uses the same Random123 Philox4x32-10 round.
void philox(EitPhilox p, EitUInt *out) {
    for (int i = 0; i < 10; ++i) {
        const uint64_t a = uint64_t(0xD2511F53u) * p.a;
        const uint64_t b = uint64_t(0xCD9E8D57u) * p.c;
        p = {EitUInt(b >> 32) ^ p.b ^ p.k0, EitUInt(b),
             EitUInt(a >> 32) ^ p.d ^ p.k1, EitUInt(a),
             p.k0 + 0x9E3779B9u, p.k1 + 0xBB67AE85u};
    }
    out[0] = p.a;
    out[1] = p.b;
    out[2] = p.c;
    out[3] = p.d;
}

int finish(id<MTLCommandBuffer> command) {
    if (!command) return fail("Metal command buffer allocation failed");
    [command commit];
    [command waitUntilCompleted];
    return command.status == MTLCommandBufferStatusCompleted ? 0 :
        fail(command.error, "Metal command did not complete");
}

id<MTLBuffer> robin_quantiles(Metal &m) {
    const std::lock_guard<std::mutex> lock(m.table_mutex);
    if (m.robin_table) return m.robin_table;
    constexpr size_t parameters = 513, quantiles = 129;
    auto pipeline = m.pipeline(@"eit_robin_quantiles");
    if (!pipeline) return nil;
    auto table = m.buffer(parameters * quantiles * 2 * sizeof(float));
    if (!table) {
        fail("Metal Robin table allocation failed");
        return nil;
    }
    auto command = [m.queue commandBuffer];
    auto encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:table offset:0 atIndex:0];
    [encoder dispatchThreads:MTLSizeMake(quantiles, parameters, 1)
       threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth, 1, 1)];
    [encoder endEncoding];
    if (finish(command)) return nil;
    m.robin_table = table;
    return table;
}

struct Geometry {
    std::vector<EitEdge> edges;
    std::vector<EitRange> ranges;
    std::vector<EitUInt> indices;

    Geometry(int grid, const float *sigma, const float *nodes, bool x_jump) : ranges(grid * grid) {
        const float h = 2.f / grid;
        const int row = grid * (grid - 1);
        std::vector<uint8_t> active(2 * row);
        const auto node = [grid, nodes](int x, int y, int m) {
            return nodes[32 * (y * (grid + 1) + x) + m];
        };
        const auto wall = [grid, row, &active](int axis, int i, int j) -> uint8_t & {
            return active[axis * row + (i - 1) * grid + j];
        };
        for (int axis = 0; axis < 2; ++axis) {
            const int across = axis ? grid : 1;
            const int along = axis ? 1 : grid;
            for (int i = 1; i < grid; ++i) {
                for (int j = 0; j < grid; ++j) {
                    const int plus = i * across + j * along;
                    const int minus = plus - across;
                    auto &present = wall(axis, i, j);
                    present = sigma[minus] != sigma[plus] || (x_jump && axis == 0 && 2 * i == grid);
                    for (int end = 0; nodes && !present && end < 2; ++end) {
                        const int x = axis ? j + end : i;
                        const int y = axis ? i : j + end;
                        for (int m = 0; m < 32 && !present; ++m) {
                            const double centre = node(x, y, m);
                            present = double(node(x + !axis, y + axis, m)) - centre !=
                                centre - double(node(x - !axis, y - axis, m));
                        }
                    }
                }
            }
        }
        for (int axis = 0; axis < 2; ++axis) {
            const int across = axis ? grid : 1;
            const int along = axis ? 1 : grid;
            for (int i = 1; i < grid; ++i) {
                const float line = i * h - 1.f;
                const float extent = std::sqrt(std::max(0.f, 1.f - line * line));
                for (int j = 0; j < grid; ++j) {
                    const float lo = std::max(j * h - 1.f, -extent);
                    const float hi = std::min((j + 1) * h - 1.f, extent);
                    if (lo >= hi || !wall(axis, i, j)) continue;
                    const int plus = i * across + j * along;
                    const int minus = plus - across;
                    const bool junction = j > 0 && (wall(1 - axis, j, i - 1) || wall(1 - axis, j, i));
                    if (!junction && !edges.empty()) {
                        auto &last = edges.back();
                        if (last.axis == EitUInt(axis) && last.line == line && last.hi == lo &&
                            sigma[last.minus] == sigma[minus] && sigma[last.plus] == sigma[plus]) {
                            last.hi = hi;
                            continue;
                        }
                    }
                    edges.push_back({line, lo, hi, EitUInt(axis), EitUInt(minus), EitUInt(plus)});
                }
            }
        }
        std::vector<float> distances(edges.size());
        for (int y = 0; y < grid; ++y) {
            for (int x = 0; x < grid; ++x) {
                const float xy[] = {(x + .5f) * h - 1.f, (y + .5f) * h - 1.f};
                float closest = std::numeric_limits<float>::infinity();
                for (size_t i = 0; i < edges.size(); ++i) {
                    const auto &e = edges[i];
                    const float s = xy[1 - e.axis];
                    distances[i] = std::hypot(xy[e.axis] - e.line, s - std::clamp(s, e.lo, e.hi));
                    closest = std::min(closest, distances[i]);
                }
                const size_t start = indices.size();
                // The distance to each segment is 1-Lipschitz. An edge whose
                // centre distance exceeds this bound cannot be the nearest.
                const float cutoff = closest + std::sqrt(2.f) * h + 1e-5f;
                for (size_t i = 0; i < edges.size(); ++i) {
                    if (distances[i] <= cutoff) indices.push_back(EitUInt(i));
                }
                ranges[y * grid + x] = {EitUInt(start), EitUInt(indices.size() - start)};
            }
        }
    }
};

int walks(bool gradient, const EitProblem *problem, const EitPoint *points, const float *sigma,
          const float *lookup, const float *control, const EitBatch *batch,
          const float *projection, float *means, float *raw, EitStats *stats) {
    if (!problem || !points || !sigma || !batch || !means || !stats || bool(raw) != bool(projection))
        return fail("Missing EIT walk input or output");
    EitProblem p = *problem;
    EitBatch b = *batch;
    const bool controlled = p.features & EitControl;
    if (p.grid < 2 || p.grid > 32 || !p.max_steps || p.max_steps > (1u << 24) ||
        !(p.eps_interface > 0 && p.eps_interface < 1e-3f) ||
        !(p.eps_electrode > 0 && p.eps_electrode < 1e-3f) ||
        (p.features & ~(EitControl | EitManufactured)) || (controlled && !control) ||
        (lookup && (p.lookup_size < 6 || p.lookup_size > 2049)) ||
        !b.queries || !b.walks || !b.streams || b.streams > 64 ||
        uint64_t(b.first_walk) + b.walks > (1ull << 32) ||
        uint64_t(b.first_stream) + b.streams > (1ull << 32))
        return fail("Invalid EIT walk parameters");
    p.max_mu = 0;
    for (float mu : p.mu) {
        if (!(mu > 0) || !std::isfinite(mu)) return fail("Invalid Robin coefficient");
        p.max_mu = std::max(p.max_mu, mu);
    }
    for (EitUInt i = 0; i < p.grid * p.grid; ++i) {
        if (!(sigma[i] > 0) || !std::isfinite(sigma[i])) return fail("Invalid cell conductivity");
    }
    const bool x_jump = (p.features & EitManufactured) && p.slope_minus != p.slope_plus;
    if (p.features & EitManufactured) {
        if (!std::isfinite(p.slope_minus) || !std::isfinite(p.slope_plus) ||
            !std::isfinite(p.slope_y) || !std::isfinite(p.intercept) || (x_jump && p.grid % 2))
            return fail("Manufactured data require finite coefficients and a grid-aligned jump");
    }
    if (!lookup && !(p.features & EitManufactured)) {
        for (EitUInt i = 1; i < p.grid * p.grid; ++i)
            if (sigma[i] != sigma[0]) return fail("Conductivity jumps require the background gradient lookup");
    }
    for (EitUInt i = 0; i < b.queries; ++i) {
        const auto q = points[i];
        if (!(q.x * q.x + q.y * q.y < 1)) return fail("Walk queries must be strictly inside the disk");
        if (gradient) {
            const float x = (q.x + 1) * (.5f * p.grid), y = (q.y + 1) * (.5f * p.grid);
            if (std::abs(x - std::round(x)) < 1e-6f || std::abs(y - std::round(y)) < 1e-6f)
                return fail("Gradient queries must be strictly inside a cell");
        }
    }
    Geometry geometry(int(p.grid), sigma, controlled ? control : nullptr, x_jump);
    auto &m = metal();
    const int mask = int(p.features) | (gradient ? 4 : 0) | (raw ? 8 : 0);
    auto walk = m.pipeline(@"eit_walk", mask);
    auto reduce = m.pipeline(@"eit_reduce");
    if (!walk || !reduce) return 1;
    auto robin = robin_quantiles(m);
    if (!robin) return 1;
    const EitUInt width = EitUInt(walk.threadExecutionWidth);
    const EitUInt blocks = (b.walks - 1) / width + 1;
    b.partials = blocks;
    const EitUInt row = 32 * (controlled ? 2 : 1) * (gradient ? 2 : 1);
    const size_t node_bytes = sizeof(float) * 32 * (p.grid + 1) * (p.grid + 1);
    const size_t sites = size_t(b.queries) * b.streams;
    const size_t partial_bytes = sites * blocks * row * sizeof(float);
    const size_t raw_bytes = raw ? sites * b.walks * 2 * sizeof(float) : 0;
    if (partial_bytes > m.device.maxBufferLength || raw_bytes > m.device.maxBufferLength ||
        sites * row > std::numeric_limits<EitUInt>::max())
        return fail("EIT batch exceeds Metal capacity");
    const id<MTLBuffer> buffers[] = {
        m.buffer(sizeof(p), &p), m.buffer(sizeof(b), &b),
        m.buffer(sizeof(*points) * b.queries, points),
        m.buffer(sizeof(float) * p.grid * p.grid, sigma),
        m.buffer(sizeof(EitRange) * geometry.ranges.size(), geometry.ranges.data()),
        m.buffer(sizeof(EitEdge) * geometry.edges.size(), geometry.edges.data()),
        m.buffer(sizeof(EitUInt) * geometry.indices.size(), geometry.indices.data()),
        m.buffer(lookup ? sizeof(float) * 2 * (p.grid + 1) * p.lookup_size * 32 : 0, lookup),
        m.buffer(controlled ? node_bytes : 0, controlled ? control : nullptr),
        m.buffer(projection ? sizeof(float) * b.queries * row / (controlled ? 2 : 1) : 0, projection),
        m.buffer(partial_bytes), m.buffer(raw_bytes),
        m.buffer(sites * blocks * 2 * sizeof(EitUInt)),
        m.buffer(sites * row * sizeof(float)), m.buffer(sites * 2 * sizeof(uint64_t)),
    };
    for (auto buffer : buffers)
        if (!buffer) return fail("Metal could not allocate EIT batch buffers");
    id<MTLCommandBuffer> command = [m.queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:walk];
    for (EitUInt j = 0; j < 13; ++j) [encoder setBuffer:buffers[j] offset:0 atIndex:j];
    [encoder setBuffer:robin offset:0 atIndex:13];
    [encoder dispatchThreadgroups:MTLSizeMake(blocks, b.queries, b.streams)
            threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [encoder endEncoding];

    encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:reduce];
    [encoder setBuffer:buffers[1] offset:0 atIndex:0];
    [encoder setBuffer:buffers[10] offset:0 atIndex:1];
    [encoder setBuffer:buffers[12] offset:0 atIndex:2];
    [encoder setBuffer:buffers[13] offset:0 atIndex:3];
    [encoder setBuffer:buffers[14] offset:0 atIndex:4];
    [encoder setBytes:&row length:sizeof(row) atIndex:5];
    [encoder dispatchThreads:MTLSizeMake(sites * row, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(128, reduce.maxTotalThreadsPerThreadgroup), 1, 1)];
    [encoder endEncoding];
    if (finish(command)) return 1;

    *stats = {command.GPUEndTime - command.GPUStartTime, 0, 0};
    const auto *counts = static_cast<const uint64_t *>(buffers[14].contents);
    for (size_t i = 0; i < sites; ++i) {
        stats->total_steps += counts[2 * i];
        stats->truncated_walks += counts[2 * i + 1];
    }
    std::memcpy(means, buffers[13].contents, sizeof(float) * sites * row);
    if (raw) std::memcpy(raw, buffers[11].contents, raw_bytes);
    last_error.clear();
    return 0;
}
}

const char *eit_last_error() { return last_error.c_str(); }

int eit_device(char *name, EitUInt capacity, EitUInt *tmem, EitUInt *simd_width) {
    @autoreleasepool {
        if (!name || !capacity || !tmem || !simd_width) return fail("Missing device output");
        auto &m = metal();
        auto pipeline = m.pipeline(@"eit_philox");
        if (!pipeline) return 1;
        std::strncpy(name, m.device.name.UTF8String, capacity - 1);
        name[capacity - 1] = 0;
        *tmem = EitUInt(m.device.maxThreadgroupMemoryLength);
        *simd_width = EitUInt(pipeline.threadExecutionWidth);
        last_error.clear();
        return 0;
    }
}

int eit_philox_words(const EitPhilox *input, EitUInt count, EitUInt *output, int gpu) {
    if (!count) return 0;
    if (!input || !output) return fail("Missing Philox input or output");
    if (!gpu) {
        for (EitUInt i = 0; i < count; ++i) philox(input[i], output + 4 * size_t(i));
        last_error.clear();
        return 0;
    }
    @autoreleasepool {
        auto &m = metal();
        auto pipeline = m.pipeline(@"eit_philox");
        if (!pipeline) return 1;
        auto src = m.buffer(sizeof(*input) * count, input);
        const size_t bytes = sizeof(*output) * 4 * size_t(count);
        auto dst = m.buffer(bytes);
        if (!src || !dst) return fail("Metal Philox buffer allocation failed");
        id<MTLCommandBuffer> command = [m.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:src offset:0 atIndex:0];
        [encoder setBuffer:dst offset:0 atIndex:1];
        [encoder dispatchThreads:MTLSizeMake(count, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth, 1, 1)];
        [encoder endEncoding];
        if (finish(command)) return 1;
        std::memcpy(output, dst.contents, bytes);
        last_error.clear();
        return 0;
    }
}

int eit_metal_point_walks(const EitProblem *p, const EitPoint *xy, const float *s,
                         const float *lookup, const float *control, const EitBatch *b,
                         const float *projection, float *means, float *raw, EitStats *stats) {
    @autoreleasepool {
        return walks(false, p, xy, s, lookup, control, b, projection, means, raw, stats);
    }
}

int eit_metal_grad_walks(const EitProblem *p, const EitPoint *xy, const float *s,
                        const float *lookup, const float *control, const EitBatch *b,
                        const float *projection, float *means, float *raw, EitStats *stats) {
    @autoreleasepool {
        return walks(true, p, xy, s, lookup, control, b, projection, means, raw, stats);
    }
}
