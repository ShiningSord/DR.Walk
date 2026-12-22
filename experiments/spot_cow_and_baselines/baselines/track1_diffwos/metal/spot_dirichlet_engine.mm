#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "spot_dirichlet_engine.h"
#include "spot_dirichlet_kernels.metal"
#include "embedded_dirichlet_msl.h"

static_assert(sizeof(SDNode) == 32 && sizeof(SDTriangle) == 48);
static_assert(sizeof(SDMeshQuery) == 36 && sizeof(SDMeshHit) == 48);
static_assert(sizeof(SDSpline) == 32 && sizeof(SDProblem) == 48 && sizeof(SDBatch) == 48);
static_assert(sizeof(SDPoint) == 16 && sizeof(SDMoments) == 28 && sizeof(SDSample) == 16 && sizeof(SDSplat) == 16);

namespace {
thread_local std::string last_error;

int fail(const char *message) {
    last_error = message;
    return 1;
}

int fail(NSError *error, const char *message) {
    return fail(error ? error.localizedDescription.UTF8String : message);
}

struct MetalContext {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
    std::mutex mutex;
    std::string error;

    MetalContext() {
        @autoreleasepool {
            device = MTLCreateSystemDefaultDevice();
            if (!device) { error = "Metal found no default GPU"; return; }
            NSError *compile_error = nil;
            auto options = [MTLCompileOptions new];
            options.fastMathEnabled = NO;
            options.languageVersion = MTLLanguageVersion3_1;
            library = [device newLibraryWithSource:[NSString stringWithUTF8String:embedded_dirichlet_msl]
                                           options:options error:&compile_error];
            if (!library) {
                error = compile_error ? compile_error.localizedDescription.UTF8String : "Runtime MSL compilation failed";
                return;
            }
            queue = [device newCommandQueue];
            if (!queue) { error = "Metal could not create a command queue"; return; }
            pipelines = [NSMutableDictionary new];
        }
    }

    id<MTLComputePipelineState> pipeline(NSString *name, int features = -1) {
        const std::lock_guard<std::mutex> lock(mutex);
        NSString *key = features < 0 ? name : [name stringByAppendingFormat:@"_%d", features];
        auto pipeline = pipelines[key];
        if (pipeline) return pipeline;
        NSError *compile_error = nil;
        id<MTLFunction> function;
        if (features >= 0) {
            const SDUInt bits = features;
            auto constants = [MTLFunctionConstantValues new];
            [constants setConstantValue:&bits type:MTLDataTypeUInt atIndex:0];
            function = [library newFunctionWithName:name constantValues:constants error:&compile_error];
        } else {
            function = [library newFunctionWithName:name];
        }
        if (function) pipeline = [device newComputePipelineStateWithFunction:function error:&compile_error];
        if (pipeline) pipelines[key] = pipeline;
        else fail(compile_error, name.UTF8String);
        return pipeline;
    }
};

MetalContext &context() {
    static MetalContext metal;
    return metal;
}

struct Buffers {
    id<MTLBuffer> inputs[8];
    id<MTLBuffer> output, records, counts, failures, gradient;
};
thread_local Buffers buffers;

id<MTLBuffer> reserve(id<MTLBuffer> __strong &buffer, size_t bytes) {
    if (!buffer || buffer.length < bytes)
        buffer = [context().device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    return buffer;
}

struct Input { const void *data; size_t bytes; };

bool bind_input(id<MTLComputeCommandEncoder> encoder, Input input, int slot, int storage) {
    if (input.bytes <= 4096) {
        [encoder setBytes:input.data length:input.bytes atIndex:slot];
    } else {
        auto buffer = reserve(buffers.inputs[storage], input.bytes);
        if (!buffer) return false;
        std::memcpy(buffer.contents, input.data, input.bytes);
        [encoder setBuffer:buffer offset:0 atIndex:slot];
    }
    return true;
}

bool bind(id<MTLComputeCommandEncoder> encoder, const Input *inputs, int count) {
    for (int index = 0; index < count; ++index)
        if (!bind_input(encoder, inputs[index], index, index)) return false;
    return true;
}

void dispatch_threads(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline, size_t threads) {
    const size_t width = pipeline.threadExecutionWidth;
    const size_t group = std::min(4 * width, pipeline.maxTotalThreadsPerThreadgroup);
    [encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
}

int finish(id<MTLCommandBuffer> command) {
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted)
        return fail(command.error, "Metal command did not complete");
    last_error.clear();
    return 0;
}

int dispatch(NSString *name, const Input *inputs, int count, size_t threads, void *output, size_t bytes) {
    @autoreleasepool {
        auto &metal = context();
        if (!metal.error.empty()) return fail(metal.error.c_str());
        const auto pipeline = metal.pipeline(name);
        if (!pipeline) return 1;
        auto buffer = reserve(buffers.output, bytes);
        auto command = [metal.queue commandBuffer];
        auto encoder = [command computeCommandEncoder];
        if (!buffer || !encoder) return fail("Metal could not allocate a compute dispatch");
        [encoder setComputePipelineState:pipeline];
        if (!bind(encoder, inputs, count)) {
            [encoder endEncoding];
            return fail("Metal could not allocate an input buffer");
        }
        [encoder setBuffer:buffer offset:0 atIndex:count];
        dispatch_threads(encoder, pipeline, threads);
        [encoder endEncoding];
        if (finish(command)) return 1;
        std::memcpy(output, buffer.contents, bytes);
        return 0;
    }
}

bool valid_spline(const SDSpline &s, SDUInt count) {
    if (s.fields < 1 || s.fields > 2 || s.nx < 4 || s.ny < 4 || s.nz < 4 ||
        s.nx > 2048 || s.ny > 2048 || s.nz > 2048 || count > INT32_MAX ||
        s.box_half[0] <= 0 || s.box_half[1] <= 0 || s.box_half[2] <= 0) return false;
    return (uint64_t(s.nx + 2) * (s.ny + 2) * (s.nz + 2) + 1) * s.fields == count;
}

bool valid_batch(const SDProblem &p, const SDBatch &b, bool cells) {
    const uint64_t count = uint64_t(b.queries) * b.walks;
    const uint64_t cell_count = 6 * uint64_t(p.resolution) * p.resolution;
    return b.queries && b.walks && count <= UINT32_MAX && b.stream <= UINT32_MAX / 8 &&
        uint64_t(b.walk_offset) + b.walks <= uint64_t(UINT32_MAX) + 1 &&
        p.box_half[0] > 0 && p.box_half[1] > 0 && p.box_half[2] > 0 &&
        p.k > 0 && p.sigma >= 0 && p.h > 0 && p.epsilon > 0 && p.flat_radius > p.epsilon &&
        p.max_steps && p.max_steps < UINT32_MAX / 256 && p.ell > 0 &&
        p.resolution && p.resolution <= 8192 && b.nodes && b.triangles &&
        (!cells || uint64_t(b.cell_offset) + b.queries <= cell_count);
}

void add_moments(double *out, const SDSample &sample) {
    const double y = sample.y, c = sample.c;
    out[0] += y; out[1] += c; out[2] += y * y; out[3] += c * c; out[4] += y * c;
    out[5] += sample.steps; out[6] += sample.failed;
}

void add_moments(double *out, const SDMoments &tile) {
    out[0] += tile.sum_y; out[1] += tile.sum_c; out[2] += tile.sum_yy;
    out[3] += tile.sum_cc; out[4] += tile.sum_yc; out[5] += tile.steps; out[6] += tile.failures;
}

int gpu_walks(const SDProblem &p, SDBatch b, const SDPoint *points, const SDNode *nodes,
              const SDTriangle *triangles, const float *grid, const SDSpline *spline,
              const float *coeff, SDUInt coeff_count, double *moments, SDUInt start_mode, int features) {
    @autoreleasepool {
        auto &metal = context();
        if (!metal.error.empty()) return fail(metal.error.c_str());
        NSString *name = (start_mode == SD_FACE_START) ? @"sd_box_primal_walks" : @"sd_surface_nd_walks";
        const auto pipeline = metal.pipeline(name, features);
        if (!pipeline) return 1;
        const SDUInt width = SDUInt(pipeline.threadExecutionWidth);
        b.tile_walks = 4 * width;
        SDUInt queries_per_group = 1;
        if (b.walks <= width / 2) {
            b.tile_walks = 1;
            while (b.tile_walks < b.walks) b.tile_walks *= 2;
            queries_per_group = width / b.tile_walks;
        }
        b.tiles = (b.walks - 1) / b.tile_walks + 1;
        const size_t bytes = size_t(b.queries) * b.tiles * sizeof(SDMoments);
        const SDPoint empty_point{};
        const SDSpline empty_spline{};
        const float empty_value = 0;
        const Input inputs[] = {
            {&p, sizeof(p)}, {&b, sizeof(b)},
            {points ? points : &empty_point, (points ? b.queries : 1) * sizeof(SDPoint)},
            {nodes, size_t(b.nodes) * sizeof(SDNode)},
            {triangles, size_t(b.triangles) * sizeof(SDTriangle)},
            {grid ? grid : &empty_value, (grid ? size_t(6) * p.resolution * p.resolution : 1) * sizeof(float)},
            {spline ? spline : &empty_spline, sizeof(SDSpline)},
            {coeff ? coeff : &empty_value, (coeff ? coeff_count : 1) * sizeof(float)},
        };
        auto buffer = reserve(buffers.output, bytes);
        auto command = [metal.queue commandBuffer];
        auto encoder = [command computeCommandEncoder];
        if (!buffer || !encoder) return fail("Metal could not allocate the walk dispatch");
        [encoder setComputePipelineState:pipeline];
        if (!bind(encoder, inputs, 8)) {
            [encoder endEncoding];
            return fail("Metal could not allocate a walk input buffer");
        }
        [encoder setBuffer:buffer offset:0 atIndex:8];
        [encoder dispatchThreadgroups:MTLSizeMake((b.queries - 1) / queries_per_group + 1, b.tiles, 1)
                threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
        [encoder endEncoding];
        if (finish(command)) return 1;
        const auto *tiles = static_cast<const SDMoments *>(buffer.contents);
        std::fill_n(moments, size_t(b.queries) * 7, 0.0);
        for (SDUInt q = 0; q < b.queries; ++q)
            for (SDUInt i = 0; i < b.tiles; ++i)
                add_moments(moments + 7 * size_t(q), tiles[size_t(q) * b.tiles + i]);
        return 0;
    }
}

int gpu_diffwos(const SDProblem &p, const SDBatch &b, const SDNode *nodes, const SDTriangle *triangles,
                const float *reference, SDUInt vertices, SDUInt *counts, double *gradient) {
    @autoreleasepool {
        auto &metal = context();
        if (!metal.error.empty()) return fail(metal.error.c_str());
        const auto outer = metal.pipeline(@"sd_diffwos_walk_splat");
        const auto reduce = metal.pipeline(@"sd_diffwos_reduce_splat");
        if (!outer || !reduce) return 1;
        const size_t total = size_t(b.queries) * b.walks;
        const size_t count_bytes = size_t(b.queries) * sizeof(SDUInt);
        const size_t grad_bytes = size_t(vertices) * 3 * sizeof(float);
        auto records = reserve(buffers.records, total * sizeof(SDSplat));
        auto hits = reserve(buffers.counts, count_bytes);
        auto failures = reserve(buffers.failures, sizeof(SDUInt));
        auto grad = reserve(buffers.gradient, grad_bytes);
        auto command = [metal.queue commandBuffer];
        auto encoder = [command computeCommandEncoder];
        if (!records || !hits || !failures || !grad || !encoder) return fail("Metal could not allocate walk-splat buffers");
        std::memset(hits.contents, 0, count_bytes);
        std::memset(failures.contents, 0, sizeof(SDUInt));
        std::memset(grad.contents, 0, grad_bytes);
        const Input inputs[] = {
            {&p, sizeof(p)}, {&b, sizeof(b)},
            {nodes, size_t(b.nodes) * sizeof(*nodes)},
            {triangles, size_t(b.triangles) * sizeof(*triangles)},
        };
        if (!bind(encoder, inputs, 4)) {
            [encoder endEncoding];
            return fail("Metal could not upload the walk-splat mesh");
        }
        [encoder setComputePipelineState:outer];
        [encoder setBuffer:records offset:0 atIndex:4];
        [encoder setBuffer:hits offset:0 atIndex:5];
        [encoder setBuffer:failures offset:0 atIndex:6];
        dispatch_threads(encoder, outer, total);
        [encoder endEncoding];

        encoder = [command computeCommandEncoder];
        if (!encoder) return fail("Metal could not allocate the splat pass");
        [encoder setComputePipelineState:reduce];
        [encoder setBytes:&p length:sizeof(p) atIndex:0];
        [encoder setBytes:&b length:sizeof(b) atIndex:1];
        if (inputs[3].bytes <= 4096) [encoder setBytes:triangles length:inputs[3].bytes atIndex:2];
        else [encoder setBuffer:buffers.inputs[3] offset:0 atIndex:2];
        if (!bind_input(encoder, {reference, size_t(b.queries) * sizeof(float)}, 3, 5)) {
            [encoder endEncoding];
            return fail("Metal could not upload the walk-splat observations");
        }
        [encoder setBuffer:records offset:0 atIndex:4];
        [encoder setBuffer:hits offset:0 atIndex:5];
        [encoder setBuffer:grad offset:0 atIndex:6];
        dispatch_threads(encoder, reduce, total);
        [encoder endEncoding];
        if (finish(command)) return 1;
        if (*static_cast<const SDUInt *>(failures.contents)) return fail("DiffWoS walk-splat exhausted steps or hit invalid geometry");
        std::memcpy(counts, hits.contents, count_bytes);
        const auto *values = static_cast<const float *>(grad.contents);
        std::copy_n(values, size_t(vertices) * 3, gradient);
        return 0;
    }
}
} // namespace

const char *sd_last_error() { return last_error.c_str(); }

int sd_device_info(char *name, SDUInt capacity) {
    @autoreleasepool {
        const auto &metal = context();
        if (!metal.error.empty()) return fail(metal.error.c_str());
        const char *device_name = metal.device.name.UTF8String;
        if (!name || !device_name || std::strlen(device_name) >= capacity) return fail("Device name buffer is too small");
        std::strcpy(name, device_name);
        last_error.clear();
        return 0;
    }
}

int sd_lbvh(const SDProblem *problem, const SDNode *nodes, SDUInt node_count, const SDTriangle *triangles, SDUInt triangle_count,
            const SDMeshQuery *queries, SDUInt count, SDMeshHit *output, int cpu) {
    if (!problem || !nodes || !node_count || !triangles || !triangle_count || !queries || !count || !output)
        return fail("Invalid mesh query buffers");
    if (cpu) {
        for (SDUInt i = 0; i < count; ++i) output[i] = query_mesh(*problem, queries[i], nodes, triangles);
        last_error.clear();
        return 0;
    }
    const Input inputs[] = {
        {problem, sizeof(*problem)},
        {nodes, size_t(node_count) * sizeof(*nodes)},
        {triangles, size_t(triangle_count) * sizeof(*triangles)},
        {queries, size_t(count) * sizeof(*queries)},
    };
    return dispatch(@"sd_lbvh_query", inputs, 4, count, output, size_t(count) * sizeof(*output));
}

int sd_contains(const SDNode *nodes, SDUInt node_count, const SDTriangle *triangles, SDUInt triangle_count,
                const SDPoint *points, SDUInt count, SDUInt *output, int cpu) {
    if (!nodes || !node_count || !triangles || !triangle_count || !points || !count || !output)
        return fail("Invalid containment buffers");
    if (cpu) {
        for (SDUInt i = 0; i < count; ++i) output[i] = mesh_contains(LOAD3(points[i].point), nodes, triangles);
        last_error.clear();
        return 0;
    }
    const Input inputs[] = {
        {nodes, size_t(node_count) * sizeof(*nodes)},
        {triangles, size_t(triangle_count) * sizeof(*triangles)},
        {points, size_t(count) * sizeof(*points)},
    };
    return dispatch(@"sd_lbvh_contains", inputs, 3, count, output, size_t(count) * sizeof(*output));
}

int sd_spline(const SDSpline *spline, const float *coeff, SDUInt coeff_count,
              const SDPoint *points, SDUInt count, float *output, int cpu) {
    if (!spline || !coeff || !valid_spline(*spline, coeff_count) || !points || !count || !output)
        return fail("Invalid spline buffers");
    const size_t stride = 5 * spline->fields;
    if (cpu) {
        for (SDUInt i = 0; i < count; ++i) eval_spline(*spline, coeff, LOAD3(points[i].point), output + stride * i);
        last_error.clear();
        return 0;
    }
    const Input inputs[] = {
        {spline, sizeof(*spline)},
        {coeff, size_t(coeff_count) * sizeof(float)},
        {points, size_t(count) * sizeof(*points)},
    };
    return dispatch(@"sd_spline3d_eval", inputs, 3, count, output, size_t(count) * stride * sizeof(float));
}

int sd_walks(const SDProblem *p, const SDBatch *b, const SDPoint *points, const SDNode *nodes,
             const SDTriangle *triangles, const float *grid, const SDSpline *spline,
             const float *coeff, SDUInt coeff_count, double *moments, SDUInt start_mode, int weighted, int cpu) {
    const bool box_cells = (start_mode == SD_FACE_START);
    if (!p || !b || !valid_batch(*p, *b, box_cells && !points) || !moments ||
        start_mode > SD_FACE_START || (!box_cells && !points) ||
        !nodes || !triangles || (spline && (!coeff || !valid_spline(*spline, coeff_count) || b->field >= spline->fields)))
        return fail("Invalid walk dispatch parameters");
    SDUInt features = 0;
    if (spline) features |= Lift;
    if (grid) features |= RobinGrid;
    if (weighted) features |= Weighted;
    if (box_cells && points) {
        features |= IndexedCells;
        const size_t cell_count = size_t(6) * p->resolution * p->resolution;
        for (SDUInt q = 0; q < b->queries; ++q)
            if (points[q].id >= cell_count) return fail("Invalid explicit cell ID");
    }
    if (!cpu) return gpu_walks(*p, *b, points, nodes, triangles, grid, spline, coeff, coeff_count, moments, start_mode, int(features));
    std::fill_n(moments, size_t(b->queries) * 7, 0.0);
    const SDSpline empty_spline{};
    for (SDUInt q = 0; q < b->queries; ++q) {
        for (SDUInt w = 0; w < b->walks; ++w) {
            const auto res = walk_sample(*p, *b, points, nodes, triangles, grid,
                                         spline ? *spline : empty_spline, coeff, q, w, features, start_mode);
            add_moments(moments + 7 * size_t(q), res);
        }
    }
    last_error.clear();
    return 0;
}

int sd_diffwos(const SDProblem *p, const SDBatch *b, const SDNode *nodes, const SDTriangle *triangles,
               const float *reference, SDUInt vertex_count, SDUInt *counts, double *gradient, int cpu) {
    if (!p || !b || !valid_batch(*p, *b, true) || !nodes || !triangles || !reference ||
        !counts || !gradient || !vertex_count || b->walks < 2 || p->inner_value != 1.0f)
        return fail("Invalid DiffWoS parameters");
    if (!cpu) return gpu_diffwos(*p, *b, nodes, triangles, reference, vertex_count, counts, gradient);
    std::fill_n(gradient, 3 * size_t(vertex_count), 0.0);
    std::vector<SDSplat> records(b->walks);
    for (SDUInt q = 0; q < b->queries; ++q) {
        SDUInt hits = 0;
        const SDUInt id = b->cell_offset + q;
        for (SDUInt w = 0; w < b->walks; ++w) {
            SDUInt value = 0, failed = 0;
            records[w] = diffwos_sample(*p, *b, nodes, triangles, id, w, value, failed);
            if (failed) return fail("DiffWoS walk-splat exhausted steps or hit invalid geometry");
            hits += value;
        }
        counts[q] = hits;
        if (!hits) continue;
        const float weight = splat_weight(*p, *b, id, hits, reference[q]);
        for (const SDSplat &record : records) {
            if (record.triangle < 0 || record.dn == 0) continue;
            const auto &triangle = triangles[record.triangle];
            const Vec update = triangle_normal(triangle) * (-record.dn * weight);
            const Vec bary(record.b0, record.b1, higher(0.0f, 1.0f - record.b0 - record.b1));
            for (int j = 0; j < 3; ++j)
                for (int axis = 0; axis < 3; ++axis)
                    gradient[3 * size_t(triangle.vertices[j]) + axis] += double(update[axis]) * bary[j];
        }
    }
    last_error.clear();
    return 0;
}
