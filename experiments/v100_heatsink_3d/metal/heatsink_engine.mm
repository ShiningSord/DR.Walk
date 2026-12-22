#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <string>

#include "heatsink_engine.h"
#include "heatsink_kernels.metal"
#include "embedded_msl.h"

static_assert(sizeof(HSNode) == 32);
static_assert(sizeof(HSTriangle) == 64);
static_assert(sizeof(HSPoint) == 16);
static_assert(sizeof(HSStencil) == 72);
static_assert(sizeof(HSRayQuery) == 32);
static_assert(sizeof(HSMacro) == 32);
static_assert(sizeof(HSSpline) == 48);
static_assert(sizeof(HSProblem) == 64);
static_assert(sizeof(HSBatch) == 48);
static_assert(sizeof(HSMoments) == 24);
static_assert(sizeof(HSCVMoments) == 32);
static_assert(sizeof(HSPhiloxInput) == 24);

namespace {
static constexpr HSUInt CHUNK_WALKS = 524288u;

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
            if (!device) {
                error = "Metal found no default GPU";
                return;
            }
            NSError *compile_error = nil;
            MTLCompileOptions *options = [MTLCompileOptions new];
            options.fastMathEnabled = NO;
            options.languageVersion = MTLLanguageVersion3_1;
            library = [device newLibraryWithSource:[NSString stringWithUTF8String:embedded_msl]
                                           options:options
                                             error:&compile_error];
            if (!library) {
                error = compile_error ? compile_error.localizedDescription.UTF8String
                                      : "Runtime MSL compilation failed";
                return;
            }
            queue = [device newCommandQueue];
            if (!queue) {
                error = "Metal could not create a command queue";
                return;
            }
            pipelines = [NSMutableDictionary new];
        }
    }

    id<MTLComputePipelineState> pipeline(NSString *name, int features = -1) {
        const std::lock_guard<std::mutex> lock(mutex);
        NSString *key = features < 0 ? name : [name stringByAppendingFormat:@"_%d", features];
        id<MTLComputePipelineState> state = pipelines[key];
        if (state) return state;
        NSError *compile_error = nil;
        id<MTLFunction> function = nil;
        if (features >= 0) {
            const HSUInt bits = HSUInt(features);
            MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
            [constants setConstantValue:&bits type:MTLDataTypeUInt atIndex:0];
            function = [library newFunctionWithName:name constantValues:constants error:&compile_error];
        } else {
            function = [library newFunctionWithName:name];
        }
        if (function) {
            state = [device newComputePipelineStateWithFunction:function error:&compile_error];
        }
        if (state) {
            pipelines[key] = state;
        } else {
            fail(compile_error, name.UTF8String);
        }
        return state;
    }
};

MetalContext &context() {
    static MetalContext metal;
    return metal;
}

struct Buffers {
    id<MTLBuffer> inputs[12];
    id<MTLBuffer> output;
};

thread_local Buffers buffers;

id<MTLBuffer> reserve(id<MTLBuffer> __strong &buffer, size_t bytes) {
    const size_t alloc = std::max<size_t>(bytes, 16u);
    if (!buffer || buffer.length < alloc) {
        buffer = [context().device newBufferWithLength:alloc options:MTLResourceStorageModeShared];
    }
    return buffer;
}

struct Input {
    const void *data;
    size_t bytes;
};

bool bind_input(id<MTLComputeCommandEncoder> encoder, Input input, int slot, int storage) {
    if (input.bytes <= 4096) {
        [encoder setBytes:input.data length:input.bytes atIndex:slot];
    } else {
        id<MTLBuffer> buffer = reserve(buffers.inputs[storage], input.bytes);
        if (!buffer) return false;
        std::memcpy(buffer.contents, input.data, input.bytes);
        [encoder setBuffer:buffer offset:0 atIndex:slot];
    }
    return true;
}

void dispatch_threads(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline,
                      size_t threads) {
    const size_t width = pipeline.threadExecutionWidth;
    const size_t group = std::min(4 * width, pipeline.maxTotalThreadsPerThreadgroup);
    [encoder dispatchThreads:MTLSizeMake(threads, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
}

int finish(id<MTLCommandBuffer> command) {
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
        return fail(command.error, "Metal command did not complete");
    }
    last_error.clear();
    return 0;
}

int dispatch_simple(NSString *name, const Input *inputs, int count, size_t threads,
                    void *output, size_t bytes) {
    @autoreleasepool {
        auto &metal = context();
        if (!metal.error.empty()) return fail(metal.error.c_str());
        const auto pipeline = metal.pipeline(name);
        if (!pipeline) return 1;
        id<MTLBuffer> buffer = reserve(buffers.output, bytes);
        id<MTLCommandBuffer> command = [metal.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!buffer || !encoder) return fail("Metal could not allocate a compute dispatch");
        [encoder setComputePipelineState:pipeline];
        for (int i = 0; i < count; ++i) {
            if (!bind_input(encoder, inputs[i], i, i)) {
                [encoder endEncoding];
                return fail("Metal could not allocate an input buffer");
            }
        }
        [encoder setBuffer:buffer offset:0 atIndex:count];
        dispatch_threads(encoder, pipeline, threads);
        [encoder endEncoding];
        if (finish(command)) return 1;
        std::memcpy(output, buffer.contents, bytes);
        return 0;
    }
}

bool valid_problem_and_batch(const HSProblem &p, const HSBatch &b, const void *queries_ptr,
                             const HSNode *nodes, const HSTriangle *triangles,
                             const HSMacro *macros, const float *bot_grid) {
    if (!b.queries || !b.walks || !p.max_steps || !queries_ptr) return false;
    if (!b.nodes || !b.triangles || !nodes || !triangles) return false;
    if (uint64_t(b.walk_offset) + b.walks > uint64_t(UINT32_MAX) + 1u) return false;
    if (b.stream > UINT32_MAX / 8u) return false;
    if (!(p.lx > 0.0f && p.ly > 0.0f && p.z_hi > 0.0f && p.mu_top >= 0.0f)) return false;
    if (!(p.eps_box > 0.0f && p.flat_radius_bot > p.eps_box && p.flat_radius_top > 0.0f)) return false;
    if (!(p.rr_threshold >= 0.0f && p.rr_threshold <= 1.0f)) return false;
    if (p.n_macros > 0u && !macros) return false;
    if (bot_grid && (!p.bot_res_x || !p.bot_res_y)) return false;
    return true;
}

bool valid_spline(const HSSpline &s, const float *coeff, HSUInt coeff_count) {
    if (!coeff || !coeff_count) return false;
    if (s.nx < 4u || s.ny < 4u || s.nz < 4u) return false;
    if (s.nx > 1024u || s.ny > 1024u || s.nz > 1024u) return false;
    if (!(s.x_hi > s.x_lo && s.y_hi > s.y_lo && s.z_hi > s.z_lo)) return false;
    const uint64_t need = uint64_t(s.nx + 2u) * uint64_t(s.ny + 2u) * uint64_t(s.nz + 2u);
    return need <= coeff_count;
}

void add_walk_result(double *out, const WalkResult &r) {
    const double y = double(r.y);
    out[0] += y;
    out[1] += y * y;
    out[2] += double(r.steps);
    out[3] += double(r.truncated);
    out[4] += double(r.bad_weight);
}

void add_tile_moments(double *out, const HSMoments &m) {
    out[0] += double(m.sum_y);
    out[1] += double(m.sum_yy);
    out[2] += double(m.total_steps);
    out[3] += double(m.truncations);
    out[4] += double(m.bad_weights);
}

void add_cv_walk_result(double *out, const WalkResult &r) {
    const double y = double(r.y);
    const double c = double(r.c);
    const double d = y - c;
    out[0] += y;
    out[1] += c;
    out[2] += y * y;
    out[3] += c * c;
    out[4] += d * d;
    out[5] += double(r.steps);
    out[6] += double(r.truncated);
    out[7] += double(r.bad_weight);
}

void add_cv_tile_moments(double *out, const HSCVMoments &m) {
    out[0] += double(m.sum_y);
    out[1] += double(m.sum_c);
    out[2] += double(m.sum_yy);
    out[3] += double(m.sum_cc);
    out[4] += double(m.sum_dd);
    out[5] += double(m.total_steps);
    out[6] += double(m.truncations);
    out[7] += double(m.bad_weights);
}

void finalize_cv_moments(double *moments, HSUInt queries) {
    for (HSUInt q = 0; q < queries; ++q) {
        double *dst = moments + 8u * size_t(q);
        dst[4] = 0.5 * (dst[2] + dst[3] - dst[4]); // exact sum_yc recovered from sum_dd in FP64
    }
}

template <typename QueryT>
int gpu_walks_impl(NSString *kernel_name, const HSProblem &p, const HSBatch &b,
                   const QueryT *queries_data, const HSNode *nodes,
                   const HSTriangle *triangles, const HSMacro *macros,
                   const float *bot_grid, HSUInt walks_per_sample, double *moments) {
    @autoreleasepool {
        auto &metal = context();
        if (!metal.error.empty()) return fail(metal.error.c_str());

        int features = 0;
        if (p.n_macros > 0u && macros != nullptr) features |= int(HS_FEAT_MACROS);
        if (bot_grid != nullptr && p.bot_res_x > 0u && p.bot_res_y > 0u) features |= int(HS_FEAT_BOT_GRID);

        const auto pipeline = metal.pipeline(kernel_name, features);
        if (!pipeline) return 1;

        const HSUInt width = HSUInt(pipeline.threadExecutionWidth);
        const HSMacro empty_macro{};
        const float empty_grid = 0.0f;

        const size_t node_bytes = size_t(b.nodes) * sizeof(HSNode);
        const size_t tri_bytes = size_t(b.triangles) * sizeof(HSTriangle);
        const size_t macro_bytes = size_t(p.n_macros ? p.n_macros : 1u) * sizeof(HSMacro);
        const size_t grid_count = bot_grid ? (size_t(p.bot_res_x) * size_t(p.bot_res_y)) : 1u;
        const size_t grid_bytes = grid_count * sizeof(float);

        id<MTLBuffer> node_buf = reserve(buffers.inputs[3], node_bytes);
        id<MTLBuffer> tri_buf = reserve(buffers.inputs[4], tri_bytes);
        id<MTLBuffer> macro_buf = reserve(buffers.inputs[5], macro_bytes);
        id<MTLBuffer> grid_buf = reserve(buffers.inputs[6], grid_bytes);
        if (!node_buf || !tri_buf || !macro_buf || !grid_buf) {
            return fail("Metal could not allocate shared input buffers");
        }
        std::memcpy(node_buf.contents, nodes, node_bytes);
        std::memcpy(tri_buf.contents, triangles, tri_bytes);
        std::memcpy(macro_buf.contents, (p.n_macros && macros) ? macros : &empty_macro, macro_bytes);
        std::memcpy(grid_buf.contents, bot_grid ? bot_grid : &empty_grid, grid_bytes);

        std::fill_n(moments, size_t(b.queries) * 5u, 0.0);

        const HSUInt sample_chunk = std::max<HSUInt>(1u, CHUNK_WALKS / std::max<HSUInt>(1u, walks_per_sample));
        const HSUInt q_chunk = (b.walks >= sample_chunk) ? 1u : std::min<HSUInt>(b.queries, sample_chunk / b.walks);
        const HSUInt w_chunk = (b.walks >= sample_chunk) ? sample_chunk : b.walks;

        for (HSUInt q0 = 0; q0 < b.queries; q0 += q_chunk) {
            const HSUInt qn = std::min<HSUInt>(q_chunk, b.queries - q0);
            const size_t q_bytes = size_t(qn) * sizeof(QueryT);
            id<MTLBuffer> q_buf = nullptr;
            if (q_bytes > 4096) {
                q_buf = reserve(buffers.inputs[2], q_bytes);
                if (!q_buf) return fail("Metal could not allocate query buffer");
                std::memcpy(q_buf.contents, queries_data + q0, q_bytes);
            }

            for (HSUInt w0 = 0; w0 < b.walks; w0 += w_chunk) {
                const HSUInt wn = std::min<HSUInt>(w_chunk, b.walks - w0);
                HSBatch sub = b;
                sub.queries = qn;
                sub.walks = wn;
                sub.walk_offset = b.walk_offset + w0;
                sub.tile_walks = 4u * width;
                HSUInt queries_per_group = 1u;
                if (sub.walks <= width / 2u) {
                    sub.tile_walks = 1u;
                    while (sub.tile_walks < sub.walks) sub.tile_walks *= 2u;
                    queries_per_group = width / sub.tile_walks;
                }
                sub.tiles = (sub.walks - 1u) / sub.tile_walks + 1u;

                const size_t out_bytes = size_t(sub.queries) * size_t(sub.tiles) * sizeof(HSMoments);
                id<MTLBuffer> out_buf = reserve(buffers.output, out_bytes);
                id<MTLCommandBuffer> command = [metal.queue commandBuffer];
                id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
                if (!out_buf || !command || !encoder) {
                    return fail("Metal could not allocate walk compute dispatch");
                }

                [encoder setComputePipelineState:pipeline];
                [encoder setBytes:&p length:sizeof(p) atIndex:0];
                [encoder setBytes:&sub length:sizeof(sub) atIndex:1];
                if (q_buf) {
                    [encoder setBuffer:q_buf offset:0 atIndex:2];
                } else {
                    [encoder setBytes:(queries_data + q0) length:q_bytes atIndex:2];
                }
                [encoder setBuffer:node_buf offset:0 atIndex:3];
                [encoder setBuffer:tri_buf offset:0 atIndex:4];
                [encoder setBuffer:macro_buf offset:0 atIndex:5];
                [encoder setBuffer:grid_buf offset:0 atIndex:6];
                [encoder setBuffer:out_buf offset:0 atIndex:7];

                const HSUInt groups_x = (sub.queries - 1u) / queries_per_group + 1u;
                [encoder dispatchThreadgroups:MTLSizeMake(groups_x, sub.tiles, 1)
                        threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
                [encoder endEncoding];
                if (finish(command)) return 1;

                const auto *tiles = static_cast<const HSMoments *>(out_buf.contents);
                for (HSUInt qi = 0; qi < sub.queries; ++qi) {
                    double *dst = moments + 5u * size_t(q0 + qi);
                    for (HSUInt ti = 0; ti < sub.tiles; ++ti) {
                        add_tile_moments(dst, tiles[size_t(qi) * sub.tiles + ti]);
                    }
                }
            }
        }
        return 0;
    }
}

template <typename QueryT>
int gpu_cv_walks_impl(NSString *kernel_name, const HSProblem &p, const HSBatch &b,
                      const QueryT *queries_data, const HSNode *nodes,
                      const HSTriangle *triangles, const HSMacro *macros,
                      const float *bot_grid, const HSSpline *spline, const float *sp_coeff,
                      HSUInt coeff_count, HSUInt walks_per_sample, double *moments_8d) {
    @autoreleasepool {
        auto &metal = context();
        if (!metal.error.empty()) return fail(metal.error.c_str());

        int features = 0;
        if (p.n_macros > 0u && macros != nullptr) features |= int(HS_FEAT_MACROS);
        if (bot_grid != nullptr && p.bot_res_x > 0u && p.bot_res_y > 0u) features |= int(HS_FEAT_BOT_GRID);
        if (spline != nullptr && sp_coeff != nullptr) features |= int(HS_FEAT_SPLINE);

        const auto pipeline = metal.pipeline(kernel_name, features);
        if (!pipeline) return 1;

        const HSUInt width = HSUInt(pipeline.threadExecutionWidth);
        const HSMacro empty_macro{};
        const float empty_float = 0.0f;
        const HSSpline empty_spline{};

        const size_t node_bytes = size_t(b.nodes) * sizeof(HSNode);
        const size_t tri_bytes = size_t(b.triangles) * sizeof(HSTriangle);
        const size_t macro_bytes = size_t(p.n_macros ? p.n_macros : 1u) * sizeof(HSMacro);
        const size_t grid_count = bot_grid ? (size_t(p.bot_res_x) * size_t(p.bot_res_y)) : 1u;
        const size_t grid_bytes = grid_count * sizeof(float);
        const size_t coeff_bytes = size_t(sp_coeff ? coeff_count : 1u) * sizeof(float);

        id<MTLBuffer> node_buf = reserve(buffers.inputs[3], node_bytes);
        id<MTLBuffer> tri_buf = reserve(buffers.inputs[4], tri_bytes);
        id<MTLBuffer> macro_buf = reserve(buffers.inputs[5], macro_bytes);
        id<MTLBuffer> grid_buf = reserve(buffers.inputs[6], grid_bytes);
        id<MTLBuffer> coeff_buf = reserve(buffers.inputs[8], coeff_bytes);
        if (!node_buf || !tri_buf || !macro_buf || !grid_buf || !coeff_buf) {
            return fail("Metal could not allocate shared CV input buffers");
        }
        std::memcpy(node_buf.contents, nodes, node_bytes);
        std::memcpy(tri_buf.contents, triangles, tri_bytes);
        std::memcpy(macro_buf.contents, (p.n_macros && macros) ? macros : &empty_macro, macro_bytes);
        std::memcpy(grid_buf.contents, bot_grid ? bot_grid : &empty_float, grid_bytes);
        std::memcpy(coeff_buf.contents, sp_coeff ? sp_coeff : &empty_float, coeff_bytes);

        std::fill_n(moments_8d, size_t(b.queries) * 8u, 0.0);

        const HSUInt sample_chunk = std::max<HSUInt>(1u, CHUNK_WALKS / std::max<HSUInt>(1u, walks_per_sample));
        const HSUInt q_chunk = (b.walks >= sample_chunk) ? 1u : std::min<HSUInt>(b.queries, sample_chunk / b.walks);
        const HSUInt w_chunk = (b.walks >= sample_chunk) ? sample_chunk : b.walks;
        const HSSpline sp_val = spline ? *spline : empty_spline;

        for (HSUInt q0 = 0; q0 < b.queries; q0 += q_chunk) {
            const HSUInt qn = std::min<HSUInt>(q_chunk, b.queries - q0);
            const size_t q_bytes = size_t(qn) * sizeof(QueryT);
            id<MTLBuffer> q_buf = nullptr;
            if (q_bytes > 4096) {
                q_buf = reserve(buffers.inputs[2], q_bytes);
                if (!q_buf) return fail("Metal could not allocate query buffer");
                std::memcpy(q_buf.contents, queries_data + q0, q_bytes);
            }

            for (HSUInt w0 = 0; w0 < b.walks; w0 += w_chunk) {
                const HSUInt wn = std::min<HSUInt>(w_chunk, b.walks - w0);
                HSBatch sub = b;
                sub.queries = qn;
                sub.walks = wn;
                sub.walk_offset = b.walk_offset + w0;
                sub.tile_walks = 4u * width;
                HSUInt queries_per_group = 1u;
                if (sub.walks <= width / 2u) {
                    sub.tile_walks = 1u;
                    while (sub.tile_walks < sub.walks) sub.tile_walks *= 2u;
                    queries_per_group = width / sub.tile_walks;
                }
                sub.tiles = (sub.walks - 1u) / sub.tile_walks + 1u;

                const size_t out_bytes = size_t(sub.queries) * size_t(sub.tiles) * sizeof(HSCVMoments);
                id<MTLBuffer> out_buf = reserve(buffers.output, out_bytes);
                id<MTLCommandBuffer> command = [metal.queue commandBuffer];
                id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
                if (!out_buf || !command || !encoder) {
                    return fail("Metal could not allocate CV walk compute dispatch");
                }

                [encoder setComputePipelineState:pipeline];
                [encoder setBytes:&p length:sizeof(p) atIndex:0];
                [encoder setBytes:&sub length:sizeof(sub) atIndex:1];
                if (q_buf) {
                    [encoder setBuffer:q_buf offset:0 atIndex:2];
                } else {
                    [encoder setBytes:(queries_data + q0) length:q_bytes atIndex:2];
                }
                [encoder setBuffer:node_buf offset:0 atIndex:3];
                [encoder setBuffer:tri_buf offset:0 atIndex:4];
                [encoder setBuffer:macro_buf offset:0 atIndex:5];
                [encoder setBuffer:grid_buf offset:0 atIndex:6];
                [encoder setBytes:&sp_val length:sizeof(sp_val) atIndex:7];
                [encoder setBuffer:coeff_buf offset:0 atIndex:8];
                [encoder setBuffer:out_buf offset:0 atIndex:9];

                const HSUInt groups_x = (sub.queries - 1u) / queries_per_group + 1u;
                [encoder dispatchThreadgroups:MTLSizeMake(groups_x, sub.tiles, 1)
                        threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
                [encoder endEncoding];
                if (finish(command)) return 1;

                const auto *tiles = static_cast<const HSCVMoments *>(out_buf.contents);
                for (HSUInt qi = 0; qi < sub.queries; ++qi) {
                    double *dst = moments_8d + 8u * size_t(q0 + qi);
                    for (HSUInt ti = 0; ti < sub.tiles; ++ti) {
                        add_cv_tile_moments(dst, tiles[size_t(qi) * sub.tiles + ti]);
                    }
                }
            }
        }
        finalize_cv_moments(moments_8d, b.queries);
        return 0;
    }
}
} // namespace

const char *hs_last_error() {
    return last_error.c_str();
}

int hs_device_info(char *name, HSUInt capacity) {
    @autoreleasepool {
        const auto &metal = context();
        if (!metal.error.empty()) return fail(metal.error.c_str());
        const char *device_name = metal.device.name.UTF8String;
        if (!name || !device_name || std::strlen(device_name) >= capacity) {
            return fail("Device name buffer is too small");
        }
        std::strcpy(name, device_name);
        last_error.clear();
        return 0;
    }
}

int hs_philox(const HSPhiloxInput *queries, HSUInt count, HSUInt *output, int cpu) {
    if (!queries || !count || !output) return fail("Invalid Philox buffers");
    if (cpu) {
        for (HSUInt i = 0; i < count; ++i) eval_philox(queries[i], output + 4u * size_t(i));
        last_error.clear();
        return 0;
    }
    const Input inputs[] = {{queries, size_t(count) * sizeof(*queries)}};
    return dispatch_simple(@"hs_philox_test", inputs, 1, count, output, size_t(count) * 4u * sizeof(*output));
}

int hs_ray_dist(const HSNode *nodes, HSUInt node_count, const HSTriangle *triangles,
                HSUInt triangle_count, const HSRayQuery *queries, HSUInt count,
                float *output, int cpu) {
    if (!nodes || !node_count || !triangles || !triangle_count || !queries || !count || !output) {
        return fail("Invalid mesh ray distance query buffers");
    }
    if (cpu) {
        int stack[64];
        for (HSUInt i = 0; i < count; ++i) {
            const HSRayQuery &rq = queries[i];
            output[i] = mesh_ray_any(LOAD3(rq.origin), LOAD3(rq.direction), rq.limit, rq.ignore_tri,
                                     nodes, triangles, stack);
        }
        last_error.clear();
        return 0;
    }
    const Input inputs[] = {
        {nodes, size_t(node_count) * sizeof(*nodes)},
        {triangles, size_t(triangle_count) * sizeof(*triangles)},
        {queries, size_t(count) * sizeof(*queries)},
    };
    return dispatch_simple(@"hs_lbvh_ray_dist", inputs, 3, count, output, size_t(count) * sizeof(*output));
}

int hs_spline_eval(const HSSpline *spline, const float *coeff, HSUInt coeff_count,
                   const float *points, HSUInt count, float *out_5f, int cpu) {
    if (!spline || !valid_spline(*spline, coeff, coeff_count) || !points || !count || !out_5f) {
        return fail("Invalid hs_spline_eval buffers");
    }
    if (cpu) {
        for (HSUInt i = 0; i < count; ++i) {
            const Vec pt(points[3u * i], points[3u * i + 1u], points[3u * i + 2u]);
            const SplineAll r = spline_eval_all(*spline, coeff, pt);
            float *dst = out_5f + 5u * size_t(i);
            dst[0] = r.val;
            dst[1] = r.grad.x;
            dst[2] = r.grad.y;
            dst[3] = r.grad.z;
            dst[4] = r.lap;
        }
        last_error.clear();
        return 0;
    }
    const Input inputs[] = {
        {spline, sizeof(*spline)},
        {coeff, size_t(coeff_count) * sizeof(float)},
        {points, size_t(count) * 3u * sizeof(float)},
    };
    return dispatch_simple(@"hs_spline_eval_kernel", inputs, 3, count, out_5f, size_t(count) * 5u * sizeof(float));
}

int hs_walks(const HSProblem *problem, const HSBatch *batch, const HSPoint *points,
             const HSNode *nodes, const HSTriangle *triangles,
             const HSMacro *macros, const float *bot_grid,
             double *moments, int cpu) {
    if (!problem || !batch || !moments ||
        !valid_problem_and_batch(*problem, *batch, points, nodes, triangles, macros, bot_grid)) {
        return fail("Invalid hs_walks dispatch parameters");
    }
    if (!cpu) {
        return gpu_walks_impl(@"hs_walks_moments", *problem, *batch, points, nodes, triangles,
                              macros, bot_grid, 1u, moments);
    }
    std::fill_n(moments, size_t(batch->queries) * 5u, 0.0);
    for (HSUInt q = 0; q < batch->queries; ++q) {
        double *dst = moments + 5u * size_t(q);
        for (HSUInt w = 0; w < batch->walks; ++w) {
            const WalkResult res = run_walk_sample(*problem, *batch, points, nodes, triangles,
                                                   macros, bot_grid, nullptr, nullptr, q, w);
            add_walk_result(dst, res);
        }
    }
    last_error.clear();
    return 0;
}

int hs_stencil_walks(const HSProblem *problem, const HSBatch *batch, const HSStencil *stencils,
                     const HSNode *nodes, const HSTriangle *triangles,
                     const HSMacro *macros, const float *bot_grid,
                     double *moments, int cpu) {
    if (!problem || !batch || !moments ||
        !valid_problem_and_batch(*problem, *batch, stencils, nodes, triangles, macros, bot_grid)) {
        return fail("Invalid hs_stencil_walks dispatch parameters");
    }
    HSUInt max_k = 1u;
    for (HSUInt q = 0; q < batch->queries; ++q) {
        if (stencils[q].count < 1u || stencils[q].count > HS_MAX_STENCIL) {
            return fail("Stencil point count must be in [1, 4]");
        }
        max_k = std::max(max_k, stencils[q].count);
    }
    if (!cpu) {
        return gpu_walks_impl(@"hs_stencil_walks_moments", *problem, *batch, stencils, nodes, triangles,
                              macros, bot_grid, max_k, moments);
    }
    std::fill_n(moments, size_t(batch->queries) * 5u, 0.0);
    for (HSUInt q = 0; q < batch->queries; ++q) {
        double *dst = moments + 5u * size_t(q);
        for (HSUInt w = 0; w < batch->walks; ++w) {
            const WalkResult res = run_stencil_sample(*problem, *batch, stencils, nodes, triangles,
                                                      macros, bot_grid, nullptr, nullptr, q, w);
            add_walk_result(dst, res);
        }
    }
    last_error.clear();
    return 0;
}

int hs_cv_walks(const HSProblem *problem, const HSBatch *batch, const HSPoint *points,
                const HSNode *nodes, const HSTriangle *triangles,
                const HSMacro *macros, const float *bot_grid,
                const HSSpline *spline, const float *coeff, HSUInt coeff_count,
                double *moments_8d, int cpu) {
    if (!problem || !batch || !moments_8d ||
        !valid_problem_and_batch(*problem, *batch, points, nodes, triangles, macros, bot_grid)) {
        return fail("Invalid hs_cv_walks dispatch parameters");
    }
    if (spline || coeff || coeff_count) {
        if (!spline || !valid_spline(*spline, coeff, coeff_count)) {
            return fail("Invalid HSSpline descriptor or coefficient buffer");
        }
    }
    if (!cpu) {
        return gpu_cv_walks_impl(@"hs_cv_walks_moments", *problem, *batch, points, nodes, triangles,
                                 macros, bot_grid, spline, coeff, coeff_count, 1u, moments_8d);
    }
    std::fill_n(moments_8d, size_t(batch->queries) * 8u, 0.0);
    for (HSUInt q = 0; q < batch->queries; ++q) {
        double *dst = moments_8d + 8u * size_t(q);
        for (HSUInt w = 0; w < batch->walks; ++w) {
            const WalkResult res = run_walk_sample(*problem, *batch, points, nodes, triangles,
                                                   macros, bot_grid, spline, coeff, q, w);
            add_cv_walk_result(dst, res);
        }
    }
    finalize_cv_moments(moments_8d, batch->queries);
    last_error.clear();
    return 0;
}

int hs_cv_stencil_walks(const HSProblem *problem, const HSBatch *batch, const HSStencil *stencils,
                        const HSNode *nodes, const HSTriangle *triangles,
                        const HSMacro *macros, const float *bot_grid,
                        const HSSpline *spline, const float *coeff, HSUInt coeff_count,
                        double *moments_8d, int cpu) {
    if (!problem || !batch || !moments_8d ||
        !valid_problem_and_batch(*problem, *batch, stencils, nodes, triangles, macros, bot_grid)) {
        return fail("Invalid hs_cv_stencil_walks dispatch parameters");
    }
    if (spline || coeff || coeff_count) {
        if (!spline || !valid_spline(*spline, coeff, coeff_count)) {
            return fail("Invalid HSSpline descriptor or coefficient buffer");
        }
    }
    HSUInt max_k = 1u;
    for (HSUInt q = 0; q < batch->queries; ++q) {
        if (stencils[q].count < 1u || stencils[q].count > HS_MAX_STENCIL) {
            return fail("Stencil point count must be in [1, 4]");
        }
        max_k = std::max(max_k, stencils[q].count);
    }
    if (!cpu) {
        return gpu_cv_walks_impl(@"hs_cv_stencil_walks_moments", *problem, *batch, stencils, nodes, triangles,
                                 macros, bot_grid, spline, coeff, coeff_count, max_k, moments_8d);
    }
    std::fill_n(moments_8d, size_t(batch->queries) * 8u, 0.0);
    for (HSUInt q = 0; q < batch->queries; ++q) {
        double *dst = moments_8d + 8u * size_t(q);
        for (HSUInt w = 0; w < batch->walks; ++w) {
            const WalkResult res = run_stencil_sample(*problem, *batch, stencils, nodes, triangles,
                                                      macros, bot_grid, spline, coeff, q, w);
            add_cv_walk_result(dst, res);
        }
    }
    finalize_cv_moments(moments_8d, batch->queries);
    last_error.clear();
    return 0;
}
