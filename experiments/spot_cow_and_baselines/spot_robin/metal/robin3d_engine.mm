#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <string>

#include "robin3d_engine.h"
#include "robin3d_kernels.metal"
#include "embedded_msl.h"

static_assert(sizeof(R3Node) == 32);
static_assert(sizeof(R3Triangle) == 64);
static_assert(sizeof(R3Point) == 16);
static_assert(sizeof(R3Problem) == 136);
static_assert(sizeof(R3Batch) == 48);
static_assert(sizeof(R3Moments) == 24);
static_assert(sizeof(R3PhiloxInput) == 24);
static_assert(sizeof(R3Stencil) == 72);
static_assert(sizeof(R3RayQuery) == 32);
static_assert(sizeof(R3Spline2) == 64);
static_assert(sizeof(R3CVMoments) == 32);

namespace {
static constexpr R3UInt CHUNK_WALKS = 131072u;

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
            const R3UInt bits = R3UInt(features);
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
    id<MTLBuffer> inputs[10];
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

bool valid_problem_and_batch(const R3Problem &p, const R3Batch &b, const void *queries_ptr,
                             const R3Node *nodes, const R3Triangle *triangles,
                             const float *robin_grid, bool stencil) {
    if (!b.queries || !b.walks || !p.max_steps) return false;
    if (uint64_t(b.walk_offset) + b.walks > uint64_t(UINT32_MAX) + 1u) return false;
    if (b.stream > UINT32_MAX / 8u) return false;
    if (p.domain > R3_DOMAIN_SPHERE || b.start_mode > R3_START_BOX_FACES) return false;
    if (stencil && (b.start_mode != R3_START_POINTS || !queries_ptr)) return false;
    if (!(p.k1 > 0.0f && p.k2 > 0.0f && p.sigma_tilde >= 0.0f)) return false;
    if (!(p.h_cow >= 0.0f && p.beta_box >= 0.0f && p.eps_box > 0.0f && p.eps_int > 0.0f && p.eps_inner > 0.0f)) return false;
    if (!(p.flat_radius_box > p.eps_box && p.flat_radius_cow > 0.0f)) return false;
    if (!(p.rr_threshold >= 0.0f && p.rr_threshold <= 1.0f)) return false;
    if (b.nodes || b.triangles) {
        if (!b.nodes || !b.triangles || !nodes || !triangles) return false;
    }
    if (robin_grid) {
        if (p.domain != R3_DOMAIN_BOX || !p.face_res_u || !p.face_res_v) return false;
    }
    if (p.domain == R3_DOMAIN_BOX) {
        for (int axis = 0; axis < 3; ++axis) {
            if (!(p.box_hi[axis] > p.box_lo[axis])) return false;
        }
        if (p.has_interface && !(p.z_int > p.box_lo[2] && p.z_int < p.box_hi[2])) return false;
        if (b.start_mode == R3_START_BOX_FACES) {
            if (!p.face_res_u || !p.face_res_v) return false;
            const uint64_t total_cells = 6u * uint64_t(p.face_res_u) * uint64_t(p.face_res_v);
            if (uint64_t(b.cell_offset) + b.queries > total_cells) return false;
        } else if (!queries_ptr) {
            return false;
        }
    } else {
        if (b.start_mode != R3_START_POINTS || !queries_ptr) return false;
        if (!(p.outer_radius > 0.0f)) return false;
        if (p.has_inner_sphere && !(p.inner_radius > 0.0f && p.inner_radius < p.outer_radius)) return false;
    }
    return true;
}

bool valid_spline(const R3Spline2 &s, const float *coeff, R3UInt coeff_count) {
    if (!coeff || !coeff_count) return false;
    if (s.nx < 4u || s.ny < 4u || s.nz[0] < 4u || s.nz[1] < 4u) return false;
    if (s.nx > 2048u || s.ny > 2048u || s.nz[0] > 2048u || s.nz[1] > 2048u) return false;
    if (!(s.x_hi > s.x_lo && s.y_hi > s.y_lo && s.z_hi[0] > s.z_lo[0] && s.z_hi[1] > s.z_lo[1])) return false;
    const uint64_t plane = uint64_t(s.nx + 2u) * uint64_t(s.ny + 2u);
    const uint64_t n0 = plane * uint64_t(s.nz[0] + 2u);
    const uint64_t n1 = plane * uint64_t(s.nz[1] + 2u);
    if (uint64_t(s.offset[0]) + n0 > coeff_count) return false;
    if (uint64_t(s.offset[1]) + n1 > coeff_count) return false;
    return true;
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

void add_cv_tile_moments(double *out, const R3CVMoments &m) {
    out[0] += double(m.sum_y);
    out[1] += double(m.sum_c);
    out[2] += double(m.sum_yy);
    out[3] += double(m.sum_cc);
    out[4] += double(m.sum_dd);
    out[5] += double(m.total_steps);
    out[6] += double(m.truncations);
    out[7] += double(m.bad_weights);
}

void finalize_cv_moments(double *moments, R3UInt queries) {
    for (R3UInt q = 0; q < queries; ++q) {
        double *dst = moments + 8u * size_t(q);
        dst[4] = 0.5 * (dst[2] + dst[3] - dst[4]); // exact sum_yc recovered from sum_dd in FP64
    }
}

void add_walk_result(double *out, const WalkResult &r) {
    const double y = double(r.y);
    out[0] += y;
    out[1] += y * y;
    out[2] += double(r.steps);
    out[3] += double(r.truncated);
    out[4] += double(r.bad_weight);
}

void add_tile_moments(double *out, const R3Moments &m) {
    out[0] += double(m.sum_y);
    out[1] += double(m.sum_yy);
    out[2] += double(m.total_steps);
    out[3] += double(m.truncations);
    out[4] += double(m.bad_weights);
}

template <typename QueryT>
int gpu_walks_impl(NSString *kernel_name, const R3Problem &p, const R3Batch &b,
                   const QueryT *queries_data, const R3Node *nodes,
                   const R3Triangle *triangles, const float *robin_grid,
                   R3UInt walks_per_sample, double *moments) {
    @autoreleasepool {
        auto &metal = context();
        if (!metal.error.empty()) return fail(metal.error.c_str());

        int features = 0;
        if (b.nodes > 0u) features |= int(R3_FEAT_MESH);
        if (p.has_interface != 0u) features |= int(R3_FEAT_INTERFACE);
        if (p.domain == R3_DOMAIN_SPHERE) features |= int(R3_FEAT_SPHERE_DOMAIN);
        if (robin_grid != nullptr) features |= int(R3_FEAT_ROBIN_GRID);

        const auto pipeline = metal.pipeline(kernel_name, features);
        if (!pipeline) return 1;

        const R3UInt width = R3UInt(pipeline.threadExecutionWidth);

        // Stage mesh and robin_grid buffers once across all chunks.
        const R3Node empty_node{};
        const R3Triangle empty_triangle{};
        const float empty_grid = 0.0f;
        const size_t node_bytes = size_t(b.nodes ? b.nodes : 1u) * sizeof(R3Node);
        const size_t tri_bytes = size_t(b.triangles ? b.triangles : 1u) * sizeof(R3Triangle);
        const size_t grid_count = robin_grid ? (6u * size_t(p.face_res_u) * size_t(p.face_res_v)) : 1u;
        const size_t grid_bytes = grid_count * sizeof(float);
        id<MTLBuffer> node_buf = reserve(buffers.inputs[3], node_bytes);
        id<MTLBuffer> tri_buf = reserve(buffers.inputs[4], tri_bytes);
        id<MTLBuffer> grid_buf = reserve(buffers.inputs[5], grid_bytes);
        if (!node_buf || !tri_buf || !grid_buf) return fail("Metal could not allocate shared input buffers");
        std::memcpy(node_buf.contents, b.nodes ? nodes : &empty_node, node_bytes);
        std::memcpy(tri_buf.contents, b.triangles ? triangles : &empty_triangle, tri_bytes);
        std::memcpy(grid_buf.contents, robin_grid ? robin_grid : &empty_grid, grid_bytes);

        std::fill_n(moments, size_t(b.queries) * 5u, 0.0);

        // Chunk strictly to <= CHUNK_WALKS = 131,072 total walk evaluations per command buffer.
        const R3UInt sample_chunk = std::max<R3UInt>(1u, CHUNK_WALKS / std::max<R3UInt>(1u, walks_per_sample));
        const R3UInt q_chunk = (b.walks >= sample_chunk)
            ? 1u
            : std::min<R3UInt>(b.queries, sample_chunk / b.walks);
        const R3UInt w_chunk = (b.walks >= sample_chunk) ? sample_chunk : b.walks;

        const QueryT empty_query{};

        for (R3UInt q0 = 0; q0 < b.queries; q0 += q_chunk) {
            const R3UInt qn = std::min<R3UInt>(q_chunk, b.queries - q0);
            const size_t q_bytes = size_t(queries_data ? qn : 1u) * sizeof(QueryT);
            id<MTLBuffer> q_buf = nullptr;
            if (q_bytes > 4096) {
                q_buf = reserve(buffers.inputs[2], q_bytes);
                if (!q_buf) return fail("Metal could not allocate query buffer");
                std::memcpy(q_buf.contents, queries_data ? (queries_data + q0) : &empty_query, q_bytes);
            }

            for (R3UInt w0 = 0; w0 < b.walks; w0 += w_chunk) {
                const R3UInt wn = std::min<R3UInt>(w_chunk, b.walks - w0);
                R3Batch sub = b;
                sub.queries = qn;
                sub.walks = wn;
                sub.walk_offset = b.walk_offset + w0;
                sub.cell_offset = b.cell_offset + q0;
                sub.tile_walks = 4u * width;
                R3UInt queries_per_group = 1u;
                if (sub.walks <= width / 2u) {
                    sub.tile_walks = 1u;
                    while (sub.tile_walks < sub.walks) sub.tile_walks *= 2u;
                    queries_per_group = width / sub.tile_walks;
                }
                sub.tiles = (sub.walks - 1u) / sub.tile_walks + 1u;

                const size_t out_bytes = size_t(sub.queries) * size_t(sub.tiles) * sizeof(R3Moments);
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
                    [encoder setBytes:(queries_data ? (queries_data + q0) : &empty_query) length:q_bytes atIndex:2];
                }
                [encoder setBuffer:node_buf offset:0 atIndex:3];
                [encoder setBuffer:tri_buf offset:0 atIndex:4];
                [encoder setBuffer:grid_buf offset:0 atIndex:5];
                [encoder setBuffer:out_buf offset:0 atIndex:6];

                const R3UInt groups_x = (sub.queries - 1u) / queries_per_group + 1u;
                [encoder dispatchThreadgroups:MTLSizeMake(groups_x, sub.tiles, 1)
                        threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
                [encoder endEncoding];
                if (finish(command)) return 1;

                // FP64 reduction across tiles and chunks on host.
                const auto *tiles = static_cast<const R3Moments *>(out_buf.contents);
                for (R3UInt qi = 0; qi < sub.queries; ++qi) {
                    double *dst = moments + 5u * size_t(q0 + qi);
                    for (R3UInt ti = 0; ti < sub.tiles; ++ti) {
                        add_tile_moments(dst, tiles[size_t(qi) * sub.tiles + ti]);
                    }
                }
            }
        }
        return 0;
    }
}

template <typename QueryT>
int gpu_cv_walks_impl(NSString *kernel_name, const R3Problem &p, const R3Batch &b,
                      const QueryT *queries_data, const R3Node *nodes,
                      const R3Triangle *triangles, const float *robin_grid,
                      const R3Spline2 *spline, const float *sp_coeff, R3UInt coeff_count,
                      R3UInt walks_per_sample, double *moments_8d) {
    @autoreleasepool {
        auto &metal = context();
        if (!metal.error.empty()) return fail(metal.error.c_str());

        int features = 0;
        if (b.nodes > 0u) features |= int(R3_FEAT_MESH);
        if (p.has_interface != 0u) features |= int(R3_FEAT_INTERFACE);
        if (p.domain == R3_DOMAIN_SPHERE) features |= int(R3_FEAT_SPHERE_DOMAIN);
        if (robin_grid != nullptr) features |= int(R3_FEAT_ROBIN_GRID);
        if (spline != nullptr && sp_coeff != nullptr) features |= int(R3_FEAT_SPLINE);

        const auto pipeline = metal.pipeline(kernel_name, features);
        if (!pipeline) return 1;

        const R3UInt width = R3UInt(pipeline.threadExecutionWidth);

        const R3Node empty_node{};
        const R3Triangle empty_triangle{};
        const float empty_float = 0.0f;
        const R3Spline2 empty_spline{};
        const size_t node_bytes = size_t(b.nodes ? b.nodes : 1u) * sizeof(R3Node);
        const size_t tri_bytes = size_t(b.triangles ? b.triangles : 1u) * sizeof(R3Triangle);
        const size_t grid_count = robin_grid ? (6u * size_t(p.face_res_u) * size_t(p.face_res_v)) : 1u;
        const size_t grid_bytes = grid_count * sizeof(float);
        const size_t coeff_bytes = size_t(sp_coeff ? coeff_count : 1u) * sizeof(float);
        id<MTLBuffer> node_buf = reserve(buffers.inputs[3], node_bytes);
        id<MTLBuffer> tri_buf = reserve(buffers.inputs[4], tri_bytes);
        id<MTLBuffer> grid_buf = reserve(buffers.inputs[5], grid_bytes);
        id<MTLBuffer> coeff_buf = reserve(buffers.inputs[7], coeff_bytes);
        if (!node_buf || !tri_buf || !grid_buf || !coeff_buf) {
            return fail("Metal could not allocate shared CV input buffers");
        }
        std::memcpy(node_buf.contents, b.nodes ? nodes : &empty_node, node_bytes);
        std::memcpy(tri_buf.contents, b.triangles ? triangles : &empty_triangle, tri_bytes);
        std::memcpy(grid_buf.contents, robin_grid ? robin_grid : &empty_float, grid_bytes);
        std::memcpy(coeff_buf.contents, sp_coeff ? sp_coeff : &empty_float, coeff_bytes);

        std::fill_n(moments_8d, size_t(b.queries) * 8u, 0.0);

        const R3UInt sample_chunk = std::max<R3UInt>(1u, CHUNK_WALKS / std::max<R3UInt>(1u, walks_per_sample));
        const R3UInt q_chunk = (b.walks >= sample_chunk)
            ? 1u
            : std::min<R3UInt>(b.queries, sample_chunk / b.walks);
        const R3UInt w_chunk = (b.walks >= sample_chunk) ? sample_chunk : b.walks;
        const QueryT empty_query{};
        const R3Spline2 sp_val = spline ? *spline : empty_spline;

        for (R3UInt q0 = 0; q0 < b.queries; q0 += q_chunk) {
            const R3UInt qn = std::min<R3UInt>(q_chunk, b.queries - q0);
            const size_t q_bytes = size_t(queries_data ? qn : 1u) * sizeof(QueryT);
            id<MTLBuffer> q_buf = nullptr;
            if (q_bytes > 4096) {
                q_buf = reserve(buffers.inputs[2], q_bytes);
                if (!q_buf) return fail("Metal could not allocate query buffer");
                std::memcpy(q_buf.contents, queries_data ? (queries_data + q0) : &empty_query, q_bytes);
            }

            for (R3UInt w0 = 0; w0 < b.walks; w0 += w_chunk) {
                const R3UInt wn = std::min<R3UInt>(w_chunk, b.walks - w0);
                R3Batch sub = b;
                sub.queries = qn;
                sub.walks = wn;
                sub.walk_offset = b.walk_offset + w0;
                sub.cell_offset = b.cell_offset + q0;
                sub.tile_walks = 4u * width;
                R3UInt queries_per_group = 1u;
                if (sub.walks <= width / 2u) {
                    sub.tile_walks = 1u;
                    while (sub.tile_walks < sub.walks) sub.tile_walks *= 2u;
                    queries_per_group = width / sub.tile_walks;
                }
                sub.tiles = (sub.walks - 1u) / sub.tile_walks + 1u;

                const size_t out_bytes = size_t(sub.queries) * size_t(sub.tiles) * sizeof(R3CVMoments);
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
                    [encoder setBytes:(queries_data ? (queries_data + q0) : &empty_query) length:q_bytes atIndex:2];
                }
                [encoder setBuffer:node_buf offset:0 atIndex:3];
                [encoder setBuffer:tri_buf offset:0 atIndex:4];
                [encoder setBuffer:grid_buf offset:0 atIndex:5];
                [encoder setBytes:&sp_val length:sizeof(sp_val) atIndex:6];
                [encoder setBuffer:coeff_buf offset:0 atIndex:7];
                [encoder setBuffer:out_buf offset:0 atIndex:8];

                const R3UInt groups_x = (sub.queries - 1u) / queries_per_group + 1u;
                [encoder dispatchThreadgroups:MTLSizeMake(groups_x, sub.tiles, 1)
                        threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
                [encoder endEncoding];
                if (finish(command)) return 1;

                const auto *tiles = static_cast<const R3CVMoments *>(out_buf.contents);
                for (R3UInt qi = 0; qi < sub.queries; ++qi) {
                    double *dst = moments_8d + 8u * size_t(q0 + qi);
                    for (R3UInt ti = 0; ti < sub.tiles; ++ti) {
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

const char *robin3d_last_error() {
    return last_error.c_str();
}

int robin3d_device_info(char *name, R3UInt capacity) {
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

int robin3d_philox(const R3PhiloxInput *queries, R3UInt count, R3UInt *output, int cpu) {
    if (!queries || !count || !output) return fail("Invalid Philox buffers");
    if (cpu) {
        for (R3UInt i = 0; i < count; ++i) eval_philox(queries[i], output + 4u * size_t(i));
        last_error.clear();
        return 0;
    }
    const Input inputs[] = {{queries, size_t(count) * sizeof(*queries)}};
    return dispatch_simple(@"philox_test", inputs, 1, count, output, size_t(count) * 4u * sizeof(*output));
}

int robin3d_contains(const R3Node *nodes, R3UInt node_count, const R3Triangle *triangles,
                     R3UInt triangle_count, const R3Point *points, R3UInt count,
                     R3UInt *output, int cpu) {
    if (!nodes || !node_count || !triangles || !triangle_count || !points || !count || !output) {
        return fail("Invalid mesh containment query buffers");
    }
    if (cpu) {
        for (R3UInt i = 0; i < count; ++i) {
            output[i] = mesh_contains(LOAD3(points[i].point), nodes, triangles) ? 1u : 0u;
        }
        last_error.clear();
        return 0;
    }
    const Input inputs[] = {
        {nodes, size_t(node_count) * sizeof(*nodes)},
        {triangles, size_t(triangle_count) * sizeof(*triangles)},
        {points, size_t(count) * sizeof(*points)},
    };
    return dispatch_simple(@"lbvh_contains", inputs, 3, count, output, size_t(count) * sizeof(*output));
}

int robin3d_ray_dist(const R3Node *nodes, R3UInt node_count, const R3Triangle *triangles,
                     R3UInt triangle_count, const R3RayQuery *queries, R3UInt count,
                     float *output, int cpu) {
    if (!nodes || !node_count || !triangles || !triangle_count || !queries || !count || !output) {
        return fail("Invalid mesh ray distance query buffers");
    }
    if (cpu) {
        int stack[64];
        for (R3UInt i = 0; i < count; ++i) {
            const R3RayQuery &rq = queries[i];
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
    return dispatch_simple(@"lbvh_ray_dist", inputs, 3, count, output, size_t(count) * sizeof(*output));
}

int robin3d_walks(const R3Problem *problem, const R3Batch *batch, const R3Point *points,
                  const R3Node *nodes, const R3Triangle *triangles,
                  const float *robin_grid, double *moments, int cpu) {
    if (!problem || !batch || !moments ||
        !valid_problem_and_batch(*problem, *batch, points, nodes, triangles, robin_grid, false)) {
        return fail("Invalid robin3d walk dispatch parameters");
    }
    if (!cpu) {
        return gpu_walks_impl(@"robin_walks_moments", *problem, *batch, points, nodes, triangles,
                              robin_grid, 1u, moments);
    }
    std::fill_n(moments, size_t(batch->queries) * 5u, 0.0);
    for (R3UInt q = 0; q < batch->queries; ++q) {
        double *dst = moments + 5u * size_t(q);
        for (R3UInt w = 0; w < batch->walks; ++w) {
            const WalkResult res = run_walk_sample(*problem, *batch, points, nodes, triangles,
                                                   robin_grid, nullptr, nullptr, q, w);
            add_walk_result(dst, res);
        }
    }
    last_error.clear();
    return 0;
}

int robin3d_stencil_walks(const R3Problem *problem, const R3Batch *batch,
                          const R3Stencil *stencils, const R3Node *nodes,
                          const R3Triangle *triangles, const float *robin_grid,
                          double *moments, int cpu) {
    if (!problem || !batch || !moments ||
        !valid_problem_and_batch(*problem, *batch, stencils, nodes, triangles, robin_grid, true)) {
        return fail("Invalid robin3d stencil walk dispatch parameters");
    }
    R3UInt max_k = 1u;
    for (R3UInt q = 0; q < batch->queries; ++q) {
        if (stencils[q].count < 1u || stencils[q].count > R3_MAX_STENCIL) {
            return fail("Stencil point count must be in [1, 4]");
        }
        max_k = std::max(max_k, stencils[q].count);
    }
    if (!cpu) {
        return gpu_walks_impl(@"robin_stencil_walks_moments", *problem, *batch, stencils, nodes,
                              triangles, robin_grid, max_k, moments);
    }
    std::fill_n(moments, size_t(batch->queries) * 5u, 0.0);
    for (R3UInt q = 0; q < batch->queries; ++q) {
        double *dst = moments + 5u * size_t(q);
        for (R3UInt w = 0; w < batch->walks; ++w) {
            const WalkResult res = run_stencil_sample(*problem, *batch, stencils, nodes, triangles,
                                                      robin_grid, nullptr, nullptr, q, w);
            add_walk_result(dst, res);
        }
    }
    last_error.clear();
    return 0;
}

int robin3d_spline_eval(const R3Spline2 *spline, const float *coeff, R3UInt coeff_count,
                        const float *points, const R3UInt *layers, R3UInt count,
                        float *out_5f, int cpu) {
    if (!spline || !valid_spline(*spline, coeff, coeff_count) || !points || !layers || !count || !out_5f) {
        return fail("Invalid robin3d_spline_eval buffers");
    }
    if (cpu) {
        for (R3UInt i = 0; i < count; ++i) {
            const Vec pt(points[3u * i], points[3u * i + 1u], points[3u * i + 2u]);
            const SplineAll r = spline2_eval_all(*spline, coeff, int(layers[i]), pt);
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
        {layers, size_t(count) * sizeof(R3UInt)},
    };
    return dispatch_simple(@"spline2_eval_kernel", inputs, 4, count, out_5f,
                           size_t(count) * 5u * sizeof(float));
}

int robin3d_signed_dist(const R3Node *nodes, R3UInt node_count, const R3Triangle *triangles,
                        R3UInt triangle_count, const float *points, R3UInt count,
                        float *out_sdf, int cpu) {
    if (!nodes || !node_count || !triangles || !triangle_count || !points || !count || !out_sdf) {
        return fail("Invalid robin3d_signed_dist buffers");
    }
    if (cpu) {
        int stack[64];
        for (R3UInt i = 0; i < count; ++i) {
            const Vec pt(points[3u * i], points[3u * i + 1u], points[3u * i + 2u]);
            const float d = mesh_closest_dist(pt, r3_huge, nodes, triangles, stack);
            out_sdf[i] = mesh_contains(pt, nodes, triangles) ? -d : d;
        }
        last_error.clear();
        return 0;
    }
    const Input inputs[] = {
        {nodes, size_t(node_count) * sizeof(*nodes)},
        {triangles, size_t(triangle_count) * sizeof(*triangles)},
        {points, size_t(count) * 3u * sizeof(float)},
    };
    return dispatch_simple(@"lbvh_signed_dist", inputs, 3, count, out_sdf,
                           size_t(count) * sizeof(float));
}

int robin3d_cv_walks(const R3Problem *problem, const R3Batch *batch, const R3Point *points,
                     const R3Node *nodes, const R3Triangle *triangles,
                     const float *robin_grid, const R3Spline2 *spline, const float *coeff,
                     R3UInt coeff_count, double *moments_8d, int cpu) {
    if (!problem || !batch || !moments_8d ||
        !valid_problem_and_batch(*problem, *batch, points, nodes, triangles, robin_grid, false)) {
        return fail("Invalid robin3d_cv_walks dispatch parameters");
    }
    if (spline || coeff || coeff_count) {
        if (problem->domain != R3_DOMAIN_BOX || !spline || !valid_spline(*spline, coeff, coeff_count)) {
            return fail("Invalid 2-layer spline descriptor or coefficient buffer");
        }
    }
    if (!cpu) {
        return gpu_cv_walks_impl(@"robin_cv_walks_moments", *problem, *batch, points, nodes,
                                 triangles, robin_grid, spline, coeff, coeff_count, 1u, moments_8d);
    }
    std::fill_n(moments_8d, size_t(batch->queries) * 8u, 0.0);
    for (R3UInt q = 0; q < batch->queries; ++q) {
        double *dst = moments_8d + 8u * size_t(q);
        for (R3UInt w = 0; w < batch->walks; ++w) {
            const WalkResult res = run_walk_sample(*problem, *batch, points, nodes, triangles,
                                                   robin_grid, spline, coeff, q, w);
            add_cv_walk_result(dst, res);
        }
    }
    finalize_cv_moments(moments_8d, batch->queries);
    last_error.clear();
    return 0;
}

int robin3d_cv_stencil_walks(const R3Problem *problem, const R3Batch *batch,
                             const R3Stencil *stencils, const R3Node *nodes,
                             const R3Triangle *triangles, const float *robin_grid,
                             const R3Spline2 *spline, const float *coeff,
                             R3UInt coeff_count, double *moments_8d, int cpu) {
    if (!problem || !batch || !moments_8d ||
        !valid_problem_and_batch(*problem, *batch, stencils, nodes, triangles, robin_grid, true)) {
        return fail("Invalid robin3d_cv_stencil_walks dispatch parameters");
    }
    if (spline || coeff || coeff_count) {
        if (problem->domain != R3_DOMAIN_BOX || !spline || !valid_spline(*spline, coeff, coeff_count)) {
            return fail("Invalid 2-layer spline descriptor or coefficient buffer");
        }
    }
    R3UInt max_k = 1u;
    for (R3UInt q = 0; q < batch->queries; ++q) {
        if (stencils[q].count < 1u || stencils[q].count > R3_MAX_STENCIL) {
            return fail("Stencil point count must be in [1, 4]");
        }
        max_k = std::max(max_k, stencils[q].count);
    }
    if (!cpu) {
        return gpu_cv_walks_impl(@"robin_cv_stencil_walks_moments", *problem, *batch, stencils, nodes,
                                 triangles, robin_grid, spline, coeff, coeff_count, max_k, moments_8d);
    }
    std::fill_n(moments_8d, size_t(batch->queries) * 8u, 0.0);
    for (R3UInt q = 0; q < batch->queries; ++q) {
        double *dst = moments_8d + 8u * size_t(q);
        for (R3UInt w = 0; w < batch->walks; ++w) {
            const WalkResult res = run_stencil_sample(*problem, *batch, stencils, nodes, triangles,
                                                      robin_grid, spline, coeff, q, w);
            add_cv_walk_result(dst, res);
        }
    }
    finalize_cv_moments(moments_8d, batch->queries);
    last_error.clear();
    return 0;
}
