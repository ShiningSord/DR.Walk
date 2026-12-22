#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <string>

#include "icml3d_engine.h"
#include "icml3d_kernels.metal"
#include "embedded_msl.h"

static_assert(sizeof(I3Node) == 32);
static_assert(sizeof(I3Triangle) == 64);
static_assert(sizeof(I3Point) == 16);
static_assert(sizeof(I3Problem) == 160);
static_assert(sizeof(I3Batch) == 56);
static_assert(sizeof(I3Moments) == 24);
static_assert(sizeof(I3PhiloxInput) == 24);
static_assert(sizeof(I3Stencil) == 72);
static_assert(sizeof(I3RayQuery) == 32);
static_assert(sizeof(I3Spline) == 48);
static_assert(sizeof(I3CVMoments) == 32);

namespace {
static constexpr I3UInt CHUNK_WALKS = 262144u;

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
            const I3UInt bits = I3UInt(features);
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

bool valid_problem_and_batch(const I3Problem &p, const I3Batch &b, const void *queries_ptr,
                             const I3Node *solid_nodes, const I3Triangle *solid_tris,
                             const I3Node *src_nodes, const I3Triangle *src_tris,
                             const float *robin_grid, bool stencil) {
    if (!b.queries || !b.walks || !p.max_steps) return false;
    if (uint64_t(b.walk_offset) + b.walks > uint64_t(UINT32_MAX) + 1u) return false;
    if (b.stream > UINT32_MAX / 8u) return false;
    if (b.start_mode > I3_START_BOX_FACES) return false;
    if (stencil && (b.start_mode != I3_START_POINTS || !queries_ptr)) return false;
    if (!(p.sigma >= 0.0f && p.h_C >= 0.0f && p.beta_box >= 0.0f)) return false;
    if (!(p.eps_box > 0.0f && p.eps_dir > 0.0f && p.flat_radius_box > p.eps_box && p.flat_radius_obj > 0.0f)) return false;
    if (!(p.rr_threshold >= 0.0f && p.rr_threshold <= 1.0f)) return false;
    for (int axis = 0; axis < 3; ++axis) {
        if (!(p.box_hi[axis] > p.box_lo[axis])) return false;
    }
    if (b.solid_nodes || b.solid_triangles) {
        if (!b.solid_nodes || !b.solid_triangles || !solid_nodes || !solid_tris) return false;
    }
    if (b.src_nodes || b.src_triangles) {
        if (!b.src_nodes || !b.src_triangles || !src_nodes || !src_tris) return false;
    }
    uint64_t expected_total = 0u;
    for (int f = 0; f < 6; ++f) {
        if (p.face_offset[f] != expected_total) return false;
        expected_total += uint64_t(p.face_ru[f]) * uint64_t(p.face_rv[f]);
    }
    if (expected_total != uint64_t(p.total_cells)) return false;
    if (robin_grid || b.start_mode == I3_START_BOX_FACES) {
        for (int f = 0; f < 6; ++f) {
            if (!p.face_ru[f] || !p.face_rv[f]) return false;
        }
        if (!p.total_cells) return false;
    }
    if (b.start_mode == I3_START_BOX_FACES) {
        if (uint64_t(b.cell_offset) + b.queries > uint64_t(p.total_cells)) return false;
    } else if (!queries_ptr) {
        return false;
    }
    return true;
}

bool valid_spline(const I3Spline &s, const float *coeff, I3UInt coeff_count) {
    if (!coeff || !coeff_count) return false;
    if (s.nx < 4u || s.ny < 4u || s.nz < 4u) return false;
    if (s.nx > 2048u || s.ny > 2048u || s.nz > 2048u) return false;
    if (!(s.x_hi > s.x_lo && s.y_hi > s.y_lo && s.z_hi > s.z_lo)) return false;
    const uint64_t total = uint64_t(s.nx + 2u) * uint64_t(s.ny + 2u) * uint64_t(s.nz + 2u);
    return total == uint64_t(coeff_count);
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

void add_cv_tile_moments(double *out, const I3CVMoments &m) {
    out[0] += double(m.sum_y);
    out[1] += double(m.sum_c);
    out[2] += double(m.sum_yy);
    out[3] += double(m.sum_cc);
    out[4] += double(m.sum_dd);
    out[5] += double(m.total_steps);
    out[6] += double(m.truncations);
    out[7] += double(m.bad_weights);
}

void finalize_cv_moments(double *moments, I3UInt queries) {
    for (I3UInt q = 0; q < queries; ++q) {
        double *dst = moments + 8u * size_t(q);
        dst[4] = 0.5 * (dst[2] + dst[3] - dst[4]);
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

void add_tile_moments(double *out, const I3Moments &m) {
    out[0] += double(m.sum_y);
    out[1] += double(m.sum_yy);
    out[2] += double(m.total_steps);
    out[3] += double(m.truncations);
    out[4] += double(m.bad_weights);
}

template <typename QueryT>
int gpu_walks_impl(NSString *kernel_name, const I3Problem &p, const I3Batch &b,
                   const QueryT *queries_data,
                   const I3Node *solid_nodes, const I3Triangle *solid_tris,
                   const I3Node *src_nodes, const I3Triangle *src_tris,
                   const float *robin_grid, I3UInt walks_per_sample, double *moments) {
    @autoreleasepool {
        auto &metal = context();
        if (!metal.error.empty()) return fail(metal.error.c_str());

        int features = 0;
        if (b.solid_nodes > 0u) features |= int(I3_FEAT_SOLID_MESH);
        if (b.src_nodes > 0u) features |= int(I3_FEAT_VOL_SOURCE);
        if (robin_grid != nullptr) features |= int(I3_FEAT_ROBIN_GRID);

        const auto pipeline = metal.pipeline(kernel_name, features);
        if (!pipeline) return 1;

        const I3UInt width = I3UInt(pipeline.threadExecutionWidth);

        const I3Node empty_node{};
        const I3Triangle empty_tri{};
        const float empty_grid = 0.0f;
        const size_t sn_bytes = size_t(b.solid_nodes ? b.solid_nodes : 1u) * sizeof(I3Node);
        const size_t st_bytes = size_t(b.solid_triangles ? b.solid_triangles : 1u) * sizeof(I3Triangle);
        const size_t vn_bytes = size_t(b.src_nodes ? b.src_nodes : 1u) * sizeof(I3Node);
        const size_t vt_bytes = size_t(b.src_triangles ? b.src_triangles : 1u) * sizeof(I3Triangle);
        const size_t g_bytes = size_t(robin_grid ? p.total_cells : 1u) * sizeof(float);

        id<MTLBuffer> sn_buf = reserve(buffers.inputs[3], sn_bytes);
        id<MTLBuffer> st_buf = reserve(buffers.inputs[4], st_bytes);
        id<MTLBuffer> vn_buf = reserve(buffers.inputs[5], vn_bytes);
        id<MTLBuffer> vt_buf = reserve(buffers.inputs[6], vt_bytes);
        id<MTLBuffer> g_buf = reserve(buffers.inputs[7], g_bytes);
        if (!sn_buf || !st_buf || !vn_buf || !vt_buf || !g_buf) {
            return fail("Metal could not allocate shared input buffers");
        }
        std::memcpy(sn_buf.contents, b.solid_nodes ? solid_nodes : &empty_node, sn_bytes);
        std::memcpy(st_buf.contents, b.solid_triangles ? solid_tris : &empty_tri, st_bytes);
        std::memcpy(vn_buf.contents, b.src_nodes ? src_nodes : &empty_node, vn_bytes);
        std::memcpy(vt_buf.contents, b.src_triangles ? src_tris : &empty_tri, vt_bytes);
        std::memcpy(g_buf.contents, robin_grid ? robin_grid : &empty_grid, g_bytes);

        std::fill_n(moments, size_t(b.queries) * 5u, 0.0);

        const I3UInt sample_chunk = std::max<I3UInt>(1u, CHUNK_WALKS / std::max<I3UInt>(1u, walks_per_sample));
        const I3UInt q_chunk = (b.walks >= sample_chunk)
            ? 1u
            : std::min<I3UInt>(b.queries, sample_chunk / b.walks);
        const I3UInt w_chunk = (b.walks >= sample_chunk) ? sample_chunk : b.walks;
        const QueryT empty_query{};

        for (I3UInt q0 = 0; q0 < b.queries; q0 += q_chunk) {
            const I3UInt qn = std::min<I3UInt>(q_chunk, b.queries - q0);
            const size_t q_bytes = size_t(queries_data ? qn : 1u) * sizeof(QueryT);
            id<MTLBuffer> q_buf = nullptr;
            if (q_bytes > 4096) {
                q_buf = reserve(buffers.inputs[2], q_bytes);
                if (!q_buf) return fail("Metal could not allocate query buffer");
                std::memcpy(q_buf.contents, queries_data ? (queries_data + q0) : &empty_query, q_bytes);
            }

            for (I3UInt w0 = 0; w0 < b.walks; w0 += w_chunk) {
                const I3UInt wn = std::min<I3UInt>(w_chunk, b.walks - w0);
                I3Batch sub = b;
                sub.queries = qn;
                sub.walks = wn;
                sub.walk_offset = b.walk_offset + w0;
                sub.cell_offset = b.cell_offset + q0;
                sub.tile_walks = 4u * width;
                I3UInt queries_per_group = 1u;
                if (sub.walks <= width / 2u) {
                    sub.tile_walks = 1u;
                    while (sub.tile_walks < sub.walks) sub.tile_walks *= 2u;
                    queries_per_group = width / sub.tile_walks;
                }
                sub.tiles = (sub.walks - 1u) / sub.tile_walks + 1u;

                const size_t out_bytes = size_t(sub.queries) * size_t(sub.tiles) * sizeof(I3Moments);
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
                [encoder setBuffer:sn_buf offset:0 atIndex:3];
                [encoder setBuffer:st_buf offset:0 atIndex:4];
                [encoder setBuffer:vn_buf offset:0 atIndex:5];
                [encoder setBuffer:vt_buf offset:0 atIndex:6];
                [encoder setBuffer:g_buf offset:0 atIndex:7];
                [encoder setBuffer:out_buf offset:0 atIndex:8];

                const I3UInt groups_x = (sub.queries - 1u) / queries_per_group + 1u;
                [encoder dispatchThreadgroups:MTLSizeMake(groups_x, sub.tiles, 1)
                        threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
                [encoder endEncoding];
                if (finish(command)) return 1;

                const auto *tiles = static_cast<const I3Moments *>(out_buf.contents);
                for (I3UInt qi = 0; qi < sub.queries; ++qi) {
                    double *dst = moments + 5u * size_t(q0 + qi);
                    for (I3UInt ti = 0; ti < sub.tiles; ++ti) {
                        add_tile_moments(dst, tiles[size_t(qi) * sub.tiles + ti]);
                    }
                }
            }
        }
        return 0;
    }
}

template <typename QueryT>
int gpu_cv_walks_impl(NSString *kernel_name, const I3Problem &p, const I3Batch &b,
                      const QueryT *queries_data,
                      const I3Node *solid_nodes, const I3Triangle *solid_tris,
                      const I3Node *src_nodes, const I3Triangle *src_tris,
                      const float *robin_grid, const I3Spline *spline, const float *sp_coeff,
                      I3UInt coeff_count, I3UInt walks_per_sample, double *moments_8d) {
    @autoreleasepool {
        auto &metal = context();
        if (!metal.error.empty()) return fail(metal.error.c_str());

        int features = 0;
        if (b.solid_nodes > 0u) features |= int(I3_FEAT_SOLID_MESH);
        if (b.src_nodes > 0u) features |= int(I3_FEAT_VOL_SOURCE);
        if (robin_grid != nullptr) features |= int(I3_FEAT_ROBIN_GRID);
        if (spline != nullptr && sp_coeff != nullptr) features |= int(I3_FEAT_SPLINE);

        const auto pipeline = metal.pipeline(kernel_name, features);
        if (!pipeline) return 1;

        const I3UInt width = I3UInt(pipeline.threadExecutionWidth);

        const I3Node empty_node{};
        const I3Triangle empty_tri{};
        const float empty_float = 0.0f;
        const I3Spline empty_spline{};
        const size_t sn_bytes = size_t(b.solid_nodes ? b.solid_nodes : 1u) * sizeof(I3Node);
        const size_t st_bytes = size_t(b.solid_triangles ? b.solid_triangles : 1u) * sizeof(I3Triangle);
        const size_t vn_bytes = size_t(b.src_nodes ? b.src_nodes : 1u) * sizeof(I3Node);
        const size_t vt_bytes = size_t(b.src_triangles ? b.src_triangles : 1u) * sizeof(I3Triangle);
        const size_t g_bytes = size_t(robin_grid ? p.total_cells : 1u) * sizeof(float);
        const size_t c_bytes = size_t(sp_coeff ? coeff_count : 1u) * sizeof(float);

        id<MTLBuffer> sn_buf = reserve(buffers.inputs[3], sn_bytes);
        id<MTLBuffer> st_buf = reserve(buffers.inputs[4], st_bytes);
        id<MTLBuffer> vn_buf = reserve(buffers.inputs[5], vn_bytes);
        id<MTLBuffer> vt_buf = reserve(buffers.inputs[6], vt_bytes);
        id<MTLBuffer> g_buf = reserve(buffers.inputs[7], g_bytes);
        id<MTLBuffer> c_buf = reserve(buffers.inputs[9], c_bytes);
        if (!sn_buf || !st_buf || !vn_buf || !vt_buf || !g_buf || !c_buf) {
            return fail("Metal could not allocate shared CV input buffers");
        }
        std::memcpy(sn_buf.contents, b.solid_nodes ? solid_nodes : &empty_node, sn_bytes);
        std::memcpy(st_buf.contents, b.solid_triangles ? solid_tris : &empty_tri, st_bytes);
        std::memcpy(vn_buf.contents, b.src_nodes ? src_nodes : &empty_node, vn_bytes);
        std::memcpy(vt_buf.contents, b.src_triangles ? src_tris : &empty_tri, vt_bytes);
        std::memcpy(g_buf.contents, robin_grid ? robin_grid : &empty_float, g_bytes);
        std::memcpy(c_buf.contents, sp_coeff ? sp_coeff : &empty_float, c_bytes);

        std::fill_n(moments_8d, size_t(b.queries) * 8u, 0.0);

        const I3UInt sample_chunk = std::max<I3UInt>(1u, CHUNK_WALKS / std::max<I3UInt>(1u, walks_per_sample));
        const I3UInt q_chunk = (b.walks >= sample_chunk)
            ? 1u
            : std::min<I3UInt>(b.queries, sample_chunk / b.walks);
        const I3UInt w_chunk = (b.walks >= sample_chunk) ? sample_chunk : b.walks;
        const QueryT empty_query{};
        const I3Spline sp_val = spline ? *spline : empty_spline;

        for (I3UInt q0 = 0; q0 < b.queries; q0 += q_chunk) {
            const I3UInt qn = std::min<I3UInt>(q_chunk, b.queries - q0);
            const size_t q_bytes = size_t(queries_data ? qn : 1u) * sizeof(QueryT);
            id<MTLBuffer> q_buf = nullptr;
            if (q_bytes > 4096) {
                q_buf = reserve(buffers.inputs[2], q_bytes);
                if (!q_buf) return fail("Metal could not allocate query buffer");
                std::memcpy(q_buf.contents, queries_data ? (queries_data + q0) : &empty_query, q_bytes);
            }

            for (I3UInt w0 = 0; w0 < b.walks; w0 += w_chunk) {
                const I3UInt wn = std::min<I3UInt>(w_chunk, b.walks - w0);
                I3Batch sub = b;
                sub.queries = qn;
                sub.walks = wn;
                sub.walk_offset = b.walk_offset + w0;
                sub.cell_offset = b.cell_offset + q0;
                sub.tile_walks = 4u * width;
                I3UInt queries_per_group = 1u;
                if (sub.walks <= width / 2u) {
                    sub.tile_walks = 1u;
                    while (sub.tile_walks < sub.walks) sub.tile_walks *= 2u;
                    queries_per_group = width / sub.tile_walks;
                }
                sub.tiles = (sub.walks - 1u) / sub.tile_walks + 1u;

                const size_t out_bytes = size_t(sub.queries) * size_t(sub.tiles) * sizeof(I3CVMoments);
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
                [encoder setBuffer:sn_buf offset:0 atIndex:3];
                [encoder setBuffer:st_buf offset:0 atIndex:4];
                [encoder setBuffer:vn_buf offset:0 atIndex:5];
                [encoder setBuffer:vt_buf offset:0 atIndex:6];
                [encoder setBuffer:g_buf offset:0 atIndex:7];
                [encoder setBytes:&sp_val length:sizeof(sp_val) atIndex:8];
                [encoder setBuffer:c_buf offset:0 atIndex:9];
                [encoder setBuffer:out_buf offset:0 atIndex:10];

                const I3UInt groups_x = (sub.queries - 1u) / queries_per_group + 1u;
                [encoder dispatchThreadgroups:MTLSizeMake(groups_x, sub.tiles, 1)
                        threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
                [encoder endEncoding];
                if (finish(command)) return 1;

                const auto *tiles = static_cast<const I3CVMoments *>(out_buf.contents);
                for (I3UInt qi = 0; qi < sub.queries; ++qi) {
                    double *dst = moments_8d + 8u * size_t(q0 + qi);
                    for (I3UInt ti = 0; ti < sub.tiles; ++ti) {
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

const char *icml3d_last_error() {
    return last_error.c_str();
}

int icml3d_device_info(char *name, I3UInt capacity) {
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

int icml3d_philox(const I3PhiloxInput *queries, I3UInt count, I3UInt *output, int cpu) {
    if (!queries || !count || !output) return fail("Invalid Philox buffers");
    if (cpu) {
        for (I3UInt i = 0; i < count; ++i) eval_philox(queries[i], output + 4u * size_t(i));
        last_error.clear();
        return 0;
    }
    const Input inputs[] = {{queries, size_t(count) * sizeof(*queries)}};
    return dispatch_simple(@"philox_test", inputs, 1, count, output, size_t(count) * 4u * sizeof(*output));
}

int icml3d_contains(const I3Node *nodes, I3UInt node_count, const I3Triangle *triangles,
                    I3UInt triangle_count, const I3Point *points, I3UInt count,
                    I3UInt *output, int cpu) {
    if (!nodes || !node_count || !triangles || !triangle_count || !points || !count || !output) {
        return fail("Invalid mesh containment query buffers");
    }
    if (cpu) {
        for (I3UInt i = 0; i < count; ++i) {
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

int icml3d_ray_dist(const I3Node *nodes, I3UInt node_count, const I3Triangle *triangles,
                    I3UInt triangle_count, const I3RayQuery *queries, I3UInt count,
                    float *output, int cpu) {
    if (!nodes || !node_count || !triangles || !triangle_count || !queries || !count || !output) {
        return fail("Invalid mesh ray distance query buffers");
    }
    if (cpu) {
        int stack[64];
        for (I3UInt i = 0; i < count; ++i) {
            const I3RayQuery &rq = queries[i];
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

int icml3d_signed_dist(const I3Node *nodes, I3UInt node_count, const I3Triangle *triangles,
                       I3UInt triangle_count, const float *points, I3UInt count,
                       float *out_sdf, int cpu) {
    if (!nodes || !node_count || !triangles || !triangle_count || !points || !count || !out_sdf) {
        return fail("Invalid icml3d_signed_dist buffers");
    }
    if (cpu) {
        int stack[64];
        for (I3UInt i = 0; i < count; ++i) {
            const Vec pt(points[3u * i], points[3u * i + 1u], points[3u * i + 2u]);
            const float d = mesh_closest_dist(pt, i3_huge, nodes, triangles, stack);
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

int icml3d_spline_eval(const I3Spline *spline, const float *coeff, I3UInt coeff_count,
                       const float *points, I3UInt count, float *out_5f, int cpu) {
    if (!spline || !valid_spline(*spline, coeff, coeff_count) || !points || !count || !out_5f) {
        return fail("Invalid icml3d_spline_eval buffers");
    }
    if (cpu) {
        for (I3UInt i = 0; i < count; ++i) {
            const Vec pt(points[3u * i], points[3u * i + 1u], points[3u * i + 2u]);
            const SplineAll r = spline3_eval_all(*spline, coeff, pt);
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
    return dispatch_simple(@"spline3_eval_kernel", inputs, 3, count, out_5f,
                           size_t(count) * 5u * sizeof(float));
}

int icml3d_walks(const I3Problem *problem, const I3Batch *batch, const I3Point *points,
                 const I3Node *solid_nodes, const I3Triangle *solid_tris,
                 const I3Node *src_nodes, const I3Triangle *src_tris,
                 const float *robin_grid, double *moments, int cpu) {
    if (!problem || !batch || !moments ||
        !valid_problem_and_batch(*problem, *batch, points, solid_nodes, solid_tris,
                                 src_nodes, src_tris, robin_grid, false)) {
        return fail("Invalid icml3d walk dispatch parameters");
    }
    if (!cpu) {
        return gpu_walks_impl(@"icml_walks_moments", *problem, *batch, points,
                              solid_nodes, solid_tris, src_nodes, src_tris,
                              robin_grid, 1u, moments);
    }
    std::fill_n(moments, size_t(batch->queries) * 5u, 0.0);
    for (I3UInt q = 0; q < batch->queries; ++q) {
        double *dst = moments + 5u * size_t(q);
        for (I3UInt w = 0; w < batch->walks; ++w) {
            const WalkResult res = run_walk_sample(*problem, *batch, points,
                                                   solid_nodes, solid_tris, src_nodes, src_tris,
                                                   robin_grid, nullptr, nullptr, q, w);
            add_walk_result(dst, res);
        }
    }
    last_error.clear();
    return 0;
}

int icml3d_stencil_walks(const I3Problem *problem, const I3Batch *batch,
                         const I3Stencil *stencils,
                         const I3Node *solid_nodes, const I3Triangle *solid_tris,
                         const I3Node *src_nodes, const I3Triangle *src_tris,
                         const float *robin_grid, double *moments, int cpu) {
    if (!problem || !batch || !moments ||
        !valid_problem_and_batch(*problem, *batch, stencils, solid_nodes, solid_tris,
                                 src_nodes, src_tris, robin_grid, true)) {
        return fail("Invalid icml3d stencil walk dispatch parameters");
    }
    I3UInt max_k = 1u;
    for (I3UInt q = 0; q < batch->queries; ++q) {
        if (stencils[q].count < 1u || stencils[q].count > I3_MAX_STENCIL) {
            return fail("Stencil point count must be in [1, 4]");
        }
        max_k = std::max(max_k, stencils[q].count);
    }
    if (!cpu) {
        return gpu_walks_impl(@"icml_stencil_walks_moments", *problem, *batch, stencils,
                              solid_nodes, solid_tris, src_nodes, src_tris,
                              robin_grid, max_k, moments);
    }
    std::fill_n(moments, size_t(batch->queries) * 5u, 0.0);
    for (I3UInt q = 0; q < batch->queries; ++q) {
        double *dst = moments + 5u * size_t(q);
        for (I3UInt w = 0; w < batch->walks; ++w) {
            const WalkResult res = run_stencil_sample(*problem, *batch, stencils,
                                                      solid_nodes, solid_tris, src_nodes, src_tris,
                                                      robin_grid, nullptr, nullptr, q, w);
            add_walk_result(dst, res);
        }
    }
    last_error.clear();
    return 0;
}

int icml3d_cv_walks(const I3Problem *problem, const I3Batch *batch, const I3Point *points,
                    const I3Node *solid_nodes, const I3Triangle *solid_tris,
                    const I3Node *src_nodes, const I3Triangle *src_tris,
                    const float *robin_grid, const I3Spline *spline, const float *coeff,
                    I3UInt coeff_count, double *moments_8d, int cpu) {
    if (!problem || !batch || !moments_8d ||
        !valid_problem_and_batch(*problem, *batch, points, solid_nodes, solid_tris,
                                 src_nodes, src_tris, robin_grid, false)) {
        return fail("Invalid icml3d_cv_walks dispatch parameters");
    }
    if (spline || coeff || coeff_count) {
        if (!spline || !valid_spline(*spline, coeff, coeff_count)) {
            return fail("Invalid 3D spline descriptor or coefficient buffer");
        }
    }
    if (!cpu) {
        return gpu_cv_walks_impl(@"icml_cv_walks_moments", *problem, *batch, points,
                                 solid_nodes, solid_tris, src_nodes, src_tris,
                                 robin_grid, spline, coeff, coeff_count, 1u, moments_8d);
    }
    std::fill_n(moments_8d, size_t(batch->queries) * 8u, 0.0);
    for (I3UInt q = 0; q < batch->queries; ++q) {
        double *dst = moments_8d + 8u * size_t(q);
        for (I3UInt w = 0; w < batch->walks; ++w) {
            const WalkResult res = run_walk_sample(*problem, *batch, points,
                                                   solid_nodes, solid_tris, src_nodes, src_tris,
                                                   robin_grid, spline, coeff, q, w);
            add_cv_walk_result(dst, res);
        }
    }
    finalize_cv_moments(moments_8d, batch->queries);
    last_error.clear();
    return 0;
}

int icml3d_cv_stencil_walks(const I3Problem *problem, const I3Batch *batch,
                            const I3Stencil *stencils,
                            const I3Node *solid_nodes, const I3Triangle *solid_tris,
                            const I3Node *src_nodes, const I3Triangle *src_tris,
                            const float *robin_grid, const I3Spline *spline, const float *coeff,
                            I3UInt coeff_count, double *moments_8d, int cpu) {
    if (!problem || !batch || !moments_8d ||
        !valid_problem_and_batch(*problem, *batch, stencils, solid_nodes, solid_tris,
                                 src_nodes, src_tris, robin_grid, true)) {
        return fail("Invalid icml3d_cv_stencil_walks dispatch parameters");
    }
    if (spline || coeff || coeff_count) {
        if (!spline || !valid_spline(*spline, coeff, coeff_count)) {
            return fail("Invalid 3D spline descriptor or coefficient buffer");
        }
    }
    I3UInt max_k = 1u;
    for (I3UInt q = 0; q < batch->queries; ++q) {
        if (stencils[q].count < 1u || stencils[q].count > I3_MAX_STENCIL) {
            return fail("Stencil point count must be in [1, 4]");
        }
        max_k = std::max(max_k, stencils[q].count);
    }
    if (!cpu) {
        return gpu_cv_walks_impl(@"icml_cv_stencil_walks_moments", *problem, *batch, stencils,
                                 solid_nodes, solid_tris, src_nodes, src_tris,
                                 robin_grid, spline, coeff, coeff_count, max_k, moments_8d);
    }
    std::fill_n(moments_8d, size_t(batch->queries) * 8u, 0.0);
    for (I3UInt q = 0; q < batch->queries; ++q) {
        double *dst = moments_8d + 8u * size_t(q);
        for (I3UInt w = 0; w < batch->walks; ++w) {
            const WalkResult res = run_stencil_sample(*problem, *batch, stencils,
                                                      solid_nodes, solid_tris, src_nodes, src_tris,
                                                      robin_grid, spline, coeff, q, w);
            add_cv_walk_result(dst, res);
        }
    }
    finalize_cv_moments(moments_8d, batch->queries);
    last_error.clear();
    return 0;
}
