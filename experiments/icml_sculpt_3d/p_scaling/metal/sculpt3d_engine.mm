#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "sculpt3d_engine.h"
#include "sculpt3d_kernels.metal"
#include "embedded_msl.h"

static_assert(sizeof(S3Node) == 32 && sizeof(S3Triangle) == 48);
static_assert(sizeof(S3MeshQuery) == 36 && sizeof(S3MeshHit) == 48);
static_assert(sizeof(S3Spline) == 16 && sizeof(S3Problem) == 68 && sizeof(S3Batch) == 48);
static_assert(sizeof(S3Point) == 16 && sizeof(S3PhiloxInput) == 24);
static_assert(sizeof(S3Moments) == 28 && sizeof(S3Sample) == 16 && sizeof(S3Splat) == 16);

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
    NSMutableDictionary<NSString *,id<MTLComputePipelineState>> *pipelines;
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
            library = [device newLibraryWithSource:[NSString stringWithUTF8String:embedded_msl]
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
        NSString *key = features < 0 ? name : [name stringByAppendingFormat:@"_%d",features];
        auto pipeline = pipelines[key];
        if (pipeline) return pipeline;
        NSError *compile_error = nil;
        id<MTLFunction> function;
        if (features >= 0) {
            const S3UInt bits = features;
            auto constants = [MTLFunctionConstantValues new];
            [constants setConstantValue:&bits type:MTLDataTypeUInt atIndex:0];
            function = [library newFunctionWithName:name constantValues:constants error:&compile_error];
        } else {
            function = [library newFunctionWithName:name];
        }
        if (function) pipeline = [device newComputePipelineStateWithFunction:function error:&compile_error];
        if (pipeline) pipelines[key] = pipeline;
        else fail(compile_error,name.UTF8String);
        return pipeline;
    }
};

MetalContext &context() {
    static MetalContext metal;
    return metal;
}

struct Buffers {
    id<MTLBuffer> inputs[9];
    id<MTLBuffer> output, records, counts, failures, gradient;
};

// Dispatches wait for completion, so each host thread can reuse its own buffers.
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
        auto buffer = reserve(buffers.inputs[storage],input.bytes);
        if (!buffer) return false;
        std::memcpy(buffer.contents,input.data,input.bytes);
        [encoder setBuffer:buffer offset:0 atIndex:slot];
    }
    return true;
}

bool bind(id<MTLComputeCommandEncoder> encoder, const Input *inputs, int count) {
    for (int index = 0; index < count; ++index)
        if (!bind_input(encoder,inputs[index],index,index)) return false;
    return true;
}

void dispatch_threads(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline,
                      size_t threads) {
    const size_t width = pipeline.threadExecutionWidth;
    const size_t group = std::min(4*width,pipeline.maxTotalThreadsPerThreadgroup);
    [encoder dispatchThreads:MTLSizeMake(threads,1,1) threadsPerThreadgroup:MTLSizeMake(group,1,1)];
}

int finish(id<MTLCommandBuffer> command) {
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted)
        return fail(command.error,"Metal command did not complete");
    last_error.clear();
    return 0;
}

int dispatch(NSString *name, const Input *inputs, int count, size_t threads,
             void *output, size_t bytes) {
    @autoreleasepool {
        auto &metal = context();
        if (!metal.error.empty()) return fail(metal.error.c_str());
        const auto pipeline = metal.pipeline(name);
        if (!pipeline) return 1;
        auto buffer = reserve(buffers.output,bytes);
        auto command = [metal.queue commandBuffer];
        auto encoder = [command computeCommandEncoder];
        if (!buffer || !encoder) return fail("Metal could not allocate a compute dispatch");
        [encoder setComputePipelineState:pipeline];
        if (!bind(encoder,inputs,count)) {
            [encoder endEncoding];
            return fail("Metal could not allocate an input buffer");
        }
        [encoder setBuffer:buffer offset:0 atIndex:count];
        dispatch_threads(encoder,pipeline,threads);
        [encoder endEncoding];
        if (finish(command)) return 1;
        std::memcpy(output,buffer.contents,bytes);
        return 0;
    }
}

bool valid_spline(const S3Spline &s, S3UInt count) {
    if (s.fields < 1 || s.fields > 2 || s.nx < 4 || s.ny < 4 || s.nz < 4 ||
        s.nx > 2048 || s.ny > 2048 || s.nz > 2048 || count > INT32_MAX) return false;
    return (uint64_t(s.nx+2)*(s.ny+2)*(s.nz+2)+1)*s.fields == count;
}

bool valid_batch(const S3Problem &p, const S3Batch &b, bool cells) {
    const uint64_t count = uint64_t(b.queries)*b.walks;
    const uint64_t cell_count = 6*uint64_t(p.resolution)*p.resolution;
    return b.queries && b.walks && count <= UINT32_MAX && b.stream <= UINT32_MAX/8 &&
        uint64_t(b.walk_offset)+b.walks <= uint64_t(UINT32_MAX)+1 &&
        p.k > 0 && p.sigma >= 0 && p.h > 0 && p.epsilon > 0 && p.flat_radius > p.epsilon &&
        p.max_steps && p.max_steps < UINT32_MAX/256 && p.ell > 0 &&
        p.resolution && p.resolution <= 8192 && p.voxel_res <= S3_MAX_VOXEL_RES &&
        p.domain <= S3_SPHERE && p.trace <= S3_EXPONENTIAL_TRACE &&
        (p.domain == S3_BOX ? b.nodes && b.triangles : p.outer_radius > p.inner_radius && p.outer_radius <= 0.5f) &&
        (!cells || (p.domain == S3_BOX && uint64_t(b.cell_offset)+b.queries <= cell_count));
}

size_t voxel_count(const S3Problem &p) {
    return size_t(p.voxel_res)*p.voxel_res*p.voxel_res;
}

void add_moments(double *out, const S3Sample &sample) {
    const double y = sample.y, c = sample.c;
    out[0] += y; out[1] += c; out[2] += y*y; out[3] += c*c; out[4] += y*c;
    out[5] += sample.steps; out[6] += sample.failed;
}

void add_moments(double *out, const S3Moments &tile) {
    out[0] += tile.sum_y; out[1] += tile.sum_c; out[2] += tile.sum_yy;
    out[3] += tile.sum_cc; out[4] += tile.sum_yc; out[5] += tile.steps; out[6] += tile.failures;
}

int gpu_walks(const S3Problem &p, S3Batch b, const S3Point *points, const S3Node *nodes,
              const S3Triangle *triangles, const float *grid, const float *f_vol_grid, const S3Spline *spline,
              const float *coeff, S3UInt coeff_count, double *moments, S3Sample *samples,
              S3UInt start_mode, int features) {
    @autoreleasepool {
        auto &metal = context();
        if (!metal.error.empty()) return fail(metal.error.c_str());
        NSString *name = @"surface_normal_deriv_walks";
        if (samples) name = @"raw_walk_samples";
        else if (start_mode == S3_FACE_START) name = @"box_primal_walks";
        else if (start_mode == S3_VOXEL_START) name = @"vol_primal_walks";
        const auto pipeline = metal.pipeline(name,features);
        if (!pipeline) return 1;
        const S3UInt width = S3UInt(pipeline.threadExecutionWidth);
        b.tile_walks = 4*width;
        S3UInt queries_per_group = 1;
        if (!samples && b.walks <= width/2) {
            b.tile_walks = 1;
            while (b.tile_walks < b.walks) b.tile_walks *= 2;
            queries_per_group = width/b.tile_walks;
        }
        b.tiles = (b.walks-1)/b.tile_walks+1;
        const size_t bytes = samples ? size_t(b.queries)*b.walks*sizeof(S3Sample)
                                     : size_t(b.queries)*b.tiles*sizeof(S3Moments);
        const S3Point empty_point{};
        const S3Node empty_node{};
        const S3Triangle empty_triangle{};
        const S3Spline empty_spline{};
        const float empty_value = 0;
        const Input inputs[] = {
            {&p,sizeof(p)}, {&b,sizeof(b)}, {points ? points : &empty_point,(points ? b.queries : 1)*sizeof(S3Point)},
            {nodes ? nodes : &empty_node,(nodes ? b.nodes : 1)*sizeof(S3Node)},
            {triangles ? triangles : &empty_triangle,(triangles ? b.triangles : 1)*sizeof(S3Triangle)},
            {grid ? grid : &empty_value,(grid ? size_t(6)*p.resolution*p.resolution : 1)*sizeof(float)},
            {spline ? spline : &empty_spline,sizeof(S3Spline)},
            {coeff ? coeff : &empty_value,(coeff ? coeff_count : 1)*sizeof(float)},
            {f_vol_grid ? f_vol_grid : &empty_value,(f_vol_grid ? voxel_count(p) : 1)*sizeof(float)},
        };
        auto buffer = reserve(buffers.output,bytes);
        auto command = [metal.queue commandBuffer];
        auto encoder = [command computeCommandEncoder];
        if (!buffer || !encoder) return fail("Metal could not allocate the walk dispatch");
        [encoder setComputePipelineState:pipeline];
        if (!bind(encoder,inputs,9)) {
            [encoder endEncoding];
            return fail("Metal could not allocate a walk input buffer");
        }
        [encoder setBuffer:buffer offset:0 atIndex:9];
        if (samples) {
            [encoder setBytes:&start_mode length:sizeof(start_mode) atIndex:10];
            dispatch_threads(encoder,pipeline,size_t(b.queries)*b.walks);
        } else {
            [encoder dispatchThreadgroups:MTLSizeMake((b.queries-1)/queries_per_group+1,b.tiles,1)
                    threadsPerThreadgroup:MTLSizeMake(width,1,1)];
        }
        [encoder endEncoding];
        if (finish(command)) return 1;
        if (samples) {
            std::memcpy(samples,buffer.contents,bytes);
        } else {
            const auto *tiles = static_cast<const S3Moments *>(buffer.contents);
            std::fill_n(moments,size_t(b.queries)*7,0.0);
            for (S3UInt q = 0; q < b.queries; ++q)
                for (S3UInt i = 0; i < b.tiles; ++i)
                    add_moments(moments+7*size_t(q),tiles[size_t(q)*b.tiles+i]);
        }
        return 0;
    }
}

int gpu_diffwos(const S3Problem &p, const S3Batch &b, const S3Node *nodes, const S3Triangle *triangles,
                const S3UInt *voxel_ids, const float *weights, const float *reference,
                S3UInt vertices, S3UInt *counts, double *gradient) {
    @autoreleasepool {
        auto &metal = context();
        if (!metal.error.empty()) return fail(metal.error.c_str());
        const auto outer = metal.pipeline(voxel_ids ? @"diffwos_vol_splat" : @"diffwos_walk_splat");
        const auto reduce = metal.pipeline(@"diffwos_reduce_splat");
        if (!outer || !reduce) return 1;
        const size_t total = size_t(b.queries)*b.walks;
        const size_t count_bytes = size_t(b.queries)*sizeof(S3UInt), grad_bytes = size_t(vertices)*3*sizeof(float);
        auto records = reserve(buffers.records,total*sizeof(S3Splat));
        auto hits = reserve(buffers.counts,count_bytes);
        auto failures = reserve(buffers.failures,sizeof(S3UInt));
        auto grad = reserve(buffers.gradient,grad_bytes);
        auto command = [metal.queue commandBuffer];
        auto encoder = [command computeCommandEncoder];
        if (!records || !hits || !failures || !grad || !encoder) return fail("Metal could not allocate walk-splat buffers");
        std::memset(hits.contents,0,count_bytes);
        std::memset(failures.contents,0,sizeof(S3UInt));
        std::memset(grad.contents,0,grad_bytes);
        const Input inputs[] = {{&p,sizeof(p)},{&b,sizeof(b)},
                                {nodes,size_t(b.nodes)*sizeof(*nodes)},
                                {triangles,size_t(b.triangles)*sizeof(*triangles)}};
        if (!bind(encoder,inputs,4) || (voxel_ids && !bind_input(encoder,{voxel_ids,count_bytes},7,4))) {
            [encoder endEncoding];
            return fail("Metal could not upload the walk-splat mesh");
        }
        [encoder setComputePipelineState:outer];
        [encoder setBuffer:records offset:0 atIndex:4];
        [encoder setBuffer:hits offset:0 atIndex:5];
        [encoder setBuffer:failures offset:0 atIndex:6];
        dispatch_threads(encoder,outer,total);
        [encoder endEncoding];

        encoder = [command computeCommandEncoder];
        if (!encoder) return fail("Metal could not allocate the splat pass");
        [encoder setComputePipelineState:reduce];
        [encoder setBytes:&p length:sizeof(p) atIndex:0];
        [encoder setBytes:&b length:sizeof(b) atIndex:1];
        if (inputs[3].bytes <= 4096) [encoder setBytes:triangles length:inputs[3].bytes atIndex:2];
        else [encoder setBuffer:buffers.inputs[3] offset:0 atIndex:2];
        const float empty_weight = 0;
        if (!bind_input(encoder,{reference,size_t(b.queries)*sizeof(float)},3,5) ||
            !bind_input(encoder,{weights ? weights : &empty_weight,(weights ? b.queries : 1)*sizeof(float)},7,6)) {
            [encoder endEncoding];
            return fail("Metal could not upload the walk-splat observations");
        }
        [encoder setBuffer:records offset:0 atIndex:4];
        [encoder setBuffer:hits offset:0 atIndex:5];
        [encoder setBuffer:grad offset:0 atIndex:6];
        dispatch_threads(encoder,reduce,total);
        [encoder endEncoding];
        if (finish(command)) return 1;
        if (*static_cast<const S3UInt *>(failures.contents)) return fail("A walk-splat path exhausted its walk budget or encountered invalid geometry");
        std::memcpy(counts,hits.contents,count_bytes);
        const auto *values = static_cast<const float *>(grad.contents);
        std::copy_n(values,size_t(vertices)*3,gradient);
        return 0;
    }
}

int diffwos(const S3Problem *p, const S3Batch *b, const S3Node *nodes, const S3Triangle *triangles,
            const S3UInt *voxel_ids, const float *weights, const float *reference, S3UInt vertex_count,
            S3UInt *counts, double *gradient, int cpu) {
    if (!p || !b || !valid_batch(*p,*b,!voxel_ids) || p->domain != S3_BOX ||
        !nodes || !triangles || !reference || !counts || !gradient ||
        !vertex_count || b->walks < 2 || p->trace || p->inner_value != 1 ||
        (voxel_ids ? !p->voxel_res || !weights : p->voxel_res != 0))
        return fail("Walk-splat requires a primal mesh, reference data, and at least two walks per cell");
    if (voxel_ids) {
        const size_t cells = voxel_count(*p);
        for (S3UInt q = 0; q < b->queries; ++q)
            if (voxel_ids[q] >= cells || weights[q] < 0 || !isfinite(weights[q]))
                return fail("Invalid walk-splat voxel ID or weight");
    }
    if (!cpu) return gpu_diffwos(*p,*b,nodes,triangles,voxel_ids,weights,reference,vertex_count,counts,gradient);
    std::fill_n(gradient,3*size_t(vertex_count),0.0);
    std::vector<S3Splat> records(b->walks);
    for (S3UInt q = 0; q < b->queries; ++q) {
        S3UInt hits = 0;
        const S3UInt id = voxel_ids ? voxel_ids[q] : b->cell_offset+q;
        for (S3UInt w = 0; w < b->walks; ++w) {
            S3UInt value = 0, failed = 0;
            records[w] = diffwos_sample(*p,*b,nodes,triangles,id,w,bool(voxel_ids),value,failed);
            if (failed) return fail("A walk-splat path exhausted its walk budget or encountered invalid geometry");
            hits += value;
        }
        counts[q] = hits;
        if (!hits) continue;
        const float weight = splat_weight(*p,*b,hits,reference[q],weights ? weights[q] : 0);
        for (const S3Splat &record : records) {
            if (record.triangle < 0 || record.dn == 0) continue;
            const auto &triangle = triangles[record.triangle];
            const Vec update = triangle_normal(triangle)*(-record.dn*weight);
            const Vec bary(record.b0,record.b1,higher(0,1-record.b0-record.b1));
            for (int j = 0; j < 3; ++j)
                for (int axis = 0; axis < 3; ++axis)
                    gradient[3*size_t(triangle.vertices[j])+axis] += double(update[axis])*bary[j];
        }
    }
    last_error.clear();
    return 0;
}
} // namespace

const char *sculpt3d_last_error() { return last_error.c_str(); }

int sculpt3d_device_info(char *name, S3UInt capacity) {
    @autoreleasepool {
        const auto &metal = context();
        if (!metal.error.empty()) return fail(metal.error.c_str());
        const char *device_name = metal.device.name.UTF8String;
        if (!name || !device_name || std::strlen(device_name) >= capacity) return fail("Device name buffer is too small");
        std::strcpy(name,device_name);
        last_error.clear();
        return 0;
    }
}

int sculpt3d_philox(const S3PhiloxInput *queries, S3UInt count, S3UInt *output, int cpu) {
    if (!queries || !count || !output) return fail("Invalid Philox buffers");
    if (cpu) {
        for (S3UInt i = 0; i < count; ++i) eval_philox(queries[i],output+4*size_t(i));
        last_error.clear();
        return 0;
    }
    const Input inputs[] = {{queries,size_t(count)*sizeof(*queries)}};
    return dispatch(@"philox_test",inputs,1,count,output,size_t(count)*4*sizeof(*output));
}

int sculpt3d_lbvh(const S3Node *nodes, S3UInt node_count, const S3Triangle *triangles, S3UInt triangle_count,
                  const S3MeshQuery *queries, S3UInt count, S3MeshHit *output, int cpu) {
    if (!nodes || !node_count || !triangles || !triangle_count || !queries || !count || !output)
        return fail("Invalid mesh query buffers");
    if (cpu) {
        for (S3UInt i = 0; i < count; ++i) output[i] = query_mesh(queries[i],nodes,triangles);
        last_error.clear();
        return 0;
    }
    const Input inputs[] = {{nodes,size_t(node_count)*sizeof(*nodes)}, {triangles,size_t(triangle_count)*sizeof(*triangles)},
                            {queries,size_t(count)*sizeof(*queries)}};
    return dispatch(@"lbvh_query",inputs,3,count,output,size_t(count)*sizeof(*output));
}

int sculpt3d_contains(const S3Node *nodes, S3UInt node_count, const S3Triangle *triangles, S3UInt triangle_count,
                      const S3Point *points, S3UInt count, S3UInt *output, int cpu) {
    if (!nodes || !node_count || !triangles || !triangle_count || !points || !count || !output)
        return fail("Invalid mesh containment query buffers");
    if (cpu) {
        for (S3UInt i = 0; i < count; ++i) output[i] = mesh_contains(LOAD3(points[i].point),nodes,triangles);
        last_error.clear();
        return 0;
    }
    const Input inputs[] = {{nodes,size_t(node_count)*sizeof(*nodes)}, {triangles,size_t(triangle_count)*sizeof(*triangles)},
                            {points,size_t(count)*sizeof(*points)}};
    return dispatch(@"lbvh_contains",inputs,3,count,output,size_t(count)*sizeof(*output));
}

int sculpt3d_spline(const S3Spline *spline, const float *coeff, S3UInt coeff_count,
                    const S3Point *points, S3UInt count, float *output, int cpu) {
    if (!spline || !coeff || !valid_spline(*spline,coeff_count) || !points || !count || !output)
        return fail("Invalid spline buffers");
    const size_t stride = 5*spline->fields;
    if (cpu) {
        for (S3UInt i = 0; i < count; ++i) eval_spline(*spline,coeff,LOAD3(points[i].point),output+stride*i);
        last_error.clear();
        return 0;
    }
    const Input inputs[] = {{spline,sizeof(*spline)}, {coeff,size_t(coeff_count)*sizeof(float)},
                            {points,size_t(count)*sizeof(*points)}};
    return dispatch(@"spline3d_eval",inputs,3,count,output,size_t(count)*stride*sizeof(float));
}

int sculpt3d_walks(const S3Problem *p, const S3Batch *b, const S3Point *points, const S3Node *nodes,
                   const S3Triangle *triangles, const float *grid, const float *f_vol_grid, const S3Spline *spline,
                   const float *coeff, S3UInt coeff_count, double *moments, S3Sample *samples,
                   S3UInt start_mode, int weighted, int cpu) {
    const bool box_cells = start_mode == S3_FACE_START, voxels = start_mode == S3_VOXEL_START;
    if (!p || !b || !valid_batch(*p,*b,box_cells && !points) || bool(moments) == bool(samples) ||
        start_mode > S3_VOXEL_START || (!box_cells && !points) ||
        ((box_cells || voxels || f_vol_grid) && p->domain != S3_BOX) ||
        ((voxels || f_vol_grid) != bool(p->voxel_res)) || (f_vol_grid && start_mode != S3_POINT_START) ||
        (b->nodes && (!nodes || !triangles || !b->triangles)) ||
        (spline && (!coeff || !valid_spline(*spline,coeff_count) || b->field >= spline->fields)))
        return fail("Invalid walk dispatch parameters");
    S3UInt features = 0;
    if (spline) features |= Lift;
    if (grid) features |= RobinGrid;
    if (f_vol_grid) features |= VolumeGrid;
    if (b->nodes) features |= Mesh;
    if (weighted) features |= Weighted;
    if ((box_cells || voxels) && points) {
        if (box_cells) features |= IndexedCells;
        const size_t cell_count = voxels ? voxel_count(*p) : 6*p->resolution*p->resolution;
        for (S3UInt q = 0; q < b->queries; ++q)
            if (points[q].id >= cell_count) return fail("Invalid explicit cell ID");
    }
    if (!cpu) return gpu_walks(*p,*b,points,nodes,triangles,grid,f_vol_grid,spline,coeff,coeff_count,
                               moments,samples,start_mode,int(features));
    if (moments) std::fill_n(moments,size_t(b->queries)*7,0.0);
    const S3Spline empty_spline{};
    for (S3UInt q = 0; q < b->queries; ++q) {
        for (S3UInt w = 0; w < b->walks; ++w) {
            const auto result = walk_sample(*p,*b,points,nodes,triangles,grid,f_vol_grid,spline ? *spline : empty_spline,
                                            coeff,q,w,features,start_mode);
            if (samples) samples[size_t(q)*b->walks+w] = result;
            else add_moments(moments+size_t(q)*7,result);
        }
    }
    last_error.clear();
    return 0;
}

int sculpt3d_diffwos(const S3Problem *p, const S3Batch *b, const S3Node *nodes, const S3Triangle *triangles,
                     const float *reference, S3UInt vertex_count, S3UInt *counts, double *gradient, int cpu) {
    return diffwos(p,b,nodes,triangles,nullptr,nullptr,reference,vertex_count,counts,gradient,cpu);
}

int sculpt3d_diffwos_vol(const S3Problem *p, const S3Batch *b, const S3Node *nodes, const S3Triangle *triangles,
                         const S3UInt *voxel_ids, const float *weights, const float *reference,
                         S3UInt vertex_count, S3UInt *counts, double *gradient, int cpu) {
    if (!voxel_ids) return fail("Walk-splat requires voxel IDs");
    return diffwos(p,b,nodes,triangles,voxel_ids,weights,reference,vertex_count,counts,gradient,cpu);
}
