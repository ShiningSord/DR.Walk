#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "darcy2d_engine.h"
#include "darcy2d_kernels.metal"
#include "embedded_msl.h"

static_assert(sizeof(DarcyProblem) == 9584 && sizeof(DarcyPoint) == 8);
static_assert(sizeof(DarcyWalk) == 16 && sizeof(DarcyBatch) == 24 && sizeof(DarcyPhilox) == 24);
static_assert(sizeof(DarcySplineValue) == 16 && sizeof(DarcySplineQuery) == 16);
static_assert(sizeof(DarcyGridState) == 36);

namespace {
thread_local std::string last_error;

int fail(const char *message) {
    last_error = message;
    return 1;
}

int fail(NSError *error, const char *fallback) {
    return fail(error ? error.localizedDescription.UTF8String : fallback);
}

struct Context {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    NSMutableDictionary<NSString *,id<MTLComputePipelineState>> *pipelines;
    std::mutex mutex;
    std::string error;

    Context() {
        @autoreleasepool {
            device = MTLCreateSystemDefaultDevice();
            if (!device) {
                error = "No Apple Metal GPU device available";
                return;
            }
            queue = [device newCommandQueue];
            if (!queue) {
                error = "Metal could not create a command queue";
                return;
            }
            MTLCompileOptions *options = [MTLCompileOptions new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            options.fastMathEnabled = YES;
#pragma clang diagnostic pop
            NSError *failure = nil;
            library = [device newLibraryWithSource:[NSString stringWithUTF8String:embedded_msl]
                                           options:options error:&failure];
            if (!library) {
                error = failure ? failure.localizedDescription.UTF8String : "MSL compilation failed";
                return;
            }
            pipelines = [NSMutableDictionary new];
        }
    }

    id<MTLComputePipelineState> pipeline(NSString *name, int features = -1) {
        if (!error.empty()) {
            fail(error.c_str());
            return nil;
        }
        const std::lock_guard<std::mutex> lock(mutex);
        NSString *key = features < 0 ? name : [name stringByAppendingFormat:@"_%d", features];
        id<MTLComputePipelineState> state = pipelines[key];
        if (state) return state;
        NSError *failure = nil;
        id<MTLFunction> function;
        if (features < 0) {
            function = [library newFunctionWithName:name];
        } else {
            MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
            const DUInt mask = DUInt(features);
            [values setConstantValue:&mask type:MTLDataTypeUInt atIndex:0];
            function = [library newFunctionWithName:name constantValues:values error:&failure];
        }
        if (function) state = [device newComputePipelineStateWithFunction:function error:&failure];
        if (!state) fail(failure, name.UTF8String);
        else pipelines[key] = state;
        return state;
    }
};

Context &context() {
    static Context result;
    return result;
}

size_t coeff_bytes(const DarcyProblem &p) {
    if (!(p.features & DarcyControl)) return sizeof(float);
    const size_t nx = p.sx+3, ny = p.sy+3;
    if (p.features & DarcyGrid) return sizeof(float)*nx*ny;
    return sizeof(float)*size_t(p.mx)*p.my*(nx*ny+2*(nx+ny));
}

constexpr int far_square = 1<<22;
constexpr DUInt grid_work_quantum = 8192;
constexpr DUInt grid_dispatch_limit = 1u<<20;
constexpr DUInt grid_completion_limit = 1u<<26;

int square(int x) { return x*x; }

void grid_boxes(int n, const float *a, float *output) {
    // A cell adjacent to unlike material (even diagonally) has k=0.
    // Chessboard distance to those seeds or to the boundary gives k exactly.
    std::vector<DUInt> d(n*n, n);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const int k = j*n+i;
            if (!i || !j || i == n-1 || j == n-1 ||
                a[k] != a[k-1] || a[k] != a[k+1] ||
                a[k] != a[k-n-1] || a[k] != a[k-n] || a[k] != a[k-n+1] ||
                a[k] != a[k+n-1] || a[k] != a[k+n] || a[k] != a[k+n+1]) {
                d[k] = 0;
            } else {
                d[k] = 1+std::min({d[k-1],d[k-n-1],d[k-n],d[k-n+1]});
            }
        }
    }
    for (int j = n-2; j > 0; --j) {
        for (int i = n-2; i > 0; --i) {
            const int k = j*n+i;
            d[k] = std::min(d[k],1+std::min({d[k+1],d[k+n-1],d[k+n],d[k+n+1]}));
        }
    }
    std::memcpy(output,d.data(),d.size()*sizeof(DUInt));
}

struct EndpointDistances {
    int n, stride;
    std::vector<int> below, above, tangent2;

    EndpointDistances(int size, const std::vector<uint8_t> &vertices, bool transpose)
        : n(size), stride(n+1), below(stride*stride), above(stride*stride), tangent2(stride*stride) {
        for (int x = 0; x <= n; ++x) {
            int last = -4*n;
            for (int y = 0; y <= n; ++y) {
                if (vertices[transpose ? x*stride+y : y*stride+x]) last = y;
                below[y*stride+x] = last;
            }
            last = 5*n;
            for (int y = n; y >= 0; --y) {
                if (vertices[transpose ? x*stride+y : y*stride+x]) last = y;
                const int i = y*stride+x;
                above[i] = last;
                tangent2[i] = std::min(square(y-below[i]),square(last-y));
                if (below[i] < 0 && above[i] > n) tangent2[i] = far_square;
            }
        }
    }

    int off_axis(int x, int lo, int hi, int best) const {
        const int *a = tangent2.data()+lo*stride+x, *b = tangent2.data()+hi*stride+x;
        for (int k = 1; square(k) < best && (k <= x || x+k <= n); ++k) {
            if (k <= x) best = std::min(best,square(k)+std::min(a[-k],b[-k]));
            if (x+k <= n) best = std::min(best,square(k)+std::min(a[k],b[k]));
        }
        return best;
    }
};

float physical_distance(int squared, float h) {
    return squared == far_square ? INFINITY : std::sqrt(float(squared))*h;
}

void grid_vertices(int n, const EndpointDistances &dist, const std::vector<uint8_t> &mask,
                   const std::vector<int> &endpoints, float *output) {
    const int s = n+1;
    const int delta[4] = {1,s,-1,-s};
    const float h = 1.f/n;
    for (int i = 0; i < s*s; ++i) {
        const int x = i % s, y = i / s;
        int best = far_square;
        if (!mask[i]) {
            best = dist.off_axis(x,y,y,dist.tangent2[i]);
        } else {
            for (int q = 0; q < 4; ++q) {
                const int neighbor = i+delta[q];
                const bool valid = q == 0 ? x < n : q == 1 ? y < n : q == 2 ? x > 0 : y > 0;
                if (valid && (mask[neighbor] & ~(1u << ((q+2)&3)))) best = 1;
            }
            if (best != 1) {
                // Every nonincident segment has a lattice endpoint realizing
                // its minimum distance to the lattice vertex.
                for (int j : endpoints) {
                    const int d = square(j%s-x)+square(j/s-y);
                    if (d > 1) best = std::min(best,d);
                }
            }
        }
        output[i] = physical_distance(best,h);
    }
}

void grid_edge_runs(int n, const float *a, const std::vector<uint8_t> &mask,
                    const EndpointDistances &dist, bool transpose, float *output) {
    const int ns = n+1;
    const float h = 1.f/n;
    const auto material = [=](int x, int y) { return a[transpose ? x*n+y : y*n+x]; };
    const auto vertex = [=](int x, int y) { return transpose ? x*ns+y : y*ns+x; };
    const DUInt up = transpose ? 1u : 2u, down = transpose ? 4u : 8u;
    for (int x = 1; x < n; ++x) {
        for (int lo = 0, hi; lo < n; lo = hi) {
            const float a0 = material(x-1,lo), a1 = material(x,lo);
            hi = lo+1;
            if (a0 == a1) continue;
            while (hi < n && material(x-1,hi) == a0 && material(x,hi) == a1) ++hi;
            // Other jumps meeting either endpoint are included in r_perp.
            int below = -4*n, above = 5*n;
            if (mask[vertex(x,lo)] & ~up) below = lo;
            else if (lo > 0) below = dist.below[(lo-1)*ns+x];
            if (mask[vertex(x,hi)] & ~down) above = hi;
            else if (hi < n) above = dist.above[(hi+1)*ns+x];
            for (int y = lo; y < hi; ++y) {
                int best = far_square;
                if (below >= 0) best = square(y-below);
                if (above <= n) best = std::min(best,square(above-y-1));
                best = dist.off_axis(x,y,y+1,best);
                const int index = transpose ? (x-1)*n+y : y*(n-1)+x-1;
                const float record[4] = {lo*h,hi*h,physical_distance(best,h),0};
                std::memcpy(output+4*index,record,sizeof(record));
            }
        }
    }
}

void grid_wall_clearance(int n, DUInt dirichlet, const float *a, float *data, const DarcyGridLayout &layout) {
    struct Line { float start, offset, depth2; };
    std::array<Line,128> envelope;
    std::array<float,128> boundary;
    std::array<int,128> depth;
    int used = layout.lines;
    for (int wall = 0; wall < 4; ++wall) {
        if (dirichlet & (1u << wall)) continue;
        const auto at = [=](int k, int inward) {
            const int d = wall & 1 ? n-1-inward : inward;
            return a[wall < 2 ? k*n+d : d*n+k];
        };
        for (int k = 0; k < n; ++k) {
            boundary[k] = at(k,0);
            int i = 1;
            while (i < n && at(k,i) == boundary[k]) ++i;
            depth[k] = i;
        }
        for (int k = 0; k < n; ++k) {
            int size = 0;
            for (int col = 0; col < n; ++col) {
                if (col == k) continue;
                const int d = boundary[col] == boundary[k] ? depth[col] : 0;
                if (d == n) continue;
                const int offset = k-col-(col < k);
                const float b = float(square(offset)+square(d));
                float start = -INFINITY;
                while (size > 0) {
                    const Line old = envelope[size-1];
                    start = (b-old.offset*old.offset-old.depth2)/(2*(old.offset-offset));
                    if (start > old.start) break;
                    --size;
                }
                envelope[size] = {size ? start : -INFINITY,float(offset),float(square(d))};
                ++size;
            }
            float *cell = data+layout.clearance+1+3*(wall*n+k);
            cell[0] = depth[k] == n ? INFINITY : float(square(depth[k]));
            cell[1] = float(used);
            int first = 0;
            while (first+1 < size && envelope[first+1].start <= 0.f) ++first;
            for (int j = first; j < size && envelope[j].start < 1.f; ++j) {
                const Line line = envelope[j];
                data[used++] = line.start;
                data[used++] = line.offset;
                data[used++] = line.depth2;
            }
            cell[2] = float((used-int(cell[1]))/3);
        }
    }
    data[layout.clearance] = float(used);
}

void encode(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> pipeline, size_t count) {
    const NSUInteger width = pipeline.threadExecutionWidth;
    const NSUInteger group = std::min(width*4,pipeline.maxTotalThreadsPerThreadgroup);
    [e dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(group,1,1)];
    [e endEncoding];
}

int wait_for(id<MTLCommandBuffer> command, double *seconds) {
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted)
        return fail(command.error, "Metal dispatch failed");
    if (seconds) *seconds = command.GPUEndTime-command.GPUStartTime;
    return 0;
}

struct Prepared {
    id<MTLComputePipelineState> pipeline;
    id<MTLBuffer> problem, points, coeff, geometry, upload, output, states;
    DUInt queries, first_limit, features;
    bool continuation;
    std::mutex mutex;

    int init(const DarcyProblem &p, const DarcyPoint *xy, const float *values, DUInt count,
             const float *grid = nullptr) {
        Context &ctx = context();
        continuation = grid && p.max_steps == 32768;
        pipeline = ctx.pipeline(continuation ? @"darcy_grid_start" : @"darcy_walk_kernel", p.features);
        if (!pipeline) return 1;
        queries = count;
        first_limit = continuation ? grid_work_quantum : p.max_steps;
        features = p.features;
        problem = [ctx.device newBufferWithBytes:&p length:sizeof(p) options:MTLResourceStorageModeShared];
        points = [ctx.device newBufferWithBytes:xy length:count*sizeof(*xy) options:MTLResourceStorageModeShared];
        const float zero = 0;
        const size_t bytes = coeff_bytes(p);
        if (p.features & DarcyControl) {
            upload = [ctx.device newBufferWithBytes:values length:bytes options:MTLResourceStorageModeShared];
            coeff = [ctx.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        } else {
            coeff = [ctx.device newBufferWithBytes:&zero length:bytes options:MTLResourceStorageModeShared];
        }
        if (grid) {
            const size_t words = size_t(grid[DarcyGridLayout(p.mx).clearance]);
            geometry = [ctx.device newBufferWithBytes:grid length:words*sizeof(float)
                                              options:MTLResourceStorageModeShared];
        }
        if (!problem || !points || !coeff || (grid && !geometry) || ((p.features & DarcyControl) && !upload))
            return fail("Metal buffer allocation failed");
        return 0;
    }

    int run(const DarcyBatch &params, DarcyWalk *destination, double *seconds, DUInt *resubmitted) {
        if (params.queries != queries || !params.walks || uint64_t(queries)*params.walks > UINT32_MAX)
            return fail("incompatible prepared walk dispatch");
        const std::lock_guard<std::mutex> lock(mutex);
        const size_t count = size_t(queries)*params.walks;
        const size_t bytes = count*sizeof(*destination);
        Context &ctx = context();
        if (!output || output.length < bytes)
            output = [ctx.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        const size_t state_bytes = count*sizeof(DarcyGridState);
        if (continuation && (!states || states.length < state_bytes))
            states = [ctx.device newBufferWithLength:state_bytes options:MTLResourceStorageModePrivate];
        id<MTLCommandBuffer> command = [ctx.queue commandBuffer];
        if (!output || !command || (continuation && !states)) return fail("Metal command/output allocation failed");
        if (upload) {
            id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
            if (!blit) return fail("Metal could not encode coefficient upload");
            [blit copyFromBuffer:upload sourceOffset:0 toBuffer:coeff destinationOffset:0 size:upload.length];
            [blit endEncoding];
        }
        id<MTLComputeCommandEncoder> e = [command computeCommandEncoder];
        if (!e) return fail("Metal could not encode a compute command");
        [e setComputePipelineState:pipeline];
        [e setBuffer:problem offset:0 atIndex:0];
        [e setBuffer:points offset:0 atIndex:1];
        [e setBuffer:coeff offset:0 atIndex:2];
        [e setBytes:&params length:sizeof(params) atIndex:3];
        [e setBuffer:output offset:0 atIndex:4];
        [e setBuffer:geometry ? geometry : coeff offset:0 atIndex:7];
        if (continuation) {
            [e setBytes:&first_limit length:sizeof(first_limit) atIndex:6];
            [e setBuffer:states offset:0 atIndex:8];
        }
        encode(e,pipeline,count);
        if (wait_for(command,seconds)) return 1;
        upload = nil;
        std::memcpy(destination,output.contents,bytes);
        if (resubmitted) *resubmitted = 0;
        // Resume only active grid paths, keeping their Philox counter lanes
        // and accumulated terms. Rectilinear callers retain their replay ABI.
        if (first_limit != 32768 && !continuation) return 0;
        std::vector<DarcyRetry> tail;
        for (size_t i = 0; i < count; ++i) {
            if (destination[i].status == 1u)
                tail.push_back({DUInt(i/params.walks),DUInt(i%params.walks)+params.first_walk});
        }
        if (!tail.empty() && resubmitted) *resubmitted = DUInt(tail.size());
        const DUInt final_limit = continuation ? grid_completion_limit : (1u<<23);
        DUInt limit = continuation ? first_limit*3 : first_limit*4;
        while (!tail.empty() && limit <= final_limit) {
            auto retry_pipeline = ctx.pipeline(continuation ? @"darcy_grid_resume" : @"darcy_retry_kernel", features);
            if (!retry_pipeline) return 1;
            const size_t tail_bytes = tail.size()*sizeof(DarcyWalk);
            id<MTLBuffer> requests = [ctx.device newBufferWithBytes:tail.data()
                length:tail.size()*sizeof(DarcyRetry) options:MTLResourceStorageModeShared];
            id<MTLBuffer> finished = [ctx.device newBufferWithLength:tail_bytes options:MTLResourceStorageModeShared];
            command = [ctx.queue commandBuffer];
            e = [command computeCommandEncoder];
            if (!requests || !finished || !command || !e) return fail("Metal retry allocation failed");
            [e setComputePipelineState:retry_pipeline];
            [e setBuffer:problem offset:0 atIndex:0];
            if (!continuation) [e setBuffer:points offset:0 atIndex:1];
            [e setBuffer:coeff offset:0 atIndex:2];
            [e setBytes:&params length:sizeof(params) atIndex:3];
            [e setBuffer:finished offset:0 atIndex:4];
            [e setBuffer:requests offset:0 atIndex:5];
            [e setBytes:&limit length:sizeof(limit) atIndex:6];
            [e setBuffer:geometry ? geometry : coeff offset:0 atIndex:7];
            if (continuation) [e setBuffer:states offset:0 atIndex:8];
            encode(e,retry_pipeline,tail.size());
            double retry_seconds;
            if (wait_for(command,&retry_seconds)) return 1;
            if (seconds) *seconds += retry_seconds;
            const auto *retry_walks = static_cast<const DarcyWalk *>(finished.contents);
            size_t unfinished = 0;
            for (size_t i = 0; i < tail.size(); ++i) {
                const DarcyRetry r = tail[i];
                destination[size_t(r.query)*params.walks+r.walk-params.first_walk] = retry_walks[i];
                if (retry_walks[i].status == 1u) tail[unfinished++] = r;
            }
            tail.resize(unfinished);
            if (limit == final_limit) break;
            limit = continuation ? std::min(final_limit,limit+std::min(limit*2/3,grid_dispatch_limit)) : limit*4;
        }
        if (!tail.empty()) return fail("Metal tail walk exceeded the final step limit");
        return 0;
    }
};

struct Input { const void *data; size_t bytes; };

int small_dispatch(NSString *name, const Input *inputs, int n, DUInt count,
                   void *destination, size_t bytes) {
    Context &ctx = context();
    id<MTLComputePipelineState> pipeline = ctx.pipeline(name);
    if (!pipeline) return 1;
    id<MTLBuffer> output = [ctx.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> command = [ctx.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [command computeCommandEncoder];
    if (!output || !command || !e) return fail("Metal small dispatch allocation failed");
    [e setComputePipelineState:pipeline];
    for (int i = 0; i < n; ++i) {
        id<MTLBuffer> buffer = [ctx.device newBufferWithBytes:inputs[i].data length:inputs[i].bytes
                                                     options:MTLResourceStorageModeShared];
        if (!buffer) return fail("Metal input allocation failed");
        [e setBuffer:buffer offset:0 atIndex:i];
    }
    [e setBuffer:output offset:0 atIndex:n];
    encode(e,pipeline,count);
    if (wait_for(command,nullptr)) return 1;
    std::memcpy(destination,output.contents,bytes);
    return 0;
}

template <bool GAUSS_SEIDEL = false>
void sor_sweeps(const DarcyStencilView &a, const double *rhs, double *u,
                int count, double omega, bool reverse) {
    const int n = a.n, stride = n+2;
    for (int sweep = 0; sweep < count; ++sweep) {
        for (int color = reverse ? 1 : 0, pass = 0; pass < 2; ++pass, color ^= 1) {
            for (int y = 0; y < n; ++y) {
                const int row = y*n;
                double *dst = u+(y+1)*stride+1;
                const double *up = dst+stride, *down = dst-stride;
                for (int x = (y+color)&1; x < n; x += 2) {
                    const int i = row+x;
                    const double sum = rhs[i]+a.east[i]*dst[x+1]+a.west[i]*dst[x-1]
                                      +a.north[i]*up[x]+a.south[i]*down[x];
                    if (GAUSS_SEIDEL) dst[x] = a.inverse[i]*sum;
                    else dst[x] = (1-omega)*dst[x]+(omega*a.inverse[i])*sum;
                }
            }
        }
    }
}

void stencil_residual(const DarcyStencilView &a, const double *rhs, const double *u, double *r) {
    const int n = a.n, stride = n+2;
    for (int y = 0; y < n; ++y) {
        const double *x = u+(y+1)*stride+1, *up = x+stride, *down = x-stride;
        for (int j = 0; j < n; ++j) {
            const int i = y*n+j;
            r[i] = rhs[i]-(x[j]*a.diag[i]-a.east[i]*x[j+1]-a.west[i]*x[j-1]
                         -a.north[i]*up[j]-a.south[i]*down[j]);
        }
    }
}

void restrict_grid(int n, int mask, const double *r, double *tmp, double *out) {
    const int m = n/2;
    const double wl = mask & 1 ? .5 : 1., wr = mask & 2 ? .5 : 1.;
    for (int y = 0; y < n; ++y) {
        const double *row = r+y*n;
        double *dst = tmp+y*m;
        dst[0] = wl*row[0]+.75*row[1]+.25*row[2];
        for (int x = 1; x < m-1; ++x)
            dst[x] = .25*(row[2*x-1]+row[2*x+2])+.75*(row[2*x]+row[2*x+1]);
        dst[m-1] = .25*row[n-3]+.75*row[n-2]+wr*row[n-1];
    }
    const double wb = mask & 4 ? .5 : 1., wt = mask & 8 ? .5 : 1.;
    for (int x = 0; x < m; ++x) {
        out[x] = wb*tmp[x]+.75*tmp[m+x]+.25*tmp[2*m+x];
        out[(m-1)*m+x] = .25*tmp[(n-3)*m+x]+.75*tmp[(n-2)*m+x]+wt*tmp[(n-1)*m+x];
    }
    for (int y = 1; y < m-1; ++y) {
        const double *a = tmp+(2*y-1)*m, *b = a+m, *c = b+m, *d = c+m;
        for (int x = 0; x < m; ++x)
            out[y*m+x] = .25*(a[x]+d[x])+.75*(b[x]+c[x]);
    }
}

void prolong_add(int n, int mask, double *coarse, double *fine) {
    const int m = n/2, stride = m+2, dst_stride = n+2;
    const double left = mask & 1 ? -1. : 1., right = mask & 2 ? -1. : 1.;
    for (int y = 1; y <= m; ++y) {
        double *row = coarse+y*stride;
        row[0] = left*row[1];
        row[m+1] = right*row[m];
    }
    const double bottom = mask & 4 ? -1. : 1., top = mask & 8 ? -1. : 1.;
    for (int x = 0; x < stride; ++x) {
        coarse[x] = bottom*coarse[stride+x];
        coarse[(m+1)*stride+x] = top*coarse[m*stride+x];
    }
    for (int j = 0; j < n; ++j) {
        const double *lo = coarse+(j/2+1)*stride+1;
        const double *hi = lo+(j&1 ? stride : -stride);
        double *dest = fine+(j+1)*dst_stride+1;
        for (int x = 0; x < m; ++x) {
            const double a = .75*lo[x]+.25*hi[x];
            dest[2*x] += .75*a+.25*(.75*lo[x-1]+.25*hi[x-1]);
            dest[2*x+1] += .75*a+.25*(.75*lo[x+1]+.25*hi[x+1]);
        }
    }
}

double *mg_cycle(const DarcyStencilView *a, int levels, int mask, int sweeps, const double *coarse_inverse,
                 const double *rhs, double *work) {
    const int n = a->n, stride = n+2, cells = n*n;
    const int padded = stride*stride;
    double *x = work, *residual = x+padded, *tmp = residual+cells;
    std::fill(x,x+padded,0.);
    if (levels == 1) {
        for (int y = 0; y < n; ++y) {
            for (int j = 0; j < n; ++j) {
                const double *row = coarse_inverse+(y*n+j)*cells;
                double sum = 0;
                for (int i = 0; i < cells; ++i) sum += row[i]*rhs[i];
                x[(y+1)*stride+j+1] = sum;
            }
        }
        return x;
    }
    sor_sweeps<true>(*a,rhs,x,sweeps,1.,false);
    stencil_residual(*a,rhs,x,residual);
    double *coarse_rhs = tmp+cells/2;
    restrict_grid(n,mask,residual,tmp,coarse_rhs);
    double *coarse = mg_cycle(a+1,levels-1,mask,sweeps,coarse_inverse,coarse_rhs,coarse_rhs+cells/4);
    prolong_add(n,mask,coarse,x);
    sor_sweeps<true>(*a,rhs,x,sweeps,1.,true);
    return x;
}
}

const char *darcy_last_error() { return last_error.c_str(); }

int darcy_device(char *name, DUInt capacity, DUInt *memory, DUInt *width) {
    @autoreleasepool {
        Context &ctx = context();
        auto pipeline = ctx.pipeline(@"darcy_philox_kernel");
        if (!pipeline) return 1;
        if (!capacity) return fail("invalid device name buffer");
        std::strncpy(name,ctx.device.name.UTF8String,capacity-1);
        name[capacity-1] = 0;
        *memory = DUInt(ctx.device.maxThreadgroupMemoryLength);
        *width = DUInt(pipeline.threadExecutionWidth);
        return 0;
    }
}

int darcy_philox_words(const DarcyPhilox *input, DUInt count, DUInt *output, int gpu) {
    if (!gpu) {
        for (DUInt i = 0; i < count; ++i) {
            const Words w = philox(input[i]);
            std::memcpy(output+4*i,&w,sizeof(w));
        }
        return 0;
    }
    @autoreleasepool {
        const Input inputs[] = {{input,count*sizeof(*input)}};
        return small_dispatch(@"darcy_philox_kernel",inputs,1,count,output,count*sizeof(Words));
    }
}

int darcy_grid_geometry(DUInt n, DUInt dirichlet, const float *a, const float *walls, float *geometry) {
    if (n < 2 || n > 128) return fail("invalid Darcy grid size");
    const DarcyGridLayout layout(n);
    std::fill(geometry,geometry+layout.lines,0.f);
    std::memcpy(geometry,a,n*n*sizeof(float));
    std::memcpy(geometry+layout.walls,walls,24*n*sizeof(float));
    grid_boxes(n,a,geometry+layout.boxes);
    grid_wall_clearance(n,dirichlet,a,geometry,layout);
    const int g = int(n), s = g+1;
    std::vector<uint8_t> mask(s*s,0);
    for (int y = 0; y < g; ++y) {
        for (int x = 0; x < g; ++x) {
            const int cell = y*g+x, vertex = y*s+x;
            if (x > 0 && a[cell-1] != a[cell]) {
                mask[vertex] |= 2u;
                mask[vertex+s] |= 8u;
            }
            if (y > 0 && a[cell-g] != a[cell]) {
                mask[vertex] |= 1u;
                mask[vertex+1] |= 4u;
            }
        }
    }
    std::vector<int> endpoints;
    for (int i = 0; i < s*s; ++i)
        if (mask[i]) endpoints.push_back(i);
    if (endpoints.empty()) {
        std::fill(geometry+layout.vertices,geometry+layout.vertical,INFINITY);
        return 0;
    }
    const EndpointDistances vertical(g,mask,false), horizontal(g,mask,true);
    grid_vertices(g,vertical,mask,endpoints,geometry+layout.vertices);
    grid_edge_runs(g,a,mask,vertical,false,geometry+layout.vertical);
    grid_edge_runs(g,a,mask,horizontal,true,geometry+layout.horizontal);
    return 0;
}

static int cpu_walks(const DarcyProblem *p, const DarcyPoint *xy, const float *c, const float *grid,
                     const DarcyBatch *batch, DarcyWalk *results) {
    for (DUInt i = 0; i < batch->queries*batch->walks; ++i) {
        if (grid && p->max_steps == 32768) {
            const DUInt query = i/batch->walks, walk = i%batch->walks+batch->first_walk;
            const DarcyPoint point = xy[query];
            DarcyGridState state{point.x,point.y,0,0,0,0,0,4,0};
            DUInt limit = p->max_steps;
            while (true) {
                results[i] = resume_grid_walk(*p,c,grid,*batch,query,walk,p->features,limit,state);
                if (results[i].status != 1u) break;
                if (limit == grid_completion_limit) return fail("CPU grid walk exceeded the final step limit");
                limit = std::min(grid_completion_limit,limit+std::min(limit*2/3,grid_dispatch_limit));
            }
            continue;
        }
        results[i] = one_walk(*p,xy,c,grid,*batch,i,p->features);
        if (p->max_steps != 32768 || results[i].status != 1u) continue;
        const DUInt query = i/batch->walks, walk = i%batch->walks+batch->first_walk;
        for (DUInt limit = p->max_steps*4; results[i].status == 1u && limit <= (1u<<23); limit *= 4)
            results[i] = indexed_walk(*p,xy,c,grid,*batch,query,walk,p->features,limit);
        if (results[i].status == 1u) return fail("CPU tail walk exceeded the final replay limit");
    }
    return 0;
}

int darcy_cpu_walks(const DarcyProblem *p, const DarcyPoint *xy, const float *c,
                    const DarcyBatch *batch, DarcyWalk *results) {
    return cpu_walks(p,xy,c,nullptr,batch,results);
}

int darcy_cpu_grid_walks(const DarcyProblem *p, const DarcyPoint *xy, const float *c, const float *grid,
                         const DarcyBatch *batch, DarcyWalk *results) {
    return cpu_walks(p,xy,c,grid,batch,results);
}

int darcy_spline_eval(const DarcyProblem *p, const float *c, const DarcySplineQuery *queries,
                      DUInt count, DarcySplineValue *output) {
    @autoreleasepool {
        const Input input[] = {{p,sizeof(*p)},{c,coeff_bytes(*p)},{queries,count*sizeof(*queries)}};
        return small_dispatch(@"darcy_spline_kernel",input,3,count,output,count*sizeof(*output));
    }
}

void *darcy_prepare_grid(const DarcyProblem *p, const DarcyPoint *xy, const float *c, const float *grid,
                          DUInt queries) {
    @autoreleasepool {
        auto prepared = std::make_unique<Prepared>();
        if (prepared->init(*p,xy,c,queries,grid)) return nullptr;
        return prepared.release();
    }
}

void *darcy_prepare(const DarcyProblem *p, const DarcyPoint *xy, const float *c, DUInt queries) {
    return darcy_prepare_grid(p,xy,c,nullptr,queries);
}

void darcy_release(void *prepared) { delete static_cast<Prepared *>(prepared); }

int darcy_run_prepared(void *prepared, const DarcyBatch *params, DarcyWalk *output,
                       double *gpu_seconds, DUInt *resubmitted) {
    @autoreleasepool {
        return static_cast<Prepared *>(prepared)->run(*params,output,gpu_seconds,resubmitted);
    }
}

int darcy_metal_walks(const DarcyProblem *p, const DarcyPoint *xy, const float *c,
                      const DarcyBatch *params, DarcyWalk *output) {
    @autoreleasepool {
        Prepared prepared;
        if (prepared.init(*p,xy,c,params->queries)) return 1;
        return prepared.run(*params,output,nullptr,nullptr);
    }
}

void darcy_sor(const DarcyStencilView *a, const double *rhs, double *padded, int sweeps,
                double omega, int reverse) {
    sor_sweeps(*a,rhs,padded,sweeps,omega,reverse != 0);
}

void darcy_stencil_product(const DarcyStencilView *view, const double *u, double *output) {
    const DarcyStencilView &a = *view;
    const int n = a.n;
    for (int y = 0; y < n; ++y) {
        const int row = y*n;
        const double *c = u+row;
        const double *down = y ? c-n : c, *up = y+1 < n ? c+n : c;
        output[row] = a.diag[row]*c[0]-a.east[row]*c[1]-a.north[row]*up[0]-a.south[row]*down[0];
        for (int x = 1; x < n-1; ++x) {
            const int i = row+x;
            output[i] = a.diag[i]*c[x]-a.east[i]*c[x+1]-a.west[i]*c[x-1]
                       -a.north[i]*up[x]-a.south[i]*down[x];
        }
        const int x = n-1, i = row+x;
        output[i] = a.diag[i]*c[x]-a.west[i]*c[x-1]-a.north[i]*up[x]-a.south[i]*down[x];
    }
}

void darcy_mg_apply(const DarcyStencilView *a, int levels, int mask, int sweeps, const double *coarse_inverse,
                    const double *rhs, double *workspace, double *output) {
    const double *u = mg_cycle(a,levels,mask,sweeps,coarse_inverse,rhs,workspace);
    for (int i = 0; i < a->n; ++i)
        std::memcpy(output+i*a->n,u+(i+1)*(a->n+2)+1,a->n*sizeof(double));
}
