#ifndef EIT2D_ENGINE_H
#define EIT2D_ENGINE_H

#ifdef __METAL_VERSION__
using EitUInt = uint;
#else
#include <stdint.h>
typedef uint32_t EitUInt;
#endif

typedef struct EitPhilox { EitUInt a, b, c, d, k0, k1; } EitPhilox;
typedef struct EitPoint { float x, y; } EitPoint;
typedef struct EitEdge { float line, lo, hi; EitUInt axis, minus, plus; } EitEdge;
typedef struct EitRange { EitUInt offset, count; } EitRange;

enum EitFeatures { EitControl = 1u, EitManufactured = 2u };

typedef struct EitProblem {
    EitUInt grid, max_steps, features, lookup_size;
    float eps_interface, eps_electrode, max_mu;
    float mu[32];
    // Optional independent manufactured field c + ax + by, with separate x slopes.
    float slope_minus, slope_plus, slope_y, intercept;
} EitProblem;

typedef struct EitBatch {
    EitUInt queries, walks, streams, first_stream, first_walk, seed_lo, seed_hi, partials;
} EitBatch;

#ifndef __METAL_VERSION__
typedef struct EitStats { double gpu_seconds; uint64_t total_steps, truncated_walks; } EitStats;

#ifdef __cplusplus
extern "C" {
#endif
const char *eit_last_error(void);
int eit_device(char *name, EitUInt capacity, EitUInt *tmem, EitUInt *simd_width);
int eit_philox_words(const EitPhilox *, EitUInt count, EitUInt *output, int gpu);

// All inputs are float32. Sigma is [y,x]. Lookup is [normal axis, grid
// line, tangential sample, 32]. Control is [(G+1),(G+1),32].
// Means are [stream,query,field,dimension,32], field 0=base, 1=centered
// control when enabled. Optional projection is [query,dimension,32]
// and raw output is [stream,query,walk,2] in base/control order.
int eit_metal_point_walks(const EitProblem *, const EitPoint *, const float *sigma,
                         const float *lookup, const float *control, const EitBatch *,
                         const float *projection, float *means, float *raw, EitStats *);
int eit_metal_grad_walks(const EitProblem *, const EitPoint *, const float *sigma,
                        const float *lookup, const float *control, const EitBatch *,
                        const float *projection, float *means, float *raw, EitStats *);
#ifdef __cplusplus
}
#endif
#endif
#endif
