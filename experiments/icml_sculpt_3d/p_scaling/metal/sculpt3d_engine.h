#ifndef SCULPT3D_ENGINE_H
#define SCULPT3D_ENGINE_H

#ifdef __METAL_VERSION__
typedef uint S3UInt;
#else
#include <stdint.h>
typedef uint32_t S3UInt;
#endif

#define S3_CLOSEST 0u
#define S3_RAY 1u
#define S3_OFFSET 2u
#define S3_BOX 0u
#define S3_SPHERE 1u
#define S3_RADIAL_TRACE 1u
#define S3_EXPONENTIAL_TRACE 2u
#define S3_POINT_START 0u
#define S3_FACE_START 1u
#define S3_VOXEL_START 2u
#define S3_MAX_VOXEL_RES 1625u          // The flattened voxel ID must fit in uint32.

typedef struct {
    float lower[3];
    int left;                       // -1 - triangle index at a leaf
    float upper[3];
    int right;
} S3Node;

typedef struct {
    float a[3], b[3], c[3];
    S3UInt vertices[3];
} S3Triangle;

typedef struct {
    float point[3], limit;
    float direction[3];
    S3UInt mode;
    int triangle;                   // source triangle for an offset, or -1
} S3MeshQuery;

typedef struct {
    float point[3], distance;
    float normal[3];
    int triangle;
    float barycentric[3], ray_distance;
} S3MeshHit;

typedef struct {
    S3UInt nx, ny, nz, fields;       // sample counts, one ghost at either end
} S3Spline;

typedef struct {
    float k, sigma, h, epsilon;
    float flat_radius, ell, inner_radius, outer_radius;
    float inner_value, outer_value, frequency_y, frequency_z;
    S3UInt resolution, domain, trace, max_steps, voxel_res;
} S3Problem;

typedef struct {
    float point[3];
    S3UInt id;                       // stable Philox query ID
} S3Point;

typedef struct {
    S3UInt queries, walks, walk_offset, seed_lo, seed_hi, stream;
    S3UInt cell_offset, nodes, triangles, tiles, tile_walks, field;
} S3Batch;

typedef struct {
    float sum_y, sum_c, sum_yy, sum_cc, sum_yc;
    S3UInt steps, failures;
} S3Moments;

typedef struct {
    float y, c;
    S3UInt steps, failed;
} S3Sample;

typedef struct {
    S3UInt counter[4], key[2];
} S3PhiloxInput;

typedef struct {
    int triangle;                   // mesh-hit indicator and original triangle ID
    float b0, b1, dn;
} S3Splat;

#ifndef __METAL_VERSION__
#ifdef __cplusplus
extern "C" {
#endif

const char *sculpt3d_last_error(void);
int sculpt3d_device_info(char *name, S3UInt capacity);
int sculpt3d_philox(const S3PhiloxInput *queries, S3UInt count, S3UInt *output, int cpu);
int sculpt3d_lbvh(const S3Node *nodes, S3UInt node_count, const S3Triangle *triangles,
                  S3UInt triangle_count, const S3MeshQuery *queries, S3UInt count,
                  S3MeshHit *output, int cpu);
int sculpt3d_contains(const S3Node *nodes, S3UInt node_count, const S3Triangle *triangles,
                      S3UInt triangle_count, const S3Point *points, S3UInt count,
                      S3UInt *output, int cpu);
int sculpt3d_spline(const S3Spline *spline, const float *coefficients, S3UInt coefficient_count,
                    const S3Point *points, S3UInt count, float *output, int cpu);

// Supply point starts or voxel IDs. Box cells can also be indexed by cell_offset.
// Exactly one output must be supplied.
// The moments output is an array of [queries, 7] doubles in S3Moments field order.
int sculpt3d_walks(const S3Problem *problem, const S3Batch *batch, const S3Point *points,
                   const S3Node *nodes, const S3Triangle *triangles, const float *robin_grid,
                   const float *f_vol_grid,
                   const S3Spline *spline, const float *coefficients, S3UInt coefficient_count,
                   double *moments, S3Sample *samples, S3UInt start_mode, int weighted, int cpu);

// Native GPU walk and splat. Outputs one hit count per cell and a vertex gradient.
int sculpt3d_diffwos(const S3Problem *problem, const S3Batch *batch, const S3Node *nodes,
                     const S3Triangle *triangles, const float *reference, S3UInt vertex_count,
                     S3UInt *counts, double *gradient, int cpu);
// Voxel counts include starts inside the solid, which contribute no splat.
int sculpt3d_diffwos_vol(const S3Problem *problem, const S3Batch *batch, const S3Node *nodes,
                         const S3Triangle *triangles, const S3UInt *voxel_ids, const float *weights,
                         const float *reference, S3UInt vertex_count, S3UInt *counts,
                         double *gradient, int cpu);

#ifdef __cplusplus
}
#endif
#endif
#endif
