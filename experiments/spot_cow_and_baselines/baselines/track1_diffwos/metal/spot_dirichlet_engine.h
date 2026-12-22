#ifndef SPOT_DIRICHLET_ENGINE_H
#define SPOT_DIRICHLET_ENGINE_H

#ifdef __METAL_VERSION__
typedef uint SDUInt;
#else
#include <stdint.h>
typedef uint32_t SDUInt;
#endif

#define SD_CLOSEST 0u
#define SD_RAY 1u
#define SD_OFFSET 2u
#define SD_POINT_START 0u
#define SD_FACE_START 1u

typedef struct {
    float lower[3];
    int left;                       // -1 - triangle index at a leaf
    float upper[3];
    int right;
} SDNode;

typedef struct {
    float a[3], b[3], c[3];
    SDUInt vertices[3];
} SDTriangle;

typedef struct {
    float point[3], limit;
    float direction[3];
    SDUInt mode;
    int triangle;                   // source triangle for an offset, or -1
} SDMeshQuery;

typedef struct {
    float point[3], distance;
    float normal[3];
    int triangle;
    float barycentric[3], ray_distance;
} SDMeshHit;

typedef struct {
    float box_half[3];              // anisotropic domain [-hx, hx] x [-hy, hy] x [-hz, hz]
    SDUInt nx, ny, nz, fields;      // sample counts, one ghost at either end
    SDUInt pad;
} SDSpline;

typedef struct {
    float box_half[3];              // anisotropic outer Robin box half-extents
    float k, sigma, h, epsilon;
    float flat_radius, ell, inner_value;
    SDUInt resolution, max_steps;
} SDProblem;

typedef struct {
    float point[3];
    SDUInt id;
} SDPoint;

typedef struct {
    SDUInt queries, walks, walk_offset, seed_lo, seed_hi, stream;
    SDUInt cell_offset, nodes, triangles, tiles, tile_walks, field;
} SDBatch;

typedef struct {
    float sum_y, sum_c, sum_yy, sum_cc, sum_yc;
    SDUInt steps, failures;
} SDMoments;

typedef struct {
    float y, c;
    SDUInt steps, failed;
} SDSample;

typedef struct {
    int triangle;
    float b0, b1, dn;
} SDSplat;

#ifndef __METAL_VERSION__
#ifdef __cplusplus
extern "C" {
#endif

const char *sd_last_error(void);
int sd_device_info(char *name, SDUInt capacity);
int sd_lbvh(const SDProblem *problem, const SDNode *nodes, SDUInt node_count, const SDTriangle *triangles,
            SDUInt triangle_count, const SDMeshQuery *queries, SDUInt count,
            SDMeshHit *output, int cpu);
int sd_contains(const SDNode *nodes, SDUInt node_count, const SDTriangle *triangles,
                SDUInt triangle_count, const SDPoint *points, SDUInt count,
                SDUInt *output, int cpu);
int sd_spline(const SDSpline *spline, const float *coefficients, SDUInt coefficient_count,
              const SDPoint *points, SDUInt count, float *output, int cpu);

// moments: [queries, 7] doubles in SDMoments order.
int sd_walks(const SDProblem *problem, const SDBatch *batch, const SDPoint *points,
             const SDNode *nodes, const SDTriangle *triangles, const float *robin_grid,
             const SDSpline *spline, const float *coefficients, SDUInt coefficient_count,
             double *moments, SDUInt start_mode, int weighted, int cpu);

// Faithful anisotropic-box DiffWoS (Miller et al. 2024a): Eq. 13 backward diff + Eq. 20 U-stat splat.
int sd_diffwos(const SDProblem *problem, const SDBatch *batch, const SDNode *nodes,
               const SDTriangle *triangles, const float *reference, SDUInt vertex_count,
               SDUInt *counts, double *gradient, int cpu);

#ifdef __cplusplus
}
#endif
#endif
#endif
