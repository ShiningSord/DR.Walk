#ifndef ROBIN3D_ENGINE_H
#define ROBIN3D_ENGINE_H

#ifdef __METAL_VERSION__
typedef uint R3UInt;
#else
#include <stdint.h>
typedef uint32_t R3UInt;
#endif

#define R3_DOMAIN_BOX 0u
#define R3_DOMAIN_SPHERE 1u
#define R3_START_POINTS 0u
#define R3_START_BOX_FACES 1u

#define R3_FEAT_MESH 1u
#define R3_FEAT_INTERFACE 2u
#define R3_FEAT_SPHERE_DOMAIN 4u
#define R3_FEAT_ROBIN_GRID 8u
#define R3_FEAT_SPLINE 16u

#define R3_MAX_STENCIL 4u

typedef struct {
    float lower[3];
    int left;           // -1 - triangle index at a leaf
    float upper[3];
    int right;
} R3Node;

typedef struct {
    float a[3];
    float b[3];
    float c[3];
    float n[3];         // precomputed unit outward-from-cow normal = normalize(cross(b-a, c-a))
    int adjacent[3];    // adjacent triangle index for edges (a,b), (b,c), (c,a), or -1
    R3UInt pad;
} R3Triangle;

typedef struct {
    float point[3];
    R3UInt id;          // stable Philox query ID
} R3Point;

typedef struct {
    float box_lo[3];
    float box_hi[3];

    float z_int;
    float k1;
    float k2;
    float sigma_tilde;

    float cyl_cx;
    float cyl_cy;
    float cyl_r;
    float cyl_z_lo;
    float cyl_z_hi;
    float q_cyl;

    float h_cow;
    float u_cow;
    float beta_box;
    float outer_value;

    float inner_radius;
    float outer_radius;

    float eps_box;
    float eps_int;
    float eps_inner;
    float flat_radius_box;
    float flat_radius_cow;
    float rr_threshold;

    R3UInt domain;
    R3UInt has_interface;
    R3UInt has_inner_sphere;
    R3UInt max_steps;
    R3UInt face_res_u;
    R3UInt face_res_v;
} R3Problem;

typedef struct {
    R3UInt queries;
    R3UInt walks;
    R3UInt walk_offset;
    R3UInt seed_lo;
    R3UInt seed_hi;
    R3UInt stream;
    R3UInt cell_offset;
    R3UInt nodes;
    R3UInt triangles;
    R3UInt tiles;
    R3UInt tile_walks;
    R3UInt start_mode;
} R3Batch;

typedef struct {
    float sum_y;
    float sum_yy;
    R3UInt total_steps;
    R3UInt truncations;
    R3UInt bad_weights;
    R3UInt pad;
} R3Moments;

typedef struct {
    R3UInt counter[4];
    R3UInt key[2];
} R3PhiloxInput;

typedef struct {
    float points[R3_MAX_STENCIL][3];
    float weights[R3_MAX_STENCIL];
    R3UInt count;       // 1..R3_MAX_STENCIL
    R3UInt id;          // shared Philox query ID for CRN pairing
} R3Stencil;

typedef struct {
    float origin[3];
    float limit;
    float direction[3];
    int ignore_tri;
} R3RayQuery;

typedef struct {
    float x_lo, x_hi;
    float y_lo, y_hi;
    float z_lo[2], z_hi[2];
    R3UInt nx, ny, nz[2];
    R3UInt offset[2];   // float offset into coeff buffer for layer 0 & layer 1
    float level;        // shared DC shift across both layers for exact FP32 trace continuity
    R3UInt pad;
} R3Spline2;

typedef struct {
    float sum_y, sum_c, sum_yy, sum_cc, sum_dd; // d = y - c preserves FP32 cancellation accuracy
    R3UInt total_steps, truncations, bad_weights;
} R3CVMoments;

#ifndef __METAL_VERSION__
#ifdef __cplusplus
extern "C" {
#endif

const char *robin3d_last_error(void);
int robin3d_device_info(char *name, R3UInt capacity);
int robin3d_philox(const R3PhiloxInput *queries, R3UInt count, R3UInt *output, int cpu);
int robin3d_contains(const R3Node *nodes, R3UInt node_count, const R3Triangle *triangles,
                     R3UInt triangle_count, const R3Point *points, R3UInt count,
                     R3UInt *output, int cpu);
int robin3d_ray_dist(const R3Node *nodes, R3UInt node_count, const R3Triangle *triangles,
                     R3UInt triangle_count, const R3RayQuery *queries, R3UInt count,
                     float *output, int cpu);

// moments is an array of [queries, 5] doubles:
// [sum_y, sum_yy, total_steps, truncations, bad_weights].
// robin_grid is optional (NULL when unused); when non-NULL it holds
// 6 * face_res_u * face_res_v floats in (face, iu, iv) order representing e_box(y).
int robin3d_walks(const R3Problem *problem, const R3Batch *batch, const R3Point *points,
                  const R3Node *nodes, const R3Triangle *triangles,
                  const float *robin_grid, double *moments, int cpu);

// Paired CRN linear combination sum_{j=0}^{count-1} weights[j] * y(points[j]).
// moments is [queries, 5] doubles: [sum_d, sum_dd, total_steps, truncations, bad_weights].
int robin3d_stencil_walks(const R3Problem *problem, const R3Batch *batch,
                          const R3Stencil *stencils, const R3Node *nodes,
                          const R3Triangle *triangles, const float *robin_grid,
                          double *moments, int cpu);

// Evaluate 2-layer cubic B-spline: out_5f is [count, 5] floats [val, dx, dy, dz, lap].
int robin3d_spline_eval(const R3Spline2 *spline, const float *coeff, R3UInt coeff_count,
                        const float *points, const R3UInt *layers, R3UInt count,
                        float *out_5f, int cpu);

// Exact signed Euclidean distance to watertight mesh (< 0 inside, > 0 outside).
int robin3d_signed_dist(const R3Node *nodes, R3UInt node_count, const R3Triangle *triangles,
                        R3UInt triangle_count, const float *points, R3UInt count,
                        float *out_sdf, int cpu);

// Control-variate walks: moments_8d is [queries, 8] doubles:
// [sum_y, sum_c, sum_yy, sum_cc, sum_yc, total_steps, truncations, bad_weights].
int robin3d_cv_walks(const R3Problem *problem, const R3Batch *batch, const R3Point *points,
                     const R3Node *nodes, const R3Triangle *triangles,
                     const float *robin_grid, const R3Spline2 *spline, const float *coeff,
                     R3UInt coeff_count, double *moments_8d, int cpu);

// Paired CRN stencil control-variate walks (y = sum w_j y_j, c = sum w_j c_j).
// moments_8d is [queries, 8] doubles:
// [sum_y, sum_c, sum_yy, sum_cc, sum_yc, total_steps, truncations, bad_weights].
int robin3d_cv_stencil_walks(const R3Problem *problem, const R3Batch *batch,
                             const R3Stencil *stencils, const R3Node *nodes,
                             const R3Triangle *triangles, const float *robin_grid,
                             const R3Spline2 *spline, const float *coeff,
                             R3UInt coeff_count, double *moments_8d, int cpu);

#ifdef __cplusplus
}
#endif
#endif
#endif
