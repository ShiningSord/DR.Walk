#ifndef ICML3D_ENGINE_H
#define ICML3D_ENGINE_H

#ifdef __METAL_VERSION__
typedef uint I3UInt;
#else
#include <stdint.h>
typedef uint32_t I3UInt;
#endif

#define I3_START_POINTS 0u
#define I3_START_BOX_FACES 1u

#define I3_BC_ROBIN 0u
#define I3_BC_NEUMANN 1u
#define I3_BC_DIRICHLET 2u

#define I3_FEAT_SOLID_MESH 1u
#define I3_FEAT_VOL_SOURCE 2u
#define I3_FEAT_ROBIN_GRID 4u
#define I3_FEAT_SPLINE 8u

#define I3_MAX_STENCIL 4u

typedef struct {
    float lower[3];
    int left;           // -1 - triangle index at a leaf
    float upper[3];
    int right;
} I3Node;

typedef struct {
    float a[3];
    float b[3];
    float c[3];
    float n[3];         // precomputed unit outward-from-object normal = normalize(cross(b-a, c-a))
    int adjacent[3];    // adjacent triangle index for edges (a,b), (b,c), (c,a), or -1
    I3UInt bc_type;     // I3_BC_ROBIN (0), I3_BC_NEUMANN (1), or I3_BC_DIRICHLET (2)
} I3Triangle;

typedef struct {
    float point[3];
    I3UInt id;          // stable Philox query ID
} I3Point;

typedef struct {
    float box_lo[3];
    float box_hi[3];

    float sigma;        // homogeneous screening coefficient (k = 1.0, lam = sqrt(sigma))
    float q_I;          // permeable volumetric source strength inside src mesh I
    float h_C;          // Robin transfer coefficient on C
    float u_C;          // Robin ambient target on C (0 in adjoint)
    float g_N;          // Pure Neumann outward flux d_{n_Omega} u = g_N on M (0 in adjoint)
    float g_D;          // Dirichlet value u = g_D on L (0 in adjoint)
    float beta_box;     // outer box Robin coefficient
    float outer_value;  // outer box ambient value (0)

    float eps_box;
    float eps_dir;
    float flat_radius_box;
    float flat_radius_obj;
    float rr_threshold;

    I3UInt max_steps;
    I3UInt face_ru[6];
    I3UInt face_rv[6];
    I3UInt face_offset[6];
    I3UInt total_cells;
    I3UInt control_flags; // bit 0: center Dirichlet shell CV at x; bit 1: analytic Neumann flux reward
} I3Problem;

typedef struct {
    I3UInt queries;
    I3UInt walks;
    I3UInt walk_offset;
    I3UInt seed_lo;
    I3UInt seed_hi;
    I3UInt stream;
    I3UInt cell_offset;
    I3UInt solid_nodes;
    I3UInt solid_triangles;
    I3UInt src_nodes;
    I3UInt src_triangles;
    I3UInt tiles;
    I3UInt tile_walks;
    I3UInt start_mode;
} I3Batch;

typedef struct {
    float sum_y;
    float sum_yy;
    I3UInt total_steps;
    I3UInt truncations;
    I3UInt bad_weights;
    I3UInt pad;
} I3Moments;

typedef struct {
    I3UInt counter[4];
    I3UInt key[2];
} I3PhiloxInput;

typedef struct {
    float points[I3_MAX_STENCIL][3];
    float weights[I3_MAX_STENCIL];
    I3UInt count;       // 1..I3_MAX_STENCIL
    I3UInt id;          // shared Philox query ID for CRN pairing
} I3Stencil;

typedef struct {
    float origin[3];
    float limit;
    float direction[3];
    int ignore_tri;
} I3RayQuery;

typedef struct {
    float x_lo, x_hi;
    float y_lo, y_hi;
    float z_lo, z_hi;
    I3UInt nx, ny, nz;
    float level;        // DC shift for FP32 evaluation accuracy
    I3UInt pad0, pad1;
} I3Spline;

typedef struct {
    float sum_y, sum_c, sum_yy, sum_cc, sum_dd; // d = y - c preserves FP32 cancellation accuracy
    I3UInt total_steps, truncations, bad_weights;
} I3CVMoments;

#ifndef __METAL_VERSION__
#ifdef __cplusplus
extern "C" {
#endif

const char *icml3d_last_error(void);
int icml3d_device_info(char *name, I3UInt capacity);
int icml3d_philox(const I3PhiloxInput *queries, I3UInt count, I3UInt *output, int cpu);
int icml3d_contains(const I3Node *nodes, I3UInt node_count, const I3Triangle *triangles,
                    I3UInt triangle_count, const I3Point *points, I3UInt count,
                    I3UInt *output, int cpu);
int icml3d_ray_dist(const I3Node *nodes, I3UInt node_count, const I3Triangle *triangles,
                    I3UInt triangle_count, const I3RayQuery *queries, I3UInt count,
                    float *output, int cpu);
int icml3d_signed_dist(const I3Node *nodes, I3UInt node_count, const I3Triangle *triangles,
                       I3UInt triangle_count, const float *points, I3UInt count,
                       float *out_sdf, int cpu);
int icml3d_spline_eval(const I3Spline *spline, const float *coeff, I3UInt coeff_count,
                       const float *points, I3UInt count, float *out_5f, int cpu);

// moments is [queries, 5] doubles: [sum_y, sum_yy, total_steps, truncations, bad_weights].
int icml3d_walks(const I3Problem *problem, const I3Batch *batch, const I3Point *points,
                 const I3Node *solid_nodes, const I3Triangle *solid_tris,
                 const I3Node *src_nodes, const I3Triangle *src_tris,
                 const float *robin_grid, double *moments, int cpu);

int icml3d_stencil_walks(const I3Problem *problem, const I3Batch *batch,
                         const I3Stencil *stencils,
                         const I3Node *solid_nodes, const I3Triangle *solid_tris,
                         const I3Node *src_nodes, const I3Triangle *src_tris,
                         const float *robin_grid, double *moments, int cpu);

// moments_8d is [queries, 8] doubles:
// [sum_y, sum_c, sum_yy, sum_cc, sum_yc, total_steps, truncations, bad_weights].
int icml3d_cv_walks(const I3Problem *problem, const I3Batch *batch, const I3Point *points,
                    const I3Node *solid_nodes, const I3Triangle *solid_tris,
                    const I3Node *src_nodes, const I3Triangle *src_tris,
                    const float *robin_grid, const I3Spline *spline, const float *coeff,
                    I3UInt coeff_count, double *moments_8d, int cpu);

int icml3d_cv_stencil_walks(const I3Problem *problem, const I3Batch *batch,
                            const I3Stencil *stencils,
                            const I3Node *solid_nodes, const I3Triangle *solid_tris,
                            const I3Node *src_nodes, const I3Triangle *src_tris,
                            const float *robin_grid, const I3Spline *spline, const float *coeff,
                            I3UInt coeff_count, double *moments_8d, int cpu);

#ifdef __cplusplus
}
#endif
#endif
#endif
