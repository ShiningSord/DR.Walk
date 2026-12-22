#ifndef HEATSINK_ENGINE_H
#define HEATSINK_ENGINE_H

#ifdef __METAL_VERSION__
typedef uint HSUInt;
#else
#include <stdint.h>
typedef uint32_t HSUInt;
#endif

#define HS_FEAT_MACROS 1u
#define HS_FEAT_BOT_GRID 2u
#define HS_FEAT_SPLINE 4u

#define HS_MAX_STENCIL 4u

typedef struct {
    float lower[3];
    int left;           // -1 - triangle index at a leaf
    float upper[3];
    int right;
} HSNode;

typedef struct {
    float a[3];
    float b[3];
    float c[3];
    float n[3];         // unit inward-into-copper normal (-n_Omega), n.z < 0
    int adjacent[3];    // adjacent triangle index for edges (a,b), (b,c), (c,a), or -1
    HSUInt pad;
} HSTriangle;

typedef struct {
    float point[3];
    HSUInt id;          // stable Philox query ID
} HSPoint;

typedef struct {
    float points[HS_MAX_STENCIL][3];
    float weights[HS_MAX_STENCIL];
    HSUInt count;       // 1..HS_MAX_STENCIL
    HSUInt id;          // shared Philox query ID for CRN pairing
} HSStencil;

typedef struct {
    float origin[3];
    float limit;
    float direction[3];
    int ignore_tri;
} HSRayQuery;

typedef struct {
    float x0;
    float x1;
    float y0;
    float y1;
    float flux_norm;    // dimensionless bottom Neumann flux d_n u = (L / k_Cu) * q''
    float pad0;
    float pad1;
    float pad2;
} HSMacro;

typedef struct {
    float x_lo;
    float x_hi;
    float y_lo;
    float y_hi;
    float z_lo;
    float z_hi;
    HSUInt nx;
    HSUInt ny;
    HSUInt nz;
    float level;        // DC shift for FP32 cancellation precision
    HSUInt pad0;
    HSUInt pad1;
} HSSpline;

typedef struct {
    float lx;
    float ly;
    float z_hi;
    float mu_top;       // dimensionless Robin coeff h_top * L / k_Cu

    float eps_box;
    float flat_radius_bot;
    float flat_radius_top;
    float rr_threshold;

    HSUInt n_macros;
    HSUInt bot_res_x;
    HSUInt bot_res_y;
    HSUInt max_steps;

    HSUInt pad0;
    HSUInt pad1;
    HSUInt pad2;
    HSUInt pad3;
} HSProblem;

typedef struct {
    HSUInt queries;
    HSUInt walks;
    HSUInt walk_offset;
    HSUInt seed_lo;
    HSUInt seed_hi;
    HSUInt stream;
    HSUInt nodes;
    HSUInt triangles;
    HSUInt tiles;
    HSUInt tile_walks;
    HSUInt pad0;
    HSUInt pad1;
} HSBatch;

typedef struct {
    float sum_y;
    float sum_yy;
    HSUInt total_steps;
    HSUInt truncations;
    HSUInt bad_weights;
    HSUInt pad;
} HSMoments;

typedef struct {
    float sum_y;
    float sum_c;
    float sum_yy;
    float sum_cc;
    float sum_dd;       // d = y - c preserves FP32 cancellation accuracy
    HSUInt total_steps;
    HSUInt truncations;
    HSUInt bad_weights;
} HSCVMoments;

typedef struct {
    HSUInt counter[4];
    HSUInt key[2];
} HSPhiloxInput;

#ifndef __METAL_VERSION__
#ifdef __cplusplus
extern "C" {
#endif

const char *hs_last_error(void);
int hs_device_info(char *name, HSUInt capacity);
int hs_philox(const HSPhiloxInput *queries, HSUInt count, HSUInt *output, int cpu);
int hs_ray_dist(const HSNode *nodes, HSUInt node_count, const HSTriangle *triangles,
                HSUInt triangle_count, const HSRayQuery *queries, HSUInt count,
                float *output, int cpu);
int hs_spline_eval(const HSSpline *spline, const float *coeff, HSUInt coeff_count,
                   const float *points, HSUInt count, float *out_5f, int cpu);

// moments: [queries, 5] doubles [sum_y, sum_yy, total_steps, truncations, bad_weights]
int hs_walks(const HSProblem *problem, const HSBatch *batch, const HSPoint *points,
             const HSNode *nodes, const HSTriangle *triangles,
             const HSMacro *macros, const float *bot_grid,
             double *moments, int cpu);

int hs_stencil_walks(const HSProblem *problem, const HSBatch *batch, const HSStencil *stencils,
                     const HSNode *nodes, const HSTriangle *triangles,
                     const HSMacro *macros, const float *bot_grid,
                     double *moments, int cpu);

// moments_8d: [queries, 8] doubles [sum_y, sum_c, sum_yy, sum_cc, sum_yc, total_steps, truncations, bad_weights]
int hs_cv_walks(const HSProblem *problem, const HSBatch *batch, const HSPoint *points,
                const HSNode *nodes, const HSTriangle *triangles,
                const HSMacro *macros, const float *bot_grid,
                const HSSpline *spline, const float *coeff, HSUInt coeff_count,
                double *moments_8d, int cpu);

int hs_cv_stencil_walks(const HSProblem *problem, const HSBatch *batch, const HSStencil *stencils,
                        const HSNode *nodes, const HSTriangle *triangles,
                        const HSMacro *macros, const float *bot_grid,
                        const HSSpline *spline, const float *coeff, HSUInt coeff_count,
                        double *moments_8d, int cpu);

#ifdef __cplusplus
}
#endif
#endif
#endif
