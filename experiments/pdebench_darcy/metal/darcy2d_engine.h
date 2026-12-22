#ifndef DARCY2D_ENGINE_H
#define DARCY2D_ENGINE_H

#ifdef __METAL_VERSION__
using DUInt = uint;
#else
#include <cstdint>
using DUInt = uint32_t;
#endif

struct DarcyProblem {
    float x[9], y[9], a[64];
    float forcing[64][12];
    float wall[64][4][6];
    float beta, eps, eps_interface;
    DUInt mx, my, dirichlet_mask, max_steps, sx, sy, features;
};

struct DarcyPoint { float x, y; };
struct DarcyBatch { DUInt queries, walks, seed_lo, seed_hi, stream, first_walk; };
struct DarcyWalk { float base, control; DUInt steps, status; };
struct DarcyRetry { DUInt query, walk; };
struct DarcyGridState {
    float x, y, base, surr, initial;
    DUInt steps, move_block, move_lane, draw_block;
};
struct DarcySplineQuery { float x, y; DUInt ix, iy; };
struct DarcySplineValue { float value, dx, dy, laplacian; };
struct DarcyPhilox { DUInt a, b, c, d, k0, k1; };

enum DarcyFeatures : DUInt {
    DarcyControl = 1u, DarcyContinuous = 2u, DarcyConstantSource = 4u,
    DarcyZeroWalls = 8u, DarcyAllD = 16u, DarcyGrid = 32u,
};

// All offsets use 32-bit words. Permeability is followed by integer box
// half-widths, vertex clearances (including outer vertices), edge records,
// and per-wall forcing coefficients in tangential cell order.
struct DarcyGridLayout {
    int boxes, vertices, vertical, horizontal, walls, clearance, lines;
    DarcyGridLayout(int n) {
        boxes = n*n;
        vertices = 2*boxes;
        vertical = vertices+(n+1)*(n+1);
        horizontal = vertical+4*n*(n-1);
        walls = horizontal+4*n*(n-1);
        clearance = walls+24*n;
        lines = clearance+1+12*n;
    }
};

#ifndef __METAL_VERSION__
struct DarcyStencilView {
    const double *east, *west, *north, *south, *diag, *inverse;
    int n;
};

extern "C" {
const char *darcy_last_error();
int darcy_device(char *name, DUInt capacity, DUInt *cores, DUInt *width);
int darcy_philox_words(const DarcyPhilox *, DUInt count, DUInt *output, int gpu);
int darcy_cpu_walks(const DarcyProblem *, const DarcyPoint *, const float *, const DarcyBatch *, DarcyWalk *);
int darcy_grid_geometry(DUInt n, DUInt mask, const float *a, const float *walls, float *geometry);
int darcy_cpu_grid_walks(const DarcyProblem *, const DarcyPoint *, const float *, const float *,
                        const DarcyBatch *, DarcyWalk *);
int darcy_metal_walks(const DarcyProblem *, const DarcyPoint *, const float *, const DarcyBatch *, DarcyWalk *);
void *darcy_prepare(const DarcyProblem *, const DarcyPoint *, const float *, DUInt queries);
void *darcy_prepare_grid(const DarcyProblem *, const DarcyPoint *, const float *, const float *, DUInt queries);
void darcy_release(void *);
int darcy_run_prepared(void *, const DarcyBatch *, DarcyWalk *, double *gpu_seconds, DUInt *resubmitted);
int darcy_spline_eval(const DarcyProblem *, const float *, const DarcySplineQuery *, DUInt, DarcySplineValue *);
void darcy_sor(const DarcyStencilView *, const double *rhs, double *padded, int sweeps, double omega, int reverse);
void darcy_stencil_product(const DarcyStencilView *, const double *u, double *output);
void darcy_mg_apply(const DarcyStencilView *, int levels, int mask, int sweeps, const double *coarse_inverse,
                    const double *rhs, double *workspace, double *output);
}
#endif
#endif
