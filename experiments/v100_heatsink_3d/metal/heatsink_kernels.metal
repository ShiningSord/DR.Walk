// Compiled as MSL 3.1 at runtime and included by the single-thread C++ reference.
// Exact 3D Laplace Walk-on-Stars + Walkin' Robin + Cubic B-Spline Control Variates
// for sculpted copper heatsink domain Omega_H = [0, lx] x [0, ly] x [0, H(x, y)].

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define HS_CONST constant
#define HS_DEVICE device
#define HS_THREAD thread
using Vec = float3;
using Row = float4;
#else
#include <cmath>
#define HS_CONST
#define HS_DEVICE
#define HS_THREAD
using std::cos;
using std::fabs;
using std::floor;
using std::isfinite;
using std::sin;
using std::sqrt;

struct Vec {
    float x, y, z;
    Vec() : x(0), y(0), z(0) {}
    explicit Vec(float value) : x(value), y(value), z(value) {}
    Vec(float a, float b, float c) : x(a), y(b), z(c) {}
    float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
    float &operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }
    Vec operator+(Vec v) const { return Vec(x + v.x, y + v.y, z + v.z); }
    Vec operator-(Vec v) const { return Vec(x - v.x, y - v.y, z - v.z); }
    Vec operator-() const { return Vec(-x, -y, -z); }
    Vec operator*(float a) const { return Vec(x * a, y * a, z * a); }
    Vec operator/(float a) const { return Vec(x / a, y / a, z / a); }
};

static inline float dot(Vec a, Vec b) { return (a.x * b.x + a.y * b.y) + a.z * b.z; }
static inline Vec cross(Vec a, Vec b) {
    return Vec(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

struct Row {
    float v[4];
    Row() : v{0, 0, 0, 0} {}
    explicit Row(float a) : v{a, a, a, a} {}
    Row(float a, float b, float c, float d) : v{a, b, c, d} {}
    float operator[](int i) const { return v[i]; }
    float &operator[](int i) { return v[i]; }
    Row operator-(const Row &o) const { return Row(v[0] - o.v[0], v[1] - o.v[1], v[2] - o.v[2], v[3] - o.v[3]); }
    Row operator*(float s) const { return Row(v[0] * s, v[1] * s, v[2] * s, v[3] * s); }
};

static inline float dot(const Row &a, const Row &b) {
    return (a.v[0] * b.v[0] + a.v[1] * b.v[1]) + (a.v[2] * b.v[2] + a.v[3] * b.v[3]);
}
static inline HSUInt mulhi(HSUInt a, HSUInt b) { return HSUInt((uint64_t(a) * b) >> 32); }
#endif

static HS_CONST const float hs_pi = 3.14159265358979323846f;
static HS_CONST const float hs_huge = 3.4028234663852886e38f;

static inline float lower(float a, float b) { return a < b ? a : b; }
static inline float higher(float a, float b) { return a > b ? a : b; }
static inline float clip(float x, float lo, float hi) { return lower(hi, higher(lo, x)); }
static inline float norm(Vec x) { return sqrt(dot(x, x)); }
static inline Vec unit(Vec x) { return x / norm(x); }

#define LOAD3(arr) Vec((arr)[0], (arr)[1], (arr)[2])

#ifdef __METAL_VERSION__
constant HSUInt hs_features [[function_constant(0)]];
#define HS_HAS(feat, expr) ((hs_features & (feat)) != 0u)
#else
#define HS_HAS(feat, expr) (expr)
#endif

static inline void kahan_add(HS_THREAD float &sum, HS_THREAD float &comp, float inc) {
#pragma clang fp contract(off)
    const float y = inc - comp;
    const float t = sum + y;
    comp = (t - sum) - y;
    sum = t;
}

static inline void philox4x32(HS_THREAD HSUInt *v, HSUInt key0, HSUInt key1) {
    HSUInt a = v[0], b = v[1], c = v[2], d = v[3];
    for (int round = 0; round < 10; ++round) {
        const HSUInt hi0 = mulhi(0xD2511F53u, a), hi1 = mulhi(0xCD9E8D57u, c);
        const HSUInt lo0 = 0xD2511F53u * a, lo1 = 0xCD9E8D57u * c;
        a = hi1 ^ b ^ key0;
        c = hi0 ^ d ^ key1;
        b = lo1;
        d = lo0;
        key0 += 0x9E3779B9u;
        key1 += 0xBB67AE85u;
    }
    v[0] = a; v[1] = b; v[2] = c; v[3] = d;
}

struct Random {
    HSUInt walk, query, key0, key1, stream, block = 0, next = 4;
    HSUInt words[4]{};

    float uniform() {
        if (next == 4) {
            words[0] = block++;
            words[1] = walk;
            words[2] = query;
            words[3] = stream;
            philox4x32(words, key0, key1);
            next = 0;
        }
        return (float(words[next++] >> 9) + 0.5f) * 0x1p-23f;
    }
};

static inline Vec sphere_direction(HS_THREAD Random &rng) {
    const float z = 2.0f * rng.uniform() - 1.0f;
    const float phi = 2.0f * hs_pi * rng.uniform();
    const float xy = sqrt(higher(0.0f, 1.0f - z * z));
    return Vec(xy * cos(phi), xy * sin(phi), z);
}

static inline float volume_fraction(HS_THREAD Random &rng) {
    const float a = rng.uniform(), b = rng.uniform(), c = rng.uniform();
    return higher(lower(a, b), lower(higher(a, b), c)); // Beta(2, 2)
}

// ---------------------------------------------------------------------------
// Box Geometry Helpers (5 Neumann planes: x=0, x=lx, y=0, y=ly, z=0)
// ---------------------------------------------------------------------------

static inline int first_tangent(int axis) { return axis == 0 ? 1 : 0; }
static inline int second_tangent(int axis) { return axis == 2 ? 1 : 2; }

static inline float box_face_dist(Vec x, Vec box_hi, int face) {
    const int axis = face / 2;
    return (face & 1) ? (box_hi[axis] - x[axis]) : x[axis];
}

static inline Vec on_box_face(Vec x, Vec box_hi, int face) {
    const int axis = face / 2;
    x[axis] = (face & 1) ? box_hi[axis] : 0.0f;
    return x;
}

static inline bool in_box_xy(Vec x, float lx, float ly) {
    return x.x >= 0.0f && x.x <= lx && x.y >= 0.0f && x.y <= ly;
}

static inline Vec clip_box_5(Vec x, Vec box_hi) {
    return Vec(clip(x.x, 0.0f, box_hi.x), clip(x.y, 0.0f, box_hi.y), clip(x.z, 0.0f, box_hi.z));
}

static inline Vec fold(Vec v, HSUInt active) {
    if (active & 3u) v.x = (active & 1u) ? fabs(v.x) : -fabs(v.x);
    if (active & 12u) v.y = (active & 4u) ? fabs(v.y) : -fabs(v.y);
    if (active & 16u) v.z = fabs(v.z);
    return v;
}

static inline float eval_bot_flux(HS_CONST const HSProblem &p,
                                  HS_DEVICE const HSMacro *macros,
                                  HS_DEVICE const float *bot_grid,
                                  float x,
                                  float y) {
    float val = 0.0f;
    if (HS_HAS(HS_FEAT_MACROS, (p.n_macros > 0u && macros != nullptr))) {
        for (HSUInt i = 0u; i < p.n_macros; ++i) {
            HS_DEVICE const HSMacro &m = macros[i];
            if (x >= m.x0 && x <= m.x1 && y >= m.y0 && y <= m.y1) {
                val += m.flux_norm;
            }
        }
    }
    if (HS_HAS(HS_FEAT_BOT_GRID, (bot_grid != nullptr && p.bot_res_x > 0u && p.bot_res_y > 0u))) {
        const float fx = x / p.lx;
        const float fy = y / p.ly;
        const HSUInt ix = HSUInt(clip(floor(fx * float(p.bot_res_x)), 0.0f, float(p.bot_res_x - 1u)));
        const HSUInt iy = HSUInt(clip(floor(fy * float(p.bot_res_y)), 0.0f, float(p.bot_res_y - 1u)));
        val += bot_grid[ix * p.bot_res_y + iy];
    }
    return val;
}

// ---------------------------------------------------------------------------
// Watertight LBVH Geometry, Closest Point, Ray, Star-Robin Radius
// ---------------------------------------------------------------------------

static inline float aabb_dist_sq(Vec x, HS_DEVICE const HSNode &node) {
    float d2 = 0.0f;
    for (int axis = 0; axis < 3; ++axis) {
        const float lo = node.lower[axis] - x[axis];
        const float hi = x[axis] - node.upper[axis];
        const float gap = higher(0.0f, higher(lo, hi));
        d2 += gap * gap;
    }
    return d2;
}

static inline float aabb_ray_near(Vec x, Vec v, HS_DEVICE const HSNode &node, float best) {
    float near = 0.0f, far = best;
    for (int axis = 0; axis < 3; ++axis) {
        const float lo = node.lower[axis] - x[axis];
        const float hi = node.upper[axis] - x[axis];
        if (v[axis] == 0.0f) {
            if (lo > 0.0f || hi < 0.0f) return hs_huge;
        } else {
            const float inv = 1.0f / v[axis];
            const float a = lo * inv, b = hi * inv;
            near = higher(near, lower(a, b));
            far = lower(far, higher(a, b));
            if (near > far) return hs_huge;
        }
    }
    return near;
}

static inline float segment_dist_sq(Vec x, Vec a, Vec b) {
    const Vec ab = b - a;
    const float denom = dot(ab, ab);
    const float t = denom > 0.0f ? clip(dot(x - a, ab) / denom, 0.0f, 1.0f) : 0.0f;
    const Vec d = (a + ab * t) - x;
    return dot(d, d);
}

static inline Vec triangle_closest_point(Vec x, Vec a, Vec b, Vec c) {
    const Vec ab = b - a, ac = c - a, ap = x - a;
    const float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return a;
    const Vec bp = x - b;
    const float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return b;
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float t = d1 / (d1 - d3);
        return a + ab * t;
    }
    const Vec cp = x - c;
    const float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return c;
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float t = d2 / (d2 - d6);
        return a + ac * t;
    }
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && d4 >= d3 && d5 >= d6) {
        const float t = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * t;
    }
    const Vec normal = cross(ab, ac);
    return x - normal * (dot(ap, normal) / dot(normal, normal));
}

struct Ray {
    Vec origin, direction;
    int i, j, k;
    float shear_i, shear_j, scale;

    Ray(Vec x, Vec v) : origin(x), direction(v) {
        k = fabs(v.x) > fabs(v.y) ? 0 : 1;
        if (fabs(v.z) > fabs(v[k])) k = 2;
        i = (k + 1) % 3;
        j = (i + 1) % 3;
        if (v[k] < 0.0f) { const int tmp = i; i = j; j = tmp; }
        scale = 1.0f / v[k];
        shear_i = v[i] * scale;
        shear_j = v[j] * scale;
    }

    Vec coordinates(Vec x) const {
        const Vec p = x - origin;
        return Vec(p[i] - shear_i * p[k], p[j] - shear_j * p[k], p[k] * scale);
    }
};

struct MeshRayHit {
    Vec point;
    float distance;
    float cos_angle;
    int triangle;
};

static inline bool triangle_ray(HS_THREAD const Ray &ray, Vec a, Vec b, Vec c, float t_min,
                                HS_THREAD float &t_out, HS_THREAD Vec &hit_point) {
#pragma clang fp contract(off)
    const Vec p = ray.coordinates(a), q = ray.coordinates(b), r = ray.coordinates(c);
    const float u = q.x * r.y - q.y * r.x;
    const float v = r.x * p.y - r.y * p.x;
    const float w = p.x * q.y - p.y * q.x;
    const float det = (u + v) + w;
    if (det == 0.0f || (lower(u, lower(v, w)) < 0.0f && higher(u, higher(v, w)) > 0.0f))
        return false;
    const float t = ((u * p.z + v * q.z) + w * r.z) / det;
    if (t < t_min) return false;
    const float inv_det = 1.0f / det;
    const float b0 = u * inv_det, b1 = v * inv_det, b2 = w * inv_det;
    hit_point = a * b0 + b * b1 + c * b2;
    t_out = t;
    return true;
}

static inline MeshRayHit mesh_ray_front(Vec x, Vec direction, float limit, int ignore_tri,
                                        HS_DEVICE const HSNode *nodes,
                                        HS_DEVICE const HSTriangle *triangles,
                                        HS_THREAD int *stack) {
    MeshRayHit result{Vec(0.0f), hs_huge, 0.0f, -1};
    float best = limit;
    if (aabb_ray_near(x, direction, nodes[0], best) > best) return result;
    const Ray ray(x, direction);
    const float t_min = ignore_tri >= 0 ? 1e-7f : 0.0f;
    int depth = 0, current = 0;
    for (;;) {
        HS_DEVICE const HSNode &node = nodes[current];
        if (node.left >= 0) {
            const float a = aabb_ray_near(x, direction, nodes[node.left], best);
            const float b = aabb_ray_near(x, direction, nodes[node.right], best);
            const float near = lower(a, b), far = higher(a, b);
            if (near <= best && near < hs_huge) {
                const bool left_first = a <= b;
                if (far <= best && far < hs_huge) stack[depth++] = left_first ? node.right : node.left;
                current = left_first ? node.left : node.right;
                continue;
            }
        } else {
            const int id = -1 - node.left;
            if (id != ignore_tri) {
                HS_DEVICE const HSTriangle &tri = triangles[id];
                const float cos_angle = -dot(LOAD3(tri.n), direction);
                if (cos_angle > 1e-7f) {
                    const Vec a = LOAD3(tri.a), b = LOAD3(tri.b), c = LOAD3(tri.c);
                    float t_hit = hs_huge;
                    Vec p_hit(0.0f);
                    if (triangle_ray(ray, a, b, c, t_min, t_hit, p_hit) &&
                        (t_hit < best || (t_hit == best && (result.triangle < 0 || id < result.triangle)))) {
                        best = t_hit;
                        result = {p_hit, t_hit, cos_angle, id};
                    }
                }
            }
        }
        do {
            if (!depth) return result;
            current = stack[--depth];
        } while (aabb_ray_near(x, direction, nodes[current], best) > best);
    }
}

static inline float mesh_ray_any(Vec x, Vec direction, float limit, int ignore_tri,
                                 HS_DEVICE const HSNode *nodes,
                                 HS_DEVICE const HSTriangle *triangles,
                                 HS_THREAD int *stack) {
    float best = limit;
    bool hit_any = false;
    if (aabb_ray_near(x, direction, nodes[0], best) > best) return hs_huge;
    const Ray ray(x, direction);
    const float t_min = ignore_tri >= 0 ? 1e-7f : 0.0f;
    int depth = 0, current = 0;
    for (;;) {
        HS_DEVICE const HSNode &node = nodes[current];
        if (node.left >= 0) {
            const float a = aabb_ray_near(x, direction, nodes[node.left], best);
            const float b = aabb_ray_near(x, direction, nodes[node.right], best);
            const float near = lower(a, b), far = higher(a, b);
            if (near <= best && near < hs_huge) {
                const bool left_first = a <= b;
                if (far <= best && far < hs_huge) stack[depth++] = left_first ? node.right : node.left;
                current = left_first ? node.left : node.right;
                continue;
            }
        } else {
            const int id = -1 - node.left;
            if (id != ignore_tri) {
                HS_DEVICE const HSTriangle &tri = triangles[id];
                const Vec a = LOAD3(tri.a), b = LOAD3(tri.b), c = LOAD3(tri.c);
                float t_hit = hs_huge;
                Vec p_hit(0.0f);
                if (triangle_ray(ray, a, b, c, t_min, t_hit, p_hit) && t_hit <= best) {
                    best = t_hit;
                    hit_any = true;
                }
            }
        }
        do {
            if (!depth) return hit_any ? best : hs_huge;
            current = stack[--depth];
        } while (aabb_ray_near(x, direction, nodes[current], best) > best);
    }
}

struct MeshClosest {
    Vec point;
    float distance;
    int triangle;
};

static inline MeshClosest mesh_closest_tri(Vec x, float max_R,
                                           HS_DEVICE const HSNode *nodes,
                                           HS_DEVICE const HSTriangle *triangles,
                                           HS_THREAD int *stack) {
    MeshClosest result{x, max_R, -1};
    float best2 = lower(hs_huge, max_R * max_R);
    if (aabb_dist_sq(x, nodes[0]) >= best2) return result;
    int depth = 0, current = 0;
    for (;;) {
        HS_DEVICE const HSNode &node = nodes[current];
        if (node.left >= 0) {
            const float a = aabb_dist_sq(x, nodes[node.left]);
            const float b = aabb_dist_sq(x, nodes[node.right]);
            const float near = lower(a, b), far = higher(a, b);
            if (near < best2) {
                const bool left_first = a <= b;
                if (far < best2) stack[depth++] = left_first ? node.right : node.left;
                current = left_first ? node.left : node.right;
                continue;
            }
        } else {
            const int id = -1 - node.left;
            HS_DEVICE const HSTriangle &tri = triangles[id];
            const Vec q = triangle_closest_point(x, LOAD3(tri.a), LOAD3(tri.b), LOAD3(tri.c));
            const Vec diff = q - x;
            const float d2 = dot(diff, diff);
            if (d2 < best2) {
                best2 = d2;
                result = {q, d2, id};
            }
        }
        do {
            if (!depth) {
                if (result.triangle >= 0) result.distance = sqrt(best2);
                return result;
            }
            current = stack[--depth];
        } while (aabb_dist_sq(x, nodes[current]) >= best2);
    }
}

static inline float mesh_closest_dist(Vec x, float max_R,
                                      HS_DEVICE const HSNode *nodes,
                                      HS_DEVICE const HSTriangle *triangles,
                                      HS_THREAD int *stack) {
    return mesh_closest_tri(x, max_R, nodes, triangles, stack).distance;
}

static inline bool is_front_edge(int adj, Vec x, Vec edge_v, int on_tri,
                                 HS_DEVICE const HSTriangle *triangles) {
    if (adj == on_tri) return true;
    return dot(LOAD3(triangles[adj].n), x - edge_v) >= -1e-6f;
}

static inline float mesh_star_robin_radius(Vec x, float max_R, float mu_top, int on_tri,
                                           HS_DEVICE const HSNode *nodes,
                                           HS_DEVICE const HSTriangle *triangles,
                                           HS_THREAD int *stack) {
    float best_R = max_R;
    float best_R2 = lower(hs_huge, best_R * best_R);
    if (aabb_dist_sq(x, nodes[0]) >= best_R2) return best_R;
    const Vec on_n = on_tri >= 0 ? LOAD3(triangles[on_tri].n) : Vec(0.0f);
    const float mu_safe = 1.01f * mu_top;

    int depth = 0, current = 0;
    for (;;) {
        HS_DEVICE const HSNode &node = nodes[current];
        if (node.left >= 0) {
            const float a = aabb_dist_sq(x, nodes[node.left]);
            const float b = aabb_dist_sq(x, nodes[node.right]);
            const float near = lower(a, b), far = higher(a, b);
            if (near < best_R2) {
                const bool left_first = a <= b;
                if (far < best_R2) stack[depth++] = left_first ? node.right : node.left;
                current = left_first ? node.left : node.right;
                continue;
            }
        } else {
            const int id = -1 - node.left;
            HS_DEVICE const HSTriangle &tri = triangles[id];
            const Vec a = LOAD3(tri.a), b = LOAD3(tri.b), c = LOAD3(tri.c), n = LOAD3(tri.n);
            const float pa = dot(n, x - a);
            const bool front = (id == on_tri) ? true : (pa >= -1e-6f);

            const Vec verts[3] = {a, b, c};
            for (int e = 0; e < 3; ++e) {
                const int adj = tri.adjacent[e];
                if (adj >= 0 && adj < id && id != on_tri && adj != on_tri) continue;
                const float d2 = segment_dist_sq(x, verts[e], verts[(e + 1) % 3]);
                if (d2 < best_R2) {
                    const bool front_e = (id == on_tri) ? true : (dot(n, x - verts[e]) >= -1e-6f);
                    if (adj < 0 || is_front_edge(adj, x, verts[e], on_tri, triangles) != front_e) {
                        best_R2 = d2;
                        best_R = sqrt(d2);
                    }
                }
            }

            if (id != on_tri) {
                bool clamped_to_d = false;
                if (on_tri >= 0) {
                    const float h_max = higher(dot(on_n, a - x),
                                               higher(dot(on_n, b - x), dot(on_n, c - x)));
                    if (h_max > 1e-7f) {
                        const Vec q = triangle_closest_point(x, a, b, c);
                        const Vec diff = q - x;
                        const float d2 = dot(diff, diff);
                        if (d2 < best_R2) {
                            best_R2 = d2;
                            best_R = sqrt(d2);
                        }
                        clamped_to_d = true;
                    }
                }
                if (!clamped_to_d && front && mu_top > 0.0f) {
                    const float plane_d = higher(0.0f, lower(pa, lower(dot(n, x - b), dot(n, x - c))) - 1e-7f);
                    if (6.75f * plane_d < mu_safe * best_R2) {
                        const Vec q = triangle_closest_point(x, a, b, c);
                        const Vec diff = q - x;
                        const float d2 = dot(diff, diff);
                        if (d2 < best_R2) {
                            const float d = sqrt(d2);
                            const float p = lower(d, plane_d);
                            float r_lim = d;
                            if (p > 0.0f) {
                                const float mu_d2 = mu_safe * d2;
                                r_lim = (mu_d2 <= 3.0f * p)
                                    ? sqrt(6.75f * p / mu_safe)
                                    : d / (1.0f - p / mu_d2);
                            }
                            if (r_lim < best_R) {
                                best_R = r_lim;
                                best_R2 = r_lim * r_lim;
                            }
                        }
                    }
                }
            }
        }
        do {
            if (!depth) return (best_R < max_R) ? higher(0.0f, best_R * 0.999f - 2e-7f) : best_R;
            current = stack[--depth];
        } while (aabb_dist_sq(x, nodes[current]) >= best_R2);
    }
}

static inline bool apply_rr(HS_THREAD float &throughput, float rr_threshold, HS_THREAD Random &rng) {
    if (throughput <= 0.0f) return false;
    if (rr_threshold > 0.0f && throughput < rr_threshold) {
        const float q_rr = clip(throughput / rr_threshold, 0.0f, 0.5f);
        if (rng.uniform() >= q_rr) return false;
        throughput /= q_rr;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Single-Layer 3D Cardinal Cubic B-Spline Evaluator (1 Ghost Node Per End)
// ---------------------------------------------------------------------------

struct CubicBasis {
    int index;
    Row weights;
    float t;

    Row first() const {
#pragma clang fp contract(off)
        const float s = 1.0f - t;
        return Row(-0.5f * s * s, t * (1.5f * t - 2.0f), s * (2.0f - 1.5f * s), 0.5f * t * t);
    }

    Row second() const {
#pragma clang fp contract(off)
        return Row(1.0f - t, 3.0f * t - 2.0f, 1.0f - 3.0f * t, t);
    }
};

static inline CubicBasis cubic_basis(float coord, float lo, float hi, HSUInt n) {
#pragma clang fp contract(off)
    const float clamped = clip(coord, lo, hi);
    const float q = ((clamped - lo) / (hi - lo)) * float(n - 1u);
    const int cell = int(clip(floor(q), 0.0f, float(n - 2u)));
    const float t = clip(q - float(cell), 0.0f, 1.0f);
    const float s = 1.0f - t;
    return {cell,
            Row(s * s * s, 4.0f + t * t * (3.0f * t - 6.0f),
                4.0f + s * s * (3.0f * s - 6.0f), t * t * t) * (1.0f / 6.0f),
            t};
}

struct SplineTaps {
    CubicBasis x, y, z;
    float inv_hx, inv_hy, inv_hz;
    int row, plane;
    HS_DEVICE const float *data;
    float level;
};

static inline SplineTaps spline_taps(HS_CONST const HSSpline &s, HS_DEVICE const float *coeff, Vec point) {
    const CubicBasis bx = cubic_basis(point.x, s.x_lo, s.x_hi, s.nx);
    const CubicBasis by = cubic_basis(point.y, s.y_lo, s.y_hi, s.ny);
    const CubicBasis bz = cubic_basis(point.z, s.z_lo, s.z_hi, s.nz);
    const float inv_hx = float(s.nx - 1u) / (s.x_hi - s.x_lo);
    const float inv_hy = float(s.ny - 1u) / (s.y_hi - s.y_lo);
    const float inv_hz = float(s.nz - 1u) / (s.z_hi - s.z_lo);
    const int row = int(s.nx) + 2;
    const int plane = row * (int(s.ny) + 2);
    const HS_DEVICE float *base = coeff + bz.index * plane + by.index * row + bx.index;
    return {bx, by, bz, inv_hx, inv_hy, inv_hz, row, plane, base, s.level};
}

static inline Row row4(HS_DEVICE const float *p) {
#ifdef __METAL_VERSION__
    return Row(*reinterpret_cast<HS_DEVICE const packed_float4 *>(p));
#else
    return Row(p[0], p[1], p[2], p[3]);
#endif
}

struct SplineValGrad { float val; Vec grad; };
struct SplineAll { float val; Vec grad; float lap; };

static inline float spline_val(HS_CONST const HSSpline &s, HS_DEVICE const float *coeff, Vec point) {
#pragma clang fp contract(off)
    const SplineTaps t = spline_taps(s, coeff, point);
    const float c0 = t.data[0];
    const Row ref(c0);
    Row planes;
    for (int z = 0; z < 4; ++z) {
        Row rows;
        const HS_DEVICE float *zp = t.data + z * t.plane;
        for (int y = 0; y < 4; ++y) {
            rows[y] = dot(row4(zp + y * t.row) - ref, t.x.weights);
        }
        planes[z] = dot(rows, t.y.weights);
    }
    return t.level + (c0 + dot(planes, t.z.weights));
}

static inline float spline_axis_deriv(HS_CONST const HSSpline &s, HS_DEVICE const float *coeff,
                                      Vec point, int axis) {
#pragma clang fp contract(off)
    const SplineTaps t = spline_taps(s, coeff, point);
    const Row wx = axis == 0 ? t.x.first() * t.inv_hx : t.x.weights;
    const Row wy = axis == 1 ? t.y.first() * t.inv_hy : t.y.weights;
    const Row wz = axis == 2 ? t.z.first() * t.inv_hz : t.z.weights;
    const Row ref(t.data[0]);
    Row planes;
    for (int z = 0; z < 4; ++z) {
        Row rows;
        const HS_DEVICE float *zp = t.data + z * t.plane;
        for (int y = 0; y < 4; ++y) {
            rows[y] = dot(row4(zp + y * t.row) - ref, wx);
        }
        planes[z] = dot(rows, wy);
    }
    return dot(planes, wz);
}

static inline SplineValGrad spline_val_grad(HS_CONST const HSSpline &s, HS_DEVICE const float *coeff, Vec point) {
#pragma clang fp contract(off)
    const SplineTaps t = spline_taps(s, coeff, point);
    const Row dx = t.x.first() * t.inv_hx;
    const Row dy = t.y.first() * t.inv_hy;
    const Row dz = t.z.first() * t.inv_hz;
    const float c0 = t.data[0];
    const Row ref(c0);
    Row pv, px, py;
    for (int z = 0; z < 4; ++z) {
        Row rv, rx;
        const HS_DEVICE float *zp = t.data + z * t.plane;
        for (int y = 0; y < 4; ++y) {
            const Row c = row4(zp + y * t.row) - ref;
            rv[y] = dot(c, t.x.weights);
            rx[y] = dot(c, dx);
        }
        pv[z] = dot(rv, t.y.weights);
        px[z] = dot(rx, t.y.weights);
        py[z] = dot(rv, dy);
    }
    const float val = t.level + (c0 + dot(pv, t.z.weights));
    const Vec grad(dot(px, t.z.weights), dot(py, t.z.weights), dot(pv, dz));
    return {val, grad};
}

static inline float spline_lap(HS_CONST const HSSpline &s, HS_DEVICE const float *coeff, Vec point) {
#pragma clang fp contract(off)
    const SplineTaps t = spline_taps(s, coeff, point);
    const Row dxx = t.x.second() * (t.inv_hx * t.inv_hx);
    const Row dyy = t.y.second() * (t.inv_hy * t.inv_hy);
    const Row dzz = t.z.second() * (t.inv_hz * t.inv_hz);
    const Row ref(t.data[0]);
    Row pv, pxy;
    for (int z = 0; z < 4; ++z) {
        Row rv, rxx;
        const HS_DEVICE float *zp = t.data + z * t.plane;
        for (int y = 0; y < 4; ++y) {
            const Row c = row4(zp + y * t.row) - ref;
            rv[y] = dot(c, t.x.weights);
            rxx[y] = dot(c, dxx);
        }
        pv[z] = dot(rv, t.y.weights);
        pxy[z] = dot(rxx, t.y.weights) + dot(rv, dyy);
    }
    return dot(pxy, t.z.weights) + dot(pv, dzz);
}

static inline SplineAll spline_eval_all(HS_CONST const HSSpline &s, HS_DEVICE const float *coeff, Vec point) {
#pragma clang fp contract(off)
    const SplineTaps t = spline_taps(s, coeff, point);
    const Row dx = t.x.first() * t.inv_hx;
    const Row dy = t.y.first() * t.inv_hy;
    const Row dz = t.z.first() * t.inv_hz;
    const Row dxx = t.x.second() * (t.inv_hx * t.inv_hx);
    const Row dyy = t.y.second() * (t.inv_hy * t.inv_hy);
    const Row dzz = t.z.second() * (t.inv_hz * t.inv_hz);
    const float c0 = t.data[0];
    const Row ref(c0);
    Row pv, px, py, pxy;
    for (int z = 0; z < 4; ++z) {
        Row rv, rx, rxx;
        const HS_DEVICE float *zp = t.data + z * t.plane;
        for (int y = 0; y < 4; ++y) {
            const Row c = row4(zp + y * t.row) - ref;
            rv[y] = dot(c, t.x.weights);
            rx[y] = dot(c, dx);
            rxx[y] = dot(c, dxx);
        }
        pv[z] = dot(rv, t.y.weights);
        px[z] = dot(rx, t.y.weights);
        py[z] = dot(rv, dy);
        pxy[z] = dot(rxx, t.y.weights) + dot(rv, dyy);
    }
    const float val = t.level + (c0 + dot(pv, t.z.weights));
    const Vec grad(dot(px, t.z.weights), dot(py, t.z.weights), dot(pv, dz));
    const float lap = dot(pxy, t.z.weights) + dot(pv, dzz);
    return {val, grad, lap};
}

// ---------------------------------------------------------------------------
// Walk-on-Stars + Walkin' Robin Laplace Heatsink Solver (Pure + CV)
// ---------------------------------------------------------------------------

struct WalkResult {
    float y;
    float c;
    HSUInt steps;
    HSUInt truncated;
    HSUInt bad_weight;
};

static inline WalkResult walk_heatsink(HS_CONST const HSProblem &p,
                                       HS_DEVICE const HSNode *nodes,
                                       HS_DEVICE const HSTriangle *triangles,
                                       HS_DEVICE const HSMacro *macros,
                                       HS_DEVICE const float *bot_grid,
                                       HS_CONST const HSSpline *spline,
                                       HS_DEVICE const float *sp_coeff,
                                       Vec start,
                                       Random geom_rng) {
    WalkResult out{0.0f, 0.0f, 0u, 0u, 0u};

    const bool has_spline = HS_HAS(HS_FEAT_SPLINE, (spline != nullptr && sp_coeff != nullptr));
    const Vec box_hi(p.lx, p.ly, p.z_hi);

    Random vol_rng = geom_rng;  vol_rng.stream += 1u;
    Random face_rng = geom_rng; face_rng.stream += 3u;
    Random rr_rng = geom_rng;   rr_rng.stream += 4u;
    Random flux_rng = geom_rng; flux_rng.stream += 5u;

    Vec x = start;
    int on_tri = -1;

    float throughput = 1.0f;
    float reward = 0.0f, reward_comp = 0.0f;
    float ctrl = 0.0f, ctrl_comp = 0.0f;
    if (has_spline) {
        ctrl = -spline_val(*spline, sp_coeff, start);
    }
    bool terminated = false;
    int bvh_stack[64];

    for (HSUInt step = 1u; step <= p.max_steps; ++step) {
        out.steps = step;

        // -------------------------------------------------------------------
        // Branch A: Walk is ON moving top Robin surface (on_tri >= 0)
        // -------------------------------------------------------------------
        if (on_tri >= 0) {
            const Vec n_inward = LOAD3(triangles[on_tri].n);

            // Detect active adiabatic sidewalls (0..3) at top perimeter edges
            HSUInt active_side = 0u;
            const Vec x_pre = x;
            for (int f = 0; f < 4; ++f) {
                if (box_face_dist(x, box_hi, f) <= p.eps_box) {
                    x = on_box_face(x, box_hi, f);
                    active_side |= (1u << f);
                }
            }
            if (has_spline && (x.x != x_pre.x || x.y != x_pre.y || x.z != x_pre.z)) {
                kahan_add(ctrl, ctrl_comp, throughput * (
                    spline_val(*spline, sp_coeff, x_pre) -
                    spline_val(*spline, sp_coeff, x)));
            }

            float R = p.flat_radius_top;
            if (p.mu_top > 0.0f) R = lower(R, 0.25f / p.mu_top);
            R = lower(R, x.z); // bottom z=0 clearance
            for (int f = 0; f < 4; ++f) {
                if ((active_side & (1u << f)) == 0u) {
                    R = lower(R, box_face_dist(x, box_hi, f));
                }
            }

            const float R_cap = R;
            R = mesh_star_robin_radius(x, R_cap, p.mu_top, on_tri, nodes, triangles, bvh_stack);
            if (R < 1e-6f) {
                HS_DEVICE const HSTriangle &tri = triangles[on_tri];
                const Vec centroid = (LOAD3(tri.a) + LOAD3(tri.b) + LOAD3(tri.c)) * (1.0f / 3.0f);
                const Vec to_c = centroid - x;
                const float len_c = norm(to_c);
                if (len_c > 0.0f) {
                    const Vec x_old = x;
                    const float shift = lower(1e-5f, 0.25f * len_c);
                    x = x + to_c * (shift / len_c);
                    if (has_spline) {
                        kahan_add(ctrl, ctrl_comp, throughput * (
                            spline_val(*spline, sp_coeff, x_old) -
                            spline_val(*spline, sp_coeff, x)));
                    }
                    R = mesh_star_robin_radius(x, R_cap, p.mu_top, on_tri, nodes, triangles, bvh_stack);
                }
                R = higher(R, 1e-6f);
            }
            if (!(R > 0.0f && R < hs_huge && isfinite(R))) {
                out.bad_weight = 1u;
                out.y = reward;
                out.c = ctrl;
                return out;
            }

            // Pure Laplace: disk_mass = 0.25 * R => 2 * mu * disk_mass = 0.5 * mu * R
            // Exact on interior top triangles AND on 90-deg sidewall edges/corners!
            const float robin_mass = 0.5f * p.mu_top * R;
            const float denom = 1.0f + robin_mass;
            // Ambient shifted temperature u_amb = 0 => zero Robin reward on top surface.

            if (has_spline) {
                if (robin_mass > 0.0f) {
                    kahan_add(ctrl, ctrl_comp, throughput * (robin_mass / denom) *
                              spline_val(*spline, sp_coeff, x));
                }
                // Disk normal-derivative residual on top triangle
                const Vec helper = fabs(n_inward.x) < 0.9f ? Vec(1.0f, 0.0f, 0.0f) : Vec(0.0f, 1.0f, 0.0f);
                const Vec e1 = unit(cross(helper, n_inward));
                const Vec e2 = cross(n_inward, e1);
                const float sd = lower(flux_rng.uniform(), flux_rng.uniform());
                const float phi = 2.0f * hs_pi * flux_rng.uniform();
                Vec tang = e1 * cos(phi) + e2 * sin(phi);
                if (active_side != 0u) {
                    tang = fold(tang, active_side);
                    // Project back onto triangle plane after folding
                    tang = tang - n_inward * dot(tang, n_inward);
                }
                const Vec yd = clip_box_5(x + tang * (sd * R), box_hi);
                const float dn_omega = -dot(n_inward, spline_val_grad(*spline, sp_coeff, yd).grad);
                kahan_add(ctrl, ctrl_comp, (throughput / denom) * (0.5f * R) * dn_omega);
            }

            // Sample hemisphere direction pointing into copper (and folded away from active sidewalls)
            Vec v = sphere_direction(geom_rng);
            if (dot(v, n_inward) < 0.0f) v = -v;
            if (active_side != 0u) {
                v = fold(v, active_side);
                if (dot(v, n_inward) <= 1e-6f) {
                    // Gently ensure strict inward hemisphere in case discrete normal is slightly tilted
                    v = unit(v - n_inward * (2.0f * dot(v, n_inward) - 1e-4f));
                }
            }

            float travel = R;
            int hit_tri = -1;
            int hit_face = -1;
            Vec hit_point(0.0f);
            float hit_cos = 0.0f;

            // Check non-active box faces (x=0, x=lx, y=0, y=ly, z=0)
            for (int f = 0; f < 5; ++f) {
                if ((active_side & (1u << f)) != 0u) continue;
                const int axis = f / 2;
                const float dir_c = (f & 1) ? v[axis] : -v[axis];
                if (dir_c <= 0.0f) continue;
                const float t = box_face_dist(x, box_hi, f) / dir_c;
                if (t < travel) {
                    travel = t;
                    hit_face = f;
                }
            }

            const MeshRayHit mh = mesh_ray_front(x, v, travel, on_tri, nodes, triangles, bvh_stack);
            if (mh.triangle >= 0 && mh.distance < travel) {
                travel = mh.distance;
                hit_tri = mh.triangle;
                hit_point = mh.point;
                hit_cos = mh.cos_angle;
                hit_face = -1;
            }

            if (has_spline) {
                const float sv = volume_fraction(vol_rng);
                if (sv * R < travel) {
                    const Vec yv = clip_box_5(x + v * (sv * R), box_hi);
                    const float base_v = (throughput / denom) * (R * R * (1.0f / 6.0f));
                    kahan_add(ctrl, ctrl_comp, base_v * (-spline_lap(*spline, sp_coeff, yv)));
                }
            }

            const float frac = clip(travel / R, 0.0f, 1.0f);
            float surv = 1.0f / denom;
            if (hit_tri >= 0) {
                const float g_base = travel * (1.0f - frac) / hit_cos;
                const float abs_w = p.mu_top * g_base;
                if (has_spline) {
                    const Vec hp = clip_box_5(hit_point, box_hi);
                    const SplineValGrad vg = spline_val_grad(*spline, sp_coeff, hp);
                    const float g_norm = -dot(LOAD3(triangles[hit_tri].n), vg.grad) + p.mu_top * vg.val;
                    kahan_add(ctrl, ctrl_comp, (throughput / denom) * g_base * g_norm);
                }
                surv = (1.0f - abs_w) / denom;
            } else if (hit_face >= 0) {
                const int axis = hit_face / 2;
                const float cos_f = fabs(v[axis]);
                if (cos_f > 1e-7f) {
                    const float g_base = travel * (1.0f - frac) / cos_f;
                    const Vec y_hit = clip_box_5(on_box_face(x + v * travel, box_hi, hit_face), box_hi);
                    if (hit_face == 4) {
                        const float qn = eval_bot_flux(p, macros, bot_grid, y_hit.x, y_hit.y);
                        kahan_add(reward, reward_comp, (throughput / denom) * g_base * qn);
                    }
                    if (has_spline) {
                        const float fsign = (hit_face & 1) ? 1.0f : -1.0f;
                        const float d_ax = spline_axis_deriv(*spline, sp_coeff, y_hit, axis);
                        kahan_add(ctrl, ctrl_comp, (throughput / denom) * g_base * fsign * d_ax);
                    }
                }
            }

            if (surv < -1e-4f || !isfinite(surv)) {
                out.bad_weight = 1u;
                out.y = reward;
                out.c = ctrl;
                return out;
            }
            const float p_surv = clip(surv, 0.0f, 1.0f);
            if (p.rr_threshold >= 0.999f) {
                // Exact stochastic Robin absorption (keeps throughput == 1.0)
                if (p_surv < 1.0f && rr_rng.uniform() >= p_surv) {
                    terminated = true;
                    break;
                }
            } else {
                throughput *= p_surv;
                if (!apply_rr(throughput, p.rr_threshold, rr_rng)) {
                    terminated = true;
                    break;
                }
            }

            if (hit_tri >= 0) {
                x = clip_box_5(hit_point, box_hi);
                on_tri = hit_tri;
            } else {
                x = x + v * travel;
                if (hit_face < 0) {
                    const float plane_d = dot(n_inward, x - LOAD3(triangles[on_tri].a));
                    if (plane_d <= 0.0f) {
                        const Vec x_old = x;
                        x = x + n_inward * (1e-6f - plane_d);
                        if (has_spline) {
                            kahan_add(ctrl, ctrl_comp, throughput * (
                                spline_val(*spline, sp_coeff, clip_box_5(x_old, box_hi)) -
                                spline_val(*spline, sp_coeff, clip_box_5(x, box_hi))));
                        }
                    }
                } else {
                    x = on_box_face(x, box_hi, hit_face);
                }
                x = clip_box_5(x, box_hi);
                on_tri = -1;
            }
            continue;
        }

        // -------------------------------------------------------------------
        // Branch B: Strictly interior OR on Neumann box face/edge/corner (z=0 / sidewalls)
        // -------------------------------------------------------------------
        HSUInt active_box = 0u;
        const Vec x_pre = x;
        for (int f = 0; f < 5; ++f) {
            if (box_face_dist(x, box_hi, f) <= p.eps_box) {
                x = on_box_face(x, box_hi, f);
                active_box |= (1u << f);
            }
        }
        if (has_spline && (x.x != x_pre.x || x.y != x_pre.y || x.z != x_pre.z)) {
            kahan_add(ctrl, ctrl_comp, throughput * (
                spline_val(*spline, sp_coeff, x_pre) -
                spline_val(*spline, sp_coeff, x)));
        }

        float R = p.flat_radius_bot;
        for (int f = 0; f < 5; ++f) {
            if ((active_box & (1u << f)) == 0u) {
                const float d_f = box_face_dist(x, box_hi, f);
                // Allow WoSt ball to cross non-active box faces up to 2.5 * d_f:
                // zero Zeno steps AND bounded O(d_f) flux weight on bottom/sidewalls!
                R = lower(R, 2.5f * d_f);
            }
        }

        bool skip_mesh_ray = false;
        const float d_mesh = mesh_closest_dist(x, R, nodes, triangles, bvh_stack);
        if (d_mesh >= R) {
            skip_mesh_ray = true;
        } else if (d_mesh >= 0.045f) {
            R = d_mesh;
            skip_mesh_ray = true;
        } else {
            const float local_cap = lower(R, higher(d_mesh * 2.0f, 0.06f));
            R = mesh_star_robin_radius(x, local_cap, p.mu_top, -1, nodes, triangles, bvh_stack);
            if (R <= 1e-6f) {
                const MeshClosest mc = mesh_closest_tri(x, 1e-3f, nodes, triangles, bvh_stack);
                if (mc.triangle >= 0) {
                    const Vec x_snap = clip_box_5(mc.point, box_hi);
                    if (has_spline) {
                        kahan_add(ctrl, ctrl_comp, throughput * (
                            spline_val(*spline, sp_coeff, x) -
                            spline_val(*spline, sp_coeff, x_snap)));
                    }
                    x = x_snap;
                    on_tri = mc.triangle;
                    continue;
                }
            }
        }

        if (!(R > 0.0f && R < hs_huge && isfinite(R))) {
            out.bad_weight = 1u;
            out.y = reward;
            out.c = ctrl;
            return out;
        }

        // Exact Neumann flat-disk boundary flux on active box faces (f=4 is bottom z=0)
        if (active_box != 0u) {
            const float half_r = throughput * (0.5f * R);
            for (int f = 0; f < 5; ++f) {
                if ((active_box & (1u << f)) == 0u) continue;
                if (f != 4 && !has_spline) continue; // adiabatic sidewalls have zero primal flux
                const float u1 = face_rng.uniform(), u2 = face_rng.uniform();
                const float s = lower(u1, u2);
                const float phi = 2.0f * hs_pi * face_rng.uniform();
                const int axis = f / 2;
                Vec tang(0.0f);
                tang[first_tangent(axis)] = cos(phi);
                tang[second_tangent(axis)] = sin(phi);
                const Vec y = on_box_face(x, box_hi, f) + fold(tang, active_box) * (s * R);
                if (in_box_xy(y, p.lx, p.ly) && y.z >= 0.0f && y.z <= p.z_hi) {
                    if (f == 4) {
                        const float qn = eval_bot_flux(p, macros, bot_grid, y.x, y.y);
                        kahan_add(reward, reward_comp, half_r * qn);
                    }
                    if (has_spline) {
                        const float fsign = (f & 1) ? 1.0f : -1.0f;
                        const float d_ax = spline_axis_deriv(*spline, sp_coeff, y, axis);
                        kahan_add(ctrl, ctrl_comp, half_r * fsign * d_ax);
                    }
                }
            }
        }

        const Vec v = fold(sphere_direction(geom_rng), active_box);
        float travel = R;
        int hit_tri = -1;
        int hit_face = -1;
        Vec hit_point(0.0f);
        float hit_cos = 0.0f;

        // Check non-active box faces (direct 1-step WoSt hits on sidewalls & bottom z=0!)
        for (int f = 0; f < 5; ++f) {
            if ((active_box & (1u << f)) != 0u) continue;
            const int axis = f / 2;
            const float dir_c = (f & 1) ? v[axis] : -v[axis];
            if (dir_c <= 0.0f) continue;
            const float t = box_face_dist(x, box_hi, f) / dir_c;
            if (t < travel) {
                travel = t;
                hit_face = f;
            }
        }

        if (!skip_mesh_ray) {
            const MeshRayHit mh = mesh_ray_front(x, v, travel, -1, nodes, triangles, bvh_stack);
            if (mh.triangle >= 0 && mh.distance < travel) {
                travel = mh.distance;
                hit_tri = mh.triangle;
                hit_point = mh.point;
                hit_cos = mh.cos_angle;
                hit_face = -1;
            }
        }

        if (has_spline) {
            const float sv = volume_fraction(vol_rng);
            if (sv * R < travel) {
                const Vec yv = clip_box_5(x + v * (sv * R), box_hi);
                const float base_v = throughput * (R * R * (1.0f / 6.0f));
                kahan_add(ctrl, ctrl_comp, base_v * (-spline_lap(*spline, sp_coeff, yv)));
            }
        }

        const float frac = clip(travel / R, 0.0f, 1.0f);
        float surv = 1.0f;
        if (hit_tri >= 0) {
            const float g_base = travel * (1.0f - frac) / hit_cos;
            const float abs_w = p.mu_top * g_base;
            if (has_spline) {
                const Vec hp = clip_box_5(hit_point, box_hi);
                const SplineValGrad vg = spline_val_grad(*spline, sp_coeff, hp);
                const float g_norm = -dot(LOAD3(triangles[hit_tri].n), vg.grad) + p.mu_top * vg.val;
                kahan_add(ctrl, ctrl_comp, throughput * g_base * g_norm);
            }
            surv = 1.0f - abs_w;
        } else if (hit_face >= 0) {
            const int axis = hit_face / 2;
            const float cos_f = fabs(v[axis]);
            if (cos_f > 1e-7f) {
                const float g_base = travel * (1.0f - frac) / cos_f;
                const Vec y_hit = clip_box_5(on_box_face(x + v * travel, box_hi, hit_face), box_hi);
                if (hit_face == 4) {
                    const float qn = eval_bot_flux(p, macros, bot_grid, y_hit.x, y_hit.y);
                    kahan_add(reward, reward_comp, throughput * g_base * qn);
                }
                if (has_spline) {
                    const float fsign = (hit_face & 1) ? 1.0f : -1.0f;
                    const float d_ax = spline_axis_deriv(*spline, sp_coeff, y_hit, axis);
                    kahan_add(ctrl, ctrl_comp, throughput * g_base * fsign * d_ax);
                }
            }
        }

        if (surv < -1e-4f || !isfinite(surv)) {
            out.bad_weight = 1u;
            out.y = reward;
            out.c = ctrl;
            return out;
        }
        const float p_surv = clip(surv, 0.0f, 1.0f);
        if (p.rr_threshold >= 0.999f) {
            if (p_surv < 1.0f && rr_rng.uniform() >= p_surv) {
                terminated = true;
                break;
            }
        } else {
            throughput *= p_surv;
            if (!apply_rr(throughput, p.rr_threshold, rr_rng)) {
                terminated = true;
                break;
            }
        }

        if (hit_tri >= 0) {
            x = clip_box_5(hit_point, box_hi);
            on_tri = hit_tri;
        } else if (hit_face >= 0) {
            x = clip_box_5(on_box_face(x + v * travel, box_hi, hit_face), box_hi);
        } else {
            x = clip_box_5(x + v * travel, box_hi);
        }
    }

    if (!terminated) {
        out.truncated = 1u;
        if (has_spline) {
            kahan_add(ctrl, ctrl_comp, throughput * spline_val(*spline, sp_coeff, x));
        }
    }
    out.y = reward;
    out.c = ctrl;
    return out;
}

static inline WalkResult run_walk_sample(HS_CONST const HSProblem &p,
                                         HS_CONST const HSBatch &b,
                                         HS_DEVICE const HSPoint *points,
                                         HS_DEVICE const HSNode *nodes,
                                         HS_DEVICE const HSTriangle *triangles,
                                         HS_DEVICE const HSMacro *macros,
                                         HS_DEVICE const float *bot_grid,
                                         HS_CONST const HSSpline *spline,
                                         HS_DEVICE const float *sp_coeff,
                                         HSUInt q,
                                         HSUInt w) {
    const Random rng{b.walk_offset + w, points[q].id, b.seed_lo, b.seed_hi, b.stream * 8u};
    return walk_heatsink(p, nodes, triangles, macros, bot_grid, spline, sp_coeff,
                         LOAD3(points[q].point), rng);
}

static inline WalkResult run_stencil_sample(HS_CONST const HSProblem &p,
                                            HS_CONST const HSBatch &b,
                                            HS_DEVICE const HSStencil *stencils,
                                            HS_DEVICE const HSNode *nodes,
                                            HS_DEVICE const HSTriangle *triangles,
                                            HS_DEVICE const HSMacro *macros,
                                            HS_DEVICE const float *bot_grid,
                                            HS_CONST const HSSpline *spline,
                                            HS_DEVICE const float *sp_coeff,
                                            HSUInt q,
                                            HSUInt w) {
    HS_DEVICE const HSStencil &st = stencils[q];
    const Random base_rng{b.walk_offset + w, st.id, b.seed_lo, b.seed_hi, b.stream * 8u};
    float acc_y = 0.0f, comp_y = 0.0f;
    float acc_c = 0.0f, comp_c = 0.0f;
    HSUInt steps = 0u, truncs = 0u, bads = 0u;
    for (HSUInt j = 0u; j < st.count; ++j) {
        const WalkResult res = walk_heatsink(p, nodes, triangles, macros, bot_grid, spline, sp_coeff,
                                             LOAD3(st.points[j]), base_rng);
        kahan_add(acc_y, comp_y, st.weights[j] * res.y);
        kahan_add(acc_c, comp_c, st.weights[j] * res.c);
        steps += res.steps;
        truncs += res.truncated;
        bads += res.bad_weight;
    }
    return WalkResult{acc_y, acc_c, steps, truncs, bads};
}

static inline void eval_philox(HS_DEVICE const HSPhiloxInput &query, HS_DEVICE HSUInt *output) {
    HSUInt words[4] = {query.counter[0], query.counter[1], query.counter[2], query.counter[3]};
    philox4x32(words, query.key[0], query.key[1]);
    for (int i = 0; i < 4; ++i) output[i] = words[i];
}

#ifdef __METAL_VERSION__

kernel void hs_philox_test(device const HSPhiloxInput *query [[buffer(0)]],
                           device uint *output [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) {
    eval_philox(query[i], output + 4u * i);
}

kernel void hs_lbvh_ray_dist(device const HSNode *nodes [[buffer(0)]],
                             device const HSTriangle *triangles [[buffer(1)]],
                             device const HSRayQuery *queries [[buffer(2)]],
                             device float *output [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    int stack[64];
    device const HSRayQuery &rq = queries[i];
    output[i] = mesh_ray_any(LOAD3(rq.origin), LOAD3(rq.direction), rq.limit, rq.ignore_tri,
                             nodes, triangles, stack);
}

kernel void hs_spline_eval_kernel(constant HSSpline &spline [[buffer(0)]],
                                  device const float *coeff [[buffer(1)]],
                                  device const float *points [[buffer(2)]],
                                  device float *out_5f [[buffer(3)]],
                                  uint i [[thread_position_in_grid]]) {
    const Vec pt(points[3u * i], points[3u * i + 1u], points[3u * i + 2u]);
    const SplineAll r = spline_eval_all(spline, coeff, pt);
    device float *dst = out_5f + 5u * i;
    dst[0] = r.val;
    dst[1] = r.grad.x;
    dst[2] = r.grad.y;
    dst[3] = r.grad.z;
    dst[4] = r.lap;
}

static inline void reduce_tile(float sum_y, float sum_yy, uint total_steps,
                               uint truncations, uint bad_weights,
                               constant HSBatch &b, device HSMoments *output,
                               uint2 tile, uint lane, uint width, bool packed, uint q) {
    if (packed) {
        for (ushort shift = 1; shift < b.tile_walks; shift *= 2) {
            sum_y += simd_shuffle_down(sum_y, shift);
            sum_yy += simd_shuffle_down(sum_yy, shift);
            total_steps += simd_shuffle_down(total_steps, shift);
            truncations += simd_shuffle_down(truncations, shift);
            bad_weights += simd_shuffle_down(bad_weights, shift);
        }
        if (q < b.queries && (lane % b.tile_walks) == 0u) {
            output[q] = HSMoments{sum_y, sum_yy, total_steps, truncations, bad_weights, 0u};
        }
        return;
    }
    const HSMoments total{
        simd_sum(sum_y),
        simd_sum(sum_yy),
        simd_sum(total_steps),
        simd_sum(truncations),
        simd_sum(bad_weights),
        0u,
    };
    if (lane == 0u) {
        output[tile.x * b.tiles + tile.y] = total;
    }
}

static inline void reduce_cv_tile(float sum_y, float sum_c, float sum_yy, float sum_cc, float sum_dd,
                                  uint total_steps, uint truncations, uint bad_weights,
                                  constant HSBatch &b, device HSCVMoments *output,
                                  uint2 tile, uint lane, uint width, bool packed, uint q) {
    if (packed) {
        for (ushort shift = 1; shift < b.tile_walks; shift *= 2) {
            sum_y += simd_shuffle_down(sum_y, shift);
            sum_c += simd_shuffle_down(sum_c, shift);
            sum_yy += simd_shuffle_down(sum_yy, shift);
            sum_cc += simd_shuffle_down(sum_cc, shift);
            sum_dd += simd_shuffle_down(sum_dd, shift);
            total_steps += simd_shuffle_down(total_steps, shift);
            truncations += simd_shuffle_down(truncations, shift);
            bad_weights += simd_shuffle_down(bad_weights, shift);
        }
        if (q < b.queries && (lane % b.tile_walks) == 0u) {
            output[q] = HSCVMoments{sum_y, sum_c, sum_yy, sum_cc, sum_dd, total_steps, truncations, bad_weights};
        }
        return;
    }
    const HSCVMoments total{
        simd_sum(sum_y),
        simd_sum(sum_c),
        simd_sum(sum_yy),
        simd_sum(sum_cc),
        simd_sum(sum_dd),
        simd_sum(total_steps),
        simd_sum(truncations),
        simd_sum(bad_weights),
    };
    if (lane == 0u) {
        output[tile.x * b.tiles + tile.y] = total;
    }
}

kernel void hs_walks_moments(constant HSProblem &p [[buffer(0)]],
                             constant HSBatch &b [[buffer(1)]],
                             device const HSPoint *points [[buffer(2)]],
                             device const HSNode *nodes [[buffer(3)]],
                             device const HSTriangle *triangles [[buffer(4)]],
                             device const HSMacro *macros [[buffer(5)]],
                             device const float *bot_grid [[buffer(6)]],
                             device HSMoments *output [[buffer(7)]],
                             uint2 tile [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint width [[threads_per_simdgroup]]) {
    float sum_y = 0.0f, comp_y = 0.0f;
    float sum_yy = 0.0f, comp_yy = 0.0f;
    uint total_steps = 0u, truncations = 0u, bad_weights = 0u;
    const bool packed = b.tile_walks < width;
    const uint q = packed ? tile.x * (width / b.tile_walks) + lane / b.tile_walks : tile.x;
    const uint first = tile.y * b.tile_walks + (packed ? lane % b.tile_walks : lane);
    const uint end = min(b.walks, (tile.y + 1u) * b.tile_walks);
    for (uint w = first; q < b.queries && w < end; w += width) {
        const WalkResult res = run_walk_sample(p, b, points, nodes, triangles, macros, bot_grid, nullptr, nullptr, q, w);
        kahan_add(sum_y, comp_y, res.y);
        kahan_add(sum_yy, comp_yy, res.y * res.y);
        total_steps += res.steps;
        truncations += res.truncated;
        bad_weights += res.bad_weight;
    }
    reduce_tile(sum_y, sum_yy, total_steps, truncations, bad_weights, b, output, tile, lane, width, packed, q);
}

kernel void hs_stencil_walks_moments(constant HSProblem &p [[buffer(0)]],
                                     constant HSBatch &b [[buffer(1)]],
                                     device const HSStencil *stencils [[buffer(2)]],
                                     device const HSNode *nodes [[buffer(3)]],
                                     device const HSTriangle *triangles [[buffer(4)]],
                                     device const HSMacro *macros [[buffer(5)]],
                                     device const float *bot_grid [[buffer(6)]],
                                     device HSMoments *output [[buffer(7)]],
                                     uint2 tile [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint width [[threads_per_simdgroup]]) {
    float sum_y = 0.0f, comp_y = 0.0f;
    float sum_yy = 0.0f, comp_yy = 0.0f;
    uint total_steps = 0u, truncations = 0u, bad_weights = 0u;
    const bool packed = b.tile_walks < width;
    const uint q = packed ? tile.x * (width / b.tile_walks) + lane / b.tile_walks : tile.x;
    const uint first = tile.y * b.tile_walks + (packed ? lane % b.tile_walks : lane);
    const uint end = min(b.walks, (tile.y + 1u) * b.tile_walks);
    for (uint w = first; q < b.queries && w < end; w += width) {
        const WalkResult res = run_stencil_sample(p, b, stencils, nodes, triangles, macros, bot_grid, nullptr, nullptr, q, w);
        kahan_add(sum_y, comp_y, res.y);
        kahan_add(sum_yy, comp_yy, res.y * res.y);
        total_steps += res.steps;
        truncations += res.truncated;
        bad_weights += res.bad_weight;
    }
    reduce_tile(sum_y, sum_yy, total_steps, truncations, bad_weights, b, output, tile, lane, width, packed, q);
}

kernel void hs_cv_walks_moments(constant HSProblem &p [[buffer(0)]],
                                constant HSBatch &b [[buffer(1)]],
                                device const HSPoint *points [[buffer(2)]],
                                device const HSNode *nodes [[buffer(3)]],
                                device const HSTriangle *triangles [[buffer(4)]],
                                device const HSMacro *macros [[buffer(5)]],
                                device const float *bot_grid [[buffer(6)]],
                                constant HSSpline &spline [[buffer(7)]],
                                device const float *sp_coeff [[buffer(8)]],
                                device HSCVMoments *output [[buffer(9)]],
                                uint2 tile [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint width [[threads_per_simdgroup]]) {
    float sum_y = 0.0f, comp_y = 0.0f;
    float sum_c = 0.0f, comp_c = 0.0f;
    float sum_yy = 0.0f, comp_yy = 0.0f;
    float sum_cc = 0.0f, comp_cc = 0.0f;
    float sum_dd = 0.0f, comp_dd = 0.0f;
    uint total_steps = 0u, truncations = 0u, bad_weights = 0u;
    const bool packed = b.tile_walks < width;
    const uint q = packed ? tile.x * (width / b.tile_walks) + lane / b.tile_walks : tile.x;
    const uint first = tile.y * b.tile_walks + (packed ? lane % b.tile_walks : lane);
    const uint end = min(b.walks, (tile.y + 1u) * b.tile_walks);
    for (uint w = first; q < b.queries && w < end; w += width) {
        const WalkResult res = run_walk_sample(p, b, points, nodes, triangles, macros, bot_grid, &spline, sp_coeff, q, w);
        const float d = res.y - res.c;
        kahan_add(sum_y, comp_y, res.y);
        kahan_add(sum_c, comp_c, res.c);
        kahan_add(sum_yy, comp_yy, res.y * res.y);
        kahan_add(sum_cc, comp_cc, res.c * res.c);
        kahan_add(sum_dd, comp_dd, d * d);
        total_steps += res.steps;
        truncations += res.truncated;
        bad_weights += res.bad_weight;
    }
    reduce_cv_tile(sum_y, sum_c, sum_yy, sum_cc, sum_dd, total_steps, truncations, bad_weights,
                   b, output, tile, lane, width, packed, q);
}

kernel void hs_cv_stencil_walks_moments(constant HSProblem &p [[buffer(0)]],
                                        constant HSBatch &b [[buffer(1)]],
                                        device const HSStencil *stencils [[buffer(2)]],
                                        device const HSNode *nodes [[buffer(3)]],
                                        device const HSTriangle *triangles [[buffer(4)]],
                                        device const HSMacro *macros [[buffer(5)]],
                                        device const float *bot_grid [[buffer(6)]],
                                        constant HSSpline &spline [[buffer(7)]],
                                        device const float *sp_coeff [[buffer(8)]],
                                        device HSCVMoments *output [[buffer(9)]],
                                        uint2 tile [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint width [[threads_per_simdgroup]]) {
    float sum_y = 0.0f, comp_y = 0.0f;
    float sum_c = 0.0f, comp_c = 0.0f;
    float sum_yy = 0.0f, comp_yy = 0.0f;
    float sum_cc = 0.0f, comp_cc = 0.0f;
    float sum_dd = 0.0f, comp_dd = 0.0f;
    uint total_steps = 0u, truncations = 0u, bad_weights = 0u;
    const bool packed = b.tile_walks < width;
    const uint q = packed ? tile.x * (width / b.tile_walks) + lane / b.tile_walks : tile.x;
    const uint first = tile.y * b.tile_walks + (packed ? lane % b.tile_walks : lane);
    const uint end = min(b.walks, (tile.y + 1u) * b.tile_walks);
    for (uint w = first; q < b.queries && w < end; w += width) {
        const WalkResult res = run_stencil_sample(p, b, stencils, nodes, triangles, macros, bot_grid, &spline, sp_coeff, q, w);
        const float d = res.y - res.c;
        kahan_add(sum_y, comp_y, res.y);
        kahan_add(sum_c, comp_c, res.c);
        kahan_add(sum_yy, comp_yy, res.y * res.y);
        kahan_add(sum_cc, comp_cc, res.c * res.c);
        kahan_add(sum_dd, comp_dd, d * d);
        total_steps += res.steps;
        truncations += res.truncated;
        bad_weights += res.bad_weight;
    }
    reduce_cv_tile(sum_y, sum_c, sum_yy, sum_cc, sum_dd, total_steps, truncations, bad_weights,
                   b, output, tile, lane, width, packed, q);
}

#endif
