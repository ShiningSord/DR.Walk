// Compiled as MSL 3.1 at runtime and included by the single-thread C++ reference.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define I3_CONST constant
#define I3_DEVICE device
#define I3_THREAD thread
using Vec = float3;
using Row = float4;
#else
#include <cmath>
#define I3_CONST
#define I3_DEVICE
#define I3_THREAD
using std::cos;
using std::exp;
using std::fabs;
using std::floor;
using std::isfinite;
using std::sin;
using std::sqrt;
using std::tanh;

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
static inline I3UInt mulhi(I3UInt a, I3UInt b) { return I3UInt((uint64_t(a) * b) >> 32); }
#endif

static I3_CONST const float i3_pi = 3.14159265358979323846f;
static I3_CONST const float i3_huge = 3.4028234663852886e38f;

static inline float lower(float a, float b) { return a < b ? a : b; }
static inline float higher(float a, float b) { return a > b ? a : b; }
static inline float clip(float x, float lo, float hi) { return lower(hi, higher(lo, x)); }
static inline float norm(Vec x) { return sqrt(dot(x, x)); }
static inline Vec unit(Vec x) { return x / norm(x); }

#define LOAD3(arr) Vec((arr)[0], (arr)[1], (arr)[2])

#ifdef __METAL_VERSION__
constant I3UInt i3_features [[function_constant(0)]];
#define I3_HAS(feat, expr) ((i3_features & (feat)) != 0u)
#else
#define I3_HAS(feat, expr) (expr)
#endif

static inline void kahan_add(I3_THREAD float &sum, I3_THREAD float &comp, float inc) {
#pragma clang fp contract(off)
    const float y = inc - comp;
    const float t = sum + y;
    comp = (t - sum) - y;
    sum = t;
}

static inline void philox4x32(I3_THREAD I3UInt *v, I3UInt key0, I3UInt key1) {
    I3UInt a = v[0], b = v[1], c = v[2], d = v[3];
    for (int round = 0; round < 10; ++round) {
        const I3UInt hi0 = mulhi(0xD2511F53u, a), hi1 = mulhi(0xCD9E8D57u, c);
        const I3UInt lo0 = 0xD2511F53u * a, lo1 = 0xCD9E8D57u * c;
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
    I3UInt walk, query, key0, key1, stream, block = 0, next = 4;
    I3UInt words[4]{};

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

static inline Vec sphere_direction(I3_THREAD Random &rng) {
    const float z = 2.0f * rng.uniform() - 1.0f;
    const float phi = 2.0f * i3_pi * rng.uniform();
    const float xy = sqrt(higher(0.0f, 1.0f - z * z));
    return Vec(xy * cos(phi), xy * sin(phi), z);
}

static inline float volume_fraction(I3_THREAD Random &rng) {
    const float a = rng.uniform(), b = rng.uniform(), c = rng.uniform();
    return higher(lower(a, b), lower(higher(a, b), c)); // Beta(2, 2)
}

// ---------------------------------------------------------------------------
// Box Geometry & Per-Face Rectangular Observation Grid Helpers
// ---------------------------------------------------------------------------

static inline int first_tangent(int axis) { return axis == 0 ? 1 : 0; }
static inline int second_tangent(int axis) { return axis == 2 ? 1 : 2; }

static inline float face_distance(Vec x, Vec lo, Vec hi, int face) {
    const int axis = face / 2;
    return (face & 1) ? (hi[axis] - x[axis]) : (x[axis] - lo[axis]);
}

static inline Vec on_face(Vec x, Vec lo, Vec hi, int face) {
    const int axis = face / 2;
    x[axis] = (face & 1) ? hi[axis] : lo[axis];
    return x;
}

static inline bool in_box(Vec x, Vec lo, Vec hi) {
    return x.x >= lo.x && x.x <= hi.x &&
           x.y >= lo.y && x.y <= hi.y &&
           x.z >= lo.z && x.z <= hi.z;
}

static inline Vec clip_box(Vec x, Vec lo, Vec hi) {
    return Vec(clip(x.x, lo.x, hi.x), clip(x.y, lo.y, hi.y), clip(x.z, lo.z, hi.z));
}

static inline Vec fold(Vec v, I3UInt active) {
    if (active & 3u) v.x = (active & 1u) ? fabs(v.x) : -fabs(v.x);
    if (active & 12u) v.y = (active & 4u) ? fabs(v.y) : -fabs(v.y);
    if (active & 48u) v.z = (active & 16u) ? fabs(v.z) : -fabs(v.z);
    return v;
}

static inline Vec box_face_start(I3_CONST const I3Problem &p, I3UInt cell, I3_THREAD Random &rng) {
    int face = 5;
    for (int f = 0; f < 5; ++f) {
        if (cell < p.face_offset[f + 1]) {
            face = f;
            break;
        }
    }
    const I3UInt rem = cell - p.face_offset[face];
    const I3UInt ru = p.face_ru[face];
    const I3UInt rv = p.face_rv[face];
    const I3UInt iu = rem / rv;
    const I3UInt iv = rem % rv;
    const int axis = face / 2;
    const int t0 = first_tangent(axis);
    const int t1 = second_tangent(axis);
    const Vec lo = LOAD3(p.box_lo), hi = LOAD3(p.box_hi);
    Vec x(0.0f);
    x[axis] = (face & 1) ? hi[axis] : lo[axis];
    x[t0] = lo[t0] + (hi[t0] - lo[t0]) * ((float(iu) + rng.uniform()) / float(ru));
    x[t1] = lo[t1] + (hi[t1] - lo[t1]) * ((float(iv) + rng.uniform()) / float(rv));
    return x;
}

static inline float lookup_robin_grid(I3_DEVICE const float *grid,
                                      I3_CONST const I3Problem &p,
                                      Vec box_lo,
                                      Vec box_hi,
                                      int face,
                                      Vec y) {
    const int axis = face / 2;
    const int t0 = first_tangent(axis);
    const int t1 = second_tangent(axis);
    const float fu = (y[t0] - box_lo[t0]) / (box_hi[t0] - box_lo[t0]);
    const float fv = (y[t1] - box_lo[t1]) / (box_hi[t1] - box_lo[t1]);
    const I3UInt ru = p.face_ru[face];
    const I3UInt rv = p.face_rv[face];
    const I3UInt iu = I3UInt(clip(floor(fu * float(ru)), 0.0f, float(ru - 1u)));
    const I3UInt iv = I3UInt(clip(floor(fv * float(rv)), 0.0f, float(rv - 1u)));
    return grid[p.face_offset[face] + iu * rv + iv];
}

// ---------------------------------------------------------------------------
// Watertight LBVH Geometry, Containment, Closest Point, Ray, Star-BC Radius
// ---------------------------------------------------------------------------

static inline float aabb_dist_sq(Vec x, I3_DEVICE const I3Node &node) {
    float d2 = 0.0f;
    for (int axis = 0; axis < 3; ++axis) {
        const float lo = node.lower[axis] - x[axis];
        const float hi = x[axis] - node.upper[axis];
        const float gap = higher(0.0f, higher(lo, hi));
        d2 += gap * gap;
    }
    return d2;
}

static inline float aabb_ray_near(Vec x, Vec v, I3_DEVICE const I3Node &node, float best) {
    float near = 0.0f, far = best;
    for (int axis = 0; axis < 3; ++axis) {
        const float lo = node.lower[axis] - x[axis];
        const float hi = node.upper[axis] - x[axis];
        if (v[axis] == 0.0f) {
            if (lo > 0.0f || hi < 0.0f) return i3_huge;
        } else {
            const float inv = 1.0f / v[axis];
            const float a = lo * inv, b = hi * inv;
            near = higher(near, lower(a, b));
            far = lower(far, higher(a, b));
            if (near > far) return i3_huge;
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

static inline bool triangle_ray(I3_THREAD const Ray &ray, Vec a, Vec b, Vec c, float t_min,
                                I3_THREAD float &t_out, I3_THREAD Vec &hit_point) {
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
                                        I3_DEVICE const I3Node *nodes,
                                        I3_DEVICE const I3Triangle *triangles,
                                        I3_THREAD int *stack) {
    MeshRayHit result{Vec(0.0f), i3_huge, 0.0f, -1};
    float best = limit;
    if (aabb_ray_near(x, direction, nodes[0], best) > best) return result;
    const Ray ray(x, direction);
    const float t_min = ignore_tri >= 0 ? 1e-7f : 0.0f;
    int depth = 0, current = 0;
    for (;;) {
        I3_DEVICE const I3Node &node = nodes[current];
        if (node.left >= 0) {
            const float a = aabb_ray_near(x, direction, nodes[node.left], best);
            const float b = aabb_ray_near(x, direction, nodes[node.right], best);
            const float near = lower(a, b), far = higher(a, b);
            if (near <= best && near < i3_huge) {
                const bool left_first = a <= b;
                if (far <= best && far < i3_huge) stack[depth++] = left_first ? node.right : node.left;
                current = left_first ? node.left : node.right;
                continue;
            }
        } else {
            const int id = -1 - node.left;
            if (id != ignore_tri) {
                I3_DEVICE const I3Triangle &tri = triangles[id];
                const float cos_angle = -dot(LOAD3(tri.n), direction);
                if (cos_angle > 1e-7f) {
                    const Vec a = LOAD3(tri.a), b = LOAD3(tri.b), c = LOAD3(tri.c);
                    float t_hit = i3_huge;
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
                                 I3_DEVICE const I3Node *nodes,
                                 I3_DEVICE const I3Triangle *triangles,
                                 I3_THREAD int *stack) {
    float best = limit;
    bool hit_any = false;
    if (aabb_ray_near(x, direction, nodes[0], best) > best) return i3_huge;
    const Ray ray(x, direction);
    const float t_min = ignore_tri >= 0 ? 1e-7f : 0.0f;
    int depth = 0, current = 0;
    for (;;) {
        I3_DEVICE const I3Node &node = nodes[current];
        if (node.left >= 0) {
            const float a = aabb_ray_near(x, direction, nodes[node.left], best);
            const float b = aabb_ray_near(x, direction, nodes[node.right], best);
            const float near = lower(a, b), far = higher(a, b);
            if (near <= best && near < i3_huge) {
                const bool left_first = a <= b;
                if (far <= best && far < i3_huge) stack[depth++] = left_first ? node.right : node.left;
                current = left_first ? node.left : node.right;
                continue;
            }
        } else {
            const int id = -1 - node.left;
            if (id != ignore_tri) {
                I3_DEVICE const I3Triangle &tri = triangles[id];
                const Vec a = LOAD3(tri.a), b = LOAD3(tri.b), c = LOAD3(tri.c);
                float t_hit = i3_huge;
                Vec p_hit(0.0f);
                if (triangle_ray(ray, a, b, c, t_min, t_hit, p_hit) && t_hit <= best) {
                    best = t_hit;
                    hit_any = true;
                }
            }
        }
        do {
            if (!depth) return hit_any ? best : i3_huge;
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
                                           I3_DEVICE const I3Node *nodes,
                                           I3_DEVICE const I3Triangle *triangles,
                                           I3_THREAD int *stack) {
    MeshClosest result{x, max_R, -1};
    float best2 = lower(i3_huge, max_R * max_R);
    if (aabb_dist_sq(x, nodes[0]) >= best2) return result;
    int depth = 0, current = 0;
    for (;;) {
        I3_DEVICE const I3Node &node = nodes[current];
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
            I3_DEVICE const I3Triangle &tri = triangles[id];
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
                                      I3_DEVICE const I3Node *nodes,
                                      I3_DEVICE const I3Triangle *triangles,
                                      I3_THREAD int *stack) {
    return mesh_closest_tri(x, max_R, nodes, triangles, stack).distance;
}

static inline bool is_front_edge(int adj, Vec x, Vec edge_v, int on_tri,
                                 I3_DEVICE const I3Triangle *triangles) {
    if (adj == on_tri) return true;
    return dot(LOAD3(triangles[adj].n), x - edge_v) > 0.0f;
}

// Unified star-shaped radius for mixed Robin (C) + Pure Neumann (M) + Dirichlet (L) solid LBVH:
//  - Dirichlet triangles strictly clamp R <= dist(x, tri) (exact WoS exclusion).
//  - Robin triangles clamp R by silhouette edges, concave intrusion, and Robin non-negativity.
//  - Neumann triangles clamp R by silhouette edges and concave intrusion only (mu = 0).
static inline float mesh_star_radius(Vec x, float max_R, float h_C, int on_tri,
                                     I3_DEVICE const I3Node *nodes,
                                     I3_DEVICE const I3Triangle *triangles,
                                     I3_THREAD int *stack) {
    float best_R = max_R;
    float best_R2 = lower(i3_huge, best_R * best_R);
    if (aabb_dist_sq(x, nodes[0]) >= best_R2) return best_R;
    const Vec on_n = on_tri >= 0 ? LOAD3(triangles[on_tri].n) : Vec(0.0f);

    int depth = 0, current = 0;
    for (;;) {
        I3_DEVICE const I3Node &node = nodes[current];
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
            I3_DEVICE const I3Triangle &tri = triangles[id];
            const Vec a = LOAD3(tri.a), b = LOAD3(tri.b), c = LOAD3(tri.c);

            if (tri.bc_type == I3_BC_DIRICHLET) {
                const Vec q = triangle_closest_point(x, a, b, c);
                const Vec diff = q - x;
                const float d2 = dot(diff, diff);
                if (d2 < best_R2) {
                    best_R2 = d2;
                    best_R = sqrt(d2);
                }
            } else {
                const Vec n = LOAD3(tri.n);
                const float pa = dot(n, x - a);
                const float pb = dot(n, x - b);
                const float pc = dot(n, x - c);
                const bool front = (id == on_tri) ? true : (higher(pa, higher(pb, pc)) > -1e-5f);

                // 1. Silhouette edges (both Robin and Neumann).
                const Vec verts[3] = {a, b, c};
                for (int e = 0; e < 3; ++e) {
                    const int adj = tri.adjacent[e];
                    if (adj >= 0 && adj < id && id != on_tri && adj != on_tri) continue;
                    const float d2 = segment_dist_sq(x, verts[e], verts[(e + 1) % 3]);
                    if (d2 < best_R2) {
                        const bool front_e = (id == on_tri) ? true : (dot(n, x - verts[e]) > 0.0f);
                        if (adj < 0 || is_front_edge(adj, x, verts[e], on_tri, triangles) != front_e) {
                            best_R2 = d2;
                            best_R = sqrt(d2);
                        }
                    }
                }

                // 2. Non-self triangles: concave intrusion guard + grazing/Robin non-negativity bound.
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
                    if (!clamped_to_d && front) {
                        // Robin uses exact h_C non-negativity bound; Pure Neumann uses a conservative
                        // grazing-hit guard mu_guard = 30 to bound g_base = travel*(1-frac)/hit_cos <= 1/30
                        // (zero bias: any smaller valid star-shaped ball satisfies the exact same Green identity).
                        const float mu_tri = (tri.bc_type == I3_BC_ROBIN) ? higher(h_C, 10.0f) : 30.0f;
                        const float mu_tri_safe = 1.01f * mu_tri;
                        const float plane_d = higher(0.0f, lower(pa, lower(pb, pc)) - 1e-7f);
                        if (6.75f * plane_d < mu_tri_safe * best_R2) {
                            const Vec q = triangle_closest_point(x, a, b, c);
                            const Vec diff = q - x;
                            const float d2 = dot(diff, diff);
                            if (d2 < best_R2) {
                                const float d = sqrt(d2);
                                const float p = lower(d, plane_d);
                                float r_lim = d;
                                if (p > 0.0f) {
                                    const float mu_d2 = mu_tri_safe * d2;
                                    r_lim = (mu_d2 <= 3.0f * p)
                                        ? sqrt(6.75f * p / mu_tri_safe)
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
        }
        do {
            if (!depth) return (best_R < max_R) ? higher(0.0f, best_R * 0.999f - 2e-7f) : best_R;
            current = stack[--depth];
        } while (aabb_dist_sq(x, nodes[current]) >= best_R2);
    }
}

// Watertight 3-direction parity containment check.
static inline bool owns_edge(Vec a, Vec b, bool positive) {
    if (a.y != b.y) return (a.y < b.y) == positive;
    return a.x != b.x && (a.x > b.x) == positive;
}

static inline bool ray_crosses(I3_THREAD const Ray &ray, I3_DEVICE const I3Triangle &triangle,
                               I3_THREAD bool &ambiguous) {
#pragma clang fp contract(off)
    const Vec a = ray.coordinates(LOAD3(triangle.a));
    const Vec b = ray.coordinates(LOAD3(triangle.b));
    const Vec c = ray.coordinates(LOAD3(triangle.c));
    const float u = b.x * c.y - b.y * c.x;
    const float v = c.x * a.y - c.y * a.x;
    const float w = a.x * b.y - a.y * b.x;
    const float lo = lower(u, lower(v, w)), hi = higher(u, higher(v, w));
    const float xy = higher(higher(fabs(a.x), fabs(a.y)),
                            higher(higher(fabs(b.x), fabs(b.y)), higher(fabs(c.x), fabs(c.y))));
    const float depth = higher(fabs(a.z), higher(fabs(b.z), fabs(c.z)));
    const float tolerance = (8.0f * 0x1p-23f) * (xy + depth) * xy;
    if (lo < -tolerance && hi > tolerance) return false;
    ambiguous |= (lo >= -tolerance && lo <= tolerance) || (hi >= -tolerance && hi <= tolerance);
    if (lo < 0.0f && hi > 0.0f) return false;
    const float det = (u + v) + w;
    if (det == 0.0f) return false;
    const bool positive = det > 0.0f;
    if ((u == 0.0f && !owns_edge(b, c, positive)) ||
        (v == 0.0f && !owns_edge(c, a, positive)) ||
        (w == 0.0f && !owns_edge(a, b, positive)))
        return false;
    const float t_scaled = (u * a.z + v * b.z) + w * c.z;
    return positive ? (t_scaled > 0.0f) : (t_scaled < 0.0f);
}

static inline bool may_cross_aabb(Vec x, Vec inverse, I3_DEVICE const I3Node &node) {
    float near = 0.0f, far = i3_huge;
    for (int axis = 0; axis < 3; ++axis) {
        near = higher(near, (node.lower[axis] - x[axis]) * inverse[axis]);
        far = lower(far, (node.upper[axis] - x[axis]) * inverse[axis]);
    }
    return near <= far * (1.0f + 4.0f * 0x1p-23f);
}

static inline bool mesh_parity(Vec x, Vec direction, I3_DEVICE const I3Node *nodes,
                               I3_DEVICE const I3Triangle *triangles, I3_THREAD bool &ambiguous) {
    const Ray ray(x, direction);
    const Vec inverse(1.0f / direction.x, 1.0f / direction.y, 1.0f / direction.z);
    int stack[64];
    int depth = 1;
    stack[0] = 0;
    bool inside = false;
    while (depth) {
        I3_DEVICE const I3Node &node = nodes[stack[--depth]];
        if (!may_cross_aabb(x, inverse, node)) continue;
        if (node.left < 0) {
            inside ^= ray_crosses(ray, triangles[-1 - node.left], ambiguous);
        } else {
            stack[depth++] = node.left;
            stack[depth++] = node.right;
        }
    }
    return inside;
}

static inline bool mesh_contains(Vec x, I3_DEVICE const I3Node *nodes,
                                 I3_DEVICE const I3Triangle *triangles) {
    for (int axis = 0; axis < 3; ++axis)
        if (x[axis] < nodes[0].lower[axis] || x[axis] > nodes[0].upper[axis]) return false;
    bool ambiguous = false;
    bool inside = mesh_parity(x, Vec(0.37139067f, 0.74278271f, 0.55708605f), nodes, triangles, ambiguous);
    if (!ambiguous) return inside;
    ambiguous = false;
    inside = mesh_parity(x, Vec(0.63137829f, 0.35902745f, 0.68736261f), nodes, triangles, ambiguous);
    if (!ambiguous) return inside;
    return mesh_parity(x, Vec(0.58138734f, 0.75844151f, 0.29473287f), nodes, triangles, ambiguous);
}

// ---------------------------------------------------------------------------
// Screened Ball Kernel & Robin Radius Helpers
// ---------------------------------------------------------------------------

static inline float exp_difference(float a) {
    if (a < 0.025f) return a * (1.0f + a * (-0.5f + a * (1.0f / 6.0f - a / 24.0f)));
    return 1.0f - exp(-a);
}

struct Ball3 {
    float radius, a, inverse_trace;

    Ball3(float r, float lambda)
        : radius(r), a(lambda * r),
          inverse_trace(a > 0.0f ? 2.0f * a / exp_difference(2.0f * a) : 1.0f) {}

    float green_ratio(float fraction) const {
        if (a == 0.0f) return 1.0f;
        const float b = 2.0f * a * (1.0f - fraction);
        const float phi = b > 0.0f ? exp_difference(b) / b : 1.0f;
        return exp(-a * fraction) * phi * inverse_trace;
    }

    float survival(float fraction) const {
        if (a == 0.0f) return 1.0f;
        if (fraction >= 1.0f) return exp(-a) * inverse_trace;
        const float b = 2.0f * a * (1.0f - fraction);
        return exp(-a * fraction) *
               (0.5f * fraction * (1.0f + exp(-b)) + exp_difference(b) / (2.0f * a)) *
               inverse_trace;
    }

    float disk_mass() const {
        return a > 0.0f ? radius * tanh(0.5f * a) / (2.0f * a) : 0.25f * radius;
    }

    float disk_first_moment() const {
        const float a2 = a * a;
        const float ratio = a < 0.5f
            ? (1.0f / 6.0f) - a2 * ((7.0f / 360.0f) - a2 * (31.0f / 15120.0f))
            : (1.0f - survival(1.0f)) / a2;
        return radius * radius * ratio / i3_pi;
    }
};

static inline float robin_radius(float d, float mu) {
    if (mu <= 0.0f) return i3_huge;
    const float a = mu * d;
    return a <= 3.0f ? sqrt(6.75f * d / mu) : d / (1.0f - 1.0f / a);
}

static inline float box_robin_mass(I3UInt active, float beta, I3_THREAD const Ball3 &ball) {
    if (active == 0u || beta <= 0.0f) return 0.0f;
    const int faces = int(bool(active & 3u)) + int(bool(active & 12u)) + int(bool(active & 48u));
    float mass = 2.0f * float(faces) * beta * ball.disk_mass();
    if (faces > 1) {
        const float first_moment = 2.0f * float(faces - 1) * beta * ball.disk_first_moment();
        mass += first_moment * float(faces) * beta;
    }
    return mass;
}

static inline bool apply_rr(I3_THREAD float &throughput, float rr_threshold, I3_THREAD Random &rng) {
    if (throughput <= 0.0f) return false;
    if (rr_threshold > 0.0f && throughput < rr_threshold) {
        const float q_rr = clip(throughput / rr_threshold, 0.0f, 0.5f);
        if (rng.uniform() >= q_rr) return false;
        throughput /= q_rr;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Single-Domain 3D Cardinal Cubic B-Spline Evaluator (1 Ghost Node Per End)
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

static inline CubicBasis cubic_basis(float coord, float lo, float hi, I3UInt n) {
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
    I3_DEVICE const float *data;
    float level;
};

static inline SplineTaps spline3_taps(I3_CONST const I3Spline &s, I3_DEVICE const float *coeff,
                                      Vec point) {
    const CubicBasis bx = cubic_basis(point.x, s.x_lo, s.x_hi, s.nx);
    const CubicBasis by = cubic_basis(point.y, s.y_lo, s.y_hi, s.ny);
    const CubicBasis bz = cubic_basis(point.z, s.z_lo, s.z_hi, s.nz);
    const float inv_hx = float(s.nx - 1u) / (s.x_hi - s.x_lo);
    const float inv_hy = float(s.ny - 1u) / (s.y_hi - s.y_lo);
    const float inv_hz = float(s.nz - 1u) / (s.z_hi - s.z_lo);
    const int row = int(s.nx) + 2;
    const int plane = row * (int(s.ny) + 2);
    const I3_DEVICE float *base = coeff + bz.index * plane + by.index * row + bx.index;
    return {bx, by, bz, inv_hx, inv_hy, inv_hz, row, plane, base, s.level};
}

static inline Row row4(I3_DEVICE const float *p) {
#ifdef __METAL_VERSION__
    return Row(*reinterpret_cast<I3_DEVICE const packed_float4 *>(p));
#else
    return Row(p[0], p[1], p[2], p[3]);
#endif
}

struct SplineValGrad {
    float val;
    Vec grad;
};

struct SplineValLap {
    float val;
    float lap;
};

struct SplineAll {
    float val;
    Vec grad;
    float lap;
};

static inline float spline3_val(I3_CONST const I3Spline &s, I3_DEVICE const float *coeff, Vec point) {
#pragma clang fp contract(off)
    const SplineTaps t = spline3_taps(s, coeff, point);
    const float c0 = t.data[0];
    const Row ref(c0);
    Row planes;
    for (int z = 0; z < 4; ++z) {
        Row rows;
        const I3_DEVICE float *zp = t.data + z * t.plane;
        for (int y = 0; y < 4; ++y) {
            rows[y] = dot(row4(zp + y * t.row) - ref, t.x.weights);
        }
        planes[z] = dot(rows, t.y.weights);
    }
    return t.level + (c0 + dot(planes, t.z.weights));
}

static inline float spline3_axis_deriv(I3_CONST const I3Spline &s, I3_DEVICE const float *coeff,
                                       Vec point, int axis) {
#pragma clang fp contract(off)
    const SplineTaps t = spline3_taps(s, coeff, point);
    const Row wx = axis == 0 ? t.x.first() * t.inv_hx : t.x.weights;
    const Row wy = axis == 1 ? t.y.first() * t.inv_hy : t.y.weights;
    const Row wz = axis == 2 ? t.z.first() * t.inv_hz : t.z.weights;
    const Row ref(t.data[0]);
    Row planes;
    for (int z = 0; z < 4; ++z) {
        Row rows;
        const I3_DEVICE float *zp = t.data + z * t.plane;
        for (int y = 0; y < 4; ++y) {
            rows[y] = dot(row4(zp + y * t.row) - ref, wx);
        }
        planes[z] = dot(rows, wy);
    }
    return dot(planes, wz);
}

static inline SplineValGrad spline3_val_grad(I3_CONST const I3Spline &s, I3_DEVICE const float *coeff,
                                             Vec point) {
#pragma clang fp contract(off)
    const SplineTaps t = spline3_taps(s, coeff, point);
    const Row dx = t.x.first() * t.inv_hx;
    const Row dy = t.y.first() * t.inv_hy;
    const Row dz = t.z.first() * t.inv_hz;
    const float c0 = t.data[0];
    const Row ref(c0);
    Row pv, px, py;
    for (int z = 0; z < 4; ++z) {
        Row rv, rx;
        const I3_DEVICE float *zp = t.data + z * t.plane;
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

static inline SplineValLap spline3_val_lap(I3_CONST const I3Spline &s, I3_DEVICE const float *coeff,
                                           Vec point) {
#pragma clang fp contract(off)
    const SplineTaps t = spline3_taps(s, coeff, point);
    const Row dxx = t.x.second() * (t.inv_hx * t.inv_hx);
    const Row dyy = t.y.second() * (t.inv_hy * t.inv_hy);
    const Row dzz = t.z.second() * (t.inv_hz * t.inv_hz);
    const float c0 = t.data[0];
    const Row ref(c0);
    Row pv, pxy;
    for (int z = 0; z < 4; ++z) {
        Row rv, rxx;
        const I3_DEVICE float *zp = t.data + z * t.plane;
        for (int y = 0; y < 4; ++y) {
            const Row c = row4(zp + y * t.row) - ref;
            rv[y] = dot(c, t.x.weights);
            rxx[y] = dot(c, dxx);
        }
        pv[z] = dot(rv, t.y.weights);
        pxy[z] = dot(rxx, t.y.weights) + dot(rv, dyy);
    }
    const float val = t.level + (c0 + dot(pv, t.z.weights));
    const float lap = dot(pxy, t.z.weights) + dot(pv, dzz);
    return {val, lap};
}

static inline SplineAll spline3_eval_all(I3_CONST const I3Spline &s, I3_DEVICE const float *coeff,
                                         Vec point) {
#pragma clang fp contract(off)
    const SplineTaps t = spline3_taps(s, coeff, point);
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
        const I3_DEVICE float *zp = t.data + z * t.plane;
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
// Unified Homogeneous 4-Physics Walk (I Vol Source, C Robin, M Neumann, L Dirichlet)
// ---------------------------------------------------------------------------

struct WalkResult {
    float y;
    float c;
    I3UInt steps;
    I3UInt truncated;
    I3UInt bad_weight;
};

static inline WalkResult walk_icml3d(I3_CONST const I3Problem &p,
                                     I3_CONST const I3Batch &b,
                                     I3_DEVICE const I3Node *solid_nodes,
                                     I3_DEVICE const I3Triangle *solid_tris,
                                     I3_DEVICE const I3Node *src_nodes,
                                     I3_DEVICE const I3Triangle *src_tris,
                                     I3_DEVICE const float *robin_grid,
                                     I3_CONST const I3Spline *spline,
                                     I3_DEVICE const float *sp_coeff,
                                     Vec start,
                                     Random geom_rng) {
#ifdef __METAL_VERSION__
    (void)b;
#endif
    WalkResult out{0.0f, 0.0f, 0u, 0u, 0u};

    const bool has_solid = I3_HAS(I3_FEAT_SOLID_MESH, (b.solid_nodes > 0u && b.solid_triangles > 0u));
    const bool has_vol_source = I3_HAS(I3_FEAT_VOL_SOURCE, (b.src_nodes > 0u && b.src_triangles > 0u));
    const bool has_robin_grid = I3_HAS(I3_FEAT_ROBIN_GRID, (robin_grid != nullptr));
    const bool has_spline = I3_HAS(I3_FEAT_SPLINE, (spline != nullptr && sp_coeff != nullptr));

    const Vec box_lo = LOAD3(p.box_lo);
    const Vec box_hi = LOAD3(p.box_hi);
    const float lam = sqrt(higher(0.0f, p.sigma));

    Random vol_rng = geom_rng;
    vol_rng.stream += 1u;
    Random face_rng = geom_rng;
    face_rng.stream += 3u;
    Random rr_rng = geom_rng;
    rr_rng.stream += 4u;
    Random flux_rng = geom_rng;
    flux_rng.stream += 6u;

    Vec x = start;
    int on_tri = -1;

    float throughput = 1.0f;
    float reward = 0.0f, reward_comp = 0.0f;
    float ctrl = 0.0f, ctrl_comp = 0.0f;
    if (has_spline) {
        ctrl = -spline3_val(*spline, sp_coeff, start);
    }
    bool terminated = false;
    int bvh_stack[64];

    for (I3UInt step = 1u; step <= p.max_steps; ++step) {
        out.steps = step;

        // -------------------------------------------------------------------
        // Branch B: Walk is ON solid Robin (C) or Pure Neumann (M) boundary
        // -------------------------------------------------------------------
        if (on_tri >= 0) {
            const I3UInt on_bc = solid_tris[on_tri].bc_type;
            const Vec n_inward = LOAD3(solid_tris[on_tri].n);
            const float mu_on = (on_bc == I3_BC_ROBIN) ? p.h_C : 0.0f;

            float R = p.flat_radius_obj;
            if (mu_on > 0.0f) R = lower(R, 0.25f / mu_on);
            for (int f = 0; f < 6; ++f) {
                R = lower(R, face_distance(x, box_lo, box_hi, f));
            }
            const float R_cap = R;
            R = mesh_star_radius(x, R_cap, p.h_C, on_tri, solid_nodes, solid_tris, bvh_stack);
            if (R < 1e-6f) {
                I3_DEVICE const I3Triangle &tri = solid_tris[on_tri];
                const Vec centroid = (LOAD3(tri.a) + LOAD3(tri.b) + LOAD3(tri.c)) * (1.0f / 3.0f);
                const Vec to_c = centroid - x;
                const float len_c = norm(to_c);
                if (len_c > 0.0f) {
                    const Vec x_old = x;
                    const float shift = lower(1e-5f, 0.25f * len_c);
                    x = x + to_c * (shift / len_c);
                    if (has_spline) {
                        kahan_add(ctrl, ctrl_comp, throughput * (
                            spline3_val(*spline, sp_coeff, x_old) -
                            spline3_val(*spline, sp_coeff, x)));
                    }
                    R = mesh_star_radius(x, R_cap, p.h_C, on_tri, solid_nodes, solid_tris, bvh_stack);
                }
                R = higher(R, 1e-6f);
            }
            if (!(R > 0.0f && R < i3_huge && isfinite(R))) {
                out.bad_weight = 1u;
                out.y = reward;
                out.c = ctrl;
                return out;
            }

            const Ball3 ball(R, lam);
            const float robin_mass = 2.0f * mu_on * ball.disk_mass();
            const float denom = 1.0f + robin_mass;

            if (on_bc == I3_BC_ROBIN) {
                if (robin_mass > 0.0f && p.u_C != 0.0f) {
                    kahan_add(reward, reward_comp, throughput * (robin_mass / denom) * p.u_C);
                }
                if (has_spline) {
                    if (robin_mass > 0.0f) {
                        kahan_add(ctrl, ctrl_comp, throughput * (robin_mass / denom) *
                                  spline3_val(*spline, sp_coeff, x));
                    }
                    const Vec helper = fabs(n_inward.x) < 0.9f ? Vec(1.0f, 0.0f, 0.0f) : Vec(0.0f, 1.0f, 0.0f);
                    const Vec e1 = unit(cross(helper, n_inward));
                    const Vec e2 = cross(n_inward, e1);
                    const float sd = lower(flux_rng.uniform(), flux_rng.uniform());
                    const float phi = 2.0f * i3_pi * flux_rng.uniform();
                    const Vec yd = x + (e1 * cos(phi) + e2 * sin(phi)) * (sd * R);
                    const float dn_omega = -dot(n_inward, spline3_val_grad(*spline, sp_coeff, yd).grad);
                    kahan_add(ctrl, ctrl_comp, (throughput / denom) * (0.5f * R * ball.green_ratio(sd)) * dn_omega);
                }
            } else {
                // Pure Neumann M: mu_on = 0, robin_mass = 0, denom = 1.
                if (!has_spline) {
                    if (p.g_N != 0.0f) {
                        kahan_add(reward, reward_comp, throughput * (2.0f * ball.disk_mass()) * p.g_N);
                    }
                } else {
                    const Vec helper = fabs(n_inward.x) < 0.9f ? Vec(1.0f, 0.0f, 0.0f) : Vec(0.0f, 1.0f, 0.0f);
                    const Vec e1 = unit(cross(helper, n_inward));
                    const Vec e2 = cross(n_inward, e1);
                    const float sd = lower(flux_rng.uniform(), flux_rng.uniform());
                    const float phi = 2.0f * i3_pi * flux_rng.uniform();
                    const Vec yd = x + (e1 * cos(phi) + e2 * sin(phi)) * (sd * R);
                    const float w_d = throughput * (0.5f * R * ball.green_ratio(sd));
                    if (p.g_N != 0.0f) {
                        // Bit 1 enables pathwise pairing against the native analytic
                        // constant-flux reward; only the control needs disk quadrature.
                        const float flux_weight = (p.control_flags & 2u)
                            ? throughput * (2.0f * ball.disk_mass()) : w_d;
                        kahan_add(reward, reward_comp, flux_weight * p.g_N);
                    }
                    const float dn_omega = -dot(n_inward, spline3_val_grad(*spline, sp_coeff, yd).grad);
                    kahan_add(ctrl, ctrl_comp, w_d * dn_omega);
                }
            }

            Vec v = sphere_direction(geom_rng);
            if (dot(v, n_inward) < 0.0f) v = -v;

            float travel = R;
            int hit_tri = -1;
            int hit_face = -1;
            Vec hit_point(0.0f);
            float hit_cos = 0.0f;

            for (int axis = 0; axis < 3; ++axis) {
                const float speed = fabs(v[axis]);
                if (speed == 0.0f) continue;
                const int f = 2 * axis + (v[axis] > 0.0f ? 1 : 0);
                const float t = face_distance(x, box_lo, box_hi, f) / speed;
                if (t < travel) {
                    travel = t;
                    hit_face = f;
                }
            }
            {
                const MeshRayHit mh = mesh_ray_front(x, v, travel, on_tri, solid_nodes, solid_tris, bvh_stack);
                if (mh.triangle >= 0 && mh.distance < travel) {
                    travel = mh.distance;
                    hit_tri = mh.triangle;
                    hit_point = mh.point;
                    hit_cos = mh.cos_angle;
                    hit_face = -1;
                }
            }

            // Paired ray-clipped volumetric source I & spline residual integral.
            if (has_vol_source || has_spline) {
                const float sv = volume_fraction(vol_rng);
                if (sv * R < travel) {
                    const Vec yv = x + v * (sv * R);
                    const float base_v = (throughput / denom) * (R * R * (1.0f / 6.0f)) * ball.green_ratio(sv);
                    if (has_vol_source && p.q_I != 0.0f && mesh_contains(yv, src_nodes, src_tris)) {
                        kahan_add(reward, reward_comp, base_v * p.q_I);
                    }
                    if (has_spline) {
                        const SplineValLap vl = spline3_val_lap(*spline, sp_coeff, yv);
                        kahan_add(ctrl, ctrl_comp, base_v * (p.sigma * vl.val - vl.lap));
                    }
                }
            }

            const float frac = clip(travel / R, 0.0f, 1.0f);
            float surv = ball.survival(frac) / denom;
            if (hit_tri >= 0) {
                const I3UInt hit_bc = solid_tris[hit_tri].bc_type;
                if (hit_bc == I3_BC_DIRICHLET) {
                    const float s_hit = clip(surv, 0.0f, 1.0f);
                    kahan_add(reward, reward_comp, throughput * s_hit * p.g_D);
                    if (has_spline) {
                        kahan_add(ctrl, ctrl_comp, throughput * s_hit * spline3_val(*spline, sp_coeff, hit_point));
                    }
                    terminated = true;
                    break;
                }
                const float g_base = (travel * (1.0f - frac) / hit_cos) * ball.green_ratio(frac);
                if (hit_bc == I3_BC_ROBIN) {
                    const float abs_w = p.h_C * g_base;
                    if (p.u_C != 0.0f) {
                        kahan_add(reward, reward_comp, (throughput / denom) * abs_w * p.u_C);
                    }
                    if (has_spline) {
                        const SplineValGrad vg = spline3_val_grad(*spline, sp_coeff, hit_point);
                        const float g_norm = -dot(LOAD3(solid_tris[hit_tri].n), vg.grad) + p.h_C * vg.val;
                        kahan_add(ctrl, ctrl_comp, (throughput / denom) * g_base * g_norm);
                    }
                    surv = (ball.survival(frac) - abs_w) / denom;
                } else {
                    // Pure Neumann M hit: abs_w = 0.
                    if (p.g_N != 0.0f) {
                        kahan_add(reward, reward_comp, (throughput / denom) * g_base * p.g_N);
                    }
                    if (has_spline) {
                        const SplineValGrad vg = spline3_val_grad(*spline, sp_coeff, hit_point);
                        const float g_norm = -dot(LOAD3(solid_tris[hit_tri].n), vg.grad);
                        kahan_add(ctrl, ctrl_comp, (throughput / denom) * g_base * g_norm);
                    }
                    surv = ball.survival(frac) / denom;
                }
            } else if (hit_face >= 0) {
                const float d_f = face_distance(x, box_lo, box_hi, hit_face);
                if (d_f > 0.0f) {
                    const float g_base = (travel * travel / d_f) * (1.0f - frac) * ball.green_ratio(frac);
                    if (p.beta_box > 0.0f) {
                        const float abs_w = p.beta_box * g_base;
                        if (p.outer_value != 0.0f) {
                            kahan_add(reward, reward_comp, (throughput / denom) * abs_w * p.outer_value);
                        }
                        surv = (ball.survival(frac) - abs_w) / denom;
                    }
                    if (has_robin_grid || has_spline) {
                        const Vec y_hit = on_face(x + v * travel, box_lo, box_hi, hit_face);
                        if (has_robin_grid) {
                            const float e_val = lookup_robin_grid(robin_grid, p, box_lo, box_hi, hit_face, y_hit);
                            kahan_add(reward, reward_comp, (throughput / denom) * g_base * e_val);
                        }
                        if (has_spline) {
                            const int axis = hit_face / 2;
                            const float fsign = (hit_face & 1) ? 1.0f : -1.0f;
                            const SplineValGrad vg = spline3_val_grad(*spline, sp_coeff, y_hit);
                            const float g_norm = fsign * vg.grad[axis] + p.beta_box * vg.val;
                            kahan_add(ctrl, ctrl_comp, (throughput / denom) * g_base * g_norm);
                        }
                    }
                }
            }

            if (surv < -1e-4f || !isfinite(surv)) {
                out.bad_weight = 1u;
                out.y = reward;
                out.c = ctrl;
                return out;
            }
            throughput *= clip(surv, 0.0f, 1.0f);
            if (!apply_rr(throughput, p.rr_threshold, rr_rng)) {
                terminated = true;
                break;
            }

            if (hit_tri >= 0) {
                x = hit_point;
                on_tri = hit_tri;
            } else {
                x = x + v * travel;
                if (hit_face < 0) {
                    const float plane_d = dot(n_inward, x - LOAD3(solid_tris[on_tri].a));
                    if (plane_d <= 0.0f) {
                        const Vec x_old = x;
                        x = x + n_inward * (1e-6f - plane_d);
                        if (has_spline) {
                            kahan_add(ctrl, ctrl_comp, throughput * (
                                spline3_val(*spline, sp_coeff, x_old) -
                                spline3_val(*spline, sp_coeff, x)));
                        }
                    }
                }
                on_tri = -1;
                if (hit_face >= 0) x = on_face(x, box_lo, box_hi, hit_face);
                x = clip_box(x, box_lo, box_hi);
            }
            continue;
        }

        // -------------------------------------------------------------------
        // Branch D: Strictly interior or on outer box Robin face/edge/corner
        // -------------------------------------------------------------------
        I3UInt active_box = 0u;
        float R = i3_huge;
        {
            const Vec x_pre = x;
            for (int f = 0; f < 6; ++f) {
                if (face_distance(x, box_lo, box_hi, f) <= p.eps_box) {
                    x = on_face(x, box_lo, box_hi, f);
                    active_box |= (1u << f);
                }
            }
            if (has_spline && (x.x != x_pre.x || x.y != x_pre.y || x.z != x_pre.z)) {
                kahan_add(ctrl, ctrl_comp, throughput * (
                    spline3_val(*spline, sp_coeff, x_pre) -
                    spline3_val(*spline, sp_coeff, x)));
            }
            if (active_box != 0u) {
                R = p.flat_radius_box;
                if (p.beta_box > 0.0f) R = lower(R, 0.25f / p.beta_box);
                for (int f = 0; f < 6; ++f) {
                    if ((active_box & (1u << f)) == 0u) {
                        R = lower(R, face_distance(x, box_lo, box_hi, f));
                    }
                }
            } else {
                for (int f = 0; f < 6; ++f) {
                    const float d_f = face_distance(x, box_lo, box_hi, f);
                    R = lower(R, p.beta_box > 0.0f ? robin_radius(d_f, 1.01f * p.beta_box) : d_f);
                }
            }
        }

        bool skip_mesh_ray = false;
        if (has_solid) {
            const MeshClosest mc = mesh_closest_tri(x, R, solid_nodes, solid_tris, bvh_stack);
            if (mc.triangle < 0) {
                // Solid mesh is farther than R: ball is strictly disjoint from C, M, L.
                skip_mesh_ray = true;
            } else if (solid_tris[mc.triangle].bc_type == I3_BC_DIRICHLET) {
                // Closest solid point is on Dirichlet L.
                if (mc.distance <= p.eps_dir) {
                    if (p.g_D != 0.0f) {
                        kahan_add(reward, reward_comp, throughput * p.g_D);
                    }
                    if (has_spline) {
                        // Bit 0 closes the auxiliary CV at the stopped state x so
                        // starting inside the Dirichlet shell cancels -v(x) exactly.
                        const Vec endpoint = (p.control_flags & 1u) ? x : mc.point;
                        kahan_add(ctrl, ctrl_comp, throughput * spline3_val(*spline, sp_coeff, endpoint));
                    }
                    terminated = true;
                    break;
                }
                // Exact WoS ball B(x, d_L) is guaranteed disjoint from C, M, AND L!
                R = lower(R, mc.distance);
                skip_mesh_ray = true;
            } else if (mc.distance >= 0.012f) {
                // Exact interior WoS ball disjoint from C, M, and L.
                R = mc.distance;
                skip_mesh_ray = true;
            } else {
                // Near Robin C or Neumann M: compute tight local star-shaped radius.
                const float local_cap = lower(R, higher(mc.distance * 1.5f, 0.020f));
                R = mesh_star_radius(x, local_cap, p.h_C, -1, solid_nodes, solid_tris, bvh_stack);
                if (R <= 1e-6f) {
                    if (has_spline) {
                        kahan_add(ctrl, ctrl_comp, throughput * (
                            spline3_val(*spline, sp_coeff, x) -
                            spline3_val(*spline, sp_coeff, mc.point)));
                    }
                    x = mc.point;
                    on_tri = mc.triangle;
                    continue;
                }
            }
        }

        if (!(R > 0.0f && R < i3_huge && isfinite(R))) {
            out.bad_weight = 1u;
            out.y = reward;
            out.c = ctrl;
            return out;
        }

        const Ball3 ball(R, lam);
        const float robin_mass = box_robin_mass(active_box, p.beta_box, ball);
        const float denom = 1.0f + robin_mass;
        if (robin_mass > 0.0f && p.outer_value != 0.0f) {
            kahan_add(reward, reward_comp, throughput * (robin_mass / denom) * p.outer_value);
        }
        if ((has_robin_grid || has_spline) && active_box != 0u) {
            const float half_r = (throughput / denom) * (0.5f * R);
            const int faces = int(bool(active_box & 3u)) + int(bool(active_box & 12u)) + int(bool(active_box & 48u));
            if (has_spline && robin_mass > 0.0f) {
                kahan_add(ctrl, ctrl_comp, throughput * (robin_mass / denom) *
                          spline3_val(*spline, sp_coeff, x));
            }
            float corner_src = 0.0f;
            for (int f = 0; f < 6; ++f) {
                if ((active_box & (1u << f)) == 0u) continue;
                const float u1 = face_rng.uniform(), u2 = face_rng.uniform();
                const float s = lower(u1, u2);
                const float phi = 2.0f * i3_pi * face_rng.uniform();
                const int axis = f / 2;
                const float fsign = (f & 1) ? 1.0f : -1.0f;
                Vec tang(0.0f);
                tang[first_tangent(axis)] = cos(phi);
                tang[second_tangent(axis)] = sin(phi);
                const Vec y = on_face(x, box_lo, box_hi, f) + fold(tang, active_box) * (s * R);
                if (in_box(y, box_lo, box_hi)) {
                    const float gr = ball.green_ratio(s);
                    if (has_robin_grid) {
                        const float e_val = lookup_robin_grid(robin_grid, p, box_lo, box_hi, f, y);
                        kahan_add(reward, reward_comp, half_r * gr * e_val);
                    }
                    if (has_spline) {
                        const float d_ax = spline3_axis_deriv(*spline, sp_coeff, y, axis);
                        kahan_add(ctrl, ctrl_comp, half_r * gr * fsign * d_ax);
                    }
                }
                if (has_robin_grid && faces > 1 && p.beta_box > 0.0f) {
                    corner_src += lookup_robin_grid(robin_grid, p, box_lo, box_hi, f, x);
                }
            }
            if (has_robin_grid && faces > 1 && p.beta_box > 0.0f) {
                const float first_moment = 2.0f * float(faces - 1) * p.beta_box * ball.disk_first_moment();
                kahan_add(reward, reward_comp, (throughput / denom) * first_moment * corner_src);
            }
        }

        const Vec v = fold(sphere_direction(geom_rng), active_box);
        float travel = R;
        int hit_type = 0; // 0: sphere shell, 1: box face, 2: solid mesh
        int hit_face = -1;
        int hit_tri = -1;
        Vec hit_point(0.0f);
        float hit_cos = 0.0f;

        if (active_box == 0u) {
            for (int axis = 0; axis < 3; ++axis) {
                const float speed = fabs(v[axis]);
                if (speed == 0.0f) continue;
                const int f = 2 * axis + (v[axis] > 0.0f ? 1 : 0);
                const float t = face_distance(x, box_lo, box_hi, f) / speed;
                if (t < travel) {
                    travel = t;
                    hit_type = 1;
                    hit_face = f;
                }
            }
        }
        if (has_solid && !skip_mesh_ray) {
            const MeshRayHit mh = mesh_ray_front(x, v, travel, -1, solid_nodes, solid_tris, bvh_stack);
            if (mh.triangle >= 0 && mh.distance < travel) {
                travel = mh.distance;
                hit_type = 2;
                hit_tri = mh.triangle;
                hit_point = mh.point;
                hit_cos = mh.cos_angle;
            }
        }

        // Paired ray-clipped volumetric source I & spline residual integral.
        if (has_vol_source || has_spline) {
            const float sv = volume_fraction(vol_rng);
            if (sv * R < travel) {
                const Vec yv = x + v * (sv * R);
                if (in_box(yv, box_lo, box_hi)) {
                    const float base_v = (throughput / denom) * (R * R * (1.0f / 6.0f)) * ball.green_ratio(sv);
                    if (has_vol_source && p.q_I != 0.0f && mesh_contains(yv, src_nodes, src_tris)) {
                        kahan_add(reward, reward_comp, base_v * p.q_I);
                    }
                    if (has_spline) {
                        const SplineValLap vl = spline3_val_lap(*spline, sp_coeff, yv);
                        kahan_add(ctrl, ctrl_comp, base_v * (p.sigma * vl.val - vl.lap));
                    }
                }
            }
        }

        const float frac = clip(travel / R, 0.0f, 1.0f);
        float surv = ball.survival(frac) / denom;
        if (hit_type == 1) {
            const float d_f = face_distance(x, box_lo, box_hi, hit_face);
            if (d_f > 0.0f) {
                const float g_base = (travel * travel / d_f) * (1.0f - frac) * ball.green_ratio(frac);
                if (p.beta_box > 0.0f) {
                    const float abs_w = p.beta_box * g_base;
                    if (p.outer_value != 0.0f) {
                        kahan_add(reward, reward_comp, (throughput / denom) * abs_w * p.outer_value);
                    }
                    surv = (ball.survival(frac) - abs_w) / denom;
                }
                if (has_robin_grid || has_spline) {
                    const Vec y_hit = on_face(x + v * travel, box_lo, box_hi, hit_face);
                    if (has_robin_grid) {
                        const float e_val = lookup_robin_grid(robin_grid, p, box_lo, box_hi, hit_face, y_hit);
                        kahan_add(reward, reward_comp, (throughput / denom) * g_base * e_val);
                    }
                    if (has_spline) {
                        const int axis = hit_face / 2;
                        const float fsign = (hit_face & 1) ? 1.0f : -1.0f;
                        const SplineValGrad vg = spline3_val_grad(*spline, sp_coeff, y_hit);
                        const float g_norm = fsign * vg.grad[axis] + p.beta_box * vg.val;
                        kahan_add(ctrl, ctrl_comp, (throughput / denom) * g_base * g_norm);
                    }
                }
            }
        } else if (hit_type == 2) {
            const I3UInt hit_bc = solid_tris[hit_tri].bc_type;
            if (hit_bc == I3_BC_DIRICHLET) {
                const float s_hit = clip(surv, 0.0f, 1.0f);
                kahan_add(reward, reward_comp, throughput * s_hit * p.g_D);
                if (has_spline) {
                    kahan_add(ctrl, ctrl_comp, throughput * s_hit * spline3_val(*spline, sp_coeff, hit_point));
                }
                terminated = true;
                break;
            }
            const float g_base = (travel * (1.0f - frac) / hit_cos) * ball.green_ratio(frac);
            if (hit_bc == I3_BC_ROBIN) {
                const float abs_w = p.h_C * g_base;
                if (p.u_C != 0.0f) {
                    kahan_add(reward, reward_comp, (throughput / denom) * abs_w * p.u_C);
                }
                if (has_spline) {
                    const SplineValGrad vg = spline3_val_grad(*spline, sp_coeff, hit_point);
                    const float g_norm = -dot(LOAD3(solid_tris[hit_tri].n), vg.grad) + p.h_C * vg.val;
                    kahan_add(ctrl, ctrl_comp, (throughput / denom) * g_base * g_norm);
                }
                surv = (ball.survival(frac) - abs_w) / denom;
            } else {
                // Pure Neumann M hit.
                if (p.g_N != 0.0f) {
                    kahan_add(reward, reward_comp, (throughput / denom) * g_base * p.g_N);
                }
                if (has_spline) {
                    const SplineValGrad vg = spline3_val_grad(*spline, sp_coeff, hit_point);
                    const float g_norm = -dot(LOAD3(solid_tris[hit_tri].n), vg.grad);
                    kahan_add(ctrl, ctrl_comp, (throughput / denom) * g_base * g_norm);
                }
                surv = ball.survival(frac) / denom;
            }
        }

        if (surv < -1e-4f || !isfinite(surv)) {
            out.bad_weight = 1u;
            out.y = reward;
            out.c = ctrl;
            return out;
        }
        throughput *= clip(surv, 0.0f, 1.0f);
        if (!apply_rr(throughput, p.rr_threshold, rr_rng)) {
            terminated = true;
            break;
        }

        if (hit_type == 2) {
            x = hit_point;
            on_tri = hit_tri;
        } else {
            x = x + v * travel;
            if (hit_type == 1) x = on_face(x, box_lo, box_hi, hit_face);
            x = clip_box(x, box_lo, box_hi);
        }
    }

    if (!terminated) {
        out.truncated = 1u;
        if (has_spline) {
            kahan_add(ctrl, ctrl_comp, throughput * spline3_val(*spline, sp_coeff, x));
        }
    }
    out.y = reward;
    out.c = ctrl;
    return out;
}

static inline WalkResult run_walk_sample(I3_CONST const I3Problem &p,
                                         I3_CONST const I3Batch &b,
                                         I3_DEVICE const I3Point *points,
                                         I3_DEVICE const I3Node *solid_nodes,
                                         I3_DEVICE const I3Triangle *solid_tris,
                                         I3_DEVICE const I3Node *src_nodes,
                                         I3_DEVICE const I3Triangle *src_tris,
                                         I3_DEVICE const float *robin_grid,
                                         I3_CONST const I3Spline *spline,
                                         I3_DEVICE const float *sp_coeff,
                                         I3UInt q,
                                         I3UInt w) {
    const I3UInt id = (b.start_mode == I3_START_BOX_FACES) ? (b.cell_offset + q) : points[q].id;
    Random rng{b.walk_offset + w, id, b.seed_lo, b.seed_hi, b.stream * 8u};
    Random jitter_rng = rng;
    jitter_rng.stream += 2u;
    const Vec start = (b.start_mode == I3_START_BOX_FACES)
        ? box_face_start(p, id, jitter_rng)
        : LOAD3(points[q].point);
    return walk_icml3d(p, b, solid_nodes, solid_tris, src_nodes, src_tris,
                       robin_grid, spline, sp_coeff, start, rng);
}

static inline WalkResult run_stencil_sample(I3_CONST const I3Problem &p,
                                            I3_CONST const I3Batch &b,
                                            I3_DEVICE const I3Stencil *stencils,
                                            I3_DEVICE const I3Node *solid_nodes,
                                            I3_DEVICE const I3Triangle *solid_tris,
                                            I3_DEVICE const I3Node *src_nodes,
                                            I3_DEVICE const I3Triangle *src_tris,
                                            I3_DEVICE const float *robin_grid,
                                            I3_CONST const I3Spline *spline,
                                            I3_DEVICE const float *sp_coeff,
                                            I3UInt q,
                                            I3UInt w) {
    I3_DEVICE const I3Stencil &st = stencils[q];
    const Random base_rng{b.walk_offset + w, st.id, b.seed_lo, b.seed_hi, b.stream * 8u};
    float acc_y = 0.0f, comp_y = 0.0f;
    float acc_c = 0.0f, comp_c = 0.0f;
    I3UInt steps = 0u, truncs = 0u, bads = 0u;
    for (I3UInt j = 0u; j < st.count; ++j) {
        const WalkResult res = walk_icml3d(p, b, solid_nodes, solid_tris, src_nodes, src_tris,
                                           robin_grid, spline, sp_coeff, LOAD3(st.points[j]), base_rng);
        kahan_add(acc_y, comp_y, st.weights[j] * res.y);
        kahan_add(acc_c, comp_c, st.weights[j] * res.c);
        steps += res.steps;
        truncs += res.truncated;
        bads += res.bad_weight;
    }
    return WalkResult{acc_y, acc_c, steps, truncs, bads};
}

static inline void eval_philox(I3_DEVICE const I3PhiloxInput &query, I3_DEVICE I3UInt *output) {
    I3UInt words[4] = {query.counter[0], query.counter[1], query.counter[2], query.counter[3]};
    philox4x32(words, query.key[0], query.key[1]);
    for (int i = 0; i < 4; ++i) output[i] = words[i];
}

#ifdef __METAL_VERSION__

kernel void philox_test(device const I3PhiloxInput *query [[buffer(0)]],
                        device uint *output [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    eval_philox(query[i], output + 4 * i);
}

kernel void lbvh_contains(device const I3Node *nodes [[buffer(0)]],
                          device const I3Triangle *triangles [[buffer(1)]],
                          device const I3Point *points [[buffer(2)]],
                          device uint *output [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    output[i] = mesh_contains(LOAD3(points[i].point), nodes, triangles) ? 1u : 0u;
}

kernel void lbvh_ray_dist(device const I3Node *nodes [[buffer(0)]],
                          device const I3Triangle *triangles [[buffer(1)]],
                          device const I3RayQuery *queries [[buffer(2)]],
                          device float *output [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    int stack[64];
    device const I3RayQuery &rq = queries[i];
    output[i] = mesh_ray_any(LOAD3(rq.origin), LOAD3(rq.direction), rq.limit, rq.ignore_tri,
                             nodes, triangles, stack);
}

kernel void lbvh_signed_dist(device const I3Node *nodes [[buffer(0)]],
                             device const I3Triangle *triangles [[buffer(1)]],
                             device const float *points [[buffer(2)]],
                             device float *out_sdf [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    int stack[64];
    const Vec pt(points[3u * i], points[3u * i + 1u], points[3u * i + 2u]);
    const float d = mesh_closest_dist(pt, i3_huge, nodes, triangles, stack);
    out_sdf[i] = mesh_contains(pt, nodes, triangles) ? -d : d;
}

kernel void spline3_eval_kernel(constant I3Spline &spline [[buffer(0)]],
                                device const float *coeff [[buffer(1)]],
                                device const float *points [[buffer(2)]],
                                device float *out_5f [[buffer(3)]],
                                uint i [[thread_position_in_grid]]) {
    const Vec pt(points[3u * i], points[3u * i + 1u], points[3u * i + 2u]);
    const SplineAll r = spline3_eval_all(spline, coeff, pt);
    device float *dst = out_5f + 5u * i;
    dst[0] = r.val;
    dst[1] = r.grad.x;
    dst[2] = r.grad.y;
    dst[3] = r.grad.z;
    dst[4] = r.lap;
}

static inline void reduce_tile(float sum_y, float sum_yy, uint total_steps,
                               uint truncations, uint bad_weights,
                               constant I3Batch &b, device I3Moments *output,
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
            output[q] = I3Moments{sum_y, sum_yy, total_steps, truncations, bad_weights, 0u};
        }
        return;
    }
    const I3Moments total{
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

kernel void icml_walks_moments(constant I3Problem &p [[buffer(0)]],
                               constant I3Batch &b [[buffer(1)]],
                               device const I3Point *points [[buffer(2)]],
                               device const I3Node *solid_nodes [[buffer(3)]],
                               device const I3Triangle *solid_tris [[buffer(4)]],
                               device const I3Node *src_nodes [[buffer(5)]],
                               device const I3Triangle *src_tris [[buffer(6)]],
                               device const float *robin_grid [[buffer(7)]],
                               device I3Moments *output [[buffer(8)]],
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
        const WalkResult res = run_walk_sample(p, b, points, solid_nodes, solid_tris, src_nodes, src_tris,
                                               robin_grid, nullptr, nullptr, q, w);
        kahan_add(sum_y, comp_y, res.y);
        kahan_add(sum_yy, comp_yy, res.y * res.y);
        total_steps += res.steps;
        truncations += res.truncated;
        bad_weights += res.bad_weight;
    }
    reduce_tile(sum_y, sum_yy, total_steps, truncations, bad_weights, b, output, tile, lane, width, packed, q);
}

kernel void icml_stencil_walks_moments(constant I3Problem &p [[buffer(0)]],
                                       constant I3Batch &b [[buffer(1)]],
                                       device const I3Stencil *stencils [[buffer(2)]],
                                       device const I3Node *solid_nodes [[buffer(3)]],
                                       device const I3Triangle *solid_tris [[buffer(4)]],
                                       device const I3Node *src_nodes [[buffer(5)]],
                                       device const I3Triangle *src_tris [[buffer(6)]],
                                       device const float *robin_grid [[buffer(7)]],
                                       device I3Moments *output [[buffer(8)]],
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
        const WalkResult res = run_stencil_sample(p, b, stencils, solid_nodes, solid_tris, src_nodes, src_tris,
                                                  robin_grid, nullptr, nullptr, q, w);
        kahan_add(sum_y, comp_y, res.y);
        kahan_add(sum_yy, comp_yy, res.y * res.y);
        total_steps += res.steps;
        truncations += res.truncated;
        bad_weights += res.bad_weight;
    }
    reduce_tile(sum_y, sum_yy, total_steps, truncations, bad_weights, b, output, tile, lane, width, packed, q);
}

static inline void reduce_cv_tile(float sum_y, float sum_c, float sum_yy, float sum_cc, float sum_dd,
                                  uint total_steps, uint truncations, uint bad_weights,
                                  constant I3Batch &b, device I3CVMoments *output,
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
            output[q] = I3CVMoments{sum_y, sum_c, sum_yy, sum_cc, sum_dd, total_steps, truncations, bad_weights};
        }
        return;
    }
    const I3CVMoments total{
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

kernel void icml_cv_walks_moments(constant I3Problem &p [[buffer(0)]],
                                  constant I3Batch &b [[buffer(1)]],
                                  device const I3Point *points [[buffer(2)]],
                                  device const I3Node *solid_nodes [[buffer(3)]],
                                  device const I3Triangle *solid_tris [[buffer(4)]],
                                  device const I3Node *src_nodes [[buffer(5)]],
                                  device const I3Triangle *src_tris [[buffer(6)]],
                                  device const float *robin_grid [[buffer(7)]],
                                  constant I3Spline &spline [[buffer(8)]],
                                  device const float *sp_coeff [[buffer(9)]],
                                  device I3CVMoments *output [[buffer(10)]],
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
        const WalkResult res = run_walk_sample(p, b, points, solid_nodes, solid_tris, src_nodes, src_tris,
                                               robin_grid, &spline, sp_coeff, q, w);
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

kernel void icml_cv_stencil_walks_moments(constant I3Problem &p [[buffer(0)]],
                                          constant I3Batch &b [[buffer(1)]],
                                          device const I3Stencil *stencils [[buffer(2)]],
                                          device const I3Node *solid_nodes [[buffer(3)]],
                                          device const I3Triangle *solid_tris [[buffer(4)]],
                                          device const I3Node *src_nodes [[buffer(5)]],
                                          device const I3Triangle *src_tris [[buffer(6)]],
                                          device const float *robin_grid [[buffer(7)]],
                                          constant I3Spline &spline [[buffer(8)]],
                                          device const float *sp_coeff [[buffer(9)]],
                                          device I3CVMoments *output [[buffer(10)]],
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
        const WalkResult res = run_stencil_sample(p, b, stencils, solid_nodes, solid_tris, src_nodes, src_tris,
                                                  robin_grid, &spline, sp_coeff, q, w);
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
