// Anisotropic-box Moving Dirichlet & DiffWoS (Miller et al., 2024a) Metal/CPU kernels.
// Faithful generalization of sculpt_3d's verified engine from [-0.5, 0.5]^3 to arbitrary
// anisotropic boxes [-hx, hx] x [-hy, hy] x [-hz, hz] with exact area-weighted sensor loss.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define SD_CONST constant
#define SD_DEVICE device
#define SD_THREAD thread
using Vec = float3;
using Row = float4;
#else
#include <cmath>
#define SD_CONST
#define SD_DEVICE
#define SD_THREAD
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
    explicit Vec(float value = 0) : x(value), y(value), z(value) {}
    Vec(float a, float b, float c) : x(a), y(b), z(c) {}
    float operator[](int i) const { return i == 0 ? x : i == 1 ? y : z; }
    float &operator[](int i) { return i == 0 ? x : i == 1 ? y : z; }
    Vec operator+(Vec v) const { return Vec(x+v.x, y+v.y, z+v.z); }
    Vec operator-(Vec v) const { return Vec(x-v.x, y-v.y, z-v.z); }
    Vec operator*(float a) const { return Vec(x*a, y*a, z*a); }
    Vec operator/(float a) const { return Vec(x/a, y/a, z/a); }
};

struct Row {
    float x, y, z, w;
    explicit Row(float value = 0) : x(value), y(value), z(value), w(value) {}
    Row(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {}
    float &operator[](int i) { return i == 0 ? x : i == 1 ? y : i == 2 ? z : w; }
    Row operator-(Row r) const { return Row(x-r.x, y-r.y, z-r.z, w-r.w); }
    Row operator+(Row r) const { return Row(x+r.x, y+r.y, z+r.z, w+r.w); }
    Row operator*(float a) const { return Row(x*a, y*a, z*a, w*a); }
};

static inline float dot(Vec a, Vec b) { return (a.x*b.x + a.y*b.y) + a.z*b.z; }
static inline float dot(Row a, Row b) { return (a.x*b.x + a.y*b.y) + (a.z*b.z + a.w*b.w); }
static inline Vec cross(Vec a, Vec b) {
    return Vec(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x);
}
static inline SDUInt mulhi(SDUInt a, SDUInt b) { return (uint64_t(a) * b) >> 32; }
#endif

static SD_CONST const float sd_pi = 3.14159265358979323846f;
static SD_CONST const float sd_no_hit = 3.4028234663852886e38f;
static inline float lower(float a, float b) { return a < b ? a : b; }
static inline float higher(float a, float b) { return a > b ? a : b; }
static inline float clip(float x, float lo, float hi) { return lower(hi, higher(lo, x)); }
static inline float norm(Vec x) { return sqrt(dot(x, x)); }
static inline Vec unit(Vec x) { return x / norm(x); }
#define LOAD3(array) Vec((array)[0], (array)[1], (array)[2])

static inline void philox4x32(SD_THREAD SDUInt *v, SDUInt key0, SDUInt key1) {
    SDUInt a = v[0], b = v[1], c = v[2], d = v[3];
    for (int round = 0; round < 10; ++round) {
        const SDUInt hi0 = mulhi(0xD2511F53u, a), hi1 = mulhi(0xCD9E8D57u, c);
        const SDUInt lo0 = 0xD2511F53u * a, lo1 = 0xCD9E8D57u * c;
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
    SDUInt walk, query, key0, key1, stream, block = 0, next = 4;
    SDUInt words[4]{};

    float uniform() {
        if (next == 4) {
            words[0] = block++; words[1] = walk; words[2] = query; words[3] = stream;
            philox4x32(words, key0, key1);
            next = 0;
        }
        return (float(words[next++] >> 9) + 0.5f) * 0x1p-23f;
    }
};

static inline Vec sphere_direction(SD_THREAD Random &rng) {
    const float z = 2.0f * rng.uniform() - 1.0f, phi = 2.0f * sd_pi * rng.uniform();
    const float xy = sqrt(higher(0.0f, 1.0f - z * z));
    return Vec(xy * cos(phi), xy * sin(phi), z);
}

static inline float volume_fraction(SD_THREAD Random &rng) {
    const float a = rng.uniform(), b = rng.uniform(), c = rng.uniform();
    return higher(lower(a, b), lower(higher(a, b), c));
}

static inline int first_tangent(int axis) { return axis == 0 ? 1 : 0; }
static inline int second_tangent(int axis) { return axis == 2 ? 1 : 2; }
static inline float face_sign(int face) { return (face % 2) ? 1.0f : -1.0f; }

static inline float face_distance(SD_CONST const SDProblem &p, Vec x, int face) {
    const int axis = face / 2;
    return p.box_half[axis] - face_sign(face) * x[axis];
}

static inline Vec on_face(SD_CONST const SDProblem &p, Vec x, int face) {
    const int axis = face / 2;
    x[axis] = p.box_half[axis] * face_sign(face);
    return x;
}

static inline bool in_box(SD_CONST const SDProblem &p, Vec x) {
    return fabs(x.x) <= p.box_half[0] && fabs(x.y) <= p.box_half[1] && fabs(x.z) <= p.box_half[2];
}

static inline Vec clip_box(SD_CONST const SDProblem &p, Vec x) {
    return Vec(clip(x.x, -p.box_half[0], p.box_half[0]),
               clip(x.y, -p.box_half[1], p.box_half[1]),
               clip(x.z, -p.box_half[2], p.box_half[2]));
}

static inline Vec fold(Vec v, SDUInt active) {
    if (active & 3u) v.x = (active & 1u) ? fabs(v.x) : -fabs(v.x);
    if (active & 12u) v.y = (active & 4u) ? fabs(v.y) : -fabs(v.y);
    if (active & 48u) v.z = (active & 16u) ? fabs(v.z) : -fabs(v.z);
    return v;
}

struct Projection { Vec point, barycentric; };
struct MeshHit { Vec point, barycentric; float distance; int triangle; };

static inline Projection triangle_closest(Vec x, Vec a, Vec b, Vec c) {
    const Vec ab = b - a, ac = c - a, ap = x - a;
    const float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0 && d2 <= 0) return {a, Vec(1, 0, 0)};
    const Vec bp = x - b;
    const float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0 && d4 <= d3) return {b, Vec(0, 1, 0)};
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) {
        const float t = d1 / (d1 - d3);
        return {a + ab * t, Vec(1 - t, t, 0)};
    }
    const Vec cp = x - c;
    const float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0 && d5 <= d6) return {c, Vec(0, 0, 1)};
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) {
        const float t = d2 / (d2 - d6);
        return {a + ac * t, Vec(1 - t, 0, t)};
    }
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0 && d4 >= d3 && d5 >= d6) {
        const float t = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return {b + (c - b) * t, Vec(0, 1 - t, t)};
    }
    const Vec normal = cross(ab, ac);
    const float inv_area2 = 1.0f / dot(normal, normal);
    const float w1 = dot(cross(ap, ac), normal) * inv_area2;
    const float w2 = dot(cross(ab, ap), normal) * inv_area2;
    return {x - normal * (dot(ap, normal) * inv_area2), Vec(1 - w1 - w2, w1, w2)};
}

struct Ray {
    Vec origin, direction;
    int i, j, k;
    float shear_i, shear_j, scale;

    Ray(Vec x, Vec v) : origin(x), direction(v) {
        k = fabs(v.x) > fabs(v.y) ? 0 : 1;
        if (fabs(v.z) > fabs(v[k])) k = 2;
        i = (k + 1) % 3; j = (i + 1) % 3;
        if (v[k] < 0) { const int t = i; i = j; j = t; }
        scale = 1.0f / v[k];
        shear_i = v[i] * scale; shear_j = v[j] * scale;
    }

    Vec coordinates(Vec x) const {
        const Vec p = x - origin;
        return Vec(p[i] - shear_i * p[k], p[j] - shear_j * p[k], p[k] * scale);
    }
};

static inline MeshHit triangle_ray(SD_THREAD const Ray &ray, Vec a, Vec b, Vec c, float t_min) {
    const Vec p = ray.coordinates(a), q = ray.coordinates(b), r = ray.coordinates(c);
    const float u = q.x * r.y - q.y * r.x, v = r.x * p.y - r.y * p.x, w = p.x * q.y - p.y * q.x;
    const float det = (u + v) + w;
    if (det == 0 || (lower(u, lower(v, w)) < 0 && higher(u, higher(v, w)) > 0))
        return {Vec(0), Vec(0), sd_no_hit, -1};
    const float t = ((u * p.z + v * q.z) + w * r.z) / det;
    if (t < t_min) return {Vec(0), Vec(0), sd_no_hit, -1};
    return {ray.origin + ray.direction * t, Vec(u, v, w) / det, t, -1};
}

template <bool IsRay>
static inline float aabb_near(Vec x, Vec v, SD_DEVICE const SDNode &node, float best) {
    float near = 0, far = best;
    for (int axis = 0; axis < 3; ++axis) {
        const float lo = node.lower[axis] - x[axis], hi = node.upper[axis] - x[axis];
        if (!IsRay) {
            const float gap = higher(0.0f, higher(lo, -hi));
            near += gap * gap;
        } else if (v[axis] == 0) {
            if (lo > 0 || hi < 0) return sd_no_hit;
        } else {
            const float a = lo / v[axis], b = hi / v[axis];
            near = higher(near, lower(a, b));
            far = lower(far, higher(a, b));
            if (near > far) return sd_no_hit;
        }
    }
    return near;
}

template <bool IsRay>
static inline MeshHit mesh_query(Vec x, Vec direction, float limit,
                                 SD_DEVICE const SDNode *nodes,
                                 SD_DEVICE const SDTriangle *triangles, int ignore = -1,
                                 float t_min = 0) {
    MeshHit result{Vec(0), Vec(0), sd_no_hit, -1};
    float best = IsRay ? limit : lower(sd_no_hit, limit * limit);
    if (aabb_near<IsRay>(x, direction, nodes[0], best) > best) return result;
    const Ray ray(x, IsRay ? direction : Vec(1, 0, 0));
    int stack[64];
    int depth = 0, current = 0;
    for (;;) {
        SD_DEVICE const SDNode &node = nodes[current];
        if (node.left >= 0) {
            const float a = aabb_near<IsRay>(x, direction, nodes[node.left], best);
            const float b = aabb_near<IsRay>(x, direction, nodes[node.right], best);
            const float near = lower(a, b), far = higher(a, b);
            if (near <= best && near < sd_no_hit) {
                const bool left_first = a <= b;
                if (far <= best && far < sd_no_hit) stack[depth++] = left_first ? node.right : node.left;
                current = left_first ? node.left : node.right;
                continue;
            }
        } else {
            const int id = -1 - node.left;
            if (id != ignore) {
                SD_DEVICE const SDTriangle &triangle = triangles[id];
                const Vec a = LOAD3(triangle.a), b = LOAD3(triangle.b), c = LOAD3(triangle.c);
                MeshHit hit;
                if (IsRay) {
                    hit = triangle_ray(ray, a, b, c, t_min);
                } else {
                    const auto proj = triangle_closest(x, a, b, c);
                    const Vec delta = proj.point - x;
                    hit = {proj.point, proj.barycentric, dot(delta, delta), id};
                }
                if (hit.distance < sd_no_hit && (hit.distance < best ||
                    (hit.distance == best && (result.triangle < 0 || id < result.triangle)))) {
                    best = hit.distance;
                    hit.triangle = id;
                    result = hit;
                }
            }
        }
        do {
            if (!depth) {
                if (!IsRay && result.triangle >= 0) result.distance = sqrt(best);
                return result;
            }
            current = stack[--depth];
        } while (aabb_near<IsRay>(x, direction, nodes[current], best) > best);
    }
}

static inline bool owns_edge(Vec a, Vec b, bool positive) {
    if (a.y != b.y) return (a.y < b.y) == positive;
    return a.x != b.x && (a.x > b.x) == positive;
}

static inline bool ray_crosses(SD_THREAD const Ray &ray, SD_DEVICE const SDTriangle &triangle,
                               SD_THREAD bool &ambiguous) {
#pragma clang fp contract(off)
    const Vec a = ray.coordinates(LOAD3(triangle.a));
    const Vec b = ray.coordinates(LOAD3(triangle.b));
    const Vec c = ray.coordinates(LOAD3(triangle.c));
    const float u = b.x * c.y - b.y * c.x, v = c.x * a.y - c.y * a.x, w = a.x * b.y - a.y * b.x;
    const float lo = lower(u, lower(v, w)), hi = higher(u, higher(v, w));
    const float xy = higher(higher(fabs(a.x), fabs(a.y)),
                            higher(higher(fabs(b.x), fabs(b.y)), higher(fabs(c.x), fabs(c.y))));
    const float depth = higher(fabs(a.z), higher(fabs(b.z), fabs(c.z)));
    const float tol = (8 * 0x1p-23f) * (xy + depth) * xy;
    if (lo < -tol && hi > tol) return false;
    ambiguous |= (lo >= -tol && lo <= tol) || (hi >= -tol && hi <= tol);
    if (lo < 0 && hi > 0) return false;
    const float det = (u + v) + w;
    if (det == 0) return false;
    const bool positive = det > 0;
    if ((u == 0 && !owns_edge(b, c, positive)) || (v == 0 && !owns_edge(c, a, positive)) ||
        (w == 0 && !owns_edge(a, b, positive))) return false;
    const float t_scaled = (u * a.z + v * b.z) + w * c.z;
    return positive ? t_scaled > 0 : t_scaled < 0;
}

static inline bool may_cross_aabb(Vec x, Vec inverse, SD_DEVICE const SDNode &node) {
    float near = 0, far = sd_no_hit;
    for (int axis = 0; axis < 3; ++axis) {
        near = higher(near, (node.lower[axis] - x[axis]) * inverse[axis]);
        far = lower(far, (node.upper[axis] - x[axis]) * inverse[axis]);
    }
    return near <= far * (1 + 4 * 0x1p-23f);
}

static inline bool mesh_parity(Vec x, Vec direction, SD_DEVICE const SDNode *nodes,
                               SD_DEVICE const SDTriangle *triangles, SD_THREAD bool &ambiguous) {
    const Ray ray(x, direction);
    const Vec inverse(1 / direction.x, 1 / direction.y, 1 / direction.z);
    int stack[64];
    int depth = 1;
    stack[0] = 0;
    bool inside = false;
    while (depth) {
        SD_DEVICE const SDNode &node = nodes[stack[--depth]];
        if (!may_cross_aabb(x, inverse, node)) continue;
        if (node.left < 0) inside ^= ray_crosses(ray, triangles[-1 - node.left], ambiguous);
        else { stack[depth++] = node.left; stack[depth++] = node.right; }
    }
    return inside;
}

static inline bool mesh_contains(Vec x, SD_DEVICE const SDNode *nodes,
                                 SD_DEVICE const SDTriangle *triangles) {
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

static inline Vec triangle_normal(SD_DEVICE const SDTriangle &triangle) {
    const Vec a = LOAD3(triangle.a);
    return unit(cross(LOAD3(triangle.b) - a, LOAD3(triangle.c) - a));
}

struct Offset { Vec point; float length, ray_distance; };

static inline Offset clamp_offset(SD_CONST const SDProblem &p, Vec s, Vec normal, float ell, int triangle,
                                  SD_DEVICE const SDNode *nodes,
                                  SD_DEVICE const SDTriangle *triangles, bool report_ray) {
    float to_box = sd_no_hit;
    for (int axis = 0; axis < 3; ++axis) {
        const float component = normal[axis];
        if (component != 0)
            to_box = lower(to_box, face_distance(p, s, 2 * axis + (component > 0)) / fabs(component));
    }
    const float cap = lower(ell, 0.45f * to_box);
    const float epsilon = lower(2e-7f, ell * 0.01f);
    const Vec shifted = s + normal * epsilon;
    const float ray_limit = report_ray ? sd_no_hit : cap / 0.45f;
    float distance = mesh_query<true>(shifted, normal, ray_limit, nodes, triangles, triangle).distance;
    const auto near = mesh_query<true>(s, normal, epsilon, nodes, triangles, triangle, 2e-8f);
    distance = lower(distance, near.distance);
    const float length = lower(cap, 0.45f * distance);
    return {s + normal * length, length, distance};
}

static inline SDMeshHit query_mesh(SD_CONST const SDProblem &p, SD_DEVICE const SDMeshQuery &query,
                                   SD_DEVICE const SDNode *nodes,
                                   SD_DEVICE const SDTriangle *triangles) {
    const Vec point = LOAD3(query.point), direction = LOAD3(query.direction);
    if (query.mode == SD_OFFSET) {
        const auto hit = clamp_offset(p, point, direction, query.limit, query.triangle, nodes, triangles, true);
        return {{hit.point.x, hit.point.y, hit.point.z}, hit.length,
                {direction.x, direction.y, direction.z}, query.triangle, {0, 0, 0}, hit.ray_distance};
    }
    const auto hit = query.mode == SD_RAY
        ? mesh_query<true>(point, direction, query.limit, nodes, triangles)
        : mesh_query<false>(point, Vec(0), sd_no_hit, nodes, triangles);
    const Vec n = hit.triangle >= 0 ? triangle_normal(triangles[hit.triangle]) : Vec(0);
    return {{hit.point.x, hit.point.y, hit.point.z}, hit.distance, {n.x, n.y, n.z}, hit.triangle,
            {hit.barycentric.x, hit.barycentric.y, hit.barycentric.z}, sd_no_hit};
}

// ---------------------------------------------------------------------------
// Anisotropic 3D Cardinal Cubic B-Spline Evaluator
// ---------------------------------------------------------------------------

struct CubicBasis {
    int index;
    Row weights;
    float t;
    Row first() const {
        const float s = 1.0f - t;
        return Row(-0.5f * s * s, t * (1.5f * t - 2.0f), s * (2.0f - 1.5f * s), 0.5f * t * t);
    }
    Row second() const { return Row(1.0f - t, 3.0f * t - 2.0f, 1.0f - 3.0f * t, t); }
};

static inline CubicBasis cubic_basis(float x, float half_ext, SDUInt n) {
    const float clamped = clip(x, -half_ext, half_ext);
    const float q = ((clamped + half_ext) / (2.0f * half_ext)) * float(n - 1);
    const int cell = int(clip(floor(q), 0.0f, float(n - 2)));
    const float t = clip(q - float(cell), 0.0f, 1.0f), s = 1.0f - t;
    return {cell, Row(s * s * s, 4.0f + t * t * (3.0f * t - 6.0f),
                      4.0f + s * s * (3.0f * s - 6.0f), t * t * t) * (1.0f / 6.0f), t};
}

struct SplineTaps {
    CubicBasis x, y, z;
    int row, plane;
    SD_DEVICE const float *data;
    float level;
};

static inline SplineTaps spline_taps(SD_CONST const SDSpline &s, SD_DEVICE const float *data,
                                     Vec point, SDUInt field) {
    const auto x = cubic_basis(point.x, s.box_half[0], s.nx);
    const auto y = cubic_basis(point.y, s.box_half[1], s.ny);
    const auto z = cubic_basis(point.z, s.box_half[2], s.nz);
    const int row = int(s.nx) + 2, plane = row * (int(s.ny) + 2), stride = plane * (int(s.nz) + 2);
    return {x, y, z, row, plane, data + field * stride + z.index * plane + y.index * row + x.index,
            data[stride * s.fields + field]};
}

static inline Row row4(SD_DEVICE const float *p) {
#ifdef __METAL_VERSION__
    return Row(*reinterpret_cast<SD_DEVICE const packed_float4 *>(p));
#else
    return Row(p[0], p[1], p[2], p[3]);
#endif
}

template <bool Derivatives>
static inline float contract(SD_THREAD const SplineTaps &taps, float value, Row dx, Row dy, Row dz) {
    const Row reference(taps.data[0]);
    Row planes, derivatives;
    for (int z = 0; z < 4; ++z) {
        Row rows, x_derivatives;
        for (int y = 0; y < 4; ++y) {
            const Row coeff = row4(taps.data + z * taps.plane + y * taps.row) - reference;
            rows[y] = dot(coeff, taps.x.weights);
            if (Derivatives) x_derivatives[y] = dot(coeff, dx);
        }
        planes[z] = dot(rows, taps.y.weights);
        if (Derivatives) derivatives[z] = dot(x_derivatives, taps.y.weights) + dot(rows, dy);
    }
    const float result = value * (taps.level + (taps.data[0] + dot(planes, taps.z.weights)));
    if (Derivatives) return result + dot(derivatives, taps.z.weights) + dot(planes, dz);
    return result;
}

static inline float spline_value(SD_CONST const SDSpline &s, SD_DEVICE const float *data,
                                 Vec x, SDUInt field) {
    const auto taps = spline_taps(s, data, x, field);
    return contract<false>(taps, 1.0f, Row(0), Row(0), Row(0));
}

static inline float spline_operator(SD_CONST const SDSpline &s, SD_DEVICE const float *data, Vec x,
                                    SDUInt field, float value, Vec gradient, float laplacian) {
    const auto taps = spline_taps(s, data, x, field);
    const float inv_hx = float(s.nx - 1) / (2.0f * s.box_half[0]);
    const float inv_hy = float(s.ny - 1) / (2.0f * s.box_half[1]);
    const float inv_hz = float(s.nz - 1) / (2.0f * s.box_half[2]);
    const Row dx = taps.x.first() * (gradient.x * inv_hx) + taps.x.second() * (laplacian * inv_hx * inv_hx);
    const Row dy = taps.y.first() * (gradient.y * inv_hy) + taps.y.second() * (laplacian * inv_hy * inv_hy);
    const Row dz = taps.z.first() * (gradient.z * inv_hz) + taps.z.second() * (laplacian * inv_hz * inv_hz);
    return contract<true>(taps, value, dx, dy, dz);
}

static inline void eval_spline(SD_CONST const SDSpline &s, SD_DEVICE const float *data, Vec x,
                               SD_DEVICE float *output) {
    for (SDUInt field = 0; field < s.fields; ++field) {
        output[5 * field] = spline_value(s, data, x, field);
        for (int axis = 0; axis < 3; ++axis) {
            Vec dir(0);
            dir[axis] = 1.0f;
            output[5 * field + 1 + axis] = spline_operator(s, data, x, field, 0.0f, dir, 0.0f);
        }
        output[5 * field + 4] = spline_operator(s, data, x, field, 0.0f, Vec(0), 1.0f);
    }
}

// ---------------------------------------------------------------------------
// Screened Poisson Walk-on-Spheres with Outer Anisotropic Robin Box
// ---------------------------------------------------------------------------

static inline float exp_difference(float a) {
    if (a < 0.025f) return a * (1.0f + a * (-0.5f + a * (1.0f / 6.0f - a / 24.0f)));
    return 1.0f - exp(-a);
}

struct Ball3 {
    float radius, a, inverse_trace;

    Ball3(float r, float lambda) : radius(r), a(lambda * r),
        inverse_trace(a > 0 ? 2.0f * a / exp_difference(2.0f * a) : 1.0f) {}

    float green_ratio(float fraction) const {
        if (a == 0) return 1.0f;
        const float b = 2.0f * a * (1.0f - fraction);
        const float phi = b > 0 ? exp_difference(b) / b : 1.0f;
        return exp(-a * fraction) * phi * inverse_trace;
    }

    float survival(float fraction) const {
        if (a == 0) return 1.0f;
        if (fraction == 1.0f) return exp(-a) * inverse_trace;
        const float b = 2.0f * a * (1.0f - fraction);
        return exp(-a * fraction) * (0.5f * fraction * (1.0f + exp(-b)) + exp_difference(b) / (2.0f * a)) * inverse_trace;
    }

    float disk_mass() const { return a > 0 ? radius * tanh(0.5f * a) / (2.0f * a) : radius * 0.25f; }

    float disk_first_moment() const {
        const float a2 = a * a;
        const float ratio = a < 0.5f ? 1.0f / 6.0f - a2 * (7.0f / 360.0f - a2 * (31.0f / 15120.0f))
                                     : (1.0f - survival(1.0f)) / a2;
        return radius * radius * ratio / sd_pi;
    }
};

static inline float robin_radius(float d, float mu) {
    const float a = mu * d;
    return a <= 3.0f ? sqrt(6.75f * d / mu) : d / (1.0f - 1.0f / a);
}

static inline float robin_source(SD_CONST const SDProblem &p, SD_DEVICE const float *grid,
                                 SDUInt m, int face, Vec y) {
    const int axis = face / 2;
    const int u = first_tangent(axis), v = second_tangent(axis);
    const SDUInt i = SDUInt(clip(((y[u] + p.box_half[u]) / (2.0f * p.box_half[u])) * float(m), 0.0f, float(m - 1)));
    const SDUInt j = SDUInt(clip(((y[v] + p.box_half[v]) / (2.0f * p.box_half[v])) * float(m), 0.0f, float(m - 1)));
    return grid[(face * m + i) * m + j];
}

static inline Vec box_start(SD_CONST const SDProblem &p, SDUInt cell, SDUInt m, SD_THREAD Random &rng) {
    const SDUInt face = cell / (m * m), i = (cell / m) % m, j = cell % m;
    const int axis = int(face / 2);
    const int u = first_tangent(axis), v = second_tangent(axis);
    Vec x(0);
    x[axis] = p.box_half[axis] * face_sign(int(face));
    x[u] = ((float(i) + rng.uniform()) / float(m) * 2.0f - 1.0f) * p.box_half[u];
    x[v] = ((float(j) + rng.uniform()) / float(m) * 2.0f - 1.0f) * p.box_half[v];
    return x;
}

enum WalkFeature : SDUInt { Lift = 1, RobinGrid = 2, Weighted = 8, IndexedCells = 16 };

struct Walk {
    float y, c;
    MeshHit hit;
    SDUInt steps, failed;
};

static inline void add_face(SD_CONST const SDProblem &p, SD_CONST const SDSpline &s,
                            SD_DEVICE const float *coeff, SD_DEVICE const float *grid,
                            SDUInt field, SDUInt features, SD_THREAD const Ball3 &ball,
                            Vec x, int face, SDUInt active, float weight,
                            SD_THREAD Random &rng, SD_THREAD Walk &out) {
    const float d = face_distance(p, x, face), delta = ball.radius - d;
    if (delta <= 0) return;
    const float a = rng.uniform(), b = rng.uniform();
    const float r = d + delta * lower(a, b);
    const int axis = face / 2;
    const float phi = 2.0f * sd_pi * rng.uniform();
    Vec tangent(0);
    tangent[first_tangent(axis)] = cos(phi);
    tangent[second_tangent(axis)] = sin(phi);
    const Vec y = on_face(p, x, face) + fold(tangent, active) * sqrt((r - d) * (r + d));
    if (!in_box(p, y)) return;
    const bool active_face = (active & (1u << face)) != 0u;
    const float factor = active_face ? 2.0f : 1.0f;
    const float mass = delta * delta / (4.0f * ball.radius) * ball.green_ratio(r / ball.radius);
    const float flux_weight = weight * factor * mass / p.k;
    if (features & RobinGrid) out.y += flux_weight * robin_source(p, grid, p.resolution, face, y);
    if (features & Lift) {
        Vec normal(0);
        normal[axis] = face_sign(face);
        out.c += flux_weight * spline_operator(s, coeff, y, field, active_face ? 0.0f : p.h, normal * p.k, 0.0f);
    }
}

static inline Walk walk(SD_CONST const SDProblem &p, SD_CONST const SDSpline &s,
                        SD_DEVICE const float *coeff, SD_DEVICE const float *grid,
                        SD_DEVICE const SDNode *nodes, SD_DEVICE const SDTriangle *triangles,
                        SDUInt field, SDUInt features, Vec x, Random geometry_rng) {
    Walk out{0, 0, {Vec(0), Vec(0), sd_no_hit, -1}, 0, 0};
    const float lambda = sqrt(p.sigma / p.k), mu = p.h / p.k;
    float weight = 1.0f;
    Random face_rng = geometry_rng, volume_rng = geometry_rng;
    ++face_rng.stream;
    volume_rng.stream += 2;
    if (features & Lift) out.c = -spline_value(s, coeff, x, field);

    for (SDUInt step = 1; step <= p.max_steps; ++step) {
        out.steps = step;
        SDUInt active = 0;
        const Vec original = x;
        for (int face = 0; face < 6; ++face) {
            if (face_distance(p, x, face) <= p.epsilon) {
                x = on_face(p, x, face);
                active |= 1u << face;
            }
        }
        if ((features & Lift) && active && dot(x - original, x - original) > 0) {
            out.c += weight * (spline_value(s, coeff, original, field) - spline_value(s, coeff, x, field));
        }
        float radius = active ? lower(p.flat_radius, 0.25f / mu) : sd_no_hit;
        for (int face = 0; face < 6; ++face) {
            if (active & (1u << face)) continue;
            const float d = face_distance(p, x, face);
            radius = lower(radius, active ? d : robin_radius(d, mu));
        }

        const MeshHit nearest = mesh_query<false>(x, Vec(0), higher(radius, p.epsilon), nodes, triangles);
        if (nearest.distance <= p.epsilon) {
            out.hit = nearest;
            out.y += weight * p.inner_value;
            if (features & Lift) out.c += weight * spline_value(s, coeff, x, field);
            return out;
        }
        radius = lower(radius, nearest.distance);
        if (!(radius > 0 && radius < sd_no_hit)) { out.failed = 1; return out; }

        const Ball3 ball(radius, lambda);
        float robin_mass = 0;
        float corner_source = 0;
        if (active) {
            const int faces = int(bool(active & 3u)) + int(bool(active & 12u)) + int(bool(active & 48u));
            robin_mass = 2.0f * float(faces) * mu * ball.disk_mass();
            if (faces > 1) {
                const float first_moment = 2.0f * float(faces - 1) * mu * ball.disk_first_moment();
                robin_mass += first_moment * float(faces) * mu;
                if (features & RobinGrid) {
                    for (int face = 0; face < 6; ++face)
                        if (active & (1u << face)) corner_source += robin_source(p, grid, p.resolution, face, x);
                    corner_source *= first_moment / p.k;
                }
            }
        }
        const float inverse_denominator = 1.0f / (1.0f + robin_mass);
        const float local_weight = weight * inverse_denominator;
        if (features & RobinGrid) out.y += local_weight * corner_source;
        if ((features & Lift) && active)
            out.c += local_weight * robin_mass * spline_value(s, coeff, x, field);
        if (features & Lift) {
            const Vec direction = fold(sphere_direction(volume_rng), active);
            const float fraction = volume_fraction(volume_rng);
            const Vec y = x + direction * (radius * fraction);
            if (in_box(p, y)) {
                const float mass = radius * radius * (1.0f / 6.0f) * ball.green_ratio(fraction);
                out.c += local_weight * mass * spline_operator(s, coeff, y, field, lambda * lambda, Vec(0), -1.0f);
            }
        }
        if (features & (RobinGrid | Lift)) {
            for (int face = 0; face < 6; ++face)
                add_face(p, s, coeff, grid, field, features, ball, x, face, active, local_weight, face_rng, out);
        }

        const Vec direction = fold(sphere_direction(geometry_rng), active);
        float travel = radius;
        int hit_face = -1;
        if (!active) {
            for (int axis = 0; axis < 3; ++axis) {
                const float speed = fabs(direction[axis]);
                const int face = 2 * axis + (direction[axis] > 0);
                if (speed == 0) continue;
                const float t = face_distance(p, x, face) / speed;
                if (t < travel) { travel = t; hit_face = face; }
            }
        }
        const float fraction = lower(1.0f, travel / radius);
        float survival = ball.survival(fraction) * inverse_denominator;
        if (hit_face >= 0) {
            const float d = face_distance(p, x, hit_face);
            survival -= mu * (travel * travel / d) * (1.0f - fraction) * ball.green_ratio(fraction);
        }
        if (survival < -2e-5f || !isfinite(survival)) { out.failed = 1; return out; }
        if (features & Weighted) {
            weight *= clip(survival, 0.0f, 1.0f);
            if (weight == 0) return out;
        } else if (survival < 1.0f && geometry_rng.uniform() >= survival) {
            return out;
        }
        x = x + direction * travel;
        if (hit_face >= 0) x = on_face(p, x, hit_face);
        x = clip_box(p, x);
    }
    out.failed = 1;
    return out;
}

static inline SDSample walk_sample(SD_CONST const SDProblem &p, SD_CONST const SDBatch &b,
                                   SD_DEVICE const SDPoint *points, SD_DEVICE const SDNode *nodes,
                                   SD_DEVICE const SDTriangle *triangles, SD_DEVICE const float *grid,
                                   SD_CONST const SDSpline &s, SD_DEVICE const float *coeff,
                                   SDUInt q, SDUInt w, SDUInt features, SDUInt start_mode) {
    const SDUInt id = (start_mode == SD_FACE_START && !(features & IndexedCells)) ? (b.cell_offset + q) : points[q].id;
    Random rng{b.walk_offset + w, id, b.seed_lo, b.seed_hi, b.stream * 8u};
    Random jitter = rng;
    jitter.stream += 3u;
    const Vec start = (start_mode == SD_FACE_START) ? box_start(p, id, p.resolution, jitter) : LOAD3(points[q].point);
    const auto result = walk(p, s, coeff, grid, nodes, triangles, b.field, features, start, rng);
    return {result.y, result.c, result.steps, result.failed};
}

#ifdef __METAL_VERSION__
constant SDSpline sd_empty_spline = {{0, 0, 0}, 0, 0, 0, 0, 0};
#endif

static inline SDSplat diffwos_sample(SD_CONST const SDProblem &p, SD_CONST const SDBatch &b,
                                     SD_DEVICE const SDNode *nodes, SD_DEVICE const SDTriangle *triangles,
                                     SDUInt id, SDUInt w, SD_THREAD SDUInt &value,
                                     SD_THREAD SDUInt &failed) {
    Random rng{b.walk_offset + w, id, b.seed_lo, b.seed_hi, b.stream * 8u};
    Random jitter = rng;
    jitter.stream += 3u;
    const Vec start = box_start(p, id, p.resolution, jitter);
#ifdef __METAL_VERSION__
    constant const SDSpline &empty = sd_empty_spline;
#else
    const SDSpline empty{};
#endif
    const auto outer = walk(p, empty, nullptr, nullptr, nodes, triangles, 0, 0, start, rng);
    failed = outer.failed;
    if (outer.hit.triangle < 0) return {-1, 0, 0, 0};
    value = 1;
    const int id_tri = outer.hit.triangle;
    const Vec n = triangle_normal(triangles[id_tri]);
    const auto offset = clamp_offset(p, outer.hit.point, n, p.ell, id_tri, nodes, triangles, false);
    if (!(offset.length > 0)) { ++failed; return {-1, 0, 0, 0}; }
    rng.stream += 4u;
    const auto nested = walk(p, empty, nullptr, nullptr, nodes, triangles, 0, 0, offset.point, rng);
    failed += nested.failed;
    return {id_tri, outer.hit.barycentric.x, outer.hit.barycentric.y, (nested.y - p.inner_value) / offset.length};
}

static inline float splat_weight(SD_CONST const SDProblem &p, SD_CONST const SDBatch &b,
                                 SDUInt cell_id, SDUInt count, float reference) {
    const int face = int(cell_id / (p.resolution * p.resolution));
    const int axis = face / 2;
    const int u = first_tangent(axis), v = second_tangent(axis);
    const float face_area = 4.0f * p.box_half[u] * p.box_half[v];
    const float total_area = 8.0f * (p.box_half[0] * p.box_half[1] + p.box_half[1] * p.box_half[2] + p.box_half[2] * p.box_half[0]);
    const float cell_w = face_area / (total_area * float(p.resolution) * float(p.resolution));
    // Every contributing walk has Y = inner_value (= 1.0).
    const float others = float(b.walks - 1);
    const float residual = float(count - 1) - others * reference;
    return cell_w * residual / (float(b.walks) * others);
}

#ifdef __METAL_VERSION__

constant SDUInt walk_features [[function_constant(0)]];

kernel void sd_lbvh_query(constant SDProblem &p [[buffer(0)]],
                          device const SDNode *nodes [[buffer(1)]],
                          device const SDTriangle *triangles [[buffer(2)]],
                          device const SDMeshQuery *queries [[buffer(3)]],
                          device SDMeshHit *output [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    output[i] = query_mesh(p, queries[i], nodes, triangles);
}

kernel void sd_lbvh_contains(device const SDNode *nodes [[buffer(0)]],
                             device const SDTriangle *triangles [[buffer(1)]],
                             device const SDPoint *points [[buffer(2)]],
                             device uint *output [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    output[i] = mesh_contains(LOAD3(points[i].point), nodes, triangles);
}

kernel void sd_spline3d_eval(constant SDSpline &s [[buffer(0)]], device const float *coeff [[buffer(1)]],
                             device const SDPoint *points [[buffer(2)]], device float *output [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    eval_spline(s, coeff, LOAD3(points[i].point), output + 5 * s.fields * i);
}

static inline void walk_moments(constant SDProblem &p, constant SDBatch &b,
                                device const SDPoint *points, device const SDNode *nodes,
                                device const SDTriangle *triangles, device const float *grid,
                                constant SDSpline &s, device const float *coeff,
                                device SDMoments *output, uint2 tile, uint lane, uint width, uint start_mode) {
    SDMoments sums{};
    const bool packed = b.tile_walks < width;
    const uint q = packed ? tile.x * (width / b.tile_walks) + lane / b.tile_walks : tile.x;
    const uint first = tile.y * b.tile_walks + (packed ? lane % b.tile_walks : lane);
    const uint end = min(b.walks, (tile.y + 1u) * b.tile_walks);
    for (uint w = first; q < b.queries && w < end; w += width) {
        const auto a = walk_sample(p, b, points, nodes, triangles, grid, s, coeff, q, w, walk_features, start_mode);
        sums.sum_y += a.y;
        sums.sum_c += a.c;
        sums.sum_yy += a.y * a.y;
        sums.sum_cc += a.c * a.c;
        sums.sum_yc += a.y * a.c;
        sums.steps += a.steps;
        sums.failures += a.failed;
    }
    if (packed) {
        for (ushort shift = 1; shift < b.tile_walks; shift *= 2) {
            sums.sum_y += simd_shuffle_down(sums.sum_y, shift);
            sums.sum_c += simd_shuffle_down(sums.sum_c, shift);
            sums.sum_yy += simd_shuffle_down(sums.sum_yy, shift);
            sums.sum_cc += simd_shuffle_down(sums.sum_cc, shift);
            sums.sum_yc += simd_shuffle_down(sums.sum_yc, shift);
            sums.steps += simd_shuffle_down(sums.steps, shift);
            sums.failures += simd_shuffle_down(sums.failures, shift);
        }
        if (q < b.queries && lane % b.tile_walks == 0) output[q] = sums;
        return;
    }
    const SDMoments total{simd_sum(sums.sum_y), simd_sum(sums.sum_c), simd_sum(sums.sum_yy),
                          simd_sum(sums.sum_cc), simd_sum(sums.sum_yc),
                          simd_sum(sums.steps), simd_sum(sums.failures)};
    if (lane == 0) output[tile.x * b.tiles + tile.y] = total;
}

#define SD_WALK_INPUTS constant SDProblem &p [[buffer(0)]], constant SDBatch &b [[buffer(1)]], \
    device const SDPoint *points [[buffer(2)]], device const SDNode *nodes [[buffer(3)]], \
    device const SDTriangle *triangles [[buffer(4)]], device const float *grid [[buffer(5)]], \
    constant SDSpline &s [[buffer(6)]], device const float *coeff [[buffer(7)]]

kernel void sd_box_primal_walks(SD_WALK_INPUTS, device SDMoments *output [[buffer(8)]],
                                uint2 tile [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]], uint width [[threads_per_simdgroup]]) {
    walk_moments(p, b, points, nodes, triangles, grid, s, coeff, output, tile, lane, width, SD_FACE_START);
}

kernel void sd_surface_nd_walks(SD_WALK_INPUTS, device SDMoments *output [[buffer(8)]],
                                uint2 tile [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]], uint width [[threads_per_simdgroup]]) {
    walk_moments(p, b, points, nodes, triangles, grid, s, coeff, output, tile, lane, width, SD_POINT_START);
}

kernel void sd_diffwos_walk_splat(constant SDProblem &p [[buffer(0)]], constant SDBatch &b [[buffer(1)]],
                                  device const SDNode *nodes [[buffer(2)]],
                                  device const SDTriangle *triangles [[buffer(3)]],
                                  device SDSplat *records [[buffer(4)]], device atomic_uint *counts [[buffer(5)]],
                                  device atomic_uint *failures [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    const uint q = i / b.walks;
    uint value = 0, failed = 0;
    const auto result = diffwos_sample(p, b, nodes, triangles, b.cell_offset + q, i % b.walks, value, failed);
    records[i] = result;
    if (value) atomic_fetch_add_explicit(counts + q, value, memory_order_relaxed);
    if (failed) atomic_fetch_add_explicit(failures, failed, memory_order_relaxed);
}

kernel void sd_diffwos_reduce_splat(constant SDProblem &p [[buffer(0)]], constant SDBatch &b [[buffer(1)]],
                                    device const SDTriangle *triangles [[buffer(2)]],
                                    device const float *reference [[buffer(3)]],
                                    device const SDSplat *records [[buffer(4)]], device const uint *counts [[buffer(5)]],
                                    device atomic_float *gradient [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    const SDSplat record = records[i];
    if (record.triangle < 0 || record.dn == 0) return;
    const uint q = i / b.walks;
    device const SDTriangle &triangle = triangles[record.triangle];
    const float weight = splat_weight(p, b, b.cell_offset + q, counts[q], reference[q]);
    const Vec update = triangle_normal(triangle) * (-record.dn * weight);
    const Vec bary(record.b0, record.b1, higher(0.0f, 1.0f - record.b0 - record.b1));
    for (int corner = 0; corner < 3; ++corner) {
        const uint index = 3 * triangle.vertices[corner];
        for (int axis = 0; axis < 3; ++axis)
            atomic_fetch_add_explicit(gradient + index + axis, update[axis] * bary[corner], memory_order_relaxed);
    }
}

#endif
