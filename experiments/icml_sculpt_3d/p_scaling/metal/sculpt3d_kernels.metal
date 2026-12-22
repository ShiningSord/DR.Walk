// Compiled as MSL at runtime and included by the single-thread C++ backend.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define S3_CONST constant
#define S3_DEVICE device
#define S3_THREAD thread
using Vec = float3;
using Row = float4;
#else
#include <cmath>
#define S3_CONST
#define S3_DEVICE
#define S3_THREAD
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
    Row operator-(Row r) const { return Row(x-r.x,y-r.y,z-r.z,w-r.w); }
    Row operator+(Row r) const { return Row(x+r.x,y+r.y,z+r.z,w+r.w); }
    Row operator*(float a) const { return Row(x*a,y*a,z*a,w*a); }
};

static inline float dot(Vec a, Vec b) { return (a.x*b.x+a.y*b.y)+a.z*b.z; }
static inline float dot(Row a, Row b) { return (a.x*b.x+a.y*b.y)+(a.z*b.z+a.w*b.w); }
static inline Vec cross(Vec a, Vec b) {
    return Vec(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x);
}
static inline S3UInt mulhi(S3UInt a, S3UInt b) { return (uint64_t(a)*b) >> 32; }
#endif

static S3_CONST const float pi3 = 3.14159265358979323846f;
static S3_CONST const float no_hit = 3.4028234663852886e38f;
static inline float lower(float a, float b) { return a < b ? a : b; }
static inline float higher(float a, float b) { return a > b ? a : b; }
static inline float clip(float x, float lo, float hi) { return lower(hi, higher(lo, x)); }
static inline float norm(Vec x) { return sqrt(dot(x,x)); }
static inline Vec unit(Vec x) { return x/norm(x); }
#define LOAD3(array) Vec((array)[0], (array)[1], (array)[2])

static inline void philox4x32(S3_THREAD S3UInt *v, S3UInt key0, S3UInt key1) {
    S3UInt a = v[0], b = v[1], c = v[2], d = v[3];
    for (int round = 0; round < 10; ++round) {
        const S3UInt hi0 = mulhi(0xD2511F53u,a), hi1 = mulhi(0xCD9E8D57u,c);
        const S3UInt lo0 = 0xD2511F53u*a, lo1 = 0xCD9E8D57u*c;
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
    S3UInt walk, query, key0, key1, stream, block = 0, next = 4;
    S3UInt words[4]{};

    float uniform() {
        if (next == 4) {
            words[0] = block++; words[1] = walk; words[2] = query; words[3] = stream;
            philox4x32(words,key0,key1);
            next = 0;
        }
        return (float(words[next++] >> 9)+0.5f)*0x1p-23f;
    }
};

static inline Vec sphere_direction(S3_THREAD Random &rng) {
    const float z = 2*rng.uniform()-1, phi = 2*pi3*rng.uniform();
    const float xy = sqrt(higher(0,1-z*z));
    return Vec(xy*cos(phi),xy*sin(phi),z);
}

static inline float volume_fraction(S3_THREAD Random &rng) {
    const float a = rng.uniform(), b = rng.uniform(), c = rng.uniform();
    return higher(lower(a,b),lower(higher(a,b),c)); // Beta(2,2) for the Laplace Green measure
}

static inline int first_tangent(int axis) { return axis == 0 ? 1 : 0; }
static inline int second_tangent(int axis) { return axis == 2 ? 1 : 2; }
static inline float face_sign(int face) { return face % 2 ? 1 : -1; }
static inline float face_distance(Vec x, int face) { return 0.5f-face_sign(face)*x[face/2]; }
static inline Vec on_face(Vec x, int face) {
    x[face/2] = 0.5f*face_sign(face);
    return x;
}
static inline bool in_box(Vec x) {
    return fabs(x.x) <= 0.5f && fabs(x.y) <= 0.5f && fabs(x.z) <= 0.5f;
}
static inline Vec fold(Vec v, S3UInt active) {
    if (active & 3u) v.x = active & 1u ? fabs(v.x) : -fabs(v.x);
    if (active & 12u) v.y = active & 4u ? fabs(v.y) : -fabs(v.y);
    if (active & 48u) v.z = active & 16u ? fabs(v.z) : -fabs(v.z);
    return v;
}

struct Projection { Vec point, barycentric; };
struct MeshHit { Vec point, barycentric; float distance; int triangle; };

static inline Projection triangle_closest(Vec x, Vec a, Vec b, Vec c) {
    const Vec ab = b-a, ac = c-a, ap = x-a;
    const float d1 = dot(ab,ap), d2 = dot(ac,ap);
    if (d1 <= 0 && d2 <= 0) return {a,Vec(1,0,0)};
    const Vec bp = x-b;
    const float d3 = dot(ab,bp), d4 = dot(ac,bp);
    if (d3 >= 0 && d4 <= d3) return {b,Vec(0,1,0)};
    const float vc = d1*d4-d3*d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) {
        const float t = d1/(d1-d3);
        return {a+ab*t,Vec(1-t,t,0)};
    }
    const Vec cp = x-c;
    const float d5 = dot(ab,cp), d6 = dot(ac,cp);
    if (d6 >= 0 && d5 <= d6) return {c,Vec(0,0,1)};
    const float vb = d5*d2-d1*d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) {
        const float t = d2/(d2-d6);
        return {a+ac*t,Vec(1-t,0,t)};
    }
    const float va = d3*d6-d5*d4;
    if (va <= 0 && d4 >= d3 && d5 >= d6) {
        const float t = (d4-d3)/((d4-d3)+(d5-d6));
        return {b+(c-b)*t,Vec(0,1-t,t)};
    }
    const Vec normal = cross(ab,ac);
    const float inverse_area_squared = 1/dot(normal,normal);
    const float w1 = dot(cross(ap,ac),normal)*inverse_area_squared;
    const float w2 = dot(cross(ab,ap),normal)*inverse_area_squared;
    return {x-normal*(dot(ap,normal)*inverse_area_squared),Vec(1-w1-w2,w1,w2)};
}

// Sheared edge functions keep the two triangles sharing an edge watertight.
struct Ray {
    Vec origin, direction;
    int i, j, k;
    float shear_i, shear_j, scale;

    Ray(Vec x, Vec v) : origin(x), direction(v) {
        k = fabs(v.x) > fabs(v.y) ? 0 : 1;
        if (fabs(v.z) > fabs(v[k])) k = 2;
        i = (k+1)%3; j = (i+1)%3;
        if (v[k] < 0) { const int t = i; i = j; j = t; }
        scale = 1/v[k];
        shear_i = v[i]*scale; shear_j = v[j]*scale;
    }

    Vec coordinates(Vec x) const {
        const Vec p = x-origin;
        return Vec(p[i]-shear_i*p[k],p[j]-shear_j*p[k],p[k]*scale);
    }
};

static inline MeshHit triangle_ray(S3_THREAD const Ray &ray, Vec a, Vec b, Vec c, float t_min) {
    const Vec p = ray.coordinates(a), q = ray.coordinates(b), r = ray.coordinates(c);
    const float u = q.x*r.y-q.y*r.x, v = r.x*p.y-r.y*p.x, w = p.x*q.y-p.y*q.x;
    const float determinant = (u+v)+w;
    if (determinant == 0 || (lower(u,lower(v,w)) < 0 && higher(u,higher(v,w)) > 0))
        return {Vec(0),Vec(0),no_hit,-1};
    const float t = ((u*p.z+v*q.z)+w*r.z)/determinant;
    if (t < t_min) return {Vec(0),Vec(0),no_hit,-1};
    return {ray.origin+ray.direction*t,Vec(u,v,w)/determinant,t,-1};
}

template <bool IsRay>
static inline float aabb_near(Vec x, Vec v, S3_DEVICE const S3Node &node, float best) {
    float near = 0, far = best;
    for (int axis = 0; axis < 3; ++axis) {
        const float lo = node.lower[axis]-x[axis], hi = node.upper[axis]-x[axis];
        if (!IsRay) {
            const float gap = higher(0,higher(lo,-hi));
            near += gap*gap;
        } else if (v[axis] == 0) {
            if (lo > 0 || hi < 0) return no_hit;
        } else {
            const float a = lo/v[axis], b = hi/v[axis];
            near = higher(near,lower(a,b));
            far = lower(far,higher(a,b));
            if (near > far) return no_hit;
        }
    }
    return near;
}

template <bool IsRay>
static inline MeshHit mesh_query(Vec x, Vec direction, float limit,
                                 S3_DEVICE const S3Node *nodes,
                                 S3_DEVICE const S3Triangle *triangles, int ignore = -1,
                                 float t_min = 0) {
    MeshHit result{Vec(0),Vec(0),no_hit,-1};
    float best = IsRay ? limit : lower(no_hit,limit*limit);
    if (aabb_near<IsRay>(x,direction,nodes[0],best) > best) return result;
    const Ray ray(x, IsRay ? direction : Vec(1,0,0));
    // The Morton radix keys have at most 63 bits, which also bounds tree depth.
    int stack[64];
    int depth = 0, current = 0;
    for (;;) {
        S3_DEVICE const S3Node &node = nodes[current];
        if (node.left >= 0) {
            const float a = aabb_near<IsRay>(x,direction,nodes[node.left],best);
            const float b = aabb_near<IsRay>(x,direction,nodes[node.right],best);
            const float near = lower(a,b), far = higher(a,b);
            if (near <= best && near < no_hit) {
                const bool left_first = a <= b;
                if (far <= best && far < no_hit) stack[depth++] = left_first ? node.right : node.left;
                current = left_first ? node.left : node.right;
                continue;
            }
        } else {
            const int id = -1-node.left;
            if (id != ignore) {
                S3_DEVICE const S3Triangle &triangle = triangles[id];
                const Vec a = LOAD3(triangle.a), b = LOAD3(triangle.b), c = LOAD3(triangle.c);
                MeshHit hit;
                if (IsRay) {
                    hit = triangle_ray(ray,a,b,c,t_min);
                } else {
                    const auto projected = triangle_closest(x,a,b,c);
                    const Vec delta = projected.point-x;
                    hit = {projected.point,projected.barycentric,dot(delta,delta),id};
                }
                if (hit.distance < no_hit && (hit.distance < best ||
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
        } while (aabb_near<IsRay>(x,direction,nodes[current],best) > best);
    }
}

static inline bool owns_edge(Vec a, Vec b, bool positive) {
    // Use a half-open triangle in the plane perpendicular to the ray. On a
    // shared edge this counts one crossing, or an even number at a silhouette.
    if (a.y != b.y) return (a.y < b.y) == positive;
    return a.x != b.x && (a.x > b.x) == positive;
}

static inline bool ray_crosses(S3_THREAD const Ray &ray, S3_DEVICE const S3Triangle &triangle,
                               S3_THREAD bool &ambiguous) {
#pragma clang fp contract(off)
    const Vec a = ray.coordinates(LOAD3(triangle.a));
    const Vec b = ray.coordinates(LOAD3(triangle.b));
    const Vec c = ray.coordinates(LOAD3(triangle.c));
    const float u = b.x*c.y-b.y*c.x, v = c.x*a.y-c.y*a.x, w = a.x*b.y-a.y*b.x;
    const float lo = lower(u,lower(v,w)), hi = higher(u,higher(v,w));
    const float xy = higher(higher(fabs(a.x),fabs(a.y)),
                            higher(higher(fabs(b.x),fabs(b.y)),higher(fabs(c.x),fabs(c.y))));
    const float depth = higher(fabs(a.z),higher(fabs(b.z),fabs(c.z)));
    const float tolerance = (8*0x1p-23f)*(xy+depth)*xy;
    if (lo < -tolerance && hi > tolerance) return false;
    // A second direction resolves FP32 uncertainty when the ray grazes an
    // edge or vertex. Retain the half-open rule for an exact projected tie.
    ambiguous |= (lo >= -tolerance && lo <= tolerance) || (hi >= -tolerance && hi <= tolerance);
    if (lo < 0 && hi > 0) return false;
    const float determinant = (u+v)+w;
    if (determinant == 0) return false;
    const bool positive = determinant > 0;
    if ((u == 0 && !owns_edge(b,c,positive)) || (v == 0 && !owns_edge(c,a,positive)) ||
        (w == 0 && !owns_edge(a,b,positive))) return false;
    const float t_scaled = (u*a.z+v*b.z)+w*c.z;
    return positive ? t_scaled > 0 : t_scaled < 0;
}

static inline bool may_cross_aabb(Vec x, Vec inverse, S3_DEVICE const S3Node &node) {
    // All parity rays have positive components. Expand the far slab bound
    // conservatively so roundoff cannot cull a shared edge or vertex.
    float near = 0, far = no_hit;
    for (int axis = 0; axis < 3; ++axis) {
        near = higher(near,(node.lower[axis]-x[axis])*inverse[axis]);
        far = lower(far,(node.upper[axis]-x[axis])*inverse[axis]);
    }
    return near <= far*(1+4*0x1p-23f);
}

static inline bool mesh_parity(Vec x, Vec direction, S3_DEVICE const S3Node *nodes,
                               S3_DEVICE const S3Triangle *triangles, S3_THREAD bool &ambiguous) {
    const Ray ray(x,direction);
    const Vec inverse(1/direction.x,1/direction.y,1/direction.z);
    int stack[64];                    // Same radix depth bound as mesh_query.
    int depth = 1;
    stack[0] = 0;
    bool inside = false;
    while (depth) {
        S3_DEVICE const S3Node &node = nodes[stack[--depth]];
        if (!may_cross_aabb(x,inverse,node)) continue;
        if (node.left < 0) {
            inside ^= ray_crosses(ray,triangles[-1-node.left],ambiguous);
        } else {
            stack[depth++] = node.left;
            stack[depth++] = node.right;
        }
    }
    return inside;
}

static inline bool mesh_contains(Vec x, S3_DEVICE const S3Node *nodes,
                                 S3_DEVICE const S3Triangle *triangles) {
    for (int axis = 0; axis < 3; ++axis)
        if (x[axis] < nodes[0].lower[axis] || x[axis] > nodes[0].upper[axis]) return false;
    bool ambiguous = false;
    bool inside = mesh_parity(x,Vec(0.37139067f,0.74278271f,0.55708605f),nodes,triangles,ambiguous);
    if (!ambiguous) return inside;
    ambiguous = false;
    inside = mesh_parity(x,Vec(0.63137829f,0.35902745f,0.68736261f),nodes,triangles,ambiguous);
    if (!ambiguous) return inside;
    return mesh_parity(x,Vec(0.58138734f,0.75844151f,0.29473287f),nodes,triangles,ambiguous);
}

static inline Vec triangle_normal(S3_DEVICE const S3Triangle &triangle) {
    const Vec a = LOAD3(triangle.a);
    return unit(cross(LOAD3(triangle.b)-a,LOAD3(triangle.c)-a));
}

struct Offset { Vec point; float length, ray_distance; };

static inline Offset clamp_offset(Vec s, Vec normal, float ell, int triangle,
                                  S3_DEVICE const S3Node *nodes,
                                  S3_DEVICE const S3Triangle *triangles, bool report_ray) {
    float to_box = no_hit;
    for (int axis = 0; axis < 3; ++axis) {
        const float component = normal[axis];
        if (component != 0)
            to_box = lower(to_box,face_distance(s,2*axis+(component > 0))/fabs(component));
    }
    const float cap = lower(ell,0.45f*to_box);
    const float epsilon = lower(2e-7f,ell*0.01f);
    const Vec shifted = s+normal*epsilon;
    const float ray_limit = report_ray ? no_hit : cap/0.45f;
    float distance = mesh_query<true>(shifted,normal,ray_limit,nodes,triangles,triangle).distance;
    // A second, short query detects obstructions that precede the shifted origin.
    const auto near = mesh_query<true>(s,normal,epsilon,nodes,triangles,triangle,2e-8f);
    distance = lower(distance,near.distance);
    const float length = lower(cap,0.45f*distance);
    return {s+normal*length,length,distance};
}

static inline S3MeshHit query_mesh(S3_DEVICE const S3MeshQuery &query,
                                  S3_DEVICE const S3Node *nodes,
                                  S3_DEVICE const S3Triangle *triangles) {
    const Vec point = LOAD3(query.point), direction = LOAD3(query.direction);
    if (query.mode == S3_OFFSET) {
        const auto hit = clamp_offset(point,direction,query.limit,query.triangle,nodes,triangles,true);
        return {{hit.point.x,hit.point.y,hit.point.z},hit.length,
                {direction.x,direction.y,direction.z},query.triangle,{0,0,0},hit.ray_distance};
    }
    const auto hit = query.mode == S3_RAY
        ? mesh_query<true>(point,direction,query.limit,nodes,triangles)
        : mesh_query<false>(point,Vec(0),no_hit,nodes,triangles);
    const Vec n = hit.triangle >= 0 ? triangle_normal(triangles[hit.triangle]) : Vec(0);
    return {{hit.point.x,hit.point.y,hit.point.z},hit.distance,{n.x,n.y,n.z},hit.triangle,
            {hit.barycentric.x,hit.barycentric.y,hit.barycentric.z},no_hit};
}

struct CubicBasis {
    int index;
    Row weights;
    float t;
    Row first() const {
        const float s = 1-t;
        return Row(-0.5f*s*s,t*(1.5f*t-2),s*(2-1.5f*s),0.5f*t*t);
    }
    Row second() const { return Row(1-t,3*t-2,1-3*t,t); }
};

static inline CubicBasis cubic_basis(float x, S3UInt n) {
    const float q = (x+0.5f)*float(n-1);
    const int cell = int(clip(floor(q),0,float(n-2)));
    const float t = q-float(cell), s = 1-t;
    return {cell,Row(s*s*s,4+t*t*(3*t-6),4+s*s*(3*s-6),t*t*t)*(1.0f/6),t};
}

struct SplineTaps {
    CubicBasis x, y, z;
    int row, plane;
    S3_DEVICE const float *data;
    float level;
};

static inline SplineTaps spline_taps(S3_CONST const S3Spline &s, S3_DEVICE const float *data,
                                    Vec point, S3UInt field) {
    const auto x = cubic_basis(point.x,s.nx), y = cubic_basis(point.y,s.ny), z = cubic_basis(point.z,s.nz);
    const int row = int(s.nx)+2, plane = row*(int(s.ny)+2), stride = plane*(int(s.nz)+2);
    return {x,y,z,row,plane,data+field*stride+z.index*plane+y.index*row+x.index,
            data[stride*s.fields+field]};
}

static inline Row row4(S3_DEVICE const float *p) {
#ifdef __METAL_VERSION__
    return Row(*reinterpret_cast<S3_DEVICE const packed_float4 *>(p));
#else
    return Row(p[0],p[1],p[2],p[3]);
#endif
}

template <bool Derivatives>
static inline float contract(S3_THREAD const SplineTaps &taps, float value, Row dx, Row dy, Row dz) {
    const Row reference(taps.data[0]);
    Row planes, derivatives;
    for (int z = 0; z < 4; ++z) {
        Row rows, x_derivatives;
        for (int y = 0; y < 4; ++y) {
            const Row coeff = row4(taps.data+z*taps.plane+y*taps.row)-reference;
            rows[y] = dot(coeff,taps.x.weights);
            if (Derivatives) x_derivatives[y] = dot(coeff,dx);
        }
        planes[z] = dot(rows,taps.y.weights);
        if (Derivatives) derivatives[z] = dot(x_derivatives,taps.y.weights)+dot(rows,dy);
    }
    const float result = value*(taps.level+(taps.data[0]+dot(planes,taps.z.weights)));
    if (Derivatives) return result+dot(derivatives,taps.z.weights)+dot(planes,dz);
    return result;
}

static inline float spline_value(S3_CONST const S3Spline &s, S3_DEVICE const float *data,
                                 Vec x, S3UInt field) {
    const auto taps = spline_taps(s,data,x,field);
    return contract<false>(taps,1,Row(0),Row(0),Row(0));
}

static inline float spline_operator(S3_CONST const S3Spline &s, S3_DEVICE const float *data, Vec x,
                                    S3UInt field, float value, Vec gradient, float laplacian) {
    const auto taps = spline_taps(s,data,x,field);
    const float hx = float(s.nx-1), hy = float(s.ny-1), hz = float(s.nz-1);
    const Row dx = taps.x.first()*(gradient.x*hx)+taps.x.second()*(laplacian*hx*hx);
    const Row dy = taps.y.first()*(gradient.y*hy)+taps.y.second()*(laplacian*hy*hy);
    const Row dz = taps.z.first()*(gradient.z*hz)+taps.z.second()*(laplacian*hz*hz);
    return contract<true>(taps,value,dx,dy,dz);
}

static inline void eval_spline(S3_CONST const S3Spline &s, S3_DEVICE const float *data, Vec x,
                               S3_DEVICE float *output) {
    for (S3UInt field = 0; field < s.fields; ++field) {
        output[5*field] = spline_value(s,data,x,field);
        for (int axis = 0; axis < 3; ++axis) {
            Vec direction(0);
            direction[axis] = 1;
            output[5*field+1+axis] = spline_operator(s,data,x,field,0,direction,0);
        }
        output[5*field+4] = spline_operator(s,data,x,field,0,Vec(0),1);
    }
}

static inline float exp_difference(float a) {
    if (a < 0.025f) return a*(1+a*(-0.5f+a*(1.0f/6-a/24)));
    return 1-exp(-a);
}

struct Ball3 {
    float radius, a, inverse_trace;

    Ball3(float r, float lambda) : radius(r), a(lambda*r),
        inverse_trace(a > 0 ? 2*a/exp_difference(2*a) : 1) {}

    float green_ratio(float fraction) const {
        if (a == 0) return 1;
        const float b = 2*a*(1-fraction);
        const float phi = b > 0 ? exp_difference(b)/b : 1;
        return exp(-a*fraction)*phi*inverse_trace;
    }

    float survival(float fraction) const {
        if (a == 0) return 1;
        if (fraction == 1) return exp(-a)*inverse_trace;
        const float b = 2*a*(1-fraction);
        return exp(-a*fraction)*(0.5f*fraction*(1+exp(-b))+exp_difference(b)/(2*a))*inverse_trace;
    }

    float disk_mass() const { return a > 0 ? radius*tanh(a/2)/(2*a) : radius/4; }

    float disk_first_moment() const {
        const float a2 = a*a;
        const float ratio = a < 0.5f ? 1.0f/6-a2*(7.0f/360-a2*(31.0f/15120))
                                     : (1-survival(1))/a2;
        return radius*radius*ratio/pi3;
    }
};

static inline float robin_radius(float d, float mu) {
    const float a = mu*d;
    return a <= 3 ? sqrt(6.75f*d/mu) : d/(1-1/a);
}

static inline float robin_source(S3_DEVICE const float *grid, S3UInt m, int face, Vec y) {
    const int axis = face/2;
    const S3UInt i = S3UInt(clip((y[first_tangent(axis)]+0.5f)*float(m),0,float(m-1)));
    const S3UInt j = S3UInt(clip((y[second_tangent(axis)]+0.5f)*float(m),0,float(m-1)));
    return grid[(face*m+i)*m+j];
}

static inline float volume_source(S3_DEVICE const float *grid, S3UInt m, Vec y) {
    const S3UInt ix = S3UInt(clip((y.x+0.5f)*float(m),0,float(m-1)));
    const S3UInt iy = S3UInt(clip((y.y+0.5f)*float(m),0,float(m-1)));
    const S3UInt iz = S3UInt(clip((y.z+0.5f)*float(m),0,float(m-1)));
    return grid[(iz*m+iy)*m+ix];
}

static inline float mesh_trace(S3_CONST const S3Problem &p, Vec y, float lambda) {
    if (p.trace == S3_RADIAL_TRACE) {
        const float r = norm(y);
        return exp(-lambda*r)/r;
    }
    if (p.trace == S3_EXPONENTIAL_TRACE) {
        const float a = sqrt(lambda*lambda+p.frequency_y*p.frequency_y+p.frequency_z*p.frequency_z);
        return exp(-a*y.x)*cos(p.frequency_y*y.y)*cos(p.frequency_z*y.z);
    }
    return p.inner_value;
}

static inline Vec box_start(S3UInt cell, S3UInt m, S3_THREAD Random &rng) {
    const S3UInt face = cell/(m*m), i = (cell/m)%m, j = cell%m;
    const int axis = int(face/2);
    Vec x(0);
    x[axis] = 0.5f*face_sign(int(face));
    x[first_tangent(axis)] = (float(i)+rng.uniform())/float(m)-0.5f;
    x[second_tangent(axis)] = (float(j)+rng.uniform())/float(m)-0.5f;
    return x;
}

static inline Vec voxel_start(S3UInt cell, S3UInt m, S3_THREAD Random &rng) {
    const float x = (float(cell%m)+rng.uniform())/float(m)-0.5f;
    const float y = (float((cell/m)%m)+rng.uniform())/float(m)-0.5f;
    const float z = (float(cell/(m*m))+rng.uniform())/float(m)-0.5f;
    return Vec(x,y,z);
}

enum WalkFeature : S3UInt { Lift = 1, RobinGrid = 2, Mesh = 4, Weighted = 8, IndexedCells = 16, VolumeGrid = 32 };

struct Walk {
    float y, c;
    MeshHit hit;
    S3UInt steps, failed;
};

static inline void add_face(S3_CONST const S3Problem &p, S3_CONST const S3Spline &s,
                            S3_DEVICE const float *coeff, S3_DEVICE const float *grid,
                            S3UInt field, S3UInt features, S3_THREAD const Ball3 &ball,
                            Vec x, int face, S3UInt active, float weight,
                            S3_THREAD Random &rng, S3_THREAD Walk &out) {
    const float d = face_distance(x,face), delta = ball.radius-d;
    if (delta <= 0) return;
    const float a = rng.uniform(), b = rng.uniform();
    const float r = d+delta*lower(a,b);
    const int axis = face/2;
    const float phi = 2*pi3*rng.uniform();
    Vec tangent(0);
    tangent[first_tangent(axis)] = cos(phi);
    tangent[second_tangent(axis)] = sin(phi);
    const Vec y = on_face(x,face)+fold(tangent,active)*sqrt((r-d)*(r+d));
    if (!in_box(y)) return;
    const bool active_face = active & (1u<<face);
    const float factor = active_face ? 2 : 1;
    const float mass = delta*delta/(4*ball.radius)*ball.green_ratio(r/ball.radius);
    const float flux_weight = weight*factor*mass/p.k;
    if (features & RobinGrid) out.y += flux_weight*robin_source(grid,p.resolution,face,y);
    if (features & Lift) {
        Vec normal(0);
        normal[axis] = face_sign(face);
        // The active-face h*phi(x) term is integrated exactly in the denominator.
        out.c += flux_weight*spline_operator(s,coeff,y,field,active_face ? 0 : p.h,normal*p.k,0);
    }
}

static inline Walk walk(S3_CONST const S3Problem &p, S3_CONST const S3Spline &s,
                        S3_DEVICE const float *coeff, S3_DEVICE const float *grid,
                        S3_DEVICE const float *f_vol_grid,
                        S3_DEVICE const S3Node *nodes, S3_DEVICE const S3Triangle *triangles,
                        S3UInt field, S3UInt features, Vec x, Random geometry_rng) {
    Walk out{0,0,{Vec(0),Vec(0),no_hit,-1},0,0};
    const bool box = p.domain == S3_BOX;
    const float lambda = sqrt(p.sigma/p.k), mu = p.h/p.k;
    float weight = 1;
    Random face_rng = geometry_rng, volume_rng = geometry_rng;
    ++face_rng.stream;
    volume_rng.stream += 2;
    if (features & Lift) out.c = -spline_value(s,coeff,x,field);

    for (S3UInt step = 1; step <= p.max_steps; ++step) {
        out.steps = step;
        S3UInt active = 0;
        float radius = no_hit;
        float sphere_r = 0;
        if (box) {
            const Vec original = x;
            for (int face = 0; face < 6; ++face) {
                if (face_distance(x,face) <= p.epsilon) {
                    x = on_face(x,face);
                    active |= 1u<<face;
                }
            }
            if ((features & Lift) && active && dot(x-original,x-original) > 0) {
                out.c += weight*(spline_value(s,coeff,original,field)-spline_value(s,coeff,x,field));
            }
            radius = active ? lower(p.flat_radius,0.25f/mu) : no_hit;
            for (int face = 0; face < 6; ++face) {
                if (active & (1u<<face)) continue;
                const float d = face_distance(x,face);
                radius = lower(radius,active ? d : robin_radius(d,mu));
            }
        } else {
            sphere_r = norm(x);
            radius = p.outer_radius-sphere_r;
        }

        MeshHit nearest{Vec(0),Vec(0),no_hit,-1};
        if (features & Mesh) {
            nearest = mesh_query<false>(x,Vec(0),higher(radius,p.epsilon),nodes,triangles);
        } else {
            nearest.distance = sphere_r-p.inner_radius;
            nearest.point = x*(p.inner_radius/sphere_r);
        }
        const float dirichlet_distance = box ? nearest.distance : lower(nearest.distance,radius);
        if (dirichlet_distance <= p.epsilon) {
            if (nearest.distance <= dirichlet_distance) {
                out.hit = nearest;
                out.y += weight*mesh_trace(p,nearest.point,lambda);
            } else {
                out.y += weight*p.outer_value;
            }
            // Use the numerical stopping point for the control. This includes
            // the known correction from the projected trace back to x.
            if (features & Lift) out.c += weight*spline_value(s,coeff,x,field);
            return out;
        }
        radius = lower(radius,nearest.distance);
        if (!(radius > 0 && radius < no_hit)) { out.failed = 1; return out; }

        const Ball3 ball(radius,lambda);
        float robin_mass = 0;
        float corner_source = 0;
        if (active) {
            const int faces = int(bool(active & 3u))+int(bool(active & 12u))+int(bool(active & 48u));
            robin_mass = 2*float(faces)*mu*ball.disk_mass();
            if (faces > 1) {
                // On a folded disk, tangential displacement along another active
                // wall is one-sided. Use that wall's Robin equation for the linear
                // term of the trace instead of replacing the trace by a constant.
                const float first_moment = 2*float(faces-1)*mu*ball.disk_first_moment();
                robin_mass += first_moment*float(faces)*mu;
                if (features & RobinGrid) {
                    for (int face = 0; face < 6; ++face)
                        if (active & (1u<<face)) corner_source += robin_source(grid,p.resolution,face,x);
                    corner_source *= first_moment/p.k;
                }
            }
        }
        const float inverse_denominator = 1/(1+robin_mass);
        const float local_weight = weight*inverse_denominator;
        if (features & RobinGrid) out.y += local_weight*corner_source;
        if ((features & Lift) && active)
            out.c += local_weight*robin_mass*spline_value(s,coeff,x,field);
        if (features & (Lift | VolumeGrid)) {
            // Folding raises the volume sampling density by the same factor
            // as the inverse solid angle at a Robin face, edge or corner.
            const Vec direction = fold(sphere_direction(volume_rng),active);
            const float fraction = volume_fraction(volume_rng);
            const Vec y = x+direction*(radius*fraction);
            if (!box || in_box(y)) {
                const float mass = radius*radius*(1.0f/6)*ball.green_ratio(fraction);
                if (features & VolumeGrid)
                    out.y += (local_weight*mass/p.k)*volume_source(f_vol_grid,p.voxel_res,y);
                if (features & Lift)
                    out.c += local_weight*mass*spline_operator(s,coeff,y,field,lambda*lambda,Vec(0),-1);
            }
        }
        if (box && (features & (RobinGrid | Lift))) {
            for (int face = 0; face < 6; ++face)
                add_face(p,s,coeff,grid,field,features,ball,x,face,active,local_weight,face_rng,out);
        }

        const Vec direction = fold(sphere_direction(geometry_rng),active);
        float travel = radius;
        int hit_face = -1;
        if (box && !active) {
            for (int axis = 0; axis < 3; ++axis) {
                const float speed = fabs(direction[axis]);
                const int face = 2*axis+(direction[axis] > 0);
                if (speed == 0) continue;
                const float t = face_distance(x,face)/speed;
                if (t < travel) { travel = t; hit_face = face; }
            }
        }
        const float fraction = lower(1,travel/radius);
        float survival = ball.survival(fraction)*inverse_denominator;
        if (hit_face >= 0) {
            const float d = face_distance(x,hit_face);
            survival -= mu*(travel*travel/d)*(1-fraction)*ball.green_ratio(fraction);
        }
        if (survival < -2e-5f || !isfinite(survival)) { out.failed = 1; return out; }
        if (features & Weighted) {
            weight *= clip(survival,0,1);
            if (weight == 0) return out;
        } else if (survival < 1 && geometry_rng.uniform() >= survival) {
            return out;
        }
        x = x+direction*travel;
        if (hit_face >= 0) x = on_face(x,hit_face);
        if (box) x = Vec(clip(x.x,-0.5f,0.5f),clip(x.y,-0.5f,0.5f),clip(x.z,-0.5f,0.5f));
    }
    out.failed = 1;
    return out;
}

static inline S3Sample walk_sample(S3_CONST const S3Problem &p, S3_CONST const S3Batch &b,
                                   S3_DEVICE const S3Point *points, S3_DEVICE const S3Node *nodes,
                                   S3_DEVICE const S3Triangle *triangles, S3_DEVICE const float *grid,
                                   S3_DEVICE const float *f_vol_grid,
                                   S3_CONST const S3Spline &s, S3_DEVICE const float *coeff,
                                   S3UInt q, S3UInt w, S3UInt features, S3UInt start_mode) {
    const S3UInt id = start_mode == S3_FACE_START && !(features & IndexedCells) ? b.cell_offset+q : points[q].id;
    Random rng{b.walk_offset+w,id,b.seed_lo,b.seed_hi,b.stream*8};
    Random jitter = rng;
    jitter.stream += 3;
    Vec start;
    if (start_mode == S3_VOXEL_START) {
        start = voxel_start(id,p.voxel_res,jitter);
        // Interior starts have exact primal and lift payoffs. The centered
        // lift is therefore zero, even when the voxel crosses the surface.
        if (mesh_contains(start,nodes,triangles)) return {1,0,0,0};
    } else {
        start = start_mode == S3_FACE_START ? box_start(id,p.resolution,jitter) : LOAD3(points[q].point);
    }
    const auto result = walk(p,s,coeff,grid,f_vol_grid,nodes,triangles,b.field,features,start,rng);
    return {result.y,result.c,result.steps,result.failed};
}

#ifdef __METAL_VERSION__
constant S3Spline empty_spline = {0,0,0,0};
#endif

static inline S3Splat diffwos_sample(S3_CONST const S3Problem &p, S3_CONST const S3Batch &b,
                                    S3_DEVICE const S3Node *nodes, S3_DEVICE const S3Triangle *triangles,
                                    S3UInt id, S3UInt w, bool voxel, S3_THREAD S3UInt &value,
                                    S3_THREAD S3UInt &failed) {
    Random rng{b.walk_offset+w,id,b.seed_lo,b.seed_hi,b.stream*8};
    Random jitter = rng;
    jitter.stream += 3;
    const Vec start = voxel ? voxel_start(id,p.voxel_res,jitter) : box_start(id,p.resolution,jitter);
    if (voxel && mesh_contains(start,nodes,triangles)) {
        value = 1;
        return {-1,0,0,0};
    }
#ifdef __METAL_VERSION__
    constant const S3Spline &empty = empty_spline;
#else
    const S3Spline empty{};
#endif
    const auto outer = walk(p,empty,nullptr,nullptr,nullptr,nodes,triangles,0,Mesh,start,rng);
    failed = outer.failed;
    if (outer.hit.triangle < 0) return {-1,0,0,0};
    value = 1;
    const int id_triangle = outer.hit.triangle;
    const Vec n = triangle_normal(triangles[id_triangle]);
    const auto offset = clamp_offset(outer.hit.point,n,p.ell,id_triangle,nodes,triangles,false);
    if (!(offset.length > 0)) { ++failed; return {-1,0,0,0}; }
    rng.stream += 4;
    const auto nested = walk(p,empty,nullptr,nullptr,nullptr,nodes,triangles,0,Mesh,offset.point,rng);
    failed += nested.failed;
    return {id_triangle,outer.hit.barycentric.x,outer.hit.barycentric.y,(nested.y-1)/offset.length};
}

static inline float splat_weight(S3_CONST const S3Problem &p, S3_CONST const S3Batch &b,
                                 S3UInt count, float reference, float voxel_weight) {
    // Every contributing walk has Y=1, so its leave-one-out coefficient is the same.
    const float others = float(b.walks-1), residual = float(count-1)-others*reference;
    if (p.voxel_res) return voxel_weight*residual/(float(b.walks)*others);
    const float cells = 6*float(p.resolution)*float(p.resolution);
    return residual/(cells*float(b.walks)*others);
}

static inline void eval_philox(S3_DEVICE const S3PhiloxInput &query, S3_DEVICE S3UInt *output) {
    S3UInt words[4] = {query.counter[0],query.counter[1],query.counter[2],query.counter[3]};
    philox4x32(words,query.key[0],query.key[1]);
    for (int i = 0; i < 4; ++i) output[i] = words[i];
}

#ifdef __METAL_VERSION__

constant S3UInt walk_features [[function_constant(0)]];

kernel void philox_test(device const S3PhiloxInput *query [[buffer(0)]],
                       device uint *output [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    eval_philox(query[i],output+4*i);
}

kernel void lbvh_query(device const S3Node *nodes [[buffer(0)]],
                       device const S3Triangle *triangles [[buffer(1)]],
                       device const S3MeshQuery *queries [[buffer(2)]],
                       device S3MeshHit *output [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    output[i] = query_mesh(queries[i],nodes,triangles);
}

kernel void lbvh_contains(device const S3Node *nodes [[buffer(0)]],
                          device const S3Triangle *triangles [[buffer(1)]],
                          device const S3Point *points [[buffer(2)]],
                          device uint *output [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    output[i] = mesh_contains(LOAD3(points[i].point),nodes,triangles);
}

kernel void spline3d_eval(constant S3Spline &s [[buffer(0)]], device const float *coeff [[buffer(1)]],
                          device const S3Point *points [[buffer(2)]], device float *output [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    eval_spline(s,coeff,LOAD3(points[i].point),output+5*s.fields*i);
}

static inline void walk_moments(constant S3Problem &p, constant S3Batch &b,
                                device const S3Point *points, device const S3Node *nodes,
                                device const S3Triangle *triangles, device const float *grid,
                                constant S3Spline &s, device const float *coeff, device const float *f_vol_grid,
                                device S3Moments *output, uint2 tile, uint lane, uint width, uint start_mode) {
    S3Moments sums{};
    const bool packed = b.tile_walks < width;
    const uint q = packed ? tile.x*(width/b.tile_walks)+lane/b.tile_walks : tile.x;
    const uint first = tile.y*b.tile_walks+(packed ? lane%b.tile_walks : lane);
    const uint end = min(b.walks,(tile.y+1)*b.tile_walks);
    for (uint w = first; q < b.queries && w < end; w += width) {
        const auto a = walk_sample(p,b,points,nodes,triangles,grid,f_vol_grid,s,coeff,q,w,walk_features,start_mode);
        sums.sum_y += a.y;
        sums.sum_c += a.c;
        sums.sum_yy += a.y*a.y;
        sums.sum_cc += a.c*a.c;
        sums.sum_yc += a.y*a.c;
        sums.steps += a.steps;
        sums.failures += a.failed;
    }
    if (packed) {
        // Several low-budget queries share a SIMD group. Only lane zero of
        // each subgroup writes, so values shuffled across subgroups are unused.
        for (ushort shift = 1; shift < b.tile_walks; shift *= 2) {
            sums.sum_y += simd_shuffle_down(sums.sum_y,shift);
            sums.sum_c += simd_shuffle_down(sums.sum_c,shift);
            sums.sum_yy += simd_shuffle_down(sums.sum_yy,shift);
            sums.sum_cc += simd_shuffle_down(sums.sum_cc,shift);
            sums.sum_yc += simd_shuffle_down(sums.sum_yc,shift);
            sums.steps += simd_shuffle_down(sums.steps,shift);
            sums.failures += simd_shuffle_down(sums.failures,shift);
        }
        if (q < b.queries && lane%b.tile_walks == 0) output[q] = sums;
        return;
    }
    const S3Moments total{simd_sum(sums.sum_y),simd_sum(sums.sum_c),simd_sum(sums.sum_yy),
                          simd_sum(sums.sum_cc),simd_sum(sums.sum_yc),
                          simd_sum(sums.steps),simd_sum(sums.failures)};
    if (lane == 0) output[tile.x*b.tiles+tile.y] = total;
}

#define WALK_INPUTS constant S3Problem &p [[buffer(0)]], constant S3Batch &b [[buffer(1)]], \
    device const S3Point *points [[buffer(2)]], device const S3Node *nodes [[buffer(3)]], \
    device const S3Triangle *triangles [[buffer(4)]], device const float *grid [[buffer(5)]], \
    constant S3Spline &s [[buffer(6)]], device const float *coeff [[buffer(7)]], \
    device const float *f_vol_grid [[buffer(8)]]

kernel void box_primal_walks(WALK_INPUTS, device S3Moments *output [[buffer(9)]],
                             uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                             uint width [[threads_per_simdgroup]]) {
    walk_moments(p,b,points,nodes,triangles,grid,s,coeff,f_vol_grid,output,tile,lane,width,S3_FACE_START);
}

kernel void vol_primal_walks(WALK_INPUTS, device S3Moments *output [[buffer(9)]],
                             uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                             uint width [[threads_per_simdgroup]]) {
    walk_moments(p,b,points,nodes,triangles,grid,s,coeff,f_vol_grid,output,tile,lane,width,S3_VOXEL_START);
}

kernel void surface_normal_deriv_walks(WALK_INPUTS, device S3Moments *output [[buffer(9)]],
                                       uint2 tile [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]], uint width [[threads_per_simdgroup]]) {
    walk_moments(p,b,points,nodes,triangles,grid,s,coeff,f_vol_grid,output,tile,lane,width,S3_POINT_START);
}

kernel void raw_walk_samples(WALK_INPUTS, device S3Sample *output [[buffer(9)]],
                             constant uint &start_mode [[buffer(10)]], uint i [[thread_position_in_grid]]) {
    output[i] = walk_sample(p,b,points,nodes,triangles,grid,f_vol_grid,s,coeff,
                            i/b.walks,i%b.walks,walk_features,start_mode);
}

static inline void write_splat(S3Splat result, uint value, uint failed, uint i, uint q,
                               device S3Splat *records, device atomic_uint *counts,
                               device atomic_uint *failures) {
    records[i] = result;
    if (value) atomic_fetch_add_explicit(counts+q,value,memory_order_relaxed);
    if (failed) atomic_fetch_add_explicit(failures,failed,memory_order_relaxed);
}

kernel void diffwos_walk_splat(constant S3Problem &p [[buffer(0)]], constant S3Batch &b [[buffer(1)]],
                              device const S3Node *nodes [[buffer(2)]],
                              device const S3Triangle *triangles [[buffer(3)]],
                              device S3Splat *records [[buffer(4)]], device atomic_uint *counts [[buffer(5)]],
                              device atomic_uint *failures [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    const uint q = i/b.walks;
    uint value = 0, failed = 0;
    const auto result = diffwos_sample(p,b,nodes,triangles,b.cell_offset+q,i%b.walks,false,value,failed);
    write_splat(result,value,failed,i,q,records,counts,failures);
}

kernel void diffwos_vol_splat(constant S3Problem &p [[buffer(0)]], constant S3Batch &b [[buffer(1)]],
                             device const S3Node *nodes [[buffer(2)]],
                             device const S3Triangle *triangles [[buffer(3)]],
                             device S3Splat *records [[buffer(4)]], device atomic_uint *counts [[buffer(5)]],
                             device atomic_uint *failures [[buffer(6)]], device const uint *ids [[buffer(7)]],
                             uint i [[thread_position_in_grid]]) {
    const uint q = i/b.walks;
    uint value = 0, failed = 0;
    const auto result = diffwos_sample(p,b,nodes,triangles,ids[q],i%b.walks,true,value,failed);
    write_splat(result,value,failed,i,q,records,counts,failures);
}

kernel void diffwos_reduce_splat(constant S3Problem &p [[buffer(0)]], constant S3Batch &b [[buffer(1)]],
                                device const S3Triangle *triangles [[buffer(2)]],
                                device const float *reference [[buffer(3)]],
                                device const S3Splat *records [[buffer(4)]], device const uint *counts [[buffer(5)]],
                                device atomic_float *gradient [[buffer(6)]],
                                device const float *weights [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    const S3Splat record = records[i];
    if (record.triangle < 0 || record.dn == 0) return;
    const uint q = i/b.walks;
    device const S3Triangle &triangle = triangles[record.triangle];
    const float weight = splat_weight(p,b,counts[q],reference[q],p.voxel_res ? weights[q] : 0);
    const Vec update = triangle_normal(triangle)*(-record.dn*weight);
    const Vec bary(record.b0,record.b1,higher(0,1-record.b0-record.b1));
    for (int corner = 0; corner < 3; ++corner) {
        const uint index = 3*triangle.vertices[corner];
        for (int axis = 0; axis < 3; ++axis)
            atomic_fetch_add_explicit(gradient+index+axis,update[axis]*bary[corner],memory_order_relaxed);
    }
}

#endif
