#include <metal_stdlib>
#include "eit2d_engine.h"

using namespace metal;

constant uint features [[function_constant(0)]];
constant float inv_pi = 0.31830988618379067154f;
constant float pitch = M_PI_F / 16.f;
constant float half_width = M_PI_F / 64.f;

inline uint4 random_words(uint4 c, uint2 k) {
    for (int round = 0; round < 10; ++round) {
        c = uint4(mulhi(0xCD9E8D57u, c.z) ^ c.y ^ k.x, 0xCD9E8D57u * c.z,
                  mulhi(0xD2511F53u, c.x) ^ c.w ^ k.y, 0xD2511F53u * c.x);
        k += uint2(0x9E3779B9u, 0xBB67AE85u);
    }
    return c;
}

kernel void eit_philox(device const EitPhilox *input [[buffer(0)]],
                       device uint4 *output [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    EitPhilox p = input[i];
    output[i] = random_words(uint4(p.a, p.b, p.c, p.d), uint2(p.k0, p.k1));
}

struct Draw {
    uint4 counter;
    uint2 key;

    float4 next() {
        uint4 words = random_words(counter, key);
        ++counter.x;
        return (float4(words >> 9) + .5f) * 0x1p-23f;
    }
};

inline float2 direction(float angle) {
    float cosine;
    float sine = fast::sincos(angle, cosine);
    return float2(cosine, sine);
}

inline float2 rotate(float2 v, float angle) {
    float2 d = direction(angle);
    return float2(v.x * d.x - v.y * d.y, v.x * d.y + v.y * d.x);
}

struct Grid {
    constant EitProblem &p;
    device const float *sigma;
    device const EitRange *ranges;
    device const EitEdge *edges;
    device const uint *indices;
    device const float4 *reference;
    device const float4 *nodes;

    float h() const { return 2.f / float(p.grid); }
    float scale() const { return .5f * float(p.grid); }

    float2 coordinates(float2 x) const { return (x + 1.f) * scale(); }

    int2 cell(float2 x) const {
        return clamp(int2(coordinates(x)), int2(0), int2(p.grid - 1));
    }

    uint index(int2 ij) const { return uint(ij.y) * p.grid + uint(ij.x); }
};

struct Nearest {
    float distance;
    uint id;
};

inline Nearest nearest_edge(thread const Grid &g, float2 x, int2 cell) {
    EitRange range = g.ranges[g.index(cell)];
    float minimum = 16.f;
    uint closest = 0;
    for (uint i = 0; i < range.count; ++i) {
        uint id = g.indices[range.offset + i];
        EitEdge e = g.edges[id];
        float perp = x[e.axis] - e.line;
        float tangent = x[1 - e.axis] - clamp(x[1 - e.axis], e.lo, e.hi);
        float distance = fma(perp, perp, tangent * tangent);
        if (distance < minimum) {
            minimum = distance;
            closest = id;
        }
    }
    return {sqrt(minimum), closest};
}

struct Q1 {
    uint offset;
    float2 t;
    float scale;
};

inline Q1 q1(thread const Grid &g, float2 x, int2 cell) {
    return {8 * (uint(cell.y) * (g.p.grid + 1) + uint(cell.x)), g.coordinates(x) - float2(cell), g.scale()};
}

struct Field {
    float4 value, dx, dy, dxy;
};

inline Field qfield(thread const Grid &g, Q1 q, uint group) {
    uint row = 8 * (g.p.grid + 1);
    device const float4 *v = g.nodes + q.offset + group;
    float4 left = v[0], right = v[8], top_left = v[row], top_right = v[row + 8];
    float4 bottom_edge = right - left, top_edge = top_right - top_left;
    float4 delta_y = mix(top_left - left, top_right - right, q.t.x);
    return {
        mix(left, right, q.t.x) + q.t.y * delta_y,
        mix(bottom_edge, top_edge, q.t.y) * q.scale,
        delta_y * q.scale,
        (top_edge - bottom_edge) * (q.scale * q.scale)
    };
}

inline float4 normal_derivative(thread const Grid &g, Q1 q, uint axis, uint group) {
    uint row = 8 * (g.p.grid + 1);
    device const float4 *v = g.nodes + q.offset + group;
    return (axis == 0
        ? mix(v[8] - v[0], v[row + 8] - v[row], q.t.y)
        : mix(v[row] - v[0], v[row + 8] - v[8], q.t.x)) * q.scale;
}

inline float x_slope(constant EitProblem &p, float x) {
    return x < 0 ? p.slope_minus : p.slope_plus;
}

inline float exact_value(constant EitProblem &p, float2 x) {
    return p.intercept + x_slope(p, x.x) * x.x + p.slope_y * x.y;
}

inline float exact_normal(constant EitProblem &p, float2 z) {
    return dot(float2(x_slope(p, z.x), p.slope_y), z);
}

struct Values {
    float4 base[8], control[8];
};

inline void snap(thread const Grid &g, float2 old, float2 centre, thread Values &v) {
    if (features & EitManufactured) {
        // Use differences of the exact affine pieces at the same location.
        float change = x_slope(g.p, old.x) * old.x - x_slope(g.p, centre.x) * centre.x
            + g.p.slope_y * (old.y - centre.y);
        for (uint k = 0; k < 8; ++k) v.base[k] += change;
    }
    if (features & EitControl) {
        int2 cell = g.cell(old);
        Q1 at_old = q1(g, old, cell);
        Q1 at_centre = q1(g, centre, g.cell(centre));
        for (uint k = 0; k < 8; ++k)
            v.control[k] += qfield(g, at_old, k).value - qfield(g, at_centre, k).value;
    }
}

struct Cubic {
    uint base;
    float4 weights;
};

inline Cubic stencil(thread const Grid &g, uint axis, uint line, float tangent) {
    uint n = g.p.lookup_size;
    float q = clamp((tangent + 1.f) * (.5f * float(n - 1)), 1.f, float(n - 3));
    uint j = uint(q);
    float t = q - float(j);
    return {8 * (((axis * (g.p.grid + 1) + line) * n) + j - 1),
        float4(-t * (1.f - t) * (2.f - t) / 6.f,
               (1.f + t) * (1.f - t) * (2.f - t) / 2.f,
               (1.f + t) * t * (2.f - t) / 2.f,
               -(1.f + t) * t * (1.f - t) / 6.f)};
}

inline float4 interpolate(thread const Grid &g, Cubic c, uint k) {
    device const float4 *v = g.reference + c.base + k;
    return c.weights.x * v[0] + c.weights.y * v[8] +
           c.weights.z * v[16] + c.weights.w * v[24];
}

inline void interface_source(thread const Grid &g, int2 minus, int2 plus, uint axis,
                             float2 x, float offset, bool symmetric, float weight,
                             float constant_weight, thread Values &v) {
    float sm = g.sigma[g.index(minus)], sp = g.sigma[g.index(plus)];
    if (features & EitManufactured) {
        float h = g.h();
        float dm = axis ? g.p.slope_y : x_slope(g.p, (float(minus.x) + .5f) * h - 1.f);
        float dp = axis ? g.p.slope_y : x_slope(g.p, (float(plus.x) + .5f) * h - 1.f);
        float contribution = constant_weight * (sm * dm - sp * dp);
        for (uint k = 0; k < 8; ++k) v.base[k] += contribution;
    } else if (sm != sp) {
        uint i = uint(axis ? plus.y : plus.x);
        float t = x[1 - axis];
        Cubic a = stencil(g, axis, i, t + offset);
        Cubic b = stencil(g, axis, i, symmetric ? t - offset : t + offset);
        Cubic centre = stencil(g, axis, i, t);
        float multiplier = .5f * weight * (sp - sm);
        float correction = (constant_weight - weight) * (sp - sm);
        for (uint k = 0; k < 8; ++k) {
            v.base[k] += multiplier * (interpolate(g, a, k) + interpolate(g, b, k));
            if (correction != 0.f) v.base[k] += correction * interpolate(g, centre, k);
        }
    }
    if (features & EitControl) {
        x[1 - axis] += symmetric ? 0.f : offset;
        Q1 a = q1(g, x, minus), b = q1(g, x, plus);
        for (uint k = 0; k < 8; ++k) {
            // The single-layer source is minus the outward flux jump.
            float4 jump = sp * normal_derivative(g, b, axis, k) - sm * normal_derivative(g, a, axis, k);
            v.control[k] -= constant_weight * jump;
        }
    }
}

inline float2 across_edge(thread const Grid &g, EitEdge e, float2 x, float2 z,
                          float radius, float4 u, thread Draw &rng, thread Values &v) {
    int2 minus = int2(e.minus % g.p.grid, e.minus / g.p.grid);
    int2 plus = int2(e.plus % g.p.grid, e.plus / g.p.grid);
    if (features & EitControl) {
        int j = g.cell(z)[1 - e.axis];
        minus[1 - e.axis] = j;
        plus[1 - e.axis] = j;
    }
    float sm = g.sigma[e.minus], sp = g.sigma[e.plus];
    float side = x[e.axis] < e.line ? -1.f : 1.f;
    float a = abs(x[e.axis] - e.line) / radius;
    float t = u.x * u.y;
    float argument = (1.f - a*a) * (1.f - t*t) / (a*a + t*t);
    float numerator = argument < .001f ? argument * (1.f - .5f * argument) : log(1.f + argument);
    float ratio = a == 0.f ? 1.f : numerator / (-2.f * log(t));
    float angle = atan(a);
    float integral = a == 0.f ? 1.f : angle / a - a * (.5f * M_PI_F - angle);
    float weight = 2.f * radius * inv_pi / (sm + sp);
    interface_source(g, minus, plus, e.axis, z, radius * t, true,
                     weight * ratio, weight * integral, v);
    // The disk Green function and the reflected pole give the transmission
    // harmonic measure even before the walk reaches the interface.
    float reflection = side * (sp - sm) / (sp + sm);
    float2 d;
    do {
        d = direction(2.f * M_PI_F * u.w);
        d = float2(2.f * a + (1.f + a*a) * d.x, (1.f - a*a) * d.y) /
            (1.f + a*a + 2.f * a * d.x);
        if (reflection >= 0.f) {
            if (d.x < 0.f && u.z < reflection) d.x = -d.x;
            break;
        }
        float acceptance = d.x < 0.f ? 1.f - reflection :
            1.f + reflection * (1.f + a*a - 2.f * a * d.x) / (1.f + a*a + 2.f * a * d.x);
        if (u.z * (1.f - reflection) <= acceptance) break;
        u = rng.next();
    } while (true);
    d.x *= side;
    return z + radius * (e.axis == 0 ? d : d.yx);
}

inline float2 across_corner(thread const Grid &g, int2 corner, float2 z,
                            float radius, float4 u, float4 extra, thread Values &v) {
    int2 sw = corner - 1, se = corner - int2(0, 1), nw = corner - int2(1, 0), ne = corner;
    float4 sigma = float4(g.sigma[g.index(sw)], g.sigma[g.index(se)],
                         g.sigma[g.index(nw)], g.sigma[g.index(ne)]);
    float sum = dot(sigma, float4(1.f));
    float weight = 2.f * radius * inv_pi / sum;
    float4 offsets = radius * u * extra;
    interface_source(g, sw, se, 0, z, -offsets.x, false, weight, weight, v);
    interface_source(g, nw, ne, 0, z, offsets.y, false, weight, weight, v);
    interface_source(g, sw, nw, 1, z, -offsets.z, false, weight, weight, v);
    interface_source(g, se, ne, 1, z, offsets.w, false, weight, weight, v);
    float choice = extra.z * sum;
    // extra.z is also used in the source quadrature. Conditional
    // independence of the additive source and the exit is unnecessary.
    bool east = (choice >= sigma.x && choice < sigma.x + sigma.y) ||
        choice >= (sigma.x + sigma.y + sigma.z);
    bool north = choice >= sigma.x + sigma.y;
    return z + radius * direction((M_PI_F / 2.f) * ((north ? 0.f : 2.f) +
                         (east == north ? extra.w : 1.f + extra.w)));
}

struct Arc {
    uint electrode;
    float offset;
};

inline Arc nearest_arc(float2 x) {
    float a = fast::atan2(-x.x, x.y);
    int k = int(round(a / pitch));
    return {uint(k) & 31u, abs(fma(-float(k), pitch, a))};
}

inline void boundary_source(thread const Grid &g, float2 z, float value_weight,
                            float normal_weight, float mixed_weight, thread Values &v) {
    if (features & EitManufactured) {
        float exact = value_weight * exact_value(g.p, z) + normal_weight * exact_normal(g.p, z);
        for (uint k = 0; k < 8; ++k) v.base[k] += exact;
    }
    if (features & EitControl) {
        Q1 q = q1(g, z, g.cell(z));
        for (uint k = 0; k < 8; ++k) {
            Field f = qfield(g, q, k);
            v.control[k] += value_weight * f.value + normal_weight * (z.x * f.dx + z.y * f.dy)
                + mixed_weight * f.dxy;
        }
    }
}

// In (theta, -log(r)) coordinates the circular water collar is harmonic and
// the Robin coefficient on r=1 is unchanged. Use the Green function of
// [-1,1] x [0,1] scaled by L, with Robin on its bottom and absorbing exits on
// the artificial sides and top. This keeps the variation along the physical
// arc in the boundary integral, including for stiff contacts.
constant float euler[20] = {
    .999999046326f, -.999979972839f, .999798774719f, -.998711585999f,
    .994091033936f, -.979305267334f, .942340850830f, -.868412017822f,
    .748277664185f, -.588098526001f, .411901473999f, -.251722335815f,
    .131587982178f, -.057659149170f, .020694732666f, -.005908966064f,
    .001288414001f, -.000201225281f, .000020027161f, -.000000953674f,
};
constant float exp_half_pi = .20787957635f;
constant float exp_pi = .04321391826f;
constant uint robin_parameters = 513;
constant uint robin_quantiles = 129;

inline float robin_absorption(float a) {
    // Subtract the Robin survival mass from the exact Neumann mass
    // termwise so the result stays accurate as a tends to zero.
    float sum = 0.f, e = exp_half_pi;
    for (uint j = 0; j < 20; ++j, e *= exp_pi) {
        float k = (float(j) + .5f) * M_PI_F;
        float q = a * (1.f - e*e);
        sum += euler[j] * (q / (k * (k * (1.f + e*e) + q)));
    }
    return clamp(2.f * sum, 0.f, 1.f);
}

inline float exit_moment_deficit(float s, float a) {
    // Survival mass minus E[exp(-s*y) cos(s*x); survival]. The top
    // and side terms cancel the exp(-k-s) factors under integration.
    float cosine = cos(s), sine = sin(.5f * s);
    float sum = 0.f, e = exp_half_pi;
    for (uint j = 0; j < 20; ++j, e *= exp_pi) {
        float k = (float(j) + .5f) * M_PI_F;
        float inv = 1.f / (k + a + (k - a) * e*e);
        float diff = 2.f * sine*sine * (1.f + e*e)
            + cosine * s * (1.f / (k + s) - e*e / (k - s));
        sum += euler[j] * inv * diff;
    }
    return 2.f * sum;
}

inline float top_cdf(float x, float a) {
    float sum = 0.f, e = exp_half_pi;
    for (uint j = 0; j < 8; ++j, e *= exp_pi) {
        float k = (float(j) + .5f) * M_PI_F;
        sum += 2.f * e * fast::sin(k * x) / (k + a + (k - a) * e*e);
    }
    return sum;
}

inline float side_tail(float y, float a) {
    float sum = 0.f, e = exp_half_pi;
    float first = exp(-.5f * M_PI_F * y);
    float first_ratio = first * first;
    float second = exp_half_pi * exp_half_pi / first;
    float second_ratio = exp_pi * exp_pi / first_ratio;
    for (uint j = 0; j < 20; ++j) {
        float k = (float(j) + .5f) * M_PI_F;
        sum += euler[j] * (first + second - 2.f * e) / (k + a + (k - a) * e*e);
        e *= exp_pi;
        first *= first_ratio;
        second *= second_ratio;
    }
    return sum;
}

inline float inverse_exit_cdf(float a, bool on_top, float target, float mass_max) {
    float hi_mass = mass_max;
    float lo = 0.f, hi = 1.f, lo_mass = 0.f;
    for (uint j = 0; j < 10; ++j) {
        float mid = .5f * (lo + hi);
        float mass = on_top ? top_cdf(mid, a) : mass_max - side_tail(mid, a);
        if (mass < target) {
            lo = mid;
            lo_mass = mass;
        } else {
            hi = mid;
            hi_mass = mass;
        }
    }
    return mix(lo, hi, clamp((target - lo_mass) / max(hi_mass - lo_mass, 1e-20f), 0.f, 1.f));
}

kernel void eit_robin_quantiles(device float2 *table [[buffer(0)]], uint2 i [[thread_position_in_grid]]) {
    float a = exp2(float(i.y) / 32.f) - 1.f;
    float v = float(i.x) / float(robin_quantiles - 1);
    float u = v*v / (v*v + (1.f - v)*(1.f - v));
    float top = top_cdf(1.f, a), side = side_tail(0.f, a);
    float2 xy = i.x == 0 || i.x == robin_quantiles - 1 ? float2(v) :
        float2(inverse_exit_cdf(a, true, u * top, top), inverse_exit_cdf(a, false, u * side, side));
    table[i.y * robin_quantiles + i.x] = xy;
}

inline float2 robin_exit(float2 z, float scale, float a, float4 u, device const float2 *table) {
    float top = top_cdf(1.f, a);
    float side = side_tail(0.f, a);
    float target = u.x * (top + side);
    bool on_top = target < top;
    float mass = on_top ? top : side;
    target = on_top ? target : side - (target - top);
    float aq = 32.f * log2(1.f + a);
    float t;
    if (aq < float(robin_parameters - 1)) {
        float v = sqrt(target), w = sqrt(max(0.f, mass - target));
        float q = clamp(float(robin_quantiles - 1) * v / (v + w), 0.f, float(robin_quantiles - 1));
        uint ix = min(uint(q), robin_quantiles - 2);
        uint iy = min(uint(aq), robin_parameters - 2);
        uint index = iy * robin_quantiles + ix;
        float2 low = mix(table[index], table[index + 1], q - float(ix));
        float2 high = mix(table[index + robin_quantiles], table[index + robin_quantiles + 1], q - float(ix));
        t = mix(low, high, aq - float(iy))[on_top ? 0 : 1];
    } else {
        t = inverse_exit_cdf(a, on_top, target, mass);
    }
    float x = (u.z < .5f ? -1.f : 1.f) * (on_top ? t : 1.f);
    float y = on_top ? 1.f : t;
    return exp(-scale * y) * rotate(z, scale * x);
}

inline uint walk(thread const Grid &g, float2 x, Draw rng, thread Values &values,
                 thread uint &truncated, device const float2 *robin_table) {
    bool boundary = false;
    for (uint step = 1; step <= g.p.max_steps; ++step) {
        float4 u = rng.next();
        int2 cell = g.cell(x);
        Nearest edge = nearest_edge(g, x, cell);
        float squared = dot(x, x);
        float rad = sqrt(squared);
        float disk = max(0.f, (1.f - squared) / (1.f + rad));
        if (disk <= 2.f * g.p.eps_interface && edge.distance < 2.f * g.p.eps_interface) {
            // A grid line meeting the circle can leave no positive-radius
            // star in floating point. Exit the joint epsilon neighborhood.
            EitEdge e = g.edges[edge.id];
            float2 z = x / rad;
            float2 tangent = float2(-z.y, z.x);
            float toward = (z[e.axis] - e.line) * tangent[e.axis] < 0.f ? -1.f : 1.f;
            float2 next = (1.f - 4.f * g.p.eps_interface)
                * rotate(z, toward * 12.f * g.p.eps_interface);
            snap(g, x, next, values);
            x = next;
            boundary = false;
            continue;
        }
        if (!boundary && disk <= 5e-7f) {
            // Within roundoff of the circle, evaluate the boundary-centred
            // identity. An outward interior ray with t rounded to zero
            // would give a spurious logarithmic Neumann source.
            float2 z = x / rad;
            snap(g, x, z, values);
            x = z;
            boundary = true;
            continue;
        }

        if (edge.distance <= .72f * g.h() && disk > 2.f * g.p.eps_interface && !boundary) {
            EitEdge e = g.edges[edge.id];
            float2 z = x;
            z[e.axis] = e.line;
            z[1 - e.axis] = clamp(x[1 - e.axis], e.lo, e.hi);
            float r = min(min(z[1 - e.axis] - e.lo, e.hi - z[1 - e.axis]),
                          min(1.f - length(z), g.h()));
            if (abs(x[e.axis] - e.line) <= .72f * r && r > 1e-7f) {
                x = across_edge(g, e, x, z, r, u, rng, values);
                continue;
            }
            if (edge.distance < g.p.eps_interface) {
                float2 coords = g.coordinates(z);
                int2 corner = int2(round(coords));
                float2 point = float2(corner) * g.h() - 1.f;
                float clear = 1.f - length(point);
                if (abs(z[1 - e.axis] - point[1 - e.axis]) <= g.p.eps_interface &&
                    all(corner > 0) && all(corner < int(g.p.grid)) && clear > g.p.eps_interface) {
                    snap(g, x, point, values);
                    x = across_corner(g, corner, point, min(g.h(), clear), u, rng.next(), values);
                } else if (r > 1e-8f) {
                    snap(g, x, z, values);
                    x = across_edge(g, e, z, z, r, u, rng, values);
                } else {
                    x = x / rad;
                    boundary = true;
                }
                continue;
            }
        }

        float radius = min(edge.distance, 2.f);
        // An entirely interior ball needs no angle or ray intersection.
        if (!boundary && radius < disk && radius > 1e-7f) {
            x += radius * direction(2.f * M_PI_F * u.x);
            continue;
        }

        Arc a = nearest_arc(x);
        float arc_gap = max(0.f, a.offset - half_width);
        if (boundary && abs(a.offset - half_width) < 2e-6f) {
            float centre = pitch * float(a.electrode);
            float2 electrode = direction(centre + .5f * M_PI_F);
            float sense = (x.x * electrode.y - x.y * electrode.x) < 0.f ? -1.f : 1.f;
            float2 next = rotate(x, sense * 4e-6f);
            snap(g, x, next, values);
            x = next;
            continue;
        }
        float mu = g.p.mu[a.electrode];
        if (arc_gap == 0.f && (boundary || disk < g.p.eps_electrode)) {
            float2 z = x / rad;
            if (!boundary) {
                snap(g, x, z, values);
                x = z;
                boundary = true;
                continue;
            }
            // The log-coordinate box fits inside one electrode and cannot
            // cross a material or Q1 interface on the way out.
            float scale = min(min(.8f * (half_width - a.offset), .015f), .65f * edge.distance);
            float a = mu * scale;
            float p = robin_absorption(a);
            if (u.y < p) {
                if (features & (EitControl | EitManufactured)) {
                    // Conditional expectation of the Robin residual under
                    // the absorption kernel, exact for Q1 on this box.
                    float first = exit_moment_deficit(scale, a);
                    float second = exit_moment_deficit(2.f * scale, a);
                    boundary_source(g, z, 1.f, first / p, (second - 2.f * first) / p * z.x * z.y, values);
                }
                return step;
            }
            x = robin_exit(z, scale, a, u, robin_table);
            boundary = false;
            continue;
        }

        if (boundary) {
            radius = min(radius, 2.f * sin(.5f * arc_gap));
        } else {
            float s = sin(.5f * arc_gap);
            float closest = sqrt(fma(4.f * rad, s * s, disk * disk));
            // Minimize t exp((1 + (1-|x|^2)/t^2)/(2 mu)) for t >= d_el.
            // This bounds the Robin coefficient for every electrode hit.
            float gap = max(0.f, 1.f - squared);
            float t = max(closest, sqrt(gap / g.p.max_mu));
            float exponent = (1.f + gap / max(t * t, 1e-30f)) / (2.f * g.p.max_mu);
            radius = min(radius, t * exp(min(exponent, 18.f)));
        }
        radius = max(radius, 2e-7f);
        float2 d = boundary ? -rotate(x, M_PI_F * (u.x - .5f)) : direction(2.f * M_PI_F * u.x);
        float b = dot(x, d);
        float gap = boundary ? 0.f : max(0.f, 1.f - squared);
        float c = sqrt(fma(b, b, gap));
        float t = b > 0.f && !boundary ? gap / (c + b) : c - b;
        if (t >= radius) {
            x += radius * d;
            boundary = false;
            continue;
        }
        float2 z = normalize(x + t * d);
        Arc hit = nearest_arc(z);
        float weight = log(radius / max(t, 1e-12f)) /
            (.5f + .5f * gap / max(t * t, 1e-24f));
        if (hit.offset <= half_width) {
            float kill = clamp(g.p.mu[hit.electrode] * weight, 0.f, 1.f);
            boundary_source(g, z, kill, kill / g.p.mu[hit.electrode], 0.f, values);
            if (u.y < kill) return step;
        } else {
            boundary_source(g, z, 0.f, weight, 0.f, values);
        }
        x = z;
        boundary = true;
    }
    ++truncated;
    return g.p.max_steps;
}

inline void write_sum(device float4 *output, float4 v, uint lane) {
    float4 sum = float4(simd_sum(v.x), simd_sum(v.y), simd_sum(v.z), simd_sum(v.w));
    if (lane == 0) *output = sum;
}

kernel void eit_walk(constant EitProblem &p [[buffer(0)]], constant EitBatch &b [[buffer(1)]],
        device const EitPoint *queries [[buffer(2)]], device const float *sigma [[buffer(3)]],
        device const EitRange *ranges [[buffer(4)]], device const EitEdge *edges [[buffer(5)]],
        device const uint *indices [[buffer(6)]], device const float4 *lookup [[buffer(7)]],
        device const float4 *nodes [[buffer(8)]], device const float4 *projection [[buffer(9)]],
        device float4 *output [[buffer(10)]], device float2 *raw [[buffer(11)]],
        device uint2 *counts [[buffer(12)]], device const float2 *robin_table [[buffer(13)]],
        uint3 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]], uint width [[threads_per_simdgroup]]) {
    bool gradient = (features & 4) != 0;
    bool controlled = (features & EitControl) != 0;
    uint walk_id = group.x * width + lane;
    uint site = group.z * b.queries + group.y;
    Grid g{p, sigma, ranges, edges, indices, lookup, nodes};
    EitPoint point = queries[group.y];
    float2 x = float2(point.x, point.y);
    Values plus{}, minus{};
    uint steps = 0, truncated = 0;
    float2 d = 0.f;
    Q1 centre = q1(g, x, g.cell(x));
    if (walk_id < b.walks) {
        Draw rng{uint4(0, b.first_walk + walk_id, group.y, b.first_stream + group.z),
                 uint2(b.seed_lo, b.seed_hi)};
        if (gradient) {
            d = direction(2.f * M_PI_F * rng.next().x);
            // Identical materials and identical Q1 pieces share a harmonic
            // region. Use its full inscribed ball for the derivative.
            float r = min(nearest_edge(g, x, g.cell(x)).distance, 1.f - length(x));
            steps += walk(g, x + r * d, rng, plus, truncated, robin_table);
            steps += walk(g, x - r * d, rng, minus, truncated, robin_table);
            d /= r;
        } else {
            steps += walk(g, x, rng, plus, truncated, robin_table);
        }
    }

    const uint dimensions = gradient ? 2u : 1u;
    uint block = site * b.partials + group.x;
    device float4 *sums = output + block * 8 * dimensions * (controlled ? 2 : 1);
    device const float4 *weights = projection + ((features & 8) ? group.y * dimensions * 8 : 0);
    float2 projected = 0.f;
    for (uint k = 0; k < 8; ++k) {
        Field f{};
        if (controlled && walk_id < b.walks) f = qfield(g, centre, k);
        float4 a = gradient ? plus.base[k] - minus.base[k] : plus.base[k];
        float4 c = gradient ? plus.control[k] - minus.control[k] : plus.control[k] - f.value;
        for (uint j = 0; j < dimensions; ++j) {
            float4 vb = gradient ? a * d[j] : a;
            write_sum(sums + j * 8 + k, vb, lane);
            float4 vc = 0.f;
            if (controlled) {
                vc = gradient ? c * d[j] - (j ? f.dy : f.dx) : c;
                write_sum(sums + (dimensions + j) * 8 + k, vc, lane);
            }
            if (features & 8) {
                float4 weight = weights[j * 8 + k];
                projected += float2(dot(vb, weight), dot(vc, weight));
            }
        }
    }
    if ((features & 8) && walk_id < b.walks) raw[site * b.walks + walk_id] = projected;
    uint2 count = uint2(simd_sum(steps), simd_sum(truncated));
    if (lane == 0) counts[block] = count;
}

kernel void eit_reduce(constant EitBatch &b [[buffer(0)]],
        device const float *partials [[buffer(1)]], device const uint2 *counts [[buffer(2)]],
        device float *means [[buffer(3)]], device ulong2 *summary [[buffer(4)]],
        constant uint &row [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    uint site = i / row;
    uint start = site * b.partials;
    uint component = i % row;
    float sum = 0.f, correction = 0.f;
    for (uint k = 0; k < b.partials; ++k) {
        float value = partials[(start + k) * row + component] - correction;
        float next = sum + value;
        correction = (next - sum) - value;
        sum = next;
    }
    means[i] = sum / float(b.walks);
    if (component == 0) {
        ulong2 totals = 0;
        for (uint k = 0; k < b.partials; ++k) totals += ulong2(counts[start + k]);
        summary[site] = totals;
    }
}
