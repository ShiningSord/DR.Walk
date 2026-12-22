#include <metal_stdlib>
using namespace metal;

struct Projection {
    float3 weights;
    float3 displacement;
    float distance2;
};

static inline Projection project(float3 p, float3 a, float3 b, float3 c) {
    // Voronoi regions of the closed triangle. The barycentric coordinate
    // is also the envelope-theorem weight in the vertex derivative.
    float3 ab = b - a, ac = c - a, ap = p - a;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    float3 weights;
    if (d1 <= 0 && d2 <= 0) {
        weights = float3(1, 0, 0);
    } else {
        float3 bp = p - b;
        float d3 = dot(ab, bp), d4 = dot(ac, bp);
        if (d3 >= 0 && d4 <= d3) {
            weights = float3(0, 1, 0);
        } else {
            float vc = d1*d4 - d3*d2;
            if (vc <= 0 && d1 >= 0 && d3 <= 0) {
                float t = d1/(d1-d3);
                weights = float3(1-t, t, 0);
            } else {
                float3 cp = p-c;
                float d5 = dot(ab, cp), d6 = dot(ac, cp);
                if (d6 >= 0 && d5 <= d6) {
                    weights = float3(0, 0, 1);
                } else {
                    float vb = d5*d2 - d1*d6;
                    if (vb <= 0 && d2 >= 0 && d6 <= 0) {
                        float t = d2/(d2-d6);
                        weights = float3(1-t, 0, t);
                    } else {
                        float va = d3*d6 - d5*d4;
                        if (va <= 0 && d4 >= d3 && d5 >= d6) {
                            float t = (d4-d3)/((d4-d3)+(d5-d6));
                            weights = float3(0, 1-t, t);
                        } else {
                            float inv = 1/(va+vb+vc);
                            weights = float3(1-(vb+vc)*inv, vb*inv, vc*inv);
                        }
                    }
                }
            }
        }
    }
    float3 delta = ap - weights.y*ab - weights.z*ac;
    return {weights, delta, dot(delta, delta)};
}

static inline float aabb_distance2(float3 p, device const float4 *bounds, uint node) {
    float3 v = max(max(bounds[2*node].xyz - p, p - bounds[2*node+1].xyz), 0.f);
    return dot(v, v);
}

kernel void closest(
    device const packed_float3 *points [[buffer(0)]],
    device const float4 *triangles [[buffer(1)]],
    device const float4 *bounds [[buffer(2)]],
    device int *vertex_index [[buffer(3)]],
    device float4 *weights_distance [[buffer(4)]],
    device float4 *direction [[buffer(5)]],
    constant uint &leaves [[buffer(6)]],
    constant uint &faces [[buffer(7)]],
    constant float &orientation [[buffer(8)]],
    device const int *face_vertices [[buffer(9)]],
    uint q [[thread_position_in_grid]]) {
    const float3 p = points[q];
    uint stack[32], size = 0, node = 1, best_face = 0;
    Projection best{float3(0), float3(0), INFINITY};
    do {
        if (aabb_distance2(p, bounds, node) <= best.distance2) {
            if (node >= leaves) {
                const uint first = 4*(node - leaves);
                for (uint index = first; index < min(first+4, faces); ++index) {
                    const auto hit = project(p, triangles[3*index].xyz, triangles[3*index+1].xyz,
                                             triangles[3*index+2].xyz);
                    if (hit.distance2 < best.distance2) {
                        best = hit;
                        best_face = index;
                    }
                }
            } else {
                uint left = 2*node, right = left+1;
                const float dl = aabb_distance2(p, bounds, left), dr = aabb_distance2(p, bounds, right);
                if (dr < dl) {
                    uint temp = left; left = right; right = temp;
                }
                if (max(dl, dr) <= best.distance2) stack[size++] = right;
                node = left;
                continue;
            }
        }
        if (size == 0) break;
        node = stack[--size];
    } while (true);
    const float d = sqrt(best.distance2);
    const float3 a = triangles[3*best_face].xyz;
    const float3 normal = orientation * normalize(cross(triangles[3*best_face+1].xyz - a,
                                                         triangles[3*best_face+2].xyz - a));
    const bool on_surface = d < 1e-8f;
    for (uint i = 0; i < 3; ++i) vertex_index[3*q+i] = face_vertices[3*best_face+i];
    weights_distance[q] = float4(best.weights, d);
    direction[q] = float4(on_surface ? normal : best.displacement / d, on_surface ? 1.f : 0.f);
}

kernel void winding(
    device const packed_float3 *points [[buffer(0)]],
    device const float4 *triangles [[buffer(1)]],
    device const int *active [[buffer(2)]],
    device float4 *weights_distance [[buffer(3)]],
    constant uint &faces [[buffer(4)]],
    constant float &orientation [[buffer(5)]],
    device float4 *direction [[buffer(6)]],
    uint thread_id [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]]) {
    const uint q = uint(active[thread_id / width]);
    const float3 p = points[q];
    float sum = 0;
    for (uint i = lane; i < faces; i += width) {
        float3 a = triangles[3*i].xyz - p;
        float3 b = triangles[3*i+1].xyz - p;
        float3 c = triangles[3*i+2].xyz - p;
        float la = length(a), lb = length(b), lc = length(c);
        float num = dot(a, cross(b-a, c-a));
        float den = la*lb*lc + dot(a,b)*lc + dot(b,c)*la + dot(c,a)*lb;
        sum += atan2(num, den);
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        const float omega = orientation * sum * (0.5f / M_PI_F);
        const float sign = 1 - 2 * clamp(omega, 0.f, 1.f);
        weights_distance[q].w *= sign;
        if (direction[q].w == 0) direction[q].xyz *= sign;
    }
}

kernel void scatter_vertex_adjoint(
    device const float *incoming [[buffer(0)]],
    device const int *indices [[buffer(1)]],
    device const float4 *weights [[buffer(2)]],
    device const float4 *directions [[buffer(3)]],
    device atomic_float *vertices [[buffer(4)]],
    device packed_float3 *points [[buffer(5)]],
    constant uint &save_points [[buffer(6)]],
    uint q [[thread_position_in_grid]]) {
    const float3 gradient = incoming[q] * directions[q].xyz;
    if (save_points) points[q] = gradient;
    if (incoming[q] == 0) return;
    const float3 barycentric = weights[q].xyz;
    for (uint v = 0; v < 3; ++v) {
        const uint at = 3*uint(indices[3*q+v]);
        const float3 contribution = -barycentric[v] * gradient;
        for (uint axis = 0; axis < 3; ++axis)
            atomic_fetch_add_explicit(vertices+at+axis, contribution[axis], memory_order_relaxed);
    }
}
