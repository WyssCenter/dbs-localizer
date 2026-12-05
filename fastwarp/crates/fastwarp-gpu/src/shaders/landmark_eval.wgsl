// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: Apache-2.0

struct Params {
    size: vec4<u32>,
    tiles: vec4<u32>,
    zero: vec4<u32>,
}

struct Lm {
    lo: vec4<i32>,
    hi: vec4<i32>,
    base: vec4<u32>,
    c_hi: vec4<f32>,
    c_lo: vec4<f32>,
    cross: vec4<f32>,
    centre: vec4<f32>,
    c_hh: vec4<f32>,
    c_hl: vec4<f32>,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> lms: array<Lm>;
@group(0) @binding(2) var<storage, read> tables: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> offsets: array<u32>;
@group(0) @binding(4) var<storage, read> ids: array<u32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;

const TZ_MAX: u32 = 8u;

fn opaque(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ p.zero.x);
}

fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = opaque(a + b);
    let v = opaque(s - a);
    let t = opaque(s - v);
    return vec2<f32>(s, (a - t) + (b - v));
}

fn quick_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = opaque(a + b);
    return vec2<f32>(s, b - opaque(s - a));
}

fn high_bits(a: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(a) & 0xfffff000u);
}

fn df_add_fast(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = two_sum(a.x, b.x);
    return quick_two_sum(s.x, s.y + (a.y + b.y));
}

fn mul_split(ah: f32, al: f32, a_lo: f32, bh: f32, bl: f32, b: vec2<f32>) -> vec2<f32> {
    let s = two_sum(ah * bh, ah * bl);
    let t = two_sum(s.x, al * bh);
    return quick_two_sum(t.x, (s.y + t.y) + (al * bl + ((ah + al) * b.y + a_lo * b.x)));
}

fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let ah = high_bits(a.x);
    let bh = high_bits(b.x);
    return mul_split(ah, a.x - ah, a.y, bh, b.x - bh, b);
}

fn df_le(a: vec2<f32>, b: vec2<f32>) -> bool {
    return a.x < b.x || (a.x == b.x && a.y <= b.y);
}

@compute @workgroup_size(8, 8, 1)
fn k_landmark_eval(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) li: vec3<u32>,
) {
    let nx = p.size.x;
    let ny = p.size.y;
    let nz = p.size.z;
    let tz = p.size.w;
    let i = wg.x * 8u + li.x;
    let j = wg.y * 8u + li.y;
    if (i >= nx || j >= ny) {
        return;
    }
    let k0 = wg.z * tz;
    let depth = min(tz, nz - k0);
    let tile = (wg.z * p.tiles.y + wg.y) * p.tiles.x + wg.x;
    let crossed = p.tiles.w != 0u;
    var ax: array<vec2<f32>, TZ_MAX>;
    var ay: array<vec2<f32>, TZ_MAX>;
    var az: array<vec2<f32>, TZ_MAX>;
    for (var z = 0u; z < TZ_MAX; z++) {
        ax[z] = vec2<f32>(0.0);
        ay[z] = vec2<f32>(0.0);
        az[z] = vec2<f32>(0.0);
    }
    let ii = i32(i);
    let jj = i32(j);
    let first = offsets[tile];
    let last = offsets[tile + 1u];
    for (var q = first; q < last; q++) {
        let l = lms[ids[q]];
        if (ii < l.lo.x || ii > l.hi.x || jj < l.lo.y || jj > l.hi.y) {
            continue;
        }
        let ex = tables[l.base.x + u32(ii - l.lo.x)];
        let ey = tables[l.base.y + u32(jj - l.lo.y)];
        let wxy = df_mul(ex.xy, ey.xy);
        let qxy = df_add_fast(ex.zw, ey.zw);
        let wh = high_bits(wxy.x);
        let wl = wxy.x - wh;
        let cx = mul_split(l.c_hh.x, l.c_hl.x, l.c_lo.x, wh, wl, wxy);
        let cy = mul_split(l.c_hh.y, l.c_hl.y, l.c_lo.y, wh, wl, wxy);
        let cz = mul_split(l.c_hh.z, l.c_hl.z, l.c_lo.z, wh, wl, wxy);
        let cxh = high_bits(cx.x);
        let cyh = high_bits(cy.x);
        let czh = high_bits(cz.x);
        let cxl = cx.x - cxh;
        let cyl = cy.x - cyh;
        let czl = cz.x - czh;
        let reach2 = vec2<f32>(l.c_hi.w, l.c_lo.w);
        let skip = reach2.x * 1.001;
        let sure = reach2.x * 0.999;
        let di = f32(ii - l.lo.x) - l.centre.x;
        let dj = f32(jj - l.lo.y) - l.centre.y;
        for (var z = 0u; z < depth; z++) {
            let kk = i32(p.tiles.z + k0 + z);
            if (kk < l.lo.z || kk > l.hi.z) {
                continue;
            }
            let ez = tables[l.base.z + u32(kk - l.lo.z)];
            let rough = qxy.x + ez.z;
            if (rough > skip) {
                continue;
            }
            var e = ez.xy;
            var s = 0.0;
            if (crossed) {
                let dk = f32(kk - l.lo.z) - l.centre.z;
                s = l.cross.x * di * dj + l.cross.y * di * dk + l.cross.z * dj * dk;
                let x = s * l.centre.w;
                let f = df_add_fast(vec2<f32>(1.0, 0.0), vec2<f32>(x * (-1.0 + x * (0.5 - x / 6.0)), 0.0));
                e = df_mul(e, f);
            }
            var inside = rough < sure;
            if (!inside) {
                inside = df_le(df_add_fast(df_add_fast(qxy, ez.zw), vec2<f32>(s, 0.0)), reach2);
            }
            if (inside) {
                let eh = high_bits(e.x);
                let el = e.x - eh;
                ax[z] = df_add_fast(ax[z], mul_split(eh, el, e.y, cxh, cxl, cx));
                ay[z] = df_add_fast(ay[z], mul_split(eh, el, e.y, cyh, cyl, cy));
                az[z] = df_add_fast(az[z], mul_split(eh, el, e.y, czh, czl, cz));
            }
        }
    }
    let n = nx * ny * nz;
    for (var z = 0u; z < depth; z++) {
        let v = (k0 + z) * nx * ny + j * nx + i;
        out[v] = ax[z].x + ax[z].y;
        out[n + v] = ay[z].x + ay[z].y;
        out[2u * n + v] = az[z].x + az[z].y;
    }
}
