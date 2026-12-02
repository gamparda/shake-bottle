// 렌더링: 배경(스튜디오) → 병 뒷면 → 물(스크린 스페이스 유체 + 볼륨 레이마칭 굴절) → 기포/거품
//        → 병 앞면/뚜껑 → 톤매핑

struct Cam {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    inv_view: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    model_grid: mat4x4<f32>,  // 격자 좌표 → 월드(미터)
    model_mesh: mat4x4<f32>,  // 병 로컬(미터) → 월드
    cam_pos: vec4<f32>,
    screen: vec4<f32>,        // w, h, 1/w, 1/h
    params: vec4<f32>,        // 입자 반지름(m), 시간, dx, 바닥 높이
    bottle_pos: vec4<f32>,
    fluid: vec4<f32>,         // 흡수 강도, 거품 강도, 굴절 강도, 노출
    misc: vec4<f32>,          // x: 스왑체인이 sRGB면 1
    inv_model_grid: mat4x4<f32>, // 월드 → 격자 좌표
    grid: vec4<f32>,          // 격자 크기 xyz
    shape0: vec4<f32>,        // 병 모양(격자 단위): y_bot, y_top, 몸통 반지름, 목 반지름
    shape1: vec4<f32>,        // 어깨 시작, 어깨 끝, 바닥 모서리 반지름, -
    quality: vec4<f32>,       // x: 레이마칭 최대 걸음 수(0이면 화면 공간 굴절), y: 기포 그리기
};

struct Particle {
    pos: vec3<f32>,
    foam: f32,
    vel: vec3<f32>,
    density: f32,
    C: array<vec4<f32>, 3>,
};

struct Bubble {
    pos: vec3<f32>,
    life: f32,
    vel: vec3<f32>,
    rad: f32,
    kind: f32,
    age: f32,
    seed: f32,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> cam: Cam;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> bubbles: array<Bubble>;
@group(1) @binding(0) var t0: texture_2d<f32>;
@group(1) @binding(1) var t1: texture_2d<f32>;
@group(1) @binding(2) var t2: texture_2d<f32>;
@group(1) @binding(3) var t3: texture_2d<f32>;
@group(2) @binding(0) var vol: texture_3d<f32>;
@group(2) @binding(1) var vsamp: sampler;

const FAR: f32 = 1000.0;
const PI: f32 = 3.14159265;
const IOR: f32 = 1.333;
const ISO: f32 = 0.45;

// 실제 물의 흡수(1/m)는 아주 작아서 5 cm로는 거의 무색이다. 보기 좋게 몇 배 키운 값.
fn absorb_coef() -> vec3<f32> {
    return vec3<f32>(5.5, 1.7, 0.95) * cam.fluid.x;
}

// ---------- 환경(스튜디오 조명) ----------

fn softbox(d: vec3<f32>, c: vec3<f32>, w: f32, h: f32) -> f32 {
    let k = dot(d, c);
    if (k <= 0.0) { return 0.0; }
    let t = normalize(cross(c, vec3<f32>(0.0, 1.0, 0.0)));
    let b = cross(t, c);
    let x = dot(d, t) / k;
    let y = dot(d, b) / k;
    return (1.0 - smoothstep(w * 0.8, w, abs(x))) * (1.0 - smoothstep(h * 0.8, h, abs(y)));
}

fn env(d: vec3<f32>) -> vec3<f32> {
    // 어두운 스튜디오 + 뒤쪽 배경 조명 + 소프트박스 몇 개
    let horizon = vec3<f32>(0.05, 0.055, 0.065);
    var c: vec3<f32>;
    if (d.y >= 0.0) {
        c = mix(horizon, vec3<f32>(0.012, 0.014, 0.02), smoothstep(0.0, 0.6, d.y));
    } else {
        c = mix(horizon, vec3<f32>(0.02, 0.02, 0.022), smoothstep(0.0, 0.25, -d.y));
    }
    // 뒤 배경에 둥글게 퍼진 백라이트(물의 굴절이 잘 보이도록)
    let back = normalize(vec3<f32>(0.0, 0.12, -1.0));
    let g = max(dot(d, back), 0.0);
    c += vec3<f32>(0.55, 0.68, 0.8) * pow(g, 14.0) * 1.1;
    c += vec3<f32>(1.0, 0.96, 0.9) * 9.0 * softbox(d, normalize(vec3<f32>(-0.6, 0.7, 0.5)), 0.45, 0.25);
    c += vec3<f32>(0.8, 0.9, 1.0) * 6.0 * softbox(d, normalize(vec3<f32>(0.85, 0.3, -0.25)), 0.12, 0.45);
    c += vec3<f32>(0.9, 0.95, 1.0) * 6.0 * softbox(d, normalize(vec3<f32>(-0.9, 0.25, -0.35)), 0.1, 0.5);
    c += vec3<f32>(1.0) * 3.0 * softbox(d, normalize(vec3<f32>(0.1, 0.9, 0.1)), 0.5, 0.5);
    return c;
}

fn env_diffuse(n: vec3<f32>) -> vec3<f32> {
    let key = normalize(vec3<f32>(-0.6, 0.7, 0.5));
    let sky = mix(vec3<f32>(0.08, 0.08, 0.09), vec3<f32>(0.35, 0.38, 0.45), n.y * 0.5 + 0.5);
    return sky + vec3<f32>(1.0, 0.96, 0.9) * 1.2 * max(dot(n, key), 0.0);
}

// 바닥 또는 환경 (월드 광선)
fn scene_color(o: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    let floor_y = cam.params.w;
    var col = env(dir);
    if (dir.y < 0.0 && o.y > floor_y) {
        let t = (floor_y - o.y) / dir.y;
        let hit = o + dir * t;
        let r = length(hit.xz);
        var base = vec3<f32>(0.16, 0.165, 0.18) * (0.25 + 0.75 * exp(-r * r * 6.0));
        // 은은한 타일 줄눈
        let g = abs(fract(hit.xz / 0.12) - 0.5);
        base *= 1.0 - 0.06 * (1.0 - smoothstep(0.0, 0.015, min(g.x, g.y)));
        // 병 그림자(흐린 원)
        let bp = cam.bottle_pos.xyz;
        let h = max(bp.y - floor_y, 0.01);
        let ds = length(hit.xz - bp.xz);
        let spread = 0.035 + h * 0.25;
        base *= 1.0 - 0.6 * exp(-ds * ds / (spread * spread)) * clamp(0.25 / h, 0.2, 1.0);
        let fog = 1.0 - exp(-length(hit - cam.cam_pos.xyz) * 0.6);
        col = mix(base, env(vec3<f32>(dir.x, 0.0, dir.z)), fog);
    }
    return col;
}

// ---------- 병 SDF(격자 단위, sim.wgsl과 같은 식) ----------

fn profile_r(y: f32) -> f32 {
    let sh0 = cam.shape1.x; let sh1 = cam.shape1.y;
    if (y < sh0) { return cam.shape0.z; }
    if (y < sh1) {
        let t = (y - sh0) / (sh1 - sh0);
        return mix(cam.shape0.z, cam.shape0.w, 0.5 - 0.5 * cos(PI * t));
    }
    return cam.shape0.w;
}

fn profile_dr(y: f32) -> f32 {
    let sh0 = cam.shape1.x; let sh1 = cam.shape1.y;
    if (y < sh0 || y >= sh1) { return 0.0; }
    let h = sh1 - sh0;
    return (cam.shape0.w - cam.shape0.z) * 0.5 * PI * sin(PI * (y - sh0) / h) / h;
}

fn bottle_sdf(p: vec3<f32>) -> f32 {
    let dr = profile_dr(p.y);
    let s = (length(p.xz) - profile_r(p.y)) / sqrt(1.0 + dr * dr);
    let b = cam.shape0.x - p.y;
    let t = p.y - cam.shape0.y;
    let rc = cam.shape1.z;
    let q = vec2<f32>(s + rc, b + rc);
    let d = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - rc;
    return max(d, t);
}

fn bottle_normal(p: vec3<f32>) -> vec3<f32> {
    let e = 0.5;
    let n = vec3<f32>(
        bottle_sdf(p + vec3<f32>(e, 0.0, 0.0)) - bottle_sdf(p - vec3<f32>(e, 0.0, 0.0)),
        bottle_sdf(p + vec3<f32>(0.0, e, 0.0)) - bottle_sdf(p - vec3<f32>(0.0, e, 0.0)),
        bottle_sdf(p + vec3<f32>(0.0, 0.0, e)) - bottle_sdf(p - vec3<f32>(0.0, 0.0, e)),
    );
    return n / max(length(n), 1e-6);
}

// ---------- 공용 ----------

struct FsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn fs_tri(@builtin(vertex_index) i: u32) -> FsOut {
    var out: FsOut;
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

fn view_dir(uv: vec2<f32>) -> vec3<f32> {
    let v = cam.inv_proj * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 1.0);
    return v.xyz / v.w;
}

fn view_pos(uv: vec2<f32>, d: f32) -> vec3<f32> {
    let dir = view_dir(uv);
    return dir * (d / -dir.z);
}

// ---------- 1. 배경 ----------

@fragment
fn bg_fs(in: FsOut) -> @location(0) vec4<f32> {
    let dir = normalize((cam.inv_view * vec4<f32>(normalize(view_dir(in.uv)), 0.0)).xyz);
    return vec4<f32>(scene_color(cam.cam_pos.xyz, dir), 1.0);
}

// ---------- 2. 병 메시 ----------

struct MeshIn {
    @location(0) pos: vec4<f32>,
    @location(1) nrm: vec4<f32>,
};

struct MeshOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) wp: vec3<f32>,
    @location(1) n: vec3<f32>,
    @location(2) mat: f32,
};

@vertex
fn mesh_vs(in: MeshIn) -> MeshOut {
    var out: MeshOut;
    let wp = cam.model_mesh * vec4<f32>(in.pos.xyz, 1.0);
    out.wp = wp.xyz;
    out.n = (cam.model_mesh * vec4<f32>(in.nrm.xyz, 0.0)).xyz;
    out.mat = in.pos.w;
    out.pos = cam.proj * cam.view * wp;
    return out;
}

@fragment
fn mesh_fs(in: MeshOut, @builtin(front_facing) ff: bool) -> @location(0) vec4<f32> {
    var n = normalize(in.n);
    if (!ff) { n = -n; }
    let v = normalize(cam.cam_pos.xyz - in.wp);
    let ndv = clamp(dot(n, v), 0.0, 1.0);
    let r = reflect(-v, n);
    if (in.mat > 0.5) {
        // 뚜껑: 광택 있는 파란 플라스틱
        let base = vec3<f32>(0.03, 0.2, 0.72);
        let f = 0.04 + 0.96 * pow(1.0 - ndv, 5.0);
        let col = base * env_diffuse(n) * (1.0 - f) + env(r) * f * 0.9;
        return vec4<f32>(col, 1.0);
    }
    // PET: 거의 투명, 반사는 프레넬로
    let f = 0.04 + 0.96 * pow(1.0 - ndv, 5.0);
    let refl = env(r) * f;
    let a = clamp(0.025 + f * 0.85, 0.0, 0.95);
    return vec4<f32>(refl + vec3<f32>(0.6, 0.8, 0.85) * 0.01, a);
}

// ---------- 3. 입자 (깊이 / 두께) ----------

struct POut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) vc: vec3<f32>,
    @location(2) foam: f32,
};

@vertex
fn particle_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> POut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    let p = particles[ii];
    let wp = cam.model_grid * vec4<f32>(p.pos, 1.0);
    let vc = (cam.view * wp).xyz;
    let c = corners[vi];
    var out: POut;
    out.pos = cam.proj * vec4<f32>(vc + vec3<f32>(c * cam.params.x, 0.0), 1.0);
    out.uv = c;
    out.vc = vc;
    out.foam = p.foam;
    return out;
}

struct DepthOut {
    @location(0) d: f32,
    @builtin(frag_depth) z: f32,
};

@fragment
fn particle_depth_fs(in: POut) -> DepthOut {
    let r2 = dot(in.uv, in.uv);
    if (r2 > 1.0) { discard; }
    let nz = sqrt(1.0 - r2);
    let p = in.vc + vec3<f32>(in.uv, nz) * cam.params.x;
    let clip = cam.proj * vec4<f32>(p, 1.0);
    var out: DepthOut;
    out.d = -p.z;
    out.z = clip.z / clip.w;
    return out;
}

@fragment
fn particle_thick_fs(in: POut) -> @location(0) vec4<f32> {
    let r2 = dot(in.uv, in.uv);
    if (r2 > 1.0) { discard; }
    let nz = sqrt(1.0 - r2);
    // 겹치는 구의 부피 비율만큼 줄여서 실제 물 두께에 가깝게
    let t = 2.0 * nz * cam.params.x * 0.14;
    return vec4<f32>(t, in.foam * nz * 0.35, 0.0, 0.0);
}

// ---------- 4. 깊이 부드럽게 (양방향 필터) ----------

fn smooth_depth(pix: vec2<i32>, dir: vec2<i32>) -> f32 {
    let d0 = textureLoad(t0, pix, 0).x;
    if (d0 > FAR) { return d0; }
    let dims = vec2<i32>(textureDimensions(t0));
    let rw = cam.params.x;
    let px = rw * 4.0 * cam.proj[1][1] * cam.screen.y * 0.5 / d0;
    let radius = clamp(i32(px), 1, 24);
    let sig_s = max(f32(radius) * 0.5, 0.5);
    let sig_z = rw * 2.0;
    var sum = 0.0;
    var wsum = 0.0;
    for (var i = -radius; i <= radius; i++) {
        let q = clamp(pix + dir * i, vec2<i32>(0), dims - 1);
        let d = textureLoad(t0, q, 0).x;
        if (d > FAR) { continue; }
        let fi = f32(i);
        let dz = (d - d0) / sig_z;
        let wgt = exp(-fi * fi / (2.0 * sig_s * sig_s)) * exp(-dz * dz);
        sum += d * wgt;
        wsum += wgt;
    }
    return sum / max(wsum, 1e-6);
}

@fragment
fn smooth_h(in: FsOut) -> @location(0) f32 {
    return smooth_depth(vec2<i32>(in.pos.xy), vec2<i32>(1, 0));
}

@fragment
fn smooth_v(in: FsOut) -> @location(0) f32 {
    return smooth_depth(vec2<i32>(in.pos.xy), vec2<i32>(0, 1));
}

// ---------- 5. 물 합성 ----------

struct CompOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) z: f32,
};

fn load_pos(pix: vec2<i32>) -> vec4<f32> {
    let dims = vec2<i32>(textureDimensions(t0));
    let q = clamp(pix, vec2<i32>(0), dims - 1);
    let d = textureLoad(t0, q, 0).x;
    let uv = (vec2<f32>(q) + 0.5) * cam.screen.zw;
    return vec4<f32>(view_pos(uv, d), d);
}

// 물 밖으로 나온 광선이 보는 것: 화면 안이면 이미 그린 장면(바닥, 병 뒷면)에서, 아니면 직접 계산
fn background(o: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    var clip: vec4<f32>;
    let floor_y = cam.params.w;
    if (d.y < -1e-3 && o.y > floor_y) {
        let t = (floor_y - o.y) / d.y;
        clip = cam.proj * cam.view * vec4<f32>(o + d * t, 1.0);
    } else {
        clip = cam.proj * cam.view * vec4<f32>(d, 0.0);
    }
    if (clip.w > 1e-4) {
        let ndc = clip.xy / clip.w;
        if (all(abs(ndc) < vec2<f32>(0.999))) {
            let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            return textureLoad(t2, vec2<i32>(uv * cam.screen.xy), 0).rgb;
        }
    }
    return scene_color(o, d);
}

fn vol_c(g: vec3<f32>) -> f32 {
    return textureSampleLevel(vol, vsamp, g / cam.grid.xyz, 0.0).x;
}

// 물 양이 줄어드는 방향(바깥 법선 × 기울기 크기)
fn vol_grad(g: vec3<f32>) -> vec3<f32> {
    let e = 0.9;
    return vec3<f32>(
        vol_c(g - vec3<f32>(e, 0.0, 0.0)) - vol_c(g + vec3<f32>(e, 0.0, 0.0)),
        vol_c(g - vec3<f32>(0.0, e, 0.0)) - vol_c(g + vec3<f32>(0.0, e, 0.0)),
        vol_c(g - vec3<f32>(0.0, 0.0, e)) - vol_c(g + vec3<f32>(0.0, 0.0, e)),
    );
}

// a(값 va)와 b 사이에서 ISO 경계를 이분법으로
fn refine(a0: vec3<f32>, b0: vec3<f32>, a_inside: bool) -> vec3<f32> {
    var a = a0;
    var b = b0;
    for (var k = 0; k < 4; k++) {
        let m = (a + b) * 0.5;
        if ((vol_c(m) > ISO) == a_inside) { a = m; } else { b = m; }
    }
    return (a + b) * 0.5;
}

struct Trace {
    col: vec3<f32>,
    path: f32,   // 물속 경로 길이(m)
};

// 물 표면에서 굴절해 들어간 광선을 물 양 볼륨 속으로 따라간다.
// 물→공기 경계에서 다시 굴절하고(전반사면 반사), 공기→물이면 다시 들어간다.
// 병 벽(얇은 PET)을 지날 때는 물→공기 굴절과 같게 본다.
fn trace_water(wp: vec3<f32>, view_in: vec3<f32>, rd0: vec3<f32>) -> Trace {
    let center = cam.grid.xyz * 0.5;
    var g = (cam.inv_model_grid * vec4<f32>(wp, 1.0)).xyz;
    var d = normalize((cam.inv_model_grid * vec4<f32>(rd0, 0.0)).xyz);
    let d_view = normalize((cam.inv_model_grid * vec4<f32>(view_in, 0.0)).xyz);
    let steps = i32(cam.quality.x);
    var inside = true;
    var seen = false;
    var travelled = 0.0;
    var path = 0.0;
    var bounces = 0;
    var c_prev = 1.0;
    for (var i = 0; i < steps; i++) {
        var h = 0.6;
        if (!inside && c_prev < 0.08) { h = 1.4; }
        let gn = g + d * h;
        let c = vol_c(gn);
        let lp = gn - center;
        let sd = bottle_sdf(lp);
        // 벽 옆 두어 칸은 입자가 벽 안쪽에만 있어 물 양이 낮게 잡힌다 → 물/공기 경계로 보지 않는다
        let near_wall = sd > -2.2;
        if (inside) {
            path += h;
            travelled += h;
            if (c > ISO || near_wall) {
                seen = seen || c > ISO;
            } else if (seen) {
                // 물 → 공기(병 안)
                let ep = refine(g, gn, true);
                let gr = vol_grad(ep);
                let gl = length(gr);
                if (gl > 0.08) {
                    let n_out = gr / gl;
                    let nd = refract(d, -n_out, IOR);
                    if (dot(nd, nd) < 1e-4) {
                        // 전반사
                        d = reflect(d, -n_out);
                        g = ep - n_out * 0.25;
                        bounces++;
                        if (bounces > 3) { break; }
                        continue;
                    }
                    d = normalize(nd);
                    g = ep + n_out * 0.1;
                } else {
                    g = ep;
                }
                inside = false;
                c_prev = 0.0;
                continue;
            } else if (travelled > 2.5) {
                // 얇은 물막: 평행판처럼 통과(들어올 때의 굴절이 나갈 때 상쇄)
                d = d_view;
                inside = false;
            }
        } else if (c > ISO && !near_wall) {
            // 공기 → 물(다시 들어감)
            let ep = refine(g, gn, false);
            let gr = vol_grad(ep);
            let gl = length(gr);
            if (gl > 0.08) {
                let nd = refract(d, gr / gl, 1.0 / IOR);
                if (dot(nd, nd) > 1e-4) { d = normalize(nd); }
            }
            g = ep;
            inside = true;
            seen = true;
            travelled = 0.0;
            c_prev = 1.0;
            continue;
        }
        // 병 벽: 닿은 점을 이분법으로 정확히 찾아야 둥근 바닥 모서리에서 법선이 튀지 않는다
        if (sd > -0.7) {
            var wa = g;
            var wb = gn;
            for (var k = 0; k < 5; k++) {
                let wm = (wa + wb) * 0.5;
                if (bottle_sdf(wm - center) > -0.7) { wb = wm; } else { wa = wm; }
            }
            let hit = (wa + wb) * 0.5;
            let bn = bottle_normal(hit - center);
            if (dot(d, bn) > 0.0) {
                if (inside) {
                    path -= length(gn - hit);
                    let nd = refract(d, -bn, IOR);
                    if (dot(nd, nd) < 1e-4) {
                        d = reflect(d, -bn);
                        g = hit - bn * 0.3;
                        bounces++;
                        if (bounces > 3) { break; }
                        continue;
                    }
                    d = normalize(nd);
                }
                g = hit;
                break;
            }
        }
        g = gn;
        c_prev = c;
    }
    let wo = (cam.model_grid * vec4<f32>(g, 1.0)).xyz;
    let wd = normalize((cam.model_grid * vec4<f32>(d, 0.0)).xyz);
    var out: Trace;
    out.path = path * cam.params.z;
    out.col = background(wo, wd) * exp(-absorb_coef() * out.path);
    return out;
}

@fragment
fn composite_fs(in: FsOut) -> CompOut {
    var out: CompOut;
    let pix = vec2<i32>(in.pos.xy);
    let dims = vec2<i32>(textureDimensions(t2));
    let scene = textureLoad(t2, pix, 0).rgb;
    let c = load_pos(pix);
    if (c.w > FAR) {
        out.color = vec4<f32>(scene, 1.0);
        out.z = 1.0;
        return out;
    }
    let p = c.xyz;
    let xp = load_pos(pix + vec2<i32>(1, 0));
    let xn = load_pos(pix - vec2<i32>(1, 0));
    let yp = load_pos(pix + vec2<i32>(0, 1));
    let yn = load_pos(pix - vec2<i32>(0, 1));
    var ddx = xp.xyz - p;
    if (xp.w > FAR || (xn.w <= FAR && abs(p.z - xn.z) < abs(xp.z - p.z))) { ddx = p - xn.xyz; }
    var ddy = yp.xyz - p;
    if (yp.w > FAR || (yn.w <= FAR && abs(p.z - yn.z) < abs(yp.z - p.z))) { ddy = p - yn.xyz; }
    var nv = normalize(cross(ddx, ddy));
    if (nv.z < 0.0) { nv = -nv; }

    let th = textureLoad(t1, pix, 0).xy;
    let thick = th.x;

    let wp = (cam.inv_view * vec4<f32>(p, 1.0)).xyz;
    let n = normalize((cam.inv_view * vec4<f32>(nv, 0.0)).xyz);
    let v = normalize(cam.cam_pos.xyz - wp);
    let ndv = clamp(dot(n, v), 0.0, 1.0);
    let f = 0.02 + 0.98 * pow(1.0 - ndv, 5.0);
    let refl = env(reflect(-v, n));

    var col: vec3<f32>;
    if (cam.quality.x > 0.5) {
        // 진짜 굴절: 물 볼륨 속을 레이마칭.
        // 물이 병 벽에 닿아 있는 곳은 실제로 빛이 꺾이는 면이 매끈한 병 벽이므로
        // 입자 덩어리의 울퉁불퉁한 경계 대신 병의 법선을 쓴다.
        let gp = (cam.inv_model_grid * vec4<f32>(wp, 1.0)).xyz - cam.grid.xyz * 0.5;
        let wall_k = smoothstep(-3.5, -1.5, bottle_sdf(gp));
        var ne = n;
        if (wall_k > 0.0) {
            var bn = normalize((cam.model_grid * vec4<f32>(bottle_normal(gp), 0.0)).xyz);
            if (dot(bn, v) < 0.0) { bn = -bn; }
            ne = normalize(mix(n, bn, wall_k));
        }
        let rd = refract(-v, ne, 1.0 / IOR);
        let tr = trace_water(wp, -v, rd);
        let trans = exp(-absorb_coef() * tr.path);
        let scatter = vec3<f32>(0.006, 0.03, 0.045) * (1.0 - trans.g) * env_diffuse(n);
        // 벽에 닿은 곳의 반사는 병 메시가 이미 그린다(PET-물 경계는 반사가 약하다)
        let fw = f * (1.0 - 0.8 * wall_k);
        col = mix(tr.col + scatter, refl, fw);
    } else {
        // 빠른 근사: 법선과 두께만큼 배경을 비틀어 가져온다
        let off = nv.xy * vec2<f32>(1.0, -1.0) * cam.fluid.z * (0.012 + min(thick, 0.08)) * cam.screen.y;
        let rq = clamp(pix + vec2<i32>(off), vec2<i32>(0), dims - 1);
        let behind = textureLoad(t2, rq, 0).rgb;
        let absorb = vec3<f32>(28.0, 8.0, 4.5) * cam.fluid.x;
        let trans = exp(-absorb * thick);
        let scatter = vec3<f32>(0.01, 0.05, 0.07) * (1.0 - trans.g) * env_diffuse(n);
        col = mix(behind * trans + scatter, refl, f);
    }

    // 거품(입자에 붙은 거품 값)
    let foam = 1.0 - exp(-th.y * cam.fluid.y * 0.12);
    col = mix(col, vec3<f32>(0.85, 0.9, 0.95) * (env_diffuse(n) * 0.7 + 0.08), foam * 0.4);

    out.color = vec4<f32>(col, 1.0);
    let clip = cam.proj * vec4<f32>(p, 1.0);
    out.z = clip.z / clip.w;
    return out;
}

// ---------- 6. 기포 / 거품 / 물보라 ----------

struct BOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) depth: f32,
    @location(2) kind: f32,
    @location(3) alpha: f32,
};

@vertex
fn bubble_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> BOut {
    var out: BOut;
    let b = bubbles[ii];
    if (b.life <= 0.0 || cam.quality.y < 0.5) {
        out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    let vc = (cam.view * cam.model_grid * vec4<f32>(b.pos, 1.0)).xyz;
    let r_true = b.rad * cam.params.z;
    // 화면에서 1픽셀보다 작으면 크기를 키우는 대신 흐리게
    let min_r = 0.9 * (-vc.z) / (cam.proj[1][1] * 0.5 * cam.screen.y);
    let r = max(r_true, min_r);
    var a = clamp(b.life / 40.0, 0.0, 1.0) * clamp(b.age / 2.0, 0.0, 1.0);
    a *= clamp(r_true / min_r, 0.25, 1.0);
    let c = corners[vi];
    out.pos = cam.proj * vec4<f32>(vc + vec3<f32>(c * r, 0.0), 1.0);
    out.uv = c;
    out.depth = -vc.z;
    out.kind = b.kind;
    out.alpha = a;
    return out;
}

@fragment
fn bubble_fs(in: BOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.uv, in.uv);
    if (r2 > 1.0) { discard; }
    let nz = sqrt(1.0 - r2);
    let n = normalize((cam.inv_view * vec4<f32>(in.uv, nz, 0.0)).xyz);
    let v = normalize((cam.inv_view * vec4<f32>(0.0, 0.0, 1.0, 0.0)).xyz);
    let r = reflect(-v, n);
    var col: vec3<f32>;
    var a: f32;
    if (in.kind < 0.5) {
        // 물속 기포: 가장자리는 전반사로 은빛, 가운데는 거의 투명
        let rim = pow(r2, 2.5);
        col = env(r) * (0.05 + 0.5 * rim) + env_diffuse(n) * 0.03 * rim;
        a = 0.04 + 0.5 * rim;
    } else if (in.kind < 1.5) {
        // 거품: 하얗고 부드러운 원
        col = vec3<f32>(0.86, 0.9, 0.95) * (env_diffuse(n) * 0.45 + 0.05);
        a = 0.32 * (1.0 - r2 * 0.6);
        col *= a;
    } else {
        // 물방울: 작은 렌즈 — 프레넬 반사와 반짝임
        let fr = 0.04 + 0.96 * pow(1.0 - nz, 5.0);
        col = env(r) * fr + env(-n) * 0.08;
        a = 0.15 + 0.6 * fr;
    }
    // 수면 뒤(물속)에 있으면 물 두께만큼 흡수
    let surf = textureLoad(t0, vec2<i32>(in.pos.xy), 0).x;
    if (surf < FAR && in.depth > surf) {
        col *= exp(-absorb_coef() * (in.depth - surf));
    }
    return vec4<f32>(col * in.alpha, a * in.alpha);
}

// ---------- 7. 톤매핑 ----------

fn aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn tonemap_fs(in: FsOut) -> @location(0) vec4<f32> {
    let hdr = textureLoad(t0, vec2<i32>(in.pos.xy), 0).rgb;
    var c = aces(hdr * cam.fluid.w);
    // 가장자리 비네팅
    let q = in.uv - 0.5;
    c *= 1.0 - 0.35 * dot(q, q);
    if (cam.misc.x < 0.5) { c = pow(c, vec3<f32>(1.0 / 2.2)); }
    return vec4<f32>(c, 1.0);
}
