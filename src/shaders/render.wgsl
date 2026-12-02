// 렌더링: 배경(스튜디오) → 병 뒷면 → 물(스크린 스페이스 유체) → 병 앞면/뚜껑 → 톤매핑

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
};

struct Particle {
    pos: vec3<f32>,
    foam: f32,
    vel: vec3<f32>,
    density: f32,
    C: mat3x3<f32>,
};

@group(0) @binding(0) var<uniform> cam: Cam;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(1) @binding(0) var t0: texture_2d<f32>;
@group(1) @binding(1) var t1: texture_2d<f32>;
@group(1) @binding(2) var t2: texture_2d<f32>;
@group(1) @binding(3) var t3: texture_2d<f32>;

const FAR: f32 = 1000.0;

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
    let o = cam.cam_pos.xyz;
    let floor_y = cam.params.w;
    var col = env(dir);
    if (dir.y < 0.0) {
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
        let fog = 1.0 - exp(-t * 0.6);
        col = mix(base, env(vec3<f32>(dir.x, 0.0, dir.z)), fog);
    }
    return vec4<f32>(col, 1.0);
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

    // 굴절: 법선과 두께만큼 배경을 비틀어 가져온다
    // 얇은 물막/물방울도 렌즈처럼 배경을 비틀도록 최소값을 둔다
    let off = nv.xy * vec2<f32>(1.0, -1.0) * cam.fluid.z * (0.012 + min(thick, 0.08)) * cam.screen.y;
    let rq = clamp(pix + vec2<i32>(off), vec2<i32>(0), dims - 1);
    let behind = textureLoad(t2, rq, 0).rgb;

    // 두께에 따른 흡수(물은 붉은빛을 먼저 먹는다)
    let absorb = vec3<f32>(28.0, 8.0, 4.5) * cam.fluid.x;
    let trans = exp(-absorb * thick);
    let scatter = vec3<f32>(0.01, 0.05, 0.07) * (1.0 - trans.g) * env_diffuse(n);
    var col = mix(behind * trans + scatter, refl, f);

    // 거품
    let foam = 1.0 - exp(-th.y * cam.fluid.y * 0.12);
    col = mix(col, vec3<f32>(0.85, 0.9, 0.95) * (env_diffuse(n) * 0.7 + 0.08), foam * 0.75);

    out.color = vec4<f32>(col, 1.0);
    let clip = cam.proj * vec4<f32>(p, 1.0);
    out.z = clip.z / clip.w;
    return out;
}

// ---------- 6. 톤매핑 ----------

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
