// MLS-MPM 유체 시뮬레이션 (병 기준 좌표계, 격자 간격 = 1)
// 한 서브스텝: clear_grid → p2g → update_grid → g2p
// 프레임마다 한 번: stats_energy, bubble_spawn, bubble_update(여러 번), volume

struct Params {
    dims: vec4<i32>,      // gx, gy, gz, 입자 수
    gravity: vec4<f32>,   // 병 좌표계 중력 xyz, dt
    accel: vec4<f32>,     // 병의 선가속도 xyz, 압력 강성
    omega: vec4<f32>,     // 각속도 xyz, 정지 밀도
    alpha: vec4<f32>,     // 각가속도 xyz, 점성
    center: vec4<f32>,    // 병 중심(격자 좌표) xyz, 거품 on/off
    shape0: vec4<f32>,    // y_bot, y_top, 몸통 반지름, 목 반지름
    shape1: vec4<f32>,    // 어깨 시작, 어깨 끝, 바닥 모서리 반지름, -
    wall: vec4<f32>,      // 벽 부착력, 운동 마찰 감속, 응집력(허용 음압), 정지 마찰 감속
    extra: vec4<f32>,     // 표면장력 계수, 프레임 시드, 기포 생성률, 기포 갱신 dt
    proj: vec4<f32>,      // 압력 투영: 반복 수(0이면 끔), 물 칸 질량 기준, 밀도 보정 κ, SOR ω
};

struct Particle {
    pos: vec3<f32>,
    foam: f32,
    vel: vec3<f32>,
    density: f32,
    // xyz: 아핀 행렬 C의 열, w: 색 함수 기울기(물 안쪽을 향하는 표면 법선, 길이 = 표면다움)
    C: array<vec4<f32>, 3>,
};

// 2차 입자(기포/거품/물보라)
struct Bubble {
    pos: vec3<f32>,
    life: f32,
    vel: vec3<f32>,
    rad: f32,     // 반지름(격자칸)
    kind: f32,    // 0 물속 기포, 1 수면 거품, 2 물보라
    age: f32,
    seed: f32,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> grid: array<atomic<i32>>;
// 0 운동에너지(×16), 1..3 벽이 물에 준 충격량(×32), 4 벽 충돌 세기(×32),
// 5..7 생긴 기포/거품/물보라 수, 16 기포 링 버퍼 머리(누적)
@group(0) @binding(3) var<storage, read_write> stats: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read_write> bubbles: array<Bubble>;
@group(0) @binding(5) var vol: texture_storage_3d<rgba16float, write>;
@group(0) @binding(6) var<storage, read_write> pres: array<f32>;
@group(0) @binding(7) var<storage, read_write> rhs: array<f32>;
@group(0) @binding(8) var<storage, read_write> flags: array<u32>;

// 부동소수 원자 덧셈이 없으므로 고정소수점으로 누적한다.
const FP: f32 = 1e6;
const PI: f32 = 3.14159265;
const BCAP: u32 = 32768u;

fn enc(x: f32) -> i32 { return i32(round(x * FP)); }
fn dec(x: i32) -> f32 { return f32(x) / FP; }

fn gidx(c: vec3<i32>) -> i32 {
    return (c.x + c.y * P.dims.x + c.z * P.dims.x * P.dims.y) * 4;
}

fn cmat(p: Particle) -> mat3x3<f32> {
    return mat3x3<f32>(p.C[0].xyz, p.C[1].xyz, p.C[2].xyz);
}

fn profile_r(y: f32) -> f32 {
    let sh0 = P.shape1.x; let sh1 = P.shape1.y;
    if (y < sh0) { return P.shape0.z; }
    if (y < sh1) {
        let t = (y - sh0) / (sh1 - sh0);
        let s = 0.5 - 0.5 * cos(PI * t);
        return mix(P.shape0.z, P.shape0.w, s);
    }
    return P.shape0.w;
}

fn profile_dr(y: f32) -> f32 {
    let sh0 = P.shape1.x; let sh1 = P.shape1.y;
    if (y < sh0 || y >= sh1) { return 0.0; }
    let h = sh1 - sh0;
    let t = (y - sh0) / h;
    return (P.shape0.w - P.shape0.z) * 0.5 * PI * sin(PI * t) / h;
}

// 병 내부의 부호 거리(안쪽 음수). bottle.rs의 Shape::sdf와 동일.
fn bottle_sdf(p: vec3<f32>) -> f32 {
    let rho = length(p.xz);
    let dr = profile_dr(p.y);
    let s = (rho - profile_r(p.y)) / sqrt(1.0 + dr * dr);
    let b = P.shape0.x - p.y;
    let t = p.y - P.shape0.y;
    let rc = P.shape1.z;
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

fn weights(d: vec3<f32>) -> array<vec3<f32>, 3> {
    let a = vec3<f32>(0.5) - d;
    let b = vec3<f32>(0.5) + d;
    return array<vec3<f32>, 3>(0.5 * a * a, vec3<f32>(0.75) - d * d, 0.5 * b * b);
}

fn hash(x: u32) -> u32 {
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return (h >> 22u) ^ h;
}

fn rnd(h: ptr<function, u32>) -> f32 {
    *h = hash(*h);
    return f32(*h & 0xffffffu) / 16777216.0;
}

@compute @workgroup_size(64)
fn clear_grid(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = u32(P.dims.x * P.dims.y * P.dims.z);
    if (id.x >= n) { return; }
    let b = id.x * 4u;
    atomicStore(&grid[b], 0);
    atomicStore(&grid[b + 1u], 0);
    atomicStore(&grid[b + 2u], 0);
    atomicStore(&grid[b + 3u], 0);
}

// 입자 → 격자: 질량, 운동량(APIC), 압력+점성+표면장력 응력을 한 번에 뿌린다.
@compute @workgroup_size(64)
fn p2g(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= u32(P.dims.w)) { return; }
    let p = particles[id.x];
    let cell = floor(p.pos);
    var w = weights(p.pos - cell - 0.5);
    let ci = vec3<i32>(cell);

    let rest = P.omega.w;
    let density = max(p.density, 1e-3);
    let volume = 1.0 / density;
    let r = density / rest;
    let r2 = r * r;
    let pressure = clamp(P.accel.w * (r2 * r2 * r - 1.0), -P.wall.z, 400.0);
    let C = cmat(p);
    let strain = C + transpose(C);
    var stress = mat3x3<f32>(
        vec3<f32>(-pressure, 0.0, 0.0),
        vec3<f32>(0.0, -pressure, 0.0),
        vec3<f32>(0.0, 0.0, -pressure),
    ) + strain * P.alpha.w;

    // 표면장력(CSF): 표면을 따라 당기는 응력 σ(|n|I − n⊗n/|n|), n = 색 함수 기울기.
    // 벽 바로 옆은 질량이 끊겨서 가짜 표면이 생기므로 끈다.
    let gn = vec3<f32>(p.C[0].w, p.C[1].w, p.C[2].w);
    let gl = length(gn);
    if (P.extra.x > 0.0 && gl > 0.1) {
        let k = smoothstep(0.1, 0.25, gl)
            * (1.0 - smoothstep(-3.5, -1.5, bottle_sdf(p.pos - P.center.xyz)));
        let nh = gn / gl;
        let s = P.extra.x * k * gl;
        stress += mat3x3<f32>(
            vec3<f32>(s, 0.0, 0.0), vec3<f32>(0.0, s, 0.0), vec3<f32>(0.0, 0.0, s),
        ) - mat3x3<f32>(nh * (s * nh.x), nh * (s * nh.y), nh * (s * nh.z));
    }

    // 질량 1인 입자의 아핀 운동량 행렬 + 응력 항
    let affine = C + stress * (-volume * 4.0 * P.gravity.w);

    for (var gx = 0; gx < 3; gx++) {
        for (var gy = 0; gy < 3; gy++) {
            for (var gz = 0; gz < 3; gz++) {
                let weight = w[gx].x * w[gy].y * w[gz].z;
                let node = ci + vec3<i32>(gx - 1, gy - 1, gz - 1);
                let dist = vec3<f32>(node) + 0.5 - p.pos;
                let m = weight * (p.vel + affine * dist);
                let b = gidx(node);
                atomicAdd(&grid[b], enc(m.x));
                atomicAdd(&grid[b + 1], enc(m.y));
                atomicAdd(&grid[b + 2], enc(m.z));
                atomicAdd(&grid[b + 3], enc(weight));
            }
        }
    }
}

// 격자 한 칸 갱신. 반환값: 벽이 이 칸의 물에 준 충격량 xyz(질량×속도 변화), 충돌 세기
fn grid_cell(idx: u32) -> vec4<f32> {
    let n = u32(P.dims.x * P.dims.y * P.dims.z);
    if (idx >= n) { return vec4<f32>(0.0); }
    let b = idx * 4u;
    let m = dec(atomicLoad(&grid[b + 3u]));
    if (m <= 1e-6) {
        atomicStore(&grid[b], 0);
        atomicStore(&grid[b + 1u], 0);
        atomicStore(&grid[b + 2u], 0);
        return vec4<f32>(0.0);
    }
    var v = vec3<f32>(
        dec(atomicLoad(&grid[b])),
        dec(atomicLoad(&grid[b + 1u])),
        dec(atomicLoad(&grid[b + 2u])),
    ) / m;

    let i = i32(idx);
    let gx = P.dims.x;
    let gxy = P.dims.x * P.dims.y;
    let c = vec3<i32>(i % gx, (i / gx) % P.dims.y, i / gxy);
    let r = vec3<f32>(c) + 0.5 - P.center.xyz;

    let dt = P.gravity.w;
    let om = P.omega.xyz;
    // 병 좌표계의 겉보기 힘: -A - α×r - ω×(ω×r) - 2ω×v
    let a = P.gravity.xyz - P.accel.xyz - cross(P.alpha.xyz, r)
        - cross(om, cross(om, r)) - 2.0 * cross(om, v);
    v += a * dt;
    let v_free = v;
    var impact = 0.0;

    let d = bottle_sdf(r);
    if (d > -3.0) {
        let nrm = bottle_normal(r);
        // 벽 근처일수록 1: 얇은 경계층에만 작용
        let near = smoothstep(-2.5, -1.0, d);
        // 부착력: 물을 벽 쪽으로 살짝 당겨, 흔든 뒤 벽에 물막과 물방울이 남게 한다
        v += nrm * (P.wall.x * near * dt);
        // 벽 마찰(쿨롱식): 미끄러지는 속도에서 일정량을 빼서, 느린 물막은 벽에 머물고
        // 빠른 흐름(회전, 출렁임)은 오래 유지되게 한다
        let vn0 = dot(v, nrm);
        let vt = v - vn0 * nrm;
        let st = length(vt);
        if (st > 1e-6) {
            // 느리면(약 10cm/s 이하) 정지 마찰처럼 강하게, 빠르면 운동 마찰만 약하게
            let mu = P.wall.y + P.wall.w * (1.0 - smoothstep(0.2, 0.6, st));
            let drop = min(st, mu * near * dt);
            v -= vt * (drop / st);
        }
        // 벽을 뚫고 나가는 속도 제거
        if (d > -2.0) {
            let vn = dot(v, nrm);
            if (vn > 0.0) {
                v -= vn * nrm;
                // 소리용: 중력·관성력을 버티는 꾸준한 몫(한 스텝 가속도의 2.5배)을 넘는 부분만 "부딪힘"
                impact = m * max(vn - 2.5 * length(a) * dt, 0.0);
            }
        }
    }
    if (c.x < 2 && v.x < 0.0) { v.x = 0.0; }
    if (c.y < 2 && v.y < 0.0) { v.y = 0.0; }
    if (c.z < 2 && v.z < 0.0) { v.z = 0.0; }
    if (c.x > P.dims.x - 3 && v.x > 0.0) { v.x = 0.0; }
    if (c.y > P.dims.y - 3 && v.y > 0.0) { v.y = 0.0; }
    if (c.z > P.dims.z - 3 && v.z > 0.0) { v.z = 0.0; }
    let impulse = m * (v - v_free);

    let sp = length(v);
    let vmax = 0.9 / dt;
    if (sp > vmax) { v *= vmax / sp; }

    atomicStore(&grid[b], bitcast<i32>(v.x));
    atomicStore(&grid[b + 1u], bitcast<i32>(v.y));
    atomicStore(&grid[b + 2u], bitcast<i32>(v.z));
    return vec4<f32>(impulse, impact);
}

var<workgroup> red: array<vec4<f32>, 64>;

// 워크그룹 안에서 더한 뒤 전역 통계에 한 번만 원자 덧셈
fn reduce64(li: u32, val: vec4<f32>) -> vec4<f32> {
    red[li] = val;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (li < s) { red[li] += red[li + s]; }
        workgroupBarrier();
    }
    return red[0];
}

// 격자 속도 갱신: 중력 + 병의 움직임에서 오는 관성력 + 벽 경계
@compute @workgroup_size(64)
fn update_grid(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    let r = grid_cell(id.x);
    let s = reduce64(li, r);
    if (li == 0u) {
        atomicAdd(&stats[1], i32(round(s.x * 32.0)));
        atomicAdd(&stats[2], i32(round(s.y * 32.0)));
        atomicAdd(&stats[3], i32(round(s.z * 32.0)));
        atomicAdd(&stats[4], i32(round(s.w * 32.0)));
    }
}

// 격자 → 입자: 속도와 아핀 행렬 C, 표면 법선을 모으고 이동
@compute @workgroup_size(64)
fn g2p(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= u32(P.dims.w)) { return; }
    var p = particles[id.x];
    let cell = floor(p.pos);
    var w = weights(p.pos - cell - 0.5);
    let ci = vec3<i32>(cell);

    var v = vec3<f32>(0.0);
    var density = 0.0;
    var gm = vec3<f32>(0.0);
    var B = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    for (var gx = 0; gx < 3; gx++) {
        for (var gy = 0; gy < 3; gy++) {
            for (var gz = 0; gz < 3; gz++) {
                let weight = w[gx].x * w[gy].y * w[gz].z;
                let node = ci + vec3<i32>(gx - 1, gy - 1, gz - 1);
                let dist = vec3<f32>(node) + 0.5 - p.pos;
                let b = gidx(node);
                let gv = vec3<f32>(
                    bitcast<f32>(atomicLoad(&grid[b])),
                    bitcast<f32>(atomicLoad(&grid[b + 1])),
                    bitcast<f32>(atomicLoad(&grid[b + 2])),
                );
                let wv = gv * weight;
                let mw = weight * dec(atomicLoad(&grid[b + 3]));
                v += wv;
                density += mw;
                gm += mw * dist;
                B += mat3x3<f32>(wv * dist.x, wv * dist.y, wv * dist.z);
            }
        }
    }
    let dt = P.gravity.w;
    let C = B * 4.0;
    // 색 함수(질량/정지 밀도)의 기울기: APIC과 같은 방식(D⁻¹ = 4)으로 추정
    let gn = gm * (4.0 / P.omega.w);
    p.C[0] = vec4<f32>(C[0], gn.x);
    p.C[1] = vec4<f32>(C[1], gn.y);
    p.C[2] = vec4<f32>(C[2], gn.z);
    // 밀도는 속도 발산으로 적분(부피비 J와 같음)하고, 격자에서 잰 밀도 쪽으로 아주 조금 당겨 표류를 막는다
    let tr = C[0].x + C[1].y + C[2].z;
    let rho_j = p.density / max(1.0 + dt * tr, 0.1);
    p.density = clamp(mix(rho_j, density, 0.004), 0.5, 4.0 * P.omega.w);
    p.vel = v;
    p.pos += v * dt;

    // 벽 밖으로 나간 입자는 안으로 밀어 넣는다
    let lp = p.pos - P.center.xyz;
    let d = bottle_sdf(lp);
    if (d > -0.6) {
        let nrm = bottle_normal(lp);
        p.pos -= (d + 0.6) * nrm;
        let vn = dot(p.vel, nrm);
        if (vn > 0.0) { p.vel -= vn * nrm; }
    }
    let lo = vec3<f32>(1.0);
    let hi = vec3<f32>(P.dims.xyz) - 2.001;
    p.pos = clamp(p.pos, lo, hi);

    // 거품: 속도 기울기(난류)와 속도가 크거나, 밀도가 낮은(튀는) 곳에서 생긴다
    // 속도 단위: 격자칸/시뮬레이션 시간 (약 3.6 = 1 m/s)
    let speed = length(p.vel);
    let shear = length(C[0]) + length(C[1]) + length(C[2]);
    let spray = 1.0 - smoothstep(0.35, 0.6, p.density / P.omega.w);
    let gen = smoothstep(2.5, 6.0, shear) * smoothstep(4.0, 9.0, speed)
        + spray * smoothstep(5.0, 10.0, speed);
    let decay = exp(-dt / 35.0); // 약 0.3초에 걸쳐 사라짐
    p.foam = clamp(max(p.foam * decay, gen), 0.0, 1.0) * P.center.w;

    particles[id.x] = p;
}

// ---------- 프레임당 한 번 ----------

// 운동에너지 합(소리용)
@compute @workgroup_size(64)
fn stats_energy(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    var e = 0.0;
    if (id.x < u32(P.dims.w)) {
        let v = particles[id.x].vel;
        e = 0.5 * dot(v, v);
    }
    let s = reduce64(li, vec4<f32>(e, 0.0, 0.0, 0.0));
    if (li == 0u) {
        atomicAdd(&stats[0], i32(round(s.x * 16.0)));
    }
}

// 격자 질량/속도를 B-스플라인 가중치로 읽는다(기포가 물 흐름을 따라가게)
fn sample_grid(pos: vec3<f32>) -> vec4<f32> {
    let cell = floor(pos);
    let w = weights(pos - cell - 0.5);
    let ci = clamp(vec3<i32>(cell), vec3<i32>(1), P.dims.xyz - 2);
    var v = vec3<f32>(0.0);
    var m = 0.0;
    for (var gx = 0; gx < 3; gx++) {
        for (var gy = 0; gy < 3; gy++) {
            for (var gz = 0; gz < 3; gz++) {
                let weight = w[gx].x * w[gy].y * w[gz].z;
                let b = gidx(ci + vec3<i32>(gx - 1, gy - 1, gz - 1));
                v += weight * vec3<f32>(
                    bitcast<f32>(atomicLoad(&grid[b])),
                    bitcast<f32>(atomicLoad(&grid[b + 1])),
                    bitcast<f32>(atomicLoad(&grid[b + 2])),
                );
                m += weight * dec(atomicLoad(&grid[b + 3]));
            }
        }
    }
    return vec4<f32>(v, m / P.omega.w);
}

// 거품 값이 큰(공기가 말려 들어가는) 물 입자에서 2차 입자를 만든다 (Ihmsen 2012 방식을 단순화)
@compute @workgroup_size(64)
fn bubble_spawn(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= u32(P.dims.w) || P.extra.z <= 0.0) { return; }
    let p = particles[id.x];
    if (p.foam < 0.15) { return; }
    var h = hash(id.x * 9781u + u32(P.extra.y) * 6271u);
    let prob = P.extra.z * (p.foam - 0.15) / 0.85;
    if (rnd(&h) > prob) { return; }

    let gn = vec3<f32>(p.C[0].w, p.C[1].w, p.C[2].w);
    let gl = length(gn);
    let speed = length(p.vel);
    let rel = p.density / P.omega.w;
    var b: Bubble;
    b.age = 0.0;
    b.seed = rnd(&h);
    b._pad = 0.0;
    let jitter = vec3<f32>(rnd(&h), rnd(&h), rnd(&h)) - 0.5;
    if (rel < 0.5 && speed > 4.0) {
        // 물보라: 떨어져 나간 물방울
        b.kind = 2.0;
        b.pos = p.pos;
        b.vel = p.vel * (0.9 + 0.2 * rnd(&h)) + jitter * 1.5;
        b.rad = 0.12 + 0.3 * rnd(&h);
        b.life = 260.0;
    } else if (gl > 0.3) {
        // 표면 근처: 일부는 거품, 일부는 수면 아래로 말려 들어간 기포
        if (rnd(&h) < 0.45) {
            b.kind = 1.0;
            b.pos = p.pos + jitter * 0.6;
            b.vel = p.vel;
            b.rad = 0.25 + 0.45 * rnd(&h);
            b.life = 120.0 + 180.0 * rnd(&h);
        } else {
            b.kind = 0.0;
            b.pos = p.pos + (gn / gl) * (0.8 + 1.5 * rnd(&h)) + jitter * 0.5;
            b.vel = p.vel;
            let u = rnd(&h);
            b.rad = 0.1 + 0.75 * u * u * u;
            b.life = 900.0;
        }
    } else {
        // 물속 난류: 기포
        b.kind = 0.0;
        b.pos = p.pos + jitter * 0.8;
        b.vel = p.vel;
        let u = rnd(&h);
        b.rad = 0.1 + 0.6 * u * u * u;
        b.life = 900.0;
    }
    let slot = u32(atomicAdd(&stats[16], 1)) % BCAP;
    bubbles[slot] = b;
    atomicAdd(&stats[5 + i32(b.kind)], 1);
}

// 2차 입자 이동: 물속이면 부력으로 떠오르며 흐름을 따라가고, 수면에서는 거품으로 떠다니다 사라지고,
// 공기 중이면 포물선으로 날아간다. 종류는 위치의 물 질량으로 매번 다시 정한다.
@compute @workgroup_size(64)
fn bubble_update(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= BCAP) { return; }
    var b = bubbles[id.x];
    if (b.life <= 0.0) { return; }
    let h = P.extra.w;
    let lp = b.pos - P.center.xyz;
    let s = sample_grid(b.pos);
    let vf = s.xyz;
    let c = s.w;
    let om = P.omega.xyz;
    let g = P.gravity.xyz - P.accel.xyz - cross(om, cross(om, lp));
    let gl = max(length(g), 1e-4);
    let up = -g / gl;
    let gs = gl / 0.3; // 1이면 평소 중력

    if (c > 0.6) {
        if (b.kind > 1.5) {
            // 물방울이 물로 떨어지면 합쳐진다
            b.life = 0.0;
        } else {
            // 물속 기포: 흐름 + 종단 상승 속도(반지름에 비례, 1~3mm 기포는 약 0.15~0.3 m/s)
            b.kind = 0.0;
            let vt = clamp(1.6 * b.rad, 0.25, 1.1) * sqrt(gs);
            let wob = vec3<f32>(sin(b.age * 0.9 + b.seed * 40.0), 0.0, cos(b.age * 0.7 + b.seed * 25.0));
            b.vel = mix(b.vel, vf + up * vt + wob * 0.15 * vt, 1.0 - exp(-h * 2.0));
            b.life -= h * 0.15;
        }
    } else if (c > 0.12) {
        // 수면: 거품으로 떠다닌다
        if (b.kind > 1.5) {
            b.life = 0.0;
        } else {
            b.kind = 1.0;
            let lift = up * (c - 0.35) * 1.2;
            b.vel = mix(b.vel, vf + lift, 1.0 - exp(-h * 1.5));
            b.life -= h;
        }
    } else {
        if (b.kind > 1.5) {
            // 물보라: 포물선 + 약한 공기 저항
            b.vel += g * h;
            b.vel *= exp(-h * 0.01);
            b.life -= h * 0.5;
        } else {
            // 물이 빠져나간 자리의 거품: 벽에 붙어 천천히 미끄러지며 터진다
            b.kind = 1.0;
            b.vel = mix(b.vel, g * 2.0, 1.0 - exp(-h * 0.5));
            b.life -= h * 2.5;
        }
    }
    b.pos += b.vel * h;
    b.age += h;

    // 병 벽
    let lp2 = b.pos - P.center.xyz;
    let d = bottle_sdf(lp2);
    let lim = -0.4 - b.rad;
    if (d > lim) {
        let nrm = bottle_normal(lp2);
        b.pos -= (d - lim) * nrm;
        let vn = dot(b.vel, nrm);
        if (vn > 0.0) { b.vel -= vn * nrm; }
        if (b.kind > 1.5) { b.vel *= 0.3; }
    }
    b.pos = clamp(b.pos, vec3<f32>(1.5), vec3<f32>(P.dims.xyz) - 2.5);
    bubbles[id.x] = b;
}

// 굴절 레이마칭용 3D 텍스처: 칸마다 물 양(질량/정지 밀도)
@compute @workgroup_size(4, 4, 4)
fn volume(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= vec3<u32>(P.dims.xyz))) { return; }
    let b = gidx(vec3<i32>(id));
    let m = dec(atomicLoad(&grid[b + 3]));
    textureStore(vol, id, vec4<f32>(m / P.omega.w, 0.0, 0.0, 1.0));
}

// ---------- 압력 투영(비압축, 실험) ----------
// 격자 노드에서 ∇²p = (∇·v + κ·max(ρ/ρ0−1, 0)/dt)/dt 를 적흑 SOR로 풀고 v −= dt∇p.
// 칸 종류: 0 공기(p=0), 1 물, 2 벽(노이만). 압력은 다음 서브스텝으로 이어서 쓴다(웜 스타트).

fn cell_of(i: u32) -> vec3<i32> {
    let ii = i32(i);
    return vec3<i32>(ii % P.dims.x, (ii / P.dims.x) % P.dims.y, ii / (P.dims.x * P.dims.y));
}

fn cidx(c: vec3<i32>) -> i32 {
    return c.x + c.y * P.dims.x + c.z * P.dims.x * P.dims.y;
}

fn solid_at(c: vec3<i32>) -> bool {
    if (any(c < vec3<i32>(1)) || any(c > P.dims.xyz - 2)) { return true; }
    return bottle_sdf(vec3<f32>(c) + 0.5 - P.center.xyz) > -0.5;
}

fn gvel(ci: i32) -> vec3<f32> {
    let b = ci * 4;
    return vec3<f32>(
        bitcast<f32>(atomicLoad(&grid[b])),
        bitcast<f32>(atomicLoad(&grid[b + 1])),
        bitcast<f32>(atomicLoad(&grid[b + 2])),
    );
}

fn gmass(ci: i32) -> f32 {
    return dec(atomicLoad(&grid[ci * 4 + 3]));
}

@compute @workgroup_size(64)
fn proj_rhs(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = u32(P.dims.x * P.dims.y * P.dims.z);
    if (id.x >= n) { return; }
    let c = cell_of(id.x);
    let ci = i32(id.x);
    let m = gmass(ci);
    var f = 0u;
    if (solid_at(c)) { f = 2u; } else if (m > P.proj.y) { f = 1u; }
    flags[id.x] = f;
    if (f != 1u) {
        pres[id.x] = 0.0;
        rhs[id.x] = 0.0;
        return;
    }
    let v0 = gvel(ci);
    var div = 0.0;
    for (var a = 0; a < 3; a++) {
        var e = vec3<i32>(0);
        e[a] = 1;
        var vp = v0[a];
        var vm = v0[a];
        let cp = c + e;
        let cm = c - e;
        if (solid_at(cp)) { vp = 0.0; } else if (gmass(cidx(cp)) > 1e-3) { vp = gvel(cidx(cp))[a]; }
        if (solid_at(cm)) { vm = 0.0; } else if (gmass(cidx(cm)) > 1e-3) { vm = gvel(cidx(cm))[a]; }
        div += (vp - vm) * 0.5;
    }
    let dt = P.gravity.w;
    let comp = max(m / P.omega.w - 1.0, 0.0);
    rhs[id.x] = (div + P.proj.z * comp / dt) / dt;
}

fn proj_relax(i: u32, color: i32) {
    let n = u32(P.dims.x * P.dims.y * P.dims.z);
    if (i >= n || flags[i] != 1u) { return; }
    let c = cell_of(i);
    // 중심차분 기울기의 발산 = 두 칸 떨어진 이웃의 라플라시안(넓은 스텐실). 같은 연산자를 써야 진짜 투영이 된다.
    // 두 칸 이웃끼리 색이 갈리도록 (x/2 + y/2 + z/2)의 홀짝으로 칠한다.
    if ((((c.x >> 1u) + (c.y >> 1u) + (c.z >> 1u)) & 1) != color) { return; }
    var sum = 0.0;
    var k = 0.0;
    for (var a = 0; a < 6; a++) {
        var e = vec3<i32>(0);
        e[a % 3] = select(-2, 2, a < 3);
        let cn = clamp(c + e, vec3<i32>(0), P.dims.xyz - 1);
        let j = cidx(cn);
        let f = flags[j];
        if (f == 2u || any(cn != c + e)) { continue; }
        k += 1.0;
        if (f == 1u) { sum += pres[j]; }
    }
    if (k < 0.5) { return; }
    let pn = (sum - 4.0 * rhs[i]) / k;
    pres[i] = mix(pres[i], pn, P.proj.w);
}

@compute @workgroup_size(64)
fn proj_red(@builtin(global_invocation_id) id: vec3<u32>) { proj_relax(id.x, 0); }

@compute @workgroup_size(64)
fn proj_black(@builtin(global_invocation_id) id: vec3<u32>) { proj_relax(id.x, 1); }

@compute @workgroup_size(64)
fn proj_apply(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = u32(P.dims.x * P.dims.y * P.dims.z);
    if (id.x >= n || flags[id.x] == 2u) { return; }
    let ci = i32(id.x);
    if (gmass(ci) <= 1e-6) { return; }
    let c = cell_of(id.x);
    let p0 = pres[id.x];
    var gp = vec3<f32>(0.0);
    for (var a = 0; a < 3; a++) {
        var e = vec3<i32>(0);
        e[a] = 1;
        let jp = cidx(c + e);
        let jm = cidx(c - e);
        let pp = select(pres[jp], p0, flags[jp] == 2u);
        let pm = select(pres[jm], p0, flags[jm] == 2u);
        gp[a] = (pp - pm) * 0.5;
    }
    let dt = P.gravity.w;
    var v = gvel(ci) - dt * gp;
    let r = vec3<f32>(c) + 0.5 - P.center.xyz;
    let d = bottle_sdf(r);
    if (d > -2.0) {
        let nrm = bottle_normal(r);
        let vn = dot(v, nrm);
        if (vn > 0.0) { v -= vn * nrm; }
    }
    let sp = length(v);
    let vmax = 0.9 / dt;
    if (sp > vmax) { v *= vmax / sp; }
    let b = ci * 4;
    atomicStore(&grid[b], bitcast<i32>(v.x));
    atomicStore(&grid[b + 1], bitcast<i32>(v.y));
    atomicStore(&grid[b + 2], bitcast<i32>(v.z));
}
