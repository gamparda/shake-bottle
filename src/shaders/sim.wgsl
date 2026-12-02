// MLS-MPM 유체 시뮬레이션 (병 기준 좌표계, 격자 간격 = 1)
// 한 서브스텝: clear_grid → p2g → update_grid → g2p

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
};

struct Particle {
    pos: vec3<f32>,
    foam: f32,
    vel: vec3<f32>,
    density: f32,
    C: mat3x3<f32>,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> grid: array<atomic<i32>>;

// 부동소수 원자 덧셈이 없으므로 고정소수점으로 누적한다.
const FP: f32 = 1e6;
const PI: f32 = 3.14159265;

fn enc(x: f32) -> i32 { return i32(round(x * FP)); }
fn dec(x: i32) -> f32 { return f32(x) / FP; }

fn gidx(c: vec3<i32>) -> i32 {
    return (c.x + c.y * P.dims.x + c.z * P.dims.x * P.dims.y) * 4;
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

// 입자 → 격자: 질량, 운동량(APIC), 압력+점성 응력을 한 번에 뿌린다.
// 밀도는 직전 g2p에서 격자 질량으로 구해 둔 값을 쓴다(한 스텝 늦은 밀도).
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
    let strain = p.C + transpose(p.C);
    let stress = mat3x3<f32>(
        vec3<f32>(-pressure, 0.0, 0.0),
        vec3<f32>(0.0, -pressure, 0.0),
        vec3<f32>(0.0, 0.0, -pressure),
    ) + strain * P.alpha.w;
    // 질량 1인 입자의 아핀 운동량 행렬 + 응력 항
    let affine = p.C + stress * (-volume * 4.0 * P.gravity.w);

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

// 격자 속도 갱신: 중력 + 병의 움직임에서 오는 관성력 + 벽 경계
@compute @workgroup_size(64)
fn update_grid(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = u32(P.dims.x * P.dims.y * P.dims.z);
    if (id.x >= n) { return; }
    let b = id.x * 4u;
    let m = dec(atomicLoad(&grid[b + 3u]));
    if (m <= 1e-6) {
        atomicStore(&grid[b], 0);
        atomicStore(&grid[b + 1u], 0);
        atomicStore(&grid[b + 2u], 0);
        return;
    }
    var v = vec3<f32>(
        dec(atomicLoad(&grid[b])),
        dec(atomicLoad(&grid[b + 1u])),
        dec(atomicLoad(&grid[b + 2u])),
    ) / m;

    let i = i32(id.x);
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
            }
        }
    }
    if (c.x < 2 && v.x < 0.0) { v.x = 0.0; }
    if (c.y < 2 && v.y < 0.0) { v.y = 0.0; }
    if (c.z < 2 && v.z < 0.0) { v.z = 0.0; }
    if (c.x > P.dims.x - 3 && v.x > 0.0) { v.x = 0.0; }
    if (c.y > P.dims.y - 3 && v.y > 0.0) { v.y = 0.0; }
    if (c.z > P.dims.z - 3 && v.z > 0.0) { v.z = 0.0; }

    let sp = length(v);
    let vmax = 0.9 / dt;
    if (sp > vmax) { v *= vmax / sp; }

    atomicStore(&grid[b], bitcast<i32>(v.x));
    atomicStore(&grid[b + 1u], bitcast<i32>(v.y));
    atomicStore(&grid[b + 2u], bitcast<i32>(v.z));
}

// 격자 → 입자: 속도와 아핀 행렬 C를 모으고 이동
@compute @workgroup_size(64)
fn g2p(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= u32(P.dims.w)) { return; }
    var p = particles[id.x];
    let cell = floor(p.pos);
    var w = weights(p.pos - cell - 0.5);
    let ci = vec3<i32>(cell);

    var v = vec3<f32>(0.0);
    var density = 0.0;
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
                v += wv;
                density += weight * dec(atomicLoad(&grid[b + 3]));
                B += mat3x3<f32>(wv * dist.x, wv * dist.y, wv * dist.z);
            }
        }
    }
    let dt = P.gravity.w;
    p.C = B * 4.0;
    // 밀도는 속도 발산으로 적분(부피비 J와 같음)하고, 격자에서 잰 밀도 쪽으로 아주 조금 당겨 표류를 막는다
    let tr = p.C[0].x + p.C[1].y + p.C[2].z;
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
    // 속도 단위: 격자칸/시뮬레이션 시간 (약 5 = 1 m/s)
    let speed = length(p.vel);
    let shear = length(p.C[0]) + length(p.C[1]) + length(p.C[2]);
    let spray = 1.0 - smoothstep(0.35, 0.6, p.density / P.omega.w);
    let gen = smoothstep(2.5, 6.0, shear) * smoothstep(4.0, 9.0, speed)
        + spray * smoothstep(5.0, 10.0, speed);
    let decay = exp(-dt / 35.0); // 약 0.3초에 걸쳐 사라짐
    p.foam = clamp(max(p.foam * decay, gen), 0.0, 1.0) * P.center.w;

    particles[id.x] = p;
}
