// 입자를 격자 블록(2×2×2칸) 순서로 정렬하는 카운팅 정렬.
// 흔들고 나면 입자들이 메모리에서 뒤섞여 P2G의 원자 연산이 느려지므로 몇 프레임마다 다시 정렬한다.
// clear → count → scan(워크그룹 1개) → scatter, 그 뒤 dst를 원래 버퍼로 복사.

struct Params {
    dims: vec4<i32>,
    gravity: vec4<f32>,
    accel: vec4<f32>,
    omega: vec4<f32>,
    alpha: vec4<f32>,
    center: vec4<f32>,
    shape0: vec4<f32>,
    shape1: vec4<f32>,
    wall: vec4<f32>,
};

struct Particle {
    pos: vec3<f32>,
    foam: f32,
    vel: vec3<f32>,
    density: f32,
    C: array<vec4<f32>, 3>, // w 성분(표면 법선)까지 그대로 옮기도록 vec4로 둔다
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<Particle>;
@group(0) @binding(2) var<storage, read_write> dst: array<Particle>;
@group(0) @binding(3) var<storage, read_write> bins: array<atomic<u32>>;

fn bin_dims() -> vec3<i32> {
    return (P.dims.xyz + 1) / 2;
}

fn num_bins() -> u32 {
    let b = bin_dims();
    return u32(b.x * b.y * b.z);
}

fn bin_of(p: vec3<f32>) -> u32 {
    let b = bin_dims();
    let c = clamp(vec3<i32>(p) / 2, vec3<i32>(0), b - 1);
    return u32(c.x + c.y * b.x + c.z * b.x * b.y);
}

@compute @workgroup_size(64)
fn sort_clear(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= num_bins()) { return; }
    atomicStore(&bins[id.x], 0u);
}

@compute @workgroup_size(64)
fn sort_count(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= u32(P.dims.w)) { return; }
    atomicAdd(&bins[bin_of(src[id.x].pos)], 1u);
}

var<workgroup> partial: array<u32, 256>;

// 워크그룹 하나가 모든 칸의 배타적 누적합을 계산한다.
@compute @workgroup_size(256)
fn sort_scan(@builtin(local_invocation_index) li: u32) {
    let n = num_bins();
    let chunk = (n + 255u) / 256u;
    let start = li * chunk;
    let end = min(start + chunk, n);
    var sum = 0u;
    for (var i = start; i < end; i++) {
        sum += atomicLoad(&bins[i]);
    }
    partial[li] = sum;
    workgroupBarrier();
    // Hillis–Steele 포함 누적합
    for (var off = 1u; off < 256u; off = off * 2u) {
        var v = 0u;
        if (li >= off) { v = partial[li - off]; }
        workgroupBarrier();
        partial[li] += v;
        workgroupBarrier();
    }
    var run = partial[li] - sum;
    for (var i = start; i < end; i++) {
        let c = atomicLoad(&bins[i]);
        atomicStore(&bins[i], run);
        run += c;
    }
}

@compute @workgroup_size(64)
fn sort_scatter(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= u32(P.dims.w)) { return; }
    let p = src[id.x];
    let slot = atomicAdd(&bins[bin_of(p.pos)], 1u);
    dst[slot] = p;
}
