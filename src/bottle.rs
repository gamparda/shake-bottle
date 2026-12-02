//! 페트병 모양 정의: 시뮬레이션 경계(SDF)와 렌더링 메시가 같은 프로파일을 공유한다.
//! 모든 길이는 격자 칸(cell) 단위이고, 원점은 병의 중심이다(y축이 병의 축).

use glam::Vec3;

/// 격자 크기 (x, y, z)
pub const GX: u32 = 40;
pub const GY: u32 = 104;
pub const GZ: u32 = 40;

/// 병 모양(SHAPE)을 정의한 단위 길이(미터). 렌더링 메시는 이 단위로 만든다.
pub const DESIGN_UNIT: f32 = 0.0019;
/// 시뮬레이션 격자 한 칸(미터)
pub const DX: f32 = 0.0024;

/// 시뮬레이션 격자 단위로 바꾼 병 모양
pub fn sim_shape() -> Shape {
    SHAPE.scaled(DESIGN_UNIT / DX)
}

#[derive(Clone, Copy)]
pub struct Shape {
    pub y_bot: f32,
    pub y_top: f32,
    /// 몸통 반지름
    pub rb: f32,
    /// 목 반지름
    pub rn: f32,
    /// 어깨 시작/끝 높이
    pub sh0: f32,
    pub sh1: f32,
    /// 바닥 모서리 둥글기
    pub rc: f32,
}

pub const SHAPE: Shape = Shape {
    y_bot: -58.0,
    y_top: 58.0,
    rb: 18.0,
    rn: 7.2,
    sh0: 14.0,
    sh1: 40.0,
    rc: 5.0,
};

impl Shape {
    pub fn scaled(&self, k: f32) -> Shape {
        Shape {
            y_bot: self.y_bot * k,
            y_top: self.y_top * k,
            rb: self.rb * k,
            rn: self.rn * k,
            sh0: self.sh0 * k,
            sh1: self.sh1 * k,
            rc: self.rc * k,
        }
    }

    pub fn radius(&self, y: f32) -> f32 {
        if y < self.sh0 {
            self.rb
        } else if y < self.sh1 {
            let t = (y - self.sh0) / (self.sh1 - self.sh0);
            let s = 0.5 - 0.5 * (std::f32::consts::PI * t).cos();
            self.rb + (self.rn - self.rb) * s
        } else {
            self.rn
        }
    }

    pub fn dradius(&self, y: f32) -> f32 {
        if y < self.sh0 || y >= self.sh1 {
            0.0
        } else {
            let h = self.sh1 - self.sh0;
            let t = (y - self.sh0) / h;
            (self.rn - self.rb) * 0.5 * std::f32::consts::PI * (std::f32::consts::PI * t).sin() / h
        }
    }

    /// 병 내부 공간의 부호 거리 함수(안쪽이 음수). WGSL `bottle_sdf`와 동일해야 한다.
    pub fn sdf(&self, p: Vec3) -> f32 {
        let rho = (p.x * p.x + p.z * p.z).sqrt();
        let dr = self.dradius(p.y);
        let s = (rho - self.radius(p.y)) / (1.0 + dr * dr).sqrt();
        let b = self.y_bot - p.y;
        let t = p.y - self.y_top;
        let qx = s + self.rc;
        let qy = b + self.rc;
        let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
        let d = outside + qx.max(qy).min(0.0) - self.rc;
        d.max(t)
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    /// xyz = 위치(미터), w = 재질(0: PET, 1: 뚜껑)
    pub pos: [f32; 4],
    pub nrm: [f32; 4],
}

pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

const SEGS: u32 = 128;

impl Mesh {
    fn band(&mut self, a: (f32, f32), na: (f32, f32), b: (f32, f32), nb: (f32, f32), mat: f32, dx: f32) {
        let base = self.vertices.len() as u32;
        for i in 0..=SEGS {
            let th = i as f32 / SEGS as f32 * std::f32::consts::TAU;
            let (s, c) = th.sin_cos();
            for (p, n) in [(a, na), (b, nb)] {
                self.vertices.push(Vertex {
                    pos: [p.0 * c * dx, p.1 * dx, p.0 * s * dx, mat],
                    nrm: [n.0 * c, n.1, n.0 * s, 0.0],
                });
            }
        }
        for i in 0..SEGS {
            let a0 = base + i * 2;
            let b0 = a0 + 1;
            let a1 = a0 + 2;
            let b1 = a0 + 3;
            // 바깥을 향하는 면이 CCW가 되도록 (a, b, a') 순서
            self.indices.extend_from_slice(&[a0, b0, a1, a1, b0, b1]);
        }
    }

    /// 프로파일(ρ, y) 폴리라인을 회전시킨다. smooth=false면 각 구간을 평평하게 음영 처리.
    fn lathe(&mut self, pts: &[(f32, f32)], mat: f32, smooth: bool, dx: f32) {
        let seg_n = |a: (f32, f32), b: (f32, f32)| {
            let (dr, dy) = (b.0 - a.0, b.1 - a.1);
            let l = (dr * dr + dy * dy).sqrt().max(1e-6);
            (dy / l, -dr / l)
        };
        let n = pts.len();
        let mut normals = Vec::with_capacity(n);
        for i in 0..n {
            let prev = if i > 0 { Some(seg_n(pts[i - 1], pts[i])) } else { None };
            let next = if i + 1 < n { Some(seg_n(pts[i], pts[i + 1])) } else { None };
            let v = match (prev, next) {
                (Some(a), Some(b)) => (a.0 + b.0, a.1 + b.1),
                (Some(a), None) => a,
                (None, Some(b)) => b,
                _ => (1.0, 0.0),
            };
            let l = (v.0 * v.0 + v.1 * v.1).sqrt().max(1e-6);
            normals.push((v.0 / l, v.1 / l));
        }
        for i in 0..n - 1 {
            let (na, nb) = if smooth {
                (normals[i], normals[i + 1])
            } else {
                let s = seg_n(pts[i], pts[i + 1]);
                (s, s)
            };
            self.band(pts[i], na, pts[i + 1], nb, mat, dx);
        }
    }
}

/// 렌더링용 병 메시(바깥 면 + 목 링 + 뚜껑)를 만든다. 단위는 미터.
pub fn build_mesh(shape: &Shape, dx: f32) -> Mesh {
    let wall = 0.7;
    let mut m = Mesh { vertices: vec![], indices: vec![] };

    // 몸통: 바닥 중심 → 둥근 모서리 → 옆면(홈 포함) → 어깨 → 목 끝
    let mut body = vec![(0.0, shape.y_bot - wall)];
    let cr = shape.rc + wall;
    let (ccx, ccy) = (shape.rb - shape.rc, shape.y_bot + shape.rc);
    // 바닥은 살짝 오목하게
    for i in 1..=6 {
        let t = i as f32 / 6.0;
        let r = ccx * t;
        let dip = 1.6 * (1.0 - t * t);
        body.push((r, shape.y_bot - wall + dip * (1.0 - t)));
    }
    for i in 1..=10 {
        let a = -std::f32::consts::FRAC_PI_2 + i as f32 / 10.0 * std::f32::consts::FRAC_PI_2;
        body.push((ccx + cr * a.cos(), ccy + cr * a.sin()));
    }
    let mut y = ccy + 0.5;
    while y < shape.y_top {
        let mut r = shape.radius(y) + wall;
        // 몸통의 가로 홈(페트병 특유의 링)
        if y > shape.y_bot + 12.0 && y < shape.sh0 - 4.0 {
            let g = ((y - shape.y_bot) * std::f32::consts::TAU / 9.0).cos().max(0.0).powi(6);
            r -= 0.9 * g;
        }
        body.push((r, y));
        y += 0.5;
    }
    body.push((shape.rn + wall, shape.y_top - 9.0));
    m.lathe(&body, 0.0, true, dx);

    // 목 링(플랜지)
    let ry = shape.y_top - 11.0;
    let r0 = shape.rn + wall;
    let r1 = r0 + 2.4;
    m.lathe(&[(r0, ry), (r1, ry), (r1, ry + 1.2), (r0, ry + 1.2)], 0.0, false, dx);

    // 뚜껑
    let cr0 = r0 + 1.6;
    let cy0 = shape.y_top - 9.0;
    let cy1 = shape.y_top + 3.0;
    m.lathe(
        &[(r0, cy0), (cr0, cy0), (cr0, cy1 - 0.8), (cr0 - 0.8, cy1), (0.0, cy1)],
        1.0,
        false,
        dx,
    );
    m
}

/// 물 입자를 병 안에 채운다. 반환값은 격자 좌표의 입자 위치.
pub fn fill_particles(shape: &Shape, fill: f32, spacing: f32, center: Vec3) -> Vec<Vec3> {
    let fill_y = shape.y_bot + fill * (shape.y_top - shape.y_bot);
    let mut out = Vec::new();
    let mut seed = 0x1234_5678u32;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as f32 / u32::MAX as f32 - 0.5
    };
    let r = shape.rb + 1.0;
    let mut y = shape.y_bot;
    while y < fill_y {
        let mut z = -r;
        while z < r {
            let mut x = -r;
            while x < r {
                let p = Vec3::new(
                    x + rnd() * spacing * 0.3,
                    y + rnd() * spacing * 0.3,
                    z + rnd() * spacing * 0.3,
                );
                if shape.sdf(p) < -1.0 && p.y < fill_y {
                    out.push(p + center);
                }
                x += spacing;
            }
            z += spacing;
        }
        y += spacing;
    }
    out
}
