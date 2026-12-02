//! 페트병 흔들기 — 실시간 3D 유체 시뮬레이션 (MLS-MPM + 스크린 스페이스 유체 렌더링)

#![windows_subsystem = "windows"]

mod audio;
mod bottle;
mod gfx;

use std::sync::Arc;
use std::time::Instant;

use glam::{Mat4, Quat, Vec3};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use bottle::{sim_shape, GX, GY, GZ};
use gfx::{
    CamU, FrameOpts, FrameTag, Gfx, GpuStats, SimU, ADHESION, COHESION, DX, PRESETS, REST_DENSITY,
    SIM_DT, SIM_GRAVITY, STIFFNESS, SURFACE_TENSION, WALL_FRICTION, WALL_STICK,
};

const TITLE: &str = "페트병 흔들기";
const HELP: &str = "좌드래그: 흔들기 | 우드래그: 기울이기 | 가운데드래그: 시점 | 휠: 줌 | Space: 자동 흔들기 | S: 소용돌이 | Q/E: 병 돌리기 | R: 병 원위치 | Backspace: 물 다시 | [ ]: 물 양 | 1/2/3: 품질 | F: 거품 | H: 손맛 | M: 소리 | P: 일시정지";

/// 물 입자 하나의 실제 질량(kg): 물 1000 kg/m³, 한 칸(DX³)에 REST_DENSITY개
const PARTICLE_MASS: f32 = 1000.0 * DX * DX * DX / REST_DENSITY;
/// 손과 빈 병이 함께 움직이는 질량(kg). 물이 이보다 무거울수록 손맛이 커진다.
const HAND_MASS: f32 = 0.35;

/// 손에 들린 병의 움직임(스프링으로 부드럽게 따라감)과 그로부터 나오는 가속도.
struct Bottle {
    target_pos: Vec3,
    pos: Vec3,
    vel: Vec3,
    accel: Vec3,
    target_rot: Quat,
    rot: Quat,
    omega: Vec3,
    alpha: Vec3,
    /// 물이 병을 미는 가속도(손맛), m/s²
    feedback: Vec3,
}

impl Bottle {
    fn new() -> Self {
        Self {
            target_pos: Vec3::ZERO,
            pos: Vec3::ZERO,
            vel: Vec3::ZERO,
            accel: Vec3::ZERO,
            target_rot: Quat::IDENTITY,
            rot: Quat::IDENTITY,
            omega: Vec3::ZERO,
            alpha: Vec3::ZERO,
            feedback: Vec3::ZERO,
        }
    }

    fn update(&mut self, dt: f32) {
        // 임계 감쇠 스프링
        let w0 = 28.0;
        let mut a = (self.target_pos - self.pos) * (w0 * w0) - self.vel * (2.0 * w0);
        a = a.clamp_length_max(80.0) + self.feedback;
        self.vel += a * dt;
        self.pos += self.vel * dt;
        self.accel = a;

        let prev = self.rot;
        self.rot = self.rot.slerp(self.target_rot, 1.0 - (-dt * 18.0).exp()).normalize();
        let mut dq = self.rot * prev.inverse();
        if dq.w < 0.0 {
            dq = -dq;
        }
        let (axis, angle) = dq.to_axis_angle();
        let omega = if angle.is_finite() && angle.abs() > 1e-6 {
            (axis * angle / dt).clamp_length_max(40.0)
        } else {
            Vec3::ZERO
        };
        let alpha = ((omega - self.omega) / dt).clamp_length_max(600.0);
        self.alpha = self.alpha.lerp(alpha, 0.5);
        self.omega = omega;
    }
}

struct OrbitCam {
    yaw: f32,
    pitch: f32,
    dist: f32,
    target: Vec3,
}

impl OrbitCam {
    fn eye(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        self.target + Vec3::new(sy * cp, sp, cy * cp) * self.dist
    }
}

#[derive(Default)]
struct Input {
    mouse: (f32, f32),
    left: bool,
    right: bool,
    middle: bool,
    grab_offset: Vec3,
    grab_depth: f32,
}

struct App {
    gfx: Option<Gfx>,
    bottle: Bottle,
    cam: OrbitCam,
    input: Input,
    fill: f32,
    foam: bool,
    paused: bool,
    auto_shake: bool,
    /// 병을 작은 원 궤도로 돌려 소용돌이 만들기
    swirl: bool,
    swirl_t: f32,
    swirl_amp: f32,
    /// Q/E를 누르고 있는 동안 병을 자기 축으로 회전
    spin_q: bool,
    spin_e: bool,
    shake_t: f32,
    start: Instant,
    last: Instant,
    fps_frames: u32,
    fps_t: Instant,
    frame_no: u32,
    capture_next: Option<std::path::PathBuf>,
    /// SHAKE_DEMO=<폴더>: 자동으로 흔들며 몇 장 캡처하고 종료(개발/README용)
    demo: Option<std::path::PathBuf>,
    demo_stage: usize,
    audio: Option<audio::Audio>,
    quality: usize,
    hand_feel: bool,
    /// 철썩 소리 기준선(가만히 있을 때의 벽 충돌량을 천천히 따라간다)
    impact_base: f32,
    gpu_ms: Option<[f32; 4]>,
    profile: bool,
    stats_log: bool,
    /// 실험: SHAKE_PROJ=<반복 수>, SHAKE_DT, SHAKE_K
    proj_iters: u32,
    sim_dt: f32,
    stiffness: f32,
}

impl App {
    /// 데모 모드 시나리오: 시간에 따라 흔들고, 기울이고, 캡처한다.
    fn demo_step(&mut self, el: &ActiveEventLoop) {
        let Some(dir) = self.demo.clone() else { return };
        let t = (Instant::now() - self.start).as_secs_f32();
        // (시각, 동작) — 아직 실행하지 않은 첫 단계만 본다
        const STAGES: [f32; 18] = [
            2.5, 2.7, 4.6, 4.8, 5.4, 5.8, 6.2, 8.0, 8.3, 10.0, 10.2, 14.5, 15.0, 16.5, 20.5, 20.7, 21.7, 22.0,
        ];
        let Some(&at) = STAGES.get(self.demo_stage) else { return };
        if t < at {
            return;
        }
        let shot = |name: &str| Some(dir.join(format!("{name}.png")));
        match self.demo_stage {
            0 => self.capture_next = shot("1_still"),
            1 => self.auto_shake = true,
            2 => self.capture_next = shot("2_shake_a"),
            3 => self.capture_next = shot("3_shake_b"),
            4 => {
                self.auto_shake = false;
                self.bottle.target_pos = Vec3::ZERO;
            }
            5 => self.capture_next = shot("4_after"),
            6 => self.bottle.target_rot = Quat::from_rotation_z(-1.1),
            7 => self.capture_next = shot("5_tilt"),
            8 => self.bottle.target_rot = Quat::IDENTITY,
            9 => self.capture_next = shot("6_film"),
            10 => self.swirl = true,
            11 => self.capture_next = shot("7_swirl"),
            12 => self.swirl = false,
            13 => self.spin_e = true,
            14 => self.capture_next = shot("8_spin"),
            15 => self.spin_e = false,
            16 => self.capture_next = shot("9_vortex"),
            _ => el.exit(),
        }
        self.demo_stage += 1;
    }

    fn new() -> Self {
        let now = Instant::now();
        Self {
            gfx: None,
            bottle: Bottle::new(),
            cam: OrbitCam { yaw: 0.35, pitch: 0.18, dist: 0.62, target: Vec3::new(0.0, -0.02, 0.0) },
            input: Input::default(),
            fill: 0.45,
            foam: true,
            paused: false,
            auto_shake: false,
            swirl: false,
            swirl_t: 0.0,
            swirl_amp: 0.0,
            spin_q: false,
            spin_e: false,
            shake_t: 0.0,
            start: now,
            last: now,
            fps_frames: 0,
            fps_t: now,
            frame_no: 0,
            capture_next: None,
            demo: std::env::var_os("SHAKE_DEMO").map(std::path::PathBuf::from),
            demo_stage: 0,
            audio: None,
            quality: std::env::var("SHAKE_QUALITY")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map(|q| q.clamp(1, 3) - 1)
                .unwrap_or(2),
            hand_feel: true,
            impact_base: 0.0,
            gpu_ms: None,
            profile: std::env::var_os("SHAKE_PROFILE").is_some(),
            stats_log: std::env::var_os("SHAKE_STATS").is_some(),
            proj_iters: env_num("SHAKE_PROJ", 0.0) as u32,
            sim_dt: env_num("SHAKE_DT", SIM_DT),
            stiffness: env_num("SHAKE_K", STIFFNESS),
        }
    }

    fn view_proj(&self) -> (Mat4, Mat4) {
        let g = self.gfx.as_ref().unwrap();
        let aspect = g.config.width as f32 / g.config.height.max(1) as f32;
        let view = glam::camera::rh::view::look_at_mat4(self.cam.eye(), self.cam.target, Vec3::Y);
        let proj = glam::camera::rh::proj::directx::perspective(38f32.to_radians(), aspect, 0.01, 20.0);
        (view, proj)
    }

    /// 마우스 위치에서 월드 공간 광선
    fn mouse_ray(&self) -> (Vec3, Vec3) {
        let g = self.gfx.as_ref().unwrap();
        let (view, proj) = self.view_proj();
        let inv = (proj * view).inverse();
        let x = self.input.mouse.0 / g.config.width as f32 * 2.0 - 1.0;
        let y = 1.0 - self.input.mouse.1 / g.config.height as f32 * 2.0;
        let a = inv.project_point3(Vec3::new(x, y, 0.0));
        let b = inv.project_point3(Vec3::new(x, y, 1.0));
        (a, (b - a).normalize())
    }

    fn grab_point(&self) -> Vec3 {
        let (o, d) = self.mouse_ray();
        let fwd = (self.cam.target - self.cam.eye()).normalize();
        let t = self.input.grab_depth / d.dot(fwd);
        o + d * t
    }

    fn reset_water(&mut self) {
        if let Some(g) = self.gfx.as_mut() {
            g.reset_particles(self.fill);
        }
    }

    fn update_and_draw(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last).as_secs_f32().clamp(1e-4, 1.0 / 30.0);
        self.last = now;

        if self.auto_shake {
            self.shake_t += dt;
            let t = self.shake_t;
            let f = 3.2;
            self.bottle.target_pos = Vec3::new(
                0.055 * (std::f32::consts::TAU * f * t).sin(),
                0.02 * (std::f32::consts::TAU * f * 2.0 * t).sin(),
                0.0,
            );
        }
        // 소용돌이: 반지름을 서서히 키우고 줄여 갑자기 튀지 않게
        let amp_target = if self.swirl { 0.035 } else { 0.0 };
        let prev_amp = self.swirl_amp;
        self.swirl_amp += (amp_target - self.swirl_amp) * (1.0 - (-dt * 3.0).exp());
        if self.swirl || prev_amp > 1e-4 {
            self.swirl_t += dt;
            let a = std::f32::consts::TAU * 2.2 * self.swirl_t;
            self.bottle.target_pos = Vec3::new(a.cos(), 0.0, a.sin()) * self.swirl_amp;
        }
        // 자기 축 회전
        let spin = (self.spin_e as i32 - self.spin_q as i32) as f32;
        if spin != 0.0 {
            let axis = self.bottle.target_rot * Vec3::Y;
            self.bottle.target_rot =
                (Quat::from_axis_angle(axis, spin * 18.0 * dt) * self.bottle.target_rot).normalize();
        }
        self.bottle.update(dt);

        // 시뮬레이션 시간 단위: 격자 1칸, g_sim=0.3이 실제 9.81m/s²가 되도록
        let tau = (SIM_GRAVITY * DX / 9.81).sqrt(); // 시뮬레이션 1단위 = tau초
        let substeps = if self.paused {
            0
        } else {
            ((dt / tau / self.sim_dt).ceil() as u32).clamp(1, 32)
        };

        let inv_rot = self.bottle.rot.inverse();
        let g_local = inv_rot * Vec3::new(0.0, -SIM_GRAVITY, 0.0);
        let a_local = inv_rot * self.bottle.accel / DX * tau * tau;
        let w_local = inv_rot * self.bottle.omega * tau;
        let al_local = inv_rot * self.bottle.alpha * tau * tau;
        let center = gfx::grid_center();
        let shape = sim_shape();
        let quality = PRESETS[self.quality];
        let gfx = self.gfx.as_ref().unwrap();
        let sim = SimU {
            dims: [GX as i32, GY as i32, GZ as i32, gfx.num_particles as i32],
            gravity: [g_local.x, g_local.y, g_local.z, self.sim_dt],
            accel: [a_local.x, a_local.y, a_local.z, self.stiffness],
            omega: [w_local.x, w_local.y, w_local.z, REST_DENSITY],
            alpha: [al_local.x, al_local.y, al_local.z, 0.02],
            center: [center.x, center.y, center.z, if self.foam { 1.0 } else { 0.0 }],
            shape0: [shape.y_bot, shape.y_top, shape.rb, shape.rn],
            shape1: [shape.sh0, shape.sh1, shape.rc, 0.0],
            wall: [ADHESION, WALL_FRICTION, COHESION, WALL_STICK],
            extra: [
                SURFACE_TENSION,
                (self.frame_no % 1_000_000) as f32,
                quality.bubble_rate,
                substeps as f32 * self.sim_dt / quality.bubble_iters.max(1) as f32,
            ],
            proj: [self.proj_iters as f32, REST_DENSITY * 0.5, 0.3, 1.6],
        };
        let tag = FrameTag {
            substeps,
            particles: gfx.num_particles,
            g_eff: g_local - a_local,
            rot: self.bottle.rot,
        };

        let (view, proj) = self.view_proj();
        let model_mesh = Mat4::from_rotation_translation(self.bottle.rot, self.bottle.pos);
        let model_grid =
            model_mesh * Mat4::from_scale(Vec3::splat(DX)) * Mat4::from_translation(-center);
        let eye = self.cam.eye();
        let w = gfx.config.width as f32;
        let h = gfx.config.height as f32;
        let floor_y = -0.2;
        let cam = CamU {
            view: view.to_cols_array_2d(),
            proj: proj.to_cols_array_2d(),
            inv_view: view.inverse().to_cols_array_2d(),
            inv_proj: proj.inverse().to_cols_array_2d(),
            model_grid: model_grid.to_cols_array_2d(),
            model_mesh: model_mesh.to_cols_array_2d(),
            cam_pos: [eye.x, eye.y, eye.z, 1.0],
            screen: [w, h, 1.0 / w, 1.0 / h],
            params: [DX * 0.9, (now - self.start).as_secs_f32(), DX, floor_y],
            bottle_pos: [self.bottle.pos.x, self.bottle.pos.y, self.bottle.pos.z, 0.0],
            fluid: [1.0, if self.foam { 1.0 } else { 0.0 }, 1.0, 1.0],
            misc: [if gfx.is_srgb() { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0],
            inv_model_grid: model_grid.inverse().to_cols_array_2d(),
            grid: [GX as f32, GY as f32, GZ as f32, 0.0],
            shape0: [shape.y_bot, shape.y_top, shape.rb, shape.rn],
            shape1: [shape.sh0, shape.sh1, shape.rc, 0.0],
            quality: [
                quality.raymarch_steps as f32,
                if quality.bubble_iters > 0 { 1.0 } else { 0.0 },
                0.0,
                0.0,
            ],
        };

        let gfx = self.gfx.as_mut().unwrap();
        let capture = self.capture_next.take();
        let opts = FrameOpts {
            substeps,
            sort: self.frame_no % 8 == 0,
            quality,
            tag,
            capture: capture.as_deref(),
            proj_iters: self.proj_iters,
        };
        let stats = gfx.frame(&cam, &sim, opts);
        self.frame_no += 1;
        if self.frame_no % 30 == 0 && self.stats_log {
            let gfx = self.gfx.as_ref().unwrap();
            log::info!("frame {} {}", self.frame_no, gfx.debug_stats());
        }
        if let Some(s) = stats {
            self.on_stats(&s);
        }

        self.fps_frames += 1;
        let el = (now - self.fps_t).as_secs_f32();
        if el > 0.5 {
            let fps = self.fps_frames as f32 / el;
            let gfx = self.gfx.as_ref().unwrap();
            let gpu = match self.gpu_ms {
                Some([so, si, po, re]) => format!(
                    ", GPU {:.1} ms (시뮬 {:.1} + 기포/볼륨 {:.1} + 렌더 {:.1})",
                    so + si + po + re,
                    si + so,
                    po,
                    re
                ),
                None => String::new(),
            };
            log::info!(
                "{fps:.0} FPS, substeps {substeps}, particles {}, 품질 {}{gpu}",
                gfx.num_particles,
                quality.name
            );
            gfx.window.set_title(&format!(
                "{TITLE} — {fps:.0} FPS{gpu}, 품질 {}, 입자 {}개, 서브스텝 {substeps}   |   {HELP}",
                quality.name, gfx.num_particles
            ));
            self.fps_frames = 0;
            self.fps_t = now;
        }
    }

    /// GPU 통계(1~3프레임 늦게 도착)로 손맛과 소리를 갱신한다.
    fn on_stats(&mut self, s: &GpuStats) {
        if s.gpu_ms.is_some() {
            self.gpu_ms = s.gpu_ms;
        }
        let tag = s.tag;
        if tag.substeps == 0 || tag.particles == 0 {
            self.bottle.feedback = Vec3::ZERO;
            if let Some(a) = &self.audio {
                a.shared.set_levels(0.0, 0.0, 0.0);
            }
            return;
        }
        let n = tag.particles as f32;
        let tau = (SIM_GRAVITY * DX / 9.81).sqrt();
        let span = tag.substeps as f32 * self.sim_dt;

        // ---- 손맛: 물이 벽을 미는 힘 중 "물이 굳어 있었다면" 받았을 힘을 뺀 나머지 ----
        // 벽이 물에 준 평균 힘 = 충격량/시간, 병이 받는 힘은 그 반대.
        let f_bottle = -s.wall_impulse / span;
        let slosh_sim = f_bottle / n - tag.g_eff; // 입자당, 시뮬레이션 단위
        let slosh = tag.rot * (slosh_sim * DX / (tau * tau)); // m/s², 월드
        let water = n * PARTICLE_MASS;
        let target = if self.hand_feel {
            (slosh * (water / (water + HAND_MASS))).clamp_length_max(40.0)
        } else {
            Vec3::ZERO
        };
        self.bottle.feedback = self.bottle.feedback.lerp(target, 0.5);

        // ---- 소리 ----
        let e = s.energy / n; // 입자당 운동에너지
        let imp = s.impact / n / tag.substeps as f32 * 1000.0;
        // 가만히 있을 때도 바닥에서 조금씩 생기는 값을 기준선으로 뺀다
        self.impact_base = if imp < self.impact_base {
            imp
        } else {
            self.impact_base + (imp - self.impact_base) * 0.01
        };
        let slosh_lvl = (e.sqrt() / 2.0).clamp(0.0, 1.0);
        let splash_lvl = ((imp - self.impact_base - 8.0) / 90.0).clamp(0.0, 1.0);
        let fizz_lvl = ((s.spawned[1] + s.spawned[2]) as f32 / 250.0).clamp(0.0, 1.0);
        if let Some(a) = &self.audio {
            a.shared.set_levels(slosh_lvl, splash_lvl.sqrt(), fizz_lvl);
            let pings = (s.spawned[0] as f32 / 6.0).ceil() as u32;
            if pings > 0 {
                a.shared.add_bubbles(pings.min(10));
            }
        }
        if self.stats_log && self.frame_no % 30 == 0 {
            log::info!(
                "sound e {e:.3} imp {imp:.2} base {:.2} | slosh {slosh_lvl:.2} splash {splash_lvl:.2} fizz {fizz_lvl:.2} | spawned {:?} | feel {:.2} m/s² {:?}",
                self.impact_base,
                s.spawned,
                self.bottle.feedback.length(),
                slosh_sim
            );
        }
        if self.profile && self.frame_no % 30 == 0 {
            if let Some([so, si, po, re]) = s.gpu_ms {
                log::info!(
                    "profile sort {so:.2} ms | sim {si:.2} ms ({} substeps, {:.3} ms/step) | post {po:.2} ms | render {re:.2} ms | total {:.2} ms",
                    tag.substeps,
                    si / tag.substeps as f32,
                    so + si + po + re
                );
            }
            if let Some([c, p2g, ug, g2p]) = s.kernel_ms {
                log::info!(
                    "kernels (1 substep): clear {c:.3} | p2g {p2g:.3} | update_grid {ug:.3} | g2p {g2p:.3} ms"
                );
            }
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.gfx.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title(TITLE)
            .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 860.0));
        let window = Arc::new(el.create_window(attrs).expect("window"));
        let mut gfx = pollster::block_on(Gfx::new(window));
        gfx.reset_particles(self.fill);
        self.gfx = Some(gfx);
        let audio = audio::Audio::new();
        if self.demo.is_some() {
            audio.shared.muted.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        self.audio = Some(audio);
        self.last = Instant::now();
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        if self.gfx.is_none() {
            return;
        }
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(s) => self.gfx.as_mut().unwrap().resize(s.width, s.height),
            WindowEvent::RedrawRequested => {
                self.demo_step(el);
                self.update_and_draw();
            }
            WindowEvent::CursorMoved { position, .. } => {
                let (px, py) = self.input.mouse;
                let (x, y) = (position.x as f32, position.y as f32);
                let (dx, dy) = (x - px, y - py);
                self.input.mouse = (x, y);
                if self.input.left {
                    let p = self.grab_point() - self.input.grab_offset;
                    self.bottle.target_pos = Vec3::new(
                        p.x.clamp(-0.35, 0.35),
                        p.y.clamp(-0.05, 0.3),
                        p.z.clamp(-0.35, 0.35),
                    );
                }
                if self.input.right {
                    let eye = self.cam.eye();
                    let fwd = (self.cam.target - eye).normalize();
                    let right = fwd.cross(Vec3::Y).normalize();
                    let q = Quat::from_axis_angle(fwd, dx * 0.008)
                        * Quat::from_axis_angle(right, dy * 0.008);
                    self.bottle.target_rot = (q * self.bottle.target_rot).normalize();
                }
                if self.input.middle {
                    self.cam.yaw -= dx * 0.006;
                    self.cam.pitch = (self.cam.pitch + dy * 0.006).clamp(-0.2, 1.3);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let down = state == ElementState::Pressed;
                match button {
                    MouseButton::Left => {
                        self.input.left = down;
                        if down {
                            self.auto_shake = false;
                            self.swirl = false;
                            let fwd = (self.cam.target - self.cam.eye()).normalize();
                            self.input.grab_depth = (self.bottle.pos - self.cam.eye()).dot(fwd);
                            self.input.grab_offset = self.grab_point() - self.bottle.target_pos;
                        }
                    }
                    MouseButton::Right => self.input.right = down,
                    MouseButton::Middle => self.input.middle = down,
                    _ => {}
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let d = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 60.0,
                };
                self.cam.dist = (self.cam.dist * (1.0 - d * 0.08)).clamp(0.25, 1.6);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                // 누르고 있는 동안 동작하는 키
                if let PhysicalKey::Code(k) = event.physical_key {
                    let held = event.state == ElementState::Pressed;
                    match k {
                        KeyCode::KeyQ => self.spin_q = held,
                        KeyCode::KeyE => self.spin_e = held,
                        _ => {}
                    }
                }
                if event.state != ElementState::Pressed || event.repeat {
                    return;
                }
                if let PhysicalKey::Code(k) = event.physical_key {
                    match k {
                        KeyCode::Escape => el.exit(),
                        KeyCode::Space => {
                            self.auto_shake = !self.auto_shake;
                            self.swirl = false;
                            if !self.auto_shake {
                                self.bottle.target_pos = Vec3::ZERO;
                            }
                        }
                        KeyCode::KeyS => {
                            self.swirl = !self.swirl;
                            self.auto_shake = false;
                        }
                        KeyCode::KeyR => {
                            self.auto_shake = false;
                            self.swirl = false;
                            self.bottle.target_pos = Vec3::ZERO;
                            self.bottle.target_rot = Quat::IDENTITY;
                        }
                        KeyCode::Backspace => self.reset_water(),
                        KeyCode::BracketLeft => {
                            self.fill = (self.fill - 0.1).max(0.1);
                            self.reset_water();
                        }
                        KeyCode::BracketRight => {
                            self.fill = (self.fill + 0.1).min(0.9);
                            self.reset_water();
                        }
                        KeyCode::KeyF => self.foam = !self.foam,
                        KeyCode::Digit1 | KeyCode::Digit2 | KeyCode::Digit3 => {
                            self.quality = match k {
                                KeyCode::Digit1 => 0,
                                KeyCode::Digit2 => 1,
                                _ => 2,
                            };
                            log::info!("품질: {} ({k:?})", PRESETS[self.quality].name);
                        }
                        KeyCode::KeyH => self.hand_feel = !self.hand_feel,
                        KeyCode::KeyM => {
                            if let Some(a) = &self.audio {
                                let m = &a.shared.muted;
                                m.store(!m.load(std::sync::atomic::Ordering::Relaxed), std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                        KeyCode::KeyP => self.paused = !self.paused,
                        KeyCode::F12 => {
                            let dir = std::path::PathBuf::from("screenshots");
                            let _ = std::fs::create_dir_all(&dir);
                            let stamp = std::time::SystemTime::now()
                                .duration_since(std::time::UNIX_EPOCH)
                                .map(|d| d.as_millis())
                                .unwrap_or(0);
                            self.capture_next = Some(dir.join(format!("shot-{stamp}.png")));
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _el: &ActiveEventLoop) {
        if let Some(g) = &self.gfx {
            g.window.request_redraw();
        }
    }
}

fn env_num(name: &str, default: f32) -> f32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn main() {
    env_logger::init();
    let el = EventLoop::new().expect("event loop");
    el.set_control_flow(ControlFlow::Poll);
    let mut app = App::new();
    el.run_app(&mut app).expect("run");
}
