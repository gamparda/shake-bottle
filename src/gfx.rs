//! GPU 자원: 시뮬레이션 컴퓨트 파이프라인과 렌더 패스들.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use wgpu::util::DeviceExt;
use winit::window::Window;

use crate::bottle::{self, sim_shape, DESIGN_UNIT, GX, GY, GZ, SHAPE};
pub use crate::bottle::DX;

pub const SPACING: f32 = 0.63; // 입자 간격(칸) → 칸당 약 4개
pub const REST_DENSITY: f32 = 4.0;
pub const SIM_DT: f32 = 0.07;
pub const STIFFNESS: f32 = 40.0;
/// 벽 부착력, 운동/정지 마찰 감속(격자 가속도; 중력=0.3), 응집력(허용 음압)
pub const ADHESION: f32 = 0.35;
pub const WALL_FRICTION: f32 = 0.07;
pub const WALL_STICK: f32 = 0.32;
pub const COHESION: f32 = 1.0;
pub const SIM_GRAVITY: f32 = 0.3;
/// 표면장력 계수(시뮬레이션 단위). 실제 물 0.072 N/m ≈ 1.5
pub const SURFACE_TENSION: f32 = 1.5;

const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const PARTICLE_BYTES: u64 = 80;
/// 2차 입자(기포/거품/물보라) 링 버퍼 크기 — sim.wgsl의 BCAP과 같아야 한다
pub const BCAP: u32 = 32768;
const BUBBLE_BYTES: u64 = 48;
/// 통계 버퍼: 0..16은 매 프레임 지우고, 16은 기포 링 버퍼 머리(누적)
const STATS_WORDS: u64 = 32;
const STATS_CLEAR: u64 = 16;
const TS_COUNT: u32 = 16;
const RB_SLOTS: usize = 4;
const RB_BYTES: u64 = STATS_WORDS * 4 + TS_COUNT as u64 * 8;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct CamU {
    pub view: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub inv_view: [[f32; 4]; 4],
    pub inv_proj: [[f32; 4]; 4],
    pub model_grid: [[f32; 4]; 4],
    pub model_mesh: [[f32; 4]; 4],
    pub cam_pos: [f32; 4],
    pub screen: [f32; 4],
    pub params: [f32; 4],
    pub bottle_pos: [f32; 4],
    pub fluid: [f32; 4],
    pub misc: [f32; 4],
    pub inv_model_grid: [[f32; 4]; 4],
    pub grid: [f32; 4],
    pub shape0: [f32; 4],
    pub shape1: [f32; 4],
    /// x: 레이마칭 최대 걸음(0이면 화면 공간 근사), y: 기포 그리기
    pub quality: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct SimU {
    pub dims: [i32; 4],
    pub gravity: [f32; 4],
    pub accel: [f32; 4],
    pub omega: [f32; 4],
    pub alpha: [f32; 4],
    pub center: [f32; 4],
    pub shape0: [f32; 4],
    pub shape1: [f32; 4],
    pub wall: [f32; 4],
    /// 표면장력 계수, 프레임 시드, 기포 생성률, 기포 갱신 dt
    pub extra: [f32; 4],
    /// 압력 투영: 반복 수(0이면 끔), 물 칸 질량 기준, 밀도 보정 κ, SOR ω
    pub proj: [f32; 4],
}

/// GPU에서 읽어 온 한 프레임의 통계 (1~3프레임 늦게 도착)
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuStats {
    /// 입자 운동에너지 합 (시뮬레이션 단위, 입자 질량 1)
    pub energy: f32,
    /// 이 프레임 동안 벽이 물에 준 충격량 합 (병 좌표계, 시뮬레이션 단위)
    pub wall_impulse: Vec3,
    /// 벽에 부딪혀 사라진 법선 운동량 합
    pub impact: f32,
    /// 새로 생긴 기포/거품/물보라 수
    pub spawned: [u32; 3],
    /// GPU 시간(ms): 정렬, 시뮬레이션, 2차 입자+볼륨, 렌더링
    pub gpu_ms: Option<[f32; 4]>,
    /// SHAKE_PROFILE일 때 첫 서브스텝의 커널별 시간(ms): clear, p2g, update_grid, g2p
    pub kernel_ms: Option<[f32; 4]>,
    pub tag: FrameTag,
}

/// 통계와 함께 돌려받을 그 프레임의 정보
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameTag {
    pub substeps: u32,
    pub particles: u32,
    /// 병 좌표계의 유효 중력(g − A), 시뮬레이션 단위
    pub g_eff: Vec3,
    pub rot: glam::Quat,
}

/// 품질 단계 (해상도는 그대로, 렌더링/2차 입자만 바꾼다)
#[derive(Clone, Copy, Debug)]
pub struct Quality {
    pub name: &'static str,
    pub raymarch_steps: u32,
    pub smooth_passes: u32,
    pub bubble_rate: f32,
    pub bubble_iters: u32,
}

pub const PRESETS: [Quality; 3] = [
    Quality { name: "낮음", raymarch_steps: 0, smooth_passes: 2, bubble_rate: 0.0, bubble_iters: 0 },
    Quality { name: "보통", raymarch_steps: 96, smooth_passes: 3, bubble_rate: 0.08, bubble_iters: 3 },
    Quality { name: "높음", raymarch_steps: 192, smooth_passes: 3, bubble_rate: 0.15, bubble_iters: 4 },
];

pub struct FrameOpts<'a> {
    pub substeps: u32,
    pub sort: bool,
    pub quality: Quality,
    pub tag: FrameTag,
    pub capture: Option<&'a std::path::Path>,
    /// 압력 투영 반복 수(0이면 끔)
    pub proj_iters: u32,
}

struct Readback {
    bufs: Vec<wgpu::Buffer>,
    state: Vec<Arc<AtomicU8>>, // 0 비어 있음, 1 읽는 중, 2 준비됨
    tags: Vec<(FrameTag, u32)>, // 그 프레임에 쓴 타임스탬프 수
}

struct Profiler {
    set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    period_ns: f32,
    /// 첫 서브스텝을 커널별로 따로 잰다(SHAKE_PROFILE)
    kernels: bool,
}

struct Targets {
    scene: wgpu::TextureView,
    hdr: wgpu::TextureView,
    depth_a: wgpu::TextureView,
    depth_b: wgpu::TextureView,
    thick: wgpu::TextureView,
    fluid_z: wgpu::TextureView,
    main_z: wgpu::TextureView,
    bg_smooth_h: wgpu::BindGroup,
    bg_smooth_v: wgpu::BindGroup,
    bg_composite: wgpu::BindGroup,
    bg_tonemap: wgpu::BindGroup,
}

struct Sort {
    bg: wgpu::BindGroup,
    tmp: wgpu::Buffer,
    nbins: u32,
    clear: wgpu::ComputePipeline,
    count: wgpu::ComputePipeline,
    scan: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
}

pub struct Gfx {
    pub window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub config: wgpu::SurfaceConfiguration,
    srgb: bool,

    cam_buf: wgpu::Buffer,
    sim_buf: wgpu::Buffer,
    particle_buf: wgpu::Buffer,
    pub capacity: u32,
    pub num_particles: u32,

    sim_bg: wgpu::BindGroup,
    clear_grid: wgpu::ComputePipeline,
    p2g: wgpu::ComputePipeline,
    update_grid: wgpu::ComputePipeline,
    g2p: wgpu::ComputePipeline,
    stats_energy: wgpu::ComputePipeline,
    bubble_spawn: wgpu::ComputePipeline,
    bubble_update: wgpu::ComputePipeline,
    volume: wgpu::ComputePipeline,
    proj: [wgpu::ComputePipeline; 4],
    stats_buf: wgpu::Buffer,
    bubble_buf: wgpu::Buffer,
    readback: Readback,
    profiler: Option<Profiler>,
    sort: Sort,

    render_bg: wgpu::BindGroup,
    tex_bgl: wgpu::BindGroupLayout,
    dummy: wgpu::TextureView,
    mesh_vb: wgpu::Buffer,
    mesh_ib: wgpu::Buffer,
    mesh_count: u32,

    p_bg: wgpu::RenderPipeline,
    p_mesh_back: wgpu::RenderPipeline,
    p_mesh_front: wgpu::RenderPipeline,
    p_depth: wgpu::RenderPipeline,
    p_thick: wgpu::RenderPipeline,
    p_smooth_h: wgpu::RenderPipeline,
    p_smooth_v: wgpu::RenderPipeline,
    p_composite: wgpu::RenderPipeline,
    p_bubble: wgpu::RenderPipeline,
    p_tonemap: wgpu::RenderPipeline,
    vol_bg: wgpu::BindGroup,

    targets: Targets,
}

pub fn grid_center() -> Vec3 {
    Vec3::new(GX as f32 * 0.5, GY as f32 * 0.5, GZ as f32 * 0.5)
}

impl Gfx {
    pub async fn new(window: Arc<Window>) -> Self {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance.create_surface(window.clone()).expect("surface");
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .expect("GPU 어댑터를 찾지 못했습니다");
        log::info!("GPU: {:?}", adapter.get_info());

        let timestamps = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("device"),
                required_features: if timestamps {
                    wgpu::Features::TIMESTAMP_QUERY
                } else {
                    wgpu::Features::empty()
                },
                required_limits: wgpu::Limits {
                    max_storage_buffer_binding_size: 256 << 20,
                    max_buffer_size: 256 << 20,
                    ..wgpu::Limits::default()
                },
                ..Default::default()
            })
            .await
            .expect("device");

        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .expect("surface config");
        config.format = format;
        // 수직 동기화: 모니터 주사율에 맞춰 GPU를 쉬게 한다
        // SHAKE_NOVSYNC=1: 성능 측정용으로 끈다
        config.present_mode = if std::env::var_os("SHAKE_NOVSYNC").is_some() {
            wgpu::PresentMode::AutoNoVsync
        } else {
            wgpu::PresentMode::AutoVsync
        };
        if caps.usages.contains(wgpu::TextureUsages::COPY_SRC) {
            config.usage |= wgpu::TextureUsages::COPY_SRC; // 스크린샷(F12)
        }
        surface.configure(&device, &config);

        // ---------- 버퍼 ----------
        let cam_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cam"),
            size: std::mem::size_of::<CamU>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sim_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sim"),
            size: std::mem::size_of::<SimU>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let capacity =
            bottle::fill_particles(&sim_shape(), 1.0, SPACING, grid_center()).len() as u32 + 1024;
        let particle_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particles"),
            size: capacity as u64 * PARTICLE_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let grid_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grid"),
            size: (GX * GY * GZ) as u64 * 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let stats_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stats"),
            size: STATS_WORDS * 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bubble_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bubbles"),
            size: BCAP as u64 * BUBBLE_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vol_view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("water_volume"),
                size: wgpu::Extent3d { width: GX, height: GY, depth_or_array_layers: GZ },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let vol_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("vol_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let proj_bufs: Vec<wgpu::Buffer> = ["pressure", "rhs", "flags"]
            .iter()
            .map(|l| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(l),
                    size: (GX * GY * GZ) as u64 * 4,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                })
            })
            .collect();

        // ---------- 시뮬레이션 ----------
        let sim_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sim_bgl"),
            entries: &[
                buf_entry(0, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Uniform),
                buf_entry(
                    1,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage { read_only: false },
                ),
                buf_entry(
                    2,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage { read_only: false },
                ),
                buf_entry(
                    3,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage { read_only: false },
                ),
                buf_entry(
                    4,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage { read_only: false },
                ),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                    count: None,
                },
                buf_entry(6, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
                buf_entry(7, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
                buf_entry(8, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let sim_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sim_bg"),
            layout: &sim_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: sim_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: particle_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: grid_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: stats_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: bubble_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&vol_view),
                },
                wgpu::BindGroupEntry { binding: 6, resource: proj_bufs[0].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: proj_bufs[1].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: proj_bufs[2].as_entire_binding() },
            ],
        });
        let sim_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sim.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/sim.wgsl").into()),
        });
        let sim_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sim_layout"),
            bind_group_layouts: &[Some(&sim_bgl)],
            immediate_size: 0,
        });
        let cp = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&sim_layout),
                module: &sim_mod,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let clear_grid = cp("clear_grid");
        let p2g = cp("p2g");
        let update_grid = cp("update_grid");
        let g2p = cp("g2p");
        let stats_energy = cp("stats_energy");
        let bubble_spawn = cp("bubble_spawn");
        let bubble_update = cp("bubble_update");
        let volume = cp("volume");
        let proj = [cp("proj_rhs"), cp("proj_red"), cp("proj_black"), cp("proj_apply")];

        // ---------- 입자 정렬(메모리 지역성) ----------
        let sort_tmp = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particles_sorted"),
            size: capacity as u64 * PARTICLE_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let nbins = GX.div_ceil(2) * GY.div_ceil(2) * GZ.div_ceil(2);
        let bins_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sort_bins"),
            size: nbins as u64 * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let sort_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sort_bgl"),
            entries: &[
                buf_entry(0, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Uniform),
                buf_entry(
                    1,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
                buf_entry(
                    2,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage { read_only: false },
                ),
                buf_entry(
                    3,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage { read_only: false },
                ),
            ],
        });
        let sort_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sort_bg"),
            layout: &sort_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: sim_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: particle_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: sort_tmp.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: bins_buf.as_entire_binding() },
            ],
        });
        let sort_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sort.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/sort.wgsl").into()),
        });
        let sort_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sort_layout"),
            bind_group_layouts: &[Some(&sort_bgl)],
            immediate_size: 0,
        });
        let sp = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&sort_layout),
                module: &sort_mod,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let sort = Sort {
            bg: sort_bg,
            tmp: sort_tmp,
            nbins,
            clear: sp("sort_clear"),
            count: sp("sort_count"),
            scan: sp("sort_scan"),
            scatter: sp("sort_scatter"),
        };

        // ---------- 렌더링 ----------
        let render_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("render_bgl"),
            entries: &[
                buf_entry(
                    0,
                    wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    wgpu::BufferBindingType::Uniform,
                ),
                buf_entry(
                    1,
                    wgpu::ShaderStages::VERTEX,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
                buf_entry(
                    2,
                    wgpu::ShaderStages::VERTEX,
                    wgpu::BufferBindingType::Storage { read_only: true },
                ),
            ],
        });
        let render_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("render_bg"),
            layout: &render_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: particle_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: bubble_buf.as_entire_binding() },
            ],
        });
        let tex_entries: Vec<wgpu::BindGroupLayoutEntry> = (0..4)
            .map(|i| wgpu::BindGroupLayoutEntry {
                binding: i,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            })
            .collect();
        let tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tex_bgl"),
            entries: &tex_entries,
        });

        let vol_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vol_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let vol_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vol_bg"),
            layout: &vol_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&vol_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&vol_sampler) },
            ],
        });

        let rmod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("render.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/render.wgsl").into()),
        });
        let layout0 = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("layout0"),
            bind_group_layouts: &[Some(&render_bgl)],
            immediate_size: 0,
        });
        let layout1 = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("layout1"),
            bind_group_layouts: &[Some(&render_bgl), Some(&tex_bgl)],
            immediate_size: 0,
        });
        let layout2 = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("layout2"),
            bind_group_layouts: &[Some(&render_bgl), Some(&tex_bgl), Some(&vol_bgl)],
            immediate_size: 0,
        });

        let premul = wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING;
        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let mesh_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<bottle::Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4],
        };

        let pipe = |label: &str,
                    layout: &wgpu::PipelineLayout,
                    vs: &str,
                    fs: &str,
                    format: wgpu::TextureFormat,
                    blend: Option<wgpu::BlendState>,
                    depth: Option<(wgpu::CompareFunction, bool)>,
                    cull: Option<wgpu::Face>,
                    mesh: bool| {
            let buffers = [Some(mesh_layout.clone())];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &rmod,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers: if mesh { &buffers } else { &[] },
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: cull,
                    ..Default::default()
                },
                depth_stencil: depth.map(|(cmp, write)| wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(write),
                    depth_compare: Some(cmp),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &rmod,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        use wgpu::CompareFunction as Cmp;
        use wgpu::TextureFormat as F;
        let p_bg = pipe("bg", &layout0, "fs_tri", "bg_fs", HDR, None, None, None, false);
        let p_mesh_back = pipe(
            "mesh_back", &layout0, "mesh_vs", "mesh_fs", HDR, Some(premul), None,
            Some(wgpu::Face::Front), true,
        );
        let p_mesh_front = pipe(
            "mesh_front", &layout0, "mesh_vs", "mesh_fs", HDR, Some(premul),
            Some((Cmp::Less, true)), Some(wgpu::Face::Back), true,
        );
        let p_depth = pipe(
            "p_depth", &layout0, "particle_vs", "particle_depth_fs", F::R32Float, None,
            Some((Cmp::Less, true)), None, false,
        );
        let p_thick = pipe(
            "p_thick", &layout0, "particle_vs", "particle_thick_fs", F::Rg16Float,
            Some(additive), None, None, false,
        );
        let p_smooth_h =
            pipe("smooth_h", &layout1, "fs_tri", "smooth_h", F::R32Float, None, None, None, false);
        let p_smooth_v =
            pipe("smooth_v", &layout1, "fs_tri", "smooth_v", F::R32Float, None, None, None, false);
        let p_composite = pipe(
            "composite", &layout2, "fs_tri", "composite_fs", HDR, None,
            Some((Cmp::Always, true)), None, false,
        );
        let p_bubble = pipe(
            "bubbles", &layout1, "bubble_vs", "bubble_fs", HDR, Some(premul),
            Some((Cmp::Always, false)), None, false,
        );
        let p_tonemap =
            pipe("tonemap", &layout1, "fs_tri", "tonemap_fs", format, None, None, None, false);

        let mesh = bottle::build_mesh(&SHAPE, DESIGN_UNIT);
        let mesh_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh_vb"),
            contents: bytemuck::cast_slice(&mesh.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let mesh_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh_ib"),
            contents: bytemuck::cast_slice(&mesh.indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        let readback = Readback {
            bufs: (0..RB_SLOTS)
                .map(|_| {
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("readback"),
                        size: RB_BYTES,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    })
                })
                .collect(),
            state: (0..RB_SLOTS).map(|_| Arc::new(AtomicU8::new(0))).collect(),
            tags: vec![(FrameTag::default(), 0); RB_SLOTS],
        };
        let profiler = timestamps.then(|| Profiler {
            set: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: TS_COUNT,
            }),
            resolve: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ts_resolve"),
                size: TS_COUNT as u64 * 8,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            period_ns: queue.get_timestamp_period(),
            kernels: std::env::var_os("SHAKE_PROFILE").is_some(),
        });
        log::info!("GPU 타임스탬프 프로파일링: {}", if timestamps { "사용" } else { "지원 안 함" });

        let dummy = make_tex(&device, 1, 1, HDR, "dummy");
        let targets = make_targets(&device, &tex_bgl, &dummy, config.width, config.height);

        Self {
            window,
            surface,
            device,
            queue,
            srgb: config.format.is_srgb(),
            config,
            cam_buf,
            sim_buf,
            particle_buf,
            capacity,
            num_particles: 0,
            sim_bg,
            clear_grid,
            p2g,
            update_grid,
            g2p,
            stats_energy,
            bubble_spawn,
            bubble_update,
            volume,
            proj,
            stats_buf,
            bubble_buf,
            readback,
            profiler,
            sort,
            render_bg,
            tex_bgl,
            dummy,
            mesh_vb,
            mesh_ib,
            mesh_count: mesh.indices.len() as u32,
            p_bg,
            p_mesh_back,
            p_mesh_front,
            p_depth,
            p_thick,
            p_smooth_h,
            p_smooth_v,
            p_composite,
            p_bubble,
            p_tonemap,
            vol_bg,
            targets,
        }
    }

    pub fn resize(&mut self, w: u32, h: u32) {
        if w == 0 || h == 0 {
            return;
        }
        self.config.width = w;
        self.config.height = h;
        self.surface.configure(&self.device, &self.config);
        self.targets = make_targets(&self.device, &self.tex_bgl, &self.dummy, w, h);
    }

    /// 물을 새로 채운다.
    pub fn reset_particles(&mut self, fill: f32) {
        let pts = bottle::fill_particles(&sim_shape(), fill, SPACING, grid_center());
        let n = (pts.len() as u32).min(self.capacity);
        let mut data = vec![0f32; n as usize * 20];
        for (i, p) in pts.iter().take(n as usize).enumerate() {
            data[i * 20] = p.x;
            data[i * 20 + 1] = p.y;
            data[i * 20 + 2] = p.z;
            data[i * 20 + 7] = REST_DENSITY;
        }
        self.queue.write_buffer(&self.particle_buf, 0, bytemuck::cast_slice(&data));
        self.num_particles = n;
        let zeros = vec![0u8; (BCAP as u64 * BUBBLE_BYTES) as usize];
        self.queue.write_buffer(&self.bubble_buf, 0, &zeros);
    }

    /// 디버그: 입자 버퍼를 읽어 속도/밀도/높이 통계를 문자열로 (SHAKE_STATS=1)
    pub fn debug_stats(&self) -> String {
        let n = self.num_particles as u64;
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stats"),
            size: n * PARTICLE_BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.particle_buf, 0, &buf, 0, n * PARTICLE_BYTES);
        self.queue.submit([enc.finish()]);
        buf.map_async(wgpu::MapMode::Read, .., |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let Ok(data) = buf.get_mapped_range(..) else { return "stats: map failed".into() };
        let f: &[f32] = bytemuck::cast_slice(&data);
        let (mut sp, mut spmax, mut den, mut dmin, mut dmax, mut ymin, mut ymax, mut foam) =
            (0.0f64, 0.0f32, 0.0f64, f32::MAX, 0.0f32, f32::MAX, f32::MIN, 0.0f64);
        let mut nan = 0;
        for i in 0..n as usize {
            let q = &f[i * 20..i * 20 + 20];
            if !q[0].is_finite() || !q[4].is_finite() {
                nan += 1;
                continue;
            }
            let s = (q[4] * q[4] + q[5] * q[5] + q[6] * q[6]).sqrt();
            sp += s as f64;
            spmax = spmax.max(s);
            den += q[7] as f64;
            dmin = dmin.min(q[7]);
            dmax = dmax.max(q[7]);
            ymin = ymin.min(q[1]);
            ymax = ymax.max(q[1]);
            foam += q[3] as f64;
        }
        let k = n.max(1) as f64;
        format!(
            "speed avg {:.3} max {:.2} | density avg {:.2} min {:.2} max {:.2} | y {:.1}..{:.1} | foam avg {:.3} | nan {}",
            sp / k, spmax, den / k, dmin, dmax, ymin, ymax, foam / k, nan
        )
    }

    pub fn is_srgb(&self) -> bool {
        self.srgb
    }

    /// 한 프레임: 시뮬레이션 서브스텝 + 2차 입자 + 렌더링.
    /// 반환값은 몇 프레임 전에 요청한 GPU 통계(준비된 것이 있으면).
    pub fn frame(&mut self, cam: &CamU, sim: &SimU, opts: FrameOpts) -> Option<GpuStats> {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                return None;
            }
            _ => return None,
        };
        let view = frame.texture.create_view(&Default::default());

        self.queue.write_buffer(&self.cam_buf, 0, bytemuck::bytes_of(cam));
        self.queue.write_buffer(&self.sim_buf, 0, bytemuck::bytes_of(sim));
        self.queue
            .write_buffer(&self.stats_buf, 0, &[0u8; (STATS_CLEAR * 4) as usize]);

        // 이번 프레임 통계를 받을 빈 칸
        let slot = self.readback.state.iter().position(|s| s.load(Ordering::Acquire) == 0);
        let ts = |b: u32, e: u32| {
            self.profiler.as_ref().map(|p| wgpu::ComputePassTimestampWrites {
                query_set: &p.set,
                beginning_of_pass_write_index: Some(b),
                end_of_pass_write_index: Some(e),
            })
        };

        let mut enc = self.device.create_command_encoder(&Default::default());
        let n = self.num_particles;
        let parts = n.div_ceil(64);

        // ---------- 입자 정렬 ----------
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sort"),
                timestamp_writes: ts(0, 1),
            });
            if opts.sort && n > 0 {
                cpass.set_bind_group(0, &self.sort.bg, &[]);
                cpass.set_pipeline(&self.sort.clear);
                cpass.dispatch_workgroups(self.sort.nbins.div_ceil(64), 1, 1);
                cpass.set_pipeline(&self.sort.count);
                cpass.dispatch_workgroups(parts, 1, 1);
                cpass.set_pipeline(&self.sort.scan);
                cpass.dispatch_workgroups(1, 1, 1);
                cpass.set_pipeline(&self.sort.scatter);
                cpass.dispatch_workgroups(parts, 1, 1);
            }
        }
        if opts.sort && n > 0 {
            enc.copy_buffer_to_buffer(&self.sort.tmp, 0, &self.particle_buf, 0, n as u64 * PARTICLE_BYTES);
        }

        // ---------- 시뮬레이션 ----------
        let cells = (GX * GY * GZ).div_ceil(64);
        let kernels = self.profiler.as_ref().is_some_and(|p| p.kernels) && n > 0 && opts.substeps > 1;
        if kernels {
            // 첫 서브스텝: 커널마다 따로 패스를 열어 시간을 잰다
            let steps: [(&wgpu::ComputePipeline, u32); 4] = [
                (&self.clear_grid, cells),
                (&self.p2g, parts),
                (&self.update_grid, cells),
                (&self.g2p, parts),
            ];
            for (k, (pipe, groups)) in steps.into_iter().enumerate() {
                let k = k as u32;
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sim_kernel"),
                    timestamp_writes: ts(8 + 2 * k, 9 + 2 * k),
                });
                cpass.set_bind_group(0, &self.sim_bg, &[]);
                cpass.set_pipeline(pipe);
                cpass.dispatch_workgroups(groups, 1, 1);
            }
        }
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sim"),
                timestamp_writes: ts(2, 3),
            });
            cpass.set_bind_group(0, &self.sim_bg, &[]);
            if n > 0 {
                for _ in (kernels as u32)..opts.substeps {
                    cpass.set_pipeline(&self.clear_grid);
                    cpass.dispatch_workgroups(cells, 1, 1);
                    cpass.set_pipeline(&self.p2g);
                    cpass.dispatch_workgroups(parts, 1, 1);
                    cpass.set_pipeline(&self.update_grid);
                    cpass.dispatch_workgroups(cells, 1, 1);
                    if opts.proj_iters > 0 {
                        cpass.set_pipeline(&self.proj[0]);
                        cpass.dispatch_workgroups(cells, 1, 1);
                        for _ in 0..opts.proj_iters {
                            cpass.set_pipeline(&self.proj[1]);
                            cpass.dispatch_workgroups(cells, 1, 1);
                            cpass.set_pipeline(&self.proj[2]);
                            cpass.dispatch_workgroups(cells, 1, 1);
                        }
                        cpass.set_pipeline(&self.proj[3]);
                        cpass.dispatch_workgroups(cells, 1, 1);
                    }
                    cpass.set_pipeline(&self.g2p);
                    cpass.dispatch_workgroups(parts, 1, 1);
                }
            }
        }
        // ---------- 프레임당 한 번: 통계, 2차 입자, 볼륨 ----------
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("post"),
                timestamp_writes: ts(4, 5),
            });
            cpass.set_bind_group(0, &self.sim_bg, &[]);
            if n > 0 {
                cpass.set_pipeline(&self.stats_energy);
                cpass.dispatch_workgroups(parts, 1, 1);
                if opts.substeps > 0 && opts.quality.bubble_iters > 0 {
                    cpass.set_pipeline(&self.bubble_spawn);
                    cpass.dispatch_workgroups(parts, 1, 1);
                    cpass.set_pipeline(&self.bubble_update);
                    for _ in 0..opts.quality.bubble_iters {
                        cpass.dispatch_workgroups(BCAP / 64, 1, 1);
                    }
                }
                if opts.quality.raymarch_steps > 0 {
                    cpass.set_pipeline(&self.volume);
                    cpass.dispatch_workgroups(GX.div_ceil(4), GY.div_ceil(4), GZ.div_ceil(4));
                }
            }
        }

        let t = &self.targets;
        let black = wgpu::Color::BLACK;
        let rts = |i: u32, begin: bool| {
            self.profiler.as_ref().map(|p| wgpu::RenderPassTimestampWrites {
                query_set: &p.set,
                beginning_of_pass_write_index: begin.then_some(i),
                end_of_pass_write_index: (!begin).then_some(i),
            })
        };

        // 1~2. 배경 + 병 뒷면 → scene
        {
            let mut rp = begin(&mut enc, &t.scene, Some(black), None, "scene", rts(6, true));
            rp.set_bind_group(0, &self.render_bg, &[]);
            rp.set_pipeline(&self.p_bg);
            rp.draw(0..3, 0..1);
            rp.set_pipeline(&self.p_mesh_back);
            rp.set_vertex_buffer(0, self.mesh_vb.slice(..));
            rp.set_index_buffer(self.mesh_ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..self.mesh_count, 0, 0..1);
        }
        // 3. 입자 깊이
        {
            let far = wgpu::Color { r: 1e6, g: 0.0, b: 0.0, a: 0.0 };
            let mut rp = begin(&mut enc, &t.depth_a, Some(far), Some(&t.fluid_z), "depth", None);
            rp.set_bind_group(0, &self.render_bg, &[]);
            rp.set_pipeline(&self.p_depth);
            rp.draw(0..6, 0..n);
        }
        // 4. 두께 + 거품
        {
            let mut rp = begin(&mut enc, &t.thick, Some(black), None, "thick", None);
            rp.set_bind_group(0, &self.render_bg, &[]);
            rp.set_pipeline(&self.p_thick);
            rp.draw(0..6, 0..n);
        }
        // 5. 깊이 부드럽게 (가로/세로 반복)
        for _ in 0..opts.quality.smooth_passes {
            {
                let mut rp = begin(&mut enc, &t.depth_b, None, None, "smooth_h", None);
                rp.set_bind_group(0, &self.render_bg, &[]);
                rp.set_bind_group(1, &t.bg_smooth_h, &[]);
                rp.set_pipeline(&self.p_smooth_h);
                rp.draw(0..3, 0..1);
            }
            {
                let mut rp = begin(&mut enc, &t.depth_a, None, None, "smooth_v", None);
                rp.set_bind_group(0, &self.render_bg, &[]);
                rp.set_bind_group(1, &t.bg_smooth_v, &[]);
                rp.set_pipeline(&self.p_smooth_v);
                rp.draw(0..3, 0..1);
            }
        }
        // 6. 물 합성 + 7. 기포/거품 + 8. 병 앞면/뚜껑 → hdr
        {
            let mut rp = begin(&mut enc, &t.hdr, Some(black), Some(&t.main_z), "composite", None);
            rp.set_bind_group(0, &self.render_bg, &[]);
            rp.set_bind_group(1, &t.bg_composite, &[]);
            rp.set_bind_group(2, &self.vol_bg, &[]);
            rp.set_pipeline(&self.p_composite);
            rp.draw(0..3, 0..1);
            if opts.quality.bubble_iters > 0 {
                rp.set_bind_group(1, &t.bg_smooth_h, &[]);
                rp.set_pipeline(&self.p_bubble);
                rp.draw(0..6, 0..BCAP);
            }
            rp.set_pipeline(&self.p_mesh_front);
            rp.set_vertex_buffer(0, self.mesh_vb.slice(..));
            rp.set_index_buffer(self.mesh_ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..self.mesh_count, 0, 0..1);
        }
        // 9. 톤매핑 → 화면
        {
            let mut rp = begin(&mut enc, &view, Some(black), None, "tonemap", rts(7, false));
            rp.set_bind_group(0, &self.render_bg, &[]);
            rp.set_bind_group(1, &t.bg_tonemap, &[]);
            rp.set_pipeline(&self.p_tonemap);
            rp.draw(0..3, 0..1);
        }

        // 통계/타임스탬프를 읽기 버퍼로
        if let Some(i) = slot {
            enc.copy_buffer_to_buffer(&self.stats_buf, 0, &self.readback.bufs[i], 0, STATS_WORDS * 4);
            // 이번 프레임에 실제로 쓴 타임스탬프만 읽는다(안 쓴 쿼리는 읽지 않는다)
            let used = match &self.profiler {
                Some(_) if kernels => TS_COUNT,
                Some(_) => 8,
                None => 0,
            };
            if let Some(p) = &self.profiler {
                enc.resolve_query_set(&p.set, 0..used, &p.resolve, 0);
                enc.copy_buffer_to_buffer(
                    &p.resolve,
                    0,
                    &self.readback.bufs[i],
                    STATS_WORDS * 4,
                    used as u64 * 8,
                );
            }
            self.readback.tags[i] = (opts.tag, used);
        }

        let readback = opts
            .capture
            .filter(|_| self.config.usage.contains(wgpu::TextureUsages::COPY_SRC))
            .map(|path| {
                let (w, h) = (self.config.width, self.config.height);
                let row = (w * 4).div_ceil(256) * 256;
                let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("capture"),
                    size: row as u64 * h as u64,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                enc.copy_texture_to_buffer(
                    frame.texture.as_image_copy(),
                    wgpu::TexelCopyBufferInfo {
                        buffer: &buf,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(row),
                            rows_per_image: None,
                        },
                    },
                    wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                );
                (buf, row, w, h, path.to_path_buf())
            });

        self.queue.submit([enc.finish()]);
        self.window.pre_present_notify();
        self.queue.present(frame);

        if let Some(i) = slot {
            let st = self.readback.state[i].clone();
            st.store(1, Ordering::Release);
            self.readback.bufs[i].map_async(wgpu::MapMode::Read, .., move |r| {
                st.store(if r.is_ok() { 2 } else { 0 }, Ordering::Release);
            });
        }

        if let Some((buf, row, w, h, path)) = readback {
            buf.map_async(wgpu::MapMode::Read, .., |_| {});
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            if let Ok(data) = buf.get_mapped_range(..) {
                let bgra = matches!(
                    self.config.format,
                    wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
                );
                let mut rgba = Vec::with_capacity((w * h * 4) as usize);
                for y in 0..h {
                    let line = &data[(y * row) as usize..(y * row + w * 4) as usize];
                    for px in line.chunks_exact(4) {
                        if bgra {
                            rgba.extend_from_slice(&[px[2], px[1], px[0], 255]);
                        } else {
                            rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
                        }
                    }
                }
                drop(data);
                if let Err(e) = save_png(&path, w, h, &rgba) {
                    log::error!("스크린샷 저장 실패: {e}");
                } else {
                    log::info!("스크린샷 저장: {}", path.display());
                }
            } else {
                log::error!("스크린샷 버퍼를 읽지 못했습니다");
            }
        }

        let _ = self.device.poll(wgpu::PollType::Poll);
        self.take_stats()
    }

    /// 준비된 통계 중 가장 오래된 것 하나를 꺼낸다(나머지는 다음 프레임에).
    fn take_stats(&mut self) -> Option<GpuStats> {
        let i = (0..RB_SLOTS).find(|&i| self.readback.state[i].load(Ordering::Acquire) == 2)?;
        let buf = &self.readback.bufs[i];
        let (tag, used) = self.readback.tags[i];
        let mut out = GpuStats { tag, ..Default::default() };
        if let Ok(data) = buf.get_mapped_range(..) {
            let w: &[i32] = bytemuck::cast_slice(&data[..(STATS_WORDS * 4) as usize]);
            out.energy = w[0] as f32 / 16.0;
            out.wall_impulse = Vec3::new(w[1] as f32, w[2] as f32, w[3] as f32) / 32.0;
            out.impact = w[4] as f32 / 32.0;
            out.spawned = [w[5] as u32, w[6] as u32, w[7] as u32];
            if used >= 8 && let Some(p) = &self.profiler {
                let t: &[u64] = bytemuck::cast_slice(&data[(STATS_WORDS * 4) as usize..]);
                let ms = |a: usize, b: usize| {
                    (t[b].wrapping_sub(t[a]) as f64 * p.period_ns as f64 / 1e6) as f32
                };
                let ok = |v: f32| if v.is_finite() && v >= 0.0 && v < 1000.0 { v } else { 0.0 };
                let k = if used >= 16 {
                    [ok(ms(8, 9)), ok(ms(10, 11)), ok(ms(12, 13)), ok(ms(14, 15))]
                } else {
                    [0.0; 4]
                };
                // 따로 잰 첫 서브스텝도 시뮬레이션 시간에 넣는다
                let sim = ok(ms(2, 3)) + k.iter().sum::<f32>();
                out.gpu_ms = Some([ok(ms(0, 1)), sim, ok(ms(4, 5)), ok(ms(6, 7))]);
                if used >= 16 {
                    out.kernel_ms = Some(k);
                }
            }
        }
        buf.unmap();
        self.readback.state[i].store(0, Ordering::Release);
        Some(out)
    }
}

fn save_png(path: &std::path::Path, w: u32, h: u32, rgba: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut enc = png::Encoder::new(file, w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(rgba)?;
    Ok(())
}

fn buf_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BufferBindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

fn make_tex(
    device: &wgpu::Device,
    w: u32,
    h: u32,
    format: wgpu::TextureFormat,
    label: &str,
) -> wgpu::TextureView {
    let usage = if format == DEPTH {
        wgpu::TextureUsages::RENDER_ATTACHMENT
    } else {
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
    };
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

fn make_targets(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    dummy: &wgpu::TextureView,
    w: u32,
    h: u32,
) -> Targets {
    use wgpu::TextureFormat as F;
    let scene = make_tex(device, w, h, HDR, "scene");
    let hdr = make_tex(device, w, h, HDR, "hdr");
    let depth_a = make_tex(device, w, h, F::R32Float, "depth_a");
    let depth_b = make_tex(device, w, h, F::R32Float, "depth_b");
    let thick = make_tex(device, w, h, F::Rg16Float, "thick");
    let fluid_z = make_tex(device, w, h, DEPTH, "fluid_z");
    let main_z = make_tex(device, w, h, DEPTH, "main_z");
    let bg = |views: [&wgpu::TextureView; 4]| {
        let entries: Vec<wgpu::BindGroupEntry> = views
            .iter()
            .enumerate()
            .map(|(i, v)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: wgpu::BindingResource::TextureView(v),
            })
            .collect();
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: bgl,
            entries: &entries,
        })
    };
    let bg_smooth_h = bg([&depth_a, dummy, dummy, dummy]);
    let bg_smooth_v = bg([&depth_b, dummy, dummy, dummy]);
    let bg_composite = bg([&depth_a, &thick, &scene, dummy]);
    let bg_tonemap = bg([&hdr, dummy, dummy, dummy]);
    Targets {
        scene,
        hdr,
        depth_a,
        depth_b,
        thick,
        fluid_z,
        main_z,
        bg_smooth_h,
        bg_smooth_v,
        bg_composite,
        bg_tonemap,
    }
}

fn begin<'a>(
    enc: &'a mut wgpu::CommandEncoder,
    view: &'a wgpu::TextureView,
    clear: Option<wgpu::Color>,
    depth: Option<&'a wgpu::TextureView>,
    label: &str,
    timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'a>>,
) -> wgpu::RenderPass<'a> {
    enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: match clear {
                    Some(c) => wgpu::LoadOp::Clear(c),
                    None => wgpu::LoadOp::Load,
                },
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: depth.map(|z| wgpu::RenderPassDepthStencilAttachment {
            view: z,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.0),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}
