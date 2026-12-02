//! 물소리 합성. 녹음 파일 없이 시뮬레이션 통계로 실시간으로 만든다.
//!
//! - 출렁임: 물의 운동에너지에 따라 크기와 밝기가 바뀌는 저역 잡음
//! - 철썩: 물이 벽에 부딪힌 세기(벽이 없앤 법선 운동량)로 울리는 대역 잡음
//! - 기포: 물속에 새로 생긴 기포마다 Minnaert 공명(f ≈ 3.26 / 반지름 Hz)으로 "퐁" 소리,
//!   감쇠와 음정 상승은 van den Doel(2005)의 식
//! - 거품: 수면 거품이 생길 때 지글거리는 고역 잡음
//!
//! 메인 스레드는 원자 변수로 목표값만 넘기고, 오디오 스레드가 샘플마다 부드럽게 따라간다.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SizedSample};

#[derive(Default)]
pub struct Shared {
    slosh: AtomicU32,
    splash: AtomicU32,
    fizz: AtomicU32,
    bubbles: AtomicU32,
    pub muted: AtomicBool,
}

impl Shared {
    /// 0..1 범위의 출렁임, 철썩, 지글거림 세기
    pub fn set_levels(&self, slosh: f32, splash: f32, fizz: f32) {
        self.slosh.store(slosh.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
        self.splash.store(splash.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
        self.fizz.store(fizz.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }

    /// 기포 소리 n개 요청
    pub fn add_bubbles(&self, n: u32) {
        let cur = self.bubbles.load(Ordering::Relaxed);
        // 너무 많이 쌓이지 않게(소리가 뭉개진다)
        if cur < 64 {
            self.bubbles.fetch_add(n.min(64 - cur), Ordering::Relaxed);
        }
    }
}

pub struct Audio {
    _stream: Option<cpal::Stream>,
    pub shared: Arc<Shared>,
}

impl Audio {
    pub fn new() -> Self {
        let shared = Arc::new(Shared::default());
        let stream = match start(shared.clone()) {
            Ok(s) => Some(s),
            Err(e) => {
                log::warn!("소리를 켤 수 없습니다: {e}");
                None
            }
        };
        Self { _stream: stream, shared }
    }
}

fn start(shared: Arc<Shared>) -> Result<cpal::Stream, Box<dyn std::error::Error>> {
    let host = cpal::default_host();
    let device = host.default_output_device().ok_or("출력 장치가 없습니다")?;
    let cfg = device.default_output_config()?;
    let format = cfg.sample_format();
    let config: cpal::StreamConfig = cfg.into();
    log::info!("소리 출력: {} Hz, {}채널, {format:?}", config.sample_rate, config.channels);
    match format {
        cpal::SampleFormat::F32 => build::<f32>(&device, config, shared),
        cpal::SampleFormat::I16 => build::<i16>(&device, config, shared),
        cpal::SampleFormat::I32 => build::<i32>(&device, config, shared),
        cpal::SampleFormat::U16 => build::<u16>(&device, config, shared),
        other => Err(format!("지원하지 않는 샘플 형식: {other:?}").into()),
    }
}

fn build<T: SizedSample + FromSample<f32>>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    shared: Arc<Shared>,
) -> Result<cpal::Stream, Box<dyn std::error::Error>> {
    let channels = config.channels as usize;
    let mut synth = Synth::new(config.sample_rate as f32, shared);
    let stream = device.build_output_stream(
        config,
        move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
            synth.begin_block(data.len() / channels.max(1));
            for frame in data.chunks_mut(channels) {
                let (l, r) = synth.next();
                for (c, s) in frame.iter_mut().enumerate() {
                    *s = T::from_sample(if c % 2 == 0 { l } else { r });
                }
            }
        },
        |e| log::warn!("오디오 오류: {e}"),
        None,
    )?;
    stream.play()?;
    Ok(stream)
}

/// 상태 변수 필터(대역 통과/저역 통과)
#[derive(Default, Clone, Copy)]
struct Svf {
    lp: f32,
    bp: f32,
}

impl Svf {
    fn run(&mut self, x: f32, f: f32, q: f32) -> (f32, f32) {
        // f = 2 sin(π fc / sr)
        let hp = x - self.lp - q * self.bp;
        self.bp += f * hp;
        self.lp += f * self.bp;
        (self.lp, self.bp)
    }
}

#[derive(Clone, Copy)]
struct Voice {
    phase: f32,
    freq: f32,
    amp: f32,
    decay: f32, // 샘플당 곱
    chirp: f32, // 샘플당 주파수 증가율
    pan: f32,
    t: f32,
}

struct Synth {
    sr: f32,
    shared: Arc<Shared>,
    rng: u32,
    slosh: f32,
    splash: f32,
    fizz: f32,
    lp1: f32,
    lp2: f32,
    glug: Svf,
    splash_f: Svf,
    fizz_hp: f32,
    fizz_prev: f32,
    crackle: f32,
    voices: Vec<Voice>,
    pending: u32,
    block_left: u32,
    out_lp: (f32, f32),
    targets: (f32, f32, f32, bool),
}

impl Synth {
    fn new(sr: f32, shared: Arc<Shared>) -> Self {
        Self {
            sr,
            shared,
            rng: 0x1234_5678,
            slosh: 0.0,
            splash: 0.0,
            fizz: 0.0,
            lp1: 0.0,
            lp2: 0.0,
            glug: Svf::default(),
            splash_f: Svf::default(),
            fizz_hp: 0.0,
            fizz_prev: 0.0,
            crackle: 0.0,
            voices: Vec::with_capacity(48),
            pending: 0,
            block_left: 1,
            out_lp: (0.0, 0.0),
            targets: (0.0, 0.0, 0.0, false),
        }
    }

    fn rand(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        (self.rng >> 8) as f32 / 16_777_216.0
    }

    fn noise(&mut self) -> f32 {
        self.rand() * 2.0 - 1.0
    }

    fn begin_block(&mut self, frames: usize) {
        let s = &self.shared;
        self.targets = (
            f32::from_bits(s.slosh.load(Ordering::Relaxed)),
            f32::from_bits(s.splash.load(Ordering::Relaxed)),
            f32::from_bits(s.fizz.load(Ordering::Relaxed)),
            s.muted.load(Ordering::Relaxed),
        );
        self.pending += s.bubbles.swap(0, Ordering::Relaxed);
        self.block_left = frames.max(1) as u32;
    }

    fn spawn_bubble(&mut self) {
        if self.voices.len() >= 48 {
            return;
        }
        // 반지름 0.4~4 mm, 작은 기포가 훨씬 많다
        let u = self.rand();
        let r_mm = 0.4 + 3.6 * u * u * u;
        let f0 = 3.26 / (r_mm * 1e-3);
        let f0 = f0.min(self.sr * 0.4);
        // van den Doel: 감쇠 d = 0.043 f + 0.0014 f^1.5, 음정은 f(t) = f0 (1 + ξ d t)
        let d = 0.043 * f0 + 0.0014 * f0.powf(1.5);
        let amp = (0.05 + 0.1 * self.rand()) * (r_mm / 4.0).sqrt();
        let pan = self.rand() * 0.6 + 0.2;
        self.voices.push(Voice {
            phase: 0.0,
            freq: f0,
            amp,
            decay: (-d / self.sr).exp(),
            chirp: 0.1 * d * f0 / self.sr,
            pan,
            t: 0.0,
        });
    }

    fn next(&mut self) -> (f32, f32) {
        let (ts, tsp, tf, muted) = self.targets;
        // 목표값을 부드럽게 따라간다(약 30 ms), 철썩은 빨리 올라가고 천천히 줄어든다
        let k = 1.0 - (-1.0 / (0.03 * self.sr)).exp();
        self.slosh += (ts - self.slosh) * k;
        let ks = if tsp > self.splash { 1.0 - (-1.0 / (0.004 * self.sr)).exp() } else { k * 0.5 };
        self.splash += (tsp - self.splash) * ks;
        self.fizz += (tf - self.fizz) * k;

        // 이 블록 안에 남은 기포 소리를 고르게 흩뿌린다
        if self.pending > 0 && self.rand() * self.block_left as f32 <= self.pending as f32 {
            self.pending -= 1;
            self.spawn_bubble();
        }
        self.block_left = self.block_left.saturating_sub(1).max(1);

        let two_pi = std::f32::consts::TAU;
        // 출렁임: 세기에 따라 차단 주파수가 올라가는 저역 잡음 + 낮은 "꿀렁" 공명
        let n = self.noise();
        let fc = 120.0 + 900.0 * self.slosh;
        let a = 1.0 - (-two_pi * fc / self.sr).exp();
        self.lp1 += (n - self.lp1) * a;
        self.lp2 += (self.lp1 - self.lp2) * a;
        let gf = 2.0 * (std::f32::consts::PI * (140.0 + 120.0 * self.slosh) / self.sr).sin();
        let (_, glug) = self.glug.run(n, gf, 0.25);
        let slosh = (self.lp2 * 2.2 + glug * 0.08) * self.slosh;

        // 철썩: 1~3 kHz 대역 잡음
        let n2 = self.noise();
        let sf = 2.0 * (std::f32::consts::PI * (900.0 + 1800.0 * self.splash) / self.sr).sin();
        let (_, bp) = self.splash_f.run(n2, sf, 0.9);
        let splash = bp * self.splash * 0.9;

        // 거품: 드문드문 튀는 작은 딸깍임을 고역 통과
        if self.rand() < self.fizz * 0.03 {
            self.crackle += self.noise() * 0.6;
        }
        self.crackle *= 0.6;
        let hp = self.crackle - self.fizz_prev + 0.92 * self.fizz_hp;
        self.fizz_prev = self.crackle;
        self.fizz_hp = hp;
        let fizz = hp * 0.25;

        // 기포 공명
        let (mut bl, mut br) = (0.0, 0.0);
        let sr = self.sr;
        self.voices.retain_mut(|v| {
            // 아주 짧은 시작(딸깍 방지)
            let env = v.amp * (v.t * sr / 24.0).min(1.0);
            let s = (v.phase * two_pi).sin() * env;
            bl += s * (1.0 - v.pan);
            br += s * v.pan;
            v.phase = (v.phase + v.freq / sr).fract();
            v.freq += v.chirp;
            v.amp *= v.decay;
            v.t += 1.0 / sr;
            v.amp > 1e-4
        });

        let mono = slosh + splash;
        let mut l = mono + fizz * 0.8 + bl;
        let mut r = mono + fizz * 1.2 + br;
        // 닫힌 병 안의 소리: 살짝 먹먹하게(약 7 kHz 저역 통과)
        let b = 1.0 - (-two_pi * 7000.0 / sr).exp();
        self.out_lp.0 += (l - self.out_lp.0) * b;
        self.out_lp.1 += (r - self.out_lp.1) * b;
        l = self.out_lp.0;
        r = self.out_lp.1;
        if muted {
            return (0.0, 0.0);
        }
        let g = 0.7;
        ((l * g).tanh(), (r * g).tanh())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 소리를 직접 들을 수 없으니, 세게 흔들 때와 조용할 때의 출력이 유한하고 범위 안이며 소리가 나는지 본다.
    #[test]
    fn synth_output_is_sane() {
        let shared = Arc::new(Shared::default());
        let mut s = Synth::new(48_000.0, shared.clone());
        let mut run = |slosh: f32, splash: f32, fizz: f32, bubbles: u32| {
            shared.set_levels(slosh, splash, fizz);
            shared.add_bubbles(bubbles);
            let (mut peak, mut rms) = (0.0f32, 0.0f64);
            for _ in 0..48 {
                s.begin_block(1000);
                for _ in 0..1000 {
                    let (l, r) = s.next();
                    assert!(l.is_finite() && r.is_finite());
                    peak = peak.max(l.abs()).max(r.abs());
                    rms += (l * l) as f64;
                }
            }
            (peak, (rms / 48_000.0).sqrt())
        };
        let (quiet_peak, quiet_rms) = run(0.0, 0.0, 0.0, 0);
        let (loud_peak, loud_rms) = run(1.0, 1.0, 1.0, 40);
        println!("quiet peak {quiet_peak:.4} rms {quiet_rms:.4} | loud peak {loud_peak:.3} rms {loud_rms:.3}");
        assert!(quiet_peak < 0.01, "가만히 있을 때는 거의 무음이어야 한다");
        assert!(loud_peak <= 1.0 && loud_rms > 0.02, "세게 흔들면 소리가 나야 한다");
    }
}
