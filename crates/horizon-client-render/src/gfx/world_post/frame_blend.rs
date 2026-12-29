//! Two-frame exposure for the world only. At native resolution use the window
//! depth, not another scaled-world depth. At other scales reuse the world colour
//! as one slot. With TAA both slots already exist, at the resolved size.
use super::{Post, post_pipeline};
use crate::gfx::Frame;
use glam::DVec3;
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
struct View {
    at: Instant,
    camera: DVec3,
    yaw: f32,
    pitch: f32,
    fov: f32,
    first_person: bool,
    nether: bool,
    end: bool,
}

impl View {
    fn follows(self, last: Self) -> bool {
        // Keep a single missed 60 Hz refresh, but not a loading or resume gap.
        let yaw = (self.yaw - last.yaw).abs() % 360.0;
        self.at.saturating_duration_since(last.at) <= Duration::from_millis(50)
            && self.first_person == last.first_person
            && self.nether == last.nether
            && self.end == last.end
            && self.camera.distance_squared(last.camera) <= 4.0
            && yaw.min(360.0 - yaw) <= 15.0
            && (self.pitch - last.pitch).abs() <= 15.0
            && (self.fov - last.fov).abs() <= 8.0
    }
}

#[derive(Clone, Copy, PartialEq)]
struct Config {
    percent: u32,
    fxaa: bool,
    sharpen: Option<f32>,
}

pub(super) struct Blend {
    config: Config,
    kernel: Option<Kernel>,
    targets: Option<Targets>,
    no_room: bool,
    previous: Option<View>,
    current: usize,
    mix: bool,
}

struct Kernel {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

struct Targets {
    colors: [wgpu::TextureView; 2],
    groups: [wgpu::BindGroup; 2],
    // For the first unblended frame. TAA uses its regular show group instead.
    seed: Option<wgpu::BindGroup>,
}

// Only for creation, never per draw. A failed optional effect must not trigger
// the scaled world's lower-resolution fallback or retry on every frame.
fn optional<T>(device: &wgpu::Device, make: impl FnOnce() -> T) -> Option<T> {
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let result = make();
    let error = pollster::block_on(memory.pop())
        .or(pollster::block_on(internal.pop()))
        .or(pollster::block_on(validation.pop()));
    if let Some(error) = error {
        log::warn!("Horizon renderer: frame blending unavailable ({error})");
        return None;
    }
    Some(result)
}

impl Kernel {
    fn new(post: &Post, device: &wgpu::Device, config: Config) -> Self {
        let texture = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Horizon frame blend"),
            entries: &[
                texture(0),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                texture(2),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Horizon frame blend"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let entry = if config.fxaa {
            "fs_blend_fxaa"
        } else if config.sharpen.is_some() {
            "fs_blend_sharpen"
        } else {
            "fs_blend"
        };
        let constants = [
            ("previous_share", f64::from(config.percent) / 100.0),
            ("sharpness", f64::from(config.sharpen.unwrap_or_default())),
        ];
        let pipeline = post_pipeline(
            device,
            &post.shader,
            &pipeline_layout,
            post.format,
            entry,
            &constants[..if config.sharpen.is_some() { 2 } else { 1 }],
        );
        Self { layout, pipeline }
    }

    fn targets(&self, post: &Post, device: &wgpu::Device, window: [u32; 2]) -> Targets {
        let [width, height] = post.size().unwrap_or(window);
        let make = || {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("Horizon frame blend world"),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: post.format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let colors = match &post.target {
            Some(t) => match &t.taa {
                Some(taa) => taa.history.clone(),
                None => [t.color.clone(), make()],
            },
            None => [make(), make()],
        };
        let groups = [0, 1].map(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Horizon frame blend"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&colors[i]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&post.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&colors[1 - i]),
                    },
                ],
            })
        });
        let seed = (!post.taa_on).then(|| post.bind(device, &colors[0]));
        Targets {
            colors,
            groups,
            seed,
        }
    }
}

impl Post {
    /// Compile only on an actual setting change, outside the world draw loop.
    pub(in crate::gfx) fn set_frame_blending(&mut self, device: &wgpu::Device, percent: u32) {
        if percent == 0 || !crate::graphics::FRAME_BLENDING.contains(&percent) {
            self.blend = None;
            return;
        }
        let config = Config {
            percent,
            fxaa: self.antialias,
            sharpen: (self.taa && self.upscale > 1.0).then_some(self.sharpness),
        };
        if self.blend.as_ref().is_some_and(|b| b.config == config) {
            return;
        }
        self.blend = None;
        let kernel = optional(device, || Kernel::new(self, device, config));
        self.blend = Some(Box::new(Blend {
            config,
            kernel,
            targets: None,
            no_room: false,
            previous: None,
            current: 0,
            mix: false,
        }));
    }

    pub(in crate::gfx) fn interrupt_blend(&mut self) {
        if let Some(b) = &mut self.blend {
            b.previous = None;
            b.mix = false;
        }
    }

    pub(in crate::gfx) fn release_blend_targets(&mut self) {
        self.interrupt_blend();
        if let Some(b) = &mut self.blend {
            b.targets = None;
            b.no_room = false;
        }
    }

    /// A replacement for the world's colour attachment only. TAA keeps drawing
    /// into its own input and blends its two resolved frames in finish().
    pub(in crate::gfx) fn prepare_blend(
        &mut self,
        device: &wgpu::Device,
        window: [u32; 2],
        frame: &Frame<'_>,
        at: Instant,
        eligible: bool,
    ) -> Option<wgpu::TextureView> {
        self.blend.as_ref()?;
        if !eligible {
            self.interrupt_blend();
            return None;
        }
        let view = View {
            at,
            camera: frame.camera,
            yaw: frame.yaw,
            pitch: frame.pitch,
            fov: frame.fov_degrees,
            first_person: frame.first_person,
            nether: frame.nether_lighting,
            end: frame.end_sky,
        };
        self.begin_exposure(device, window, view)
    }

    fn begin_exposure(
        &mut self,
        device: &wgpu::Device,
        window: [u32; 2],
        view: View,
    ) -> Option<wgpu::TextureView> {
        let b = self.blend.as_ref()?;
        let kernel = b.kernel.as_ref()?;
        if b.no_room || self.taa != self.taa_on || (self.taa_on && self.taa_frame().is_none()) {
            self.interrupt_blend();
            return None;
        }
        if b.targets.is_none() {
            let targets = optional(device, || kernel.targets(self, device, window));
            let b = self.blend.as_mut()?;
            b.no_room = targets.is_none();
            b.targets = targets;
        }
        let b = self.blend.as_mut()?;
        let targets = b.targets.as_ref()?;
        b.mix = b.previous.replace(view).is_some_and(|last| view.follows(last));
        if self.taa_on {
            b.mix &= self.taa_this_frame.jitter[2] < 0.5;
            b.current = (self.taa_frame % 2) as usize;
            None
        } else {
            b.current = if b.mix { 1 - b.current } else { 0 };
            Some(targets.colors[b.current].clone())
        }
    }

    pub(super) fn blend_draw(&self) -> Option<(&wgpu::BindGroup, &wgpu::RenderPipeline)> {
        let b = self.blend.as_ref()?;
        b.previous?;
        let targets = b.targets.as_ref()?;
        if b.mix {
            Some((&targets.groups[b.current], &b.kernel.as_ref()?.pipeline))
        } else {
            let pipeline = if self.antialias {
                &self.fxaa
            } else {
                &self.copy
            };
            Some((targets.seed.as_ref()?, pipeline))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx::{test_gpu, upload::Uploads};

    fn view(at: Instant) -> View {
        View {
            at,
            camera: DVec3::ZERO,
            yaw: 359.0,
            pitch: 0.0,
            fov: 70.0,
            first_person: true,
            nether: false,
            end: false,
        }
    }

    #[test]
    fn keeps_a_missed_refresh_but_rejects_a_camera_cut_or_resume() {
        let last = view(Instant::now());
        let mut next = view(last.at + Duration::from_millis(34));
        next.yaw = 1.0;
        assert!(next.follows(last));
        for cut in [
            View { yaw: 90.0, ..next },
            View { fov: 30.0, ..next },
            View { nether: true, ..next },
            View { first_person: false, ..next },
            View { camera: DVec3::X * 12.0, ..next },
            view(last.at + Duration::from_millis(100)),
        ] {
            assert!(!cut.follows(last));
        }
    }

    #[test]
    fn display_uses_only_the_last_raw_world_and_restarts_cleanly() {
        let _gpu = test_gpu::lock();
        let Some((_adapter, device, queue)) = test_gpu::optional_device() else {
            eprintln!("Frame blending skipped: no test device");
            return;
        };
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let mut post = Post::new(&device, format);
        let mut uploads = Uploads::new(&device);
        let size = wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        };
        let output = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let screen = output.create_view(&Default::default());
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4 * 256,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        let at = Instant::now();
        let window = [1, 1];
        assert!(post.begin_exposure(&device, window, view(at)).is_none());
        post.set_frame_blending(&device, 20);
        for (i, rgb) in [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ]
        .into_iter()
        .enumerate()
        {
            if i == 3 {
                post.interrupt_blend();
            }
            let stamp = view(at + Duration::from_millis(i as u64 * 16));
            assert!(post.prepare(&device, window, false, false).is_none());
            let color = post.begin_exposure(&device, window, stamp).unwrap();
            let [r, g, b] = rgb;
            drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            }));
            post.finish(&mut uploads, &mut encoder, &screen, None);
            encoder.copy_texture_to_buffer(
                output.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: i as u64 * 256,
                        bytes_per_row: Some(256),
                        rows_per_image: None,
                    },
                },
                size,
            );
        }
        uploads.finish(&encoder);
        queue.submit([encoder.finish()]);
        readback.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let bytes = readback.get_mapped_range(..).unwrap();
        assert_eq!(&bytes[..4], &[255, 0, 0, 255]);
        assert_eq!(&bytes[256..260], &[51, 204, 0, 255]);
        // No red from two frames ago, even with all four frames in one submit.
        assert_eq!(&bytes[512..516], &[0, 51, 204, 255]);
        assert_eq!(&bytes[768..772], &[255, 255, 255, 255]);
        post.set_frame_blending(&device, 0);
        assert!(post.begin_exposure(&device, window, view(at)).is_none());
    }
}
