// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::Arc;

use clap::Parser;
use eframe::egui;

use crate::error::VizResult;
use crate::ui_tokens;
use crate::warp_refine_app::{
    HostFactory, LoadProgress, WarpRefineOutput, WarpRefinePanel, WarpRefineRequest,
};

const SCREENSHOT_MIN_FRAMES: u32 = 20;
const SCREENSHOT_TIMEOUT_FRAMES: u32 = 3000;

#[derive(Parser, Debug)]
#[command(
    name = "dbs-localizer refine-normalization",
    about = "Refine normalization view of one subject, opened from a request file (specs/19 §9)"
)]
struct Args {
    request: PathBuf,
}

pub fn run_from_args(args: impl IntoIterator<Item = String>) -> i32 {
    run_from_args_with(args, None)
}

pub fn run_from_args_with(
    args: impl IntoIterator<Item = String>,
    hosts: Option<HostFactory>,
) -> i32 {
    let args = Args::parse_from(
        std::iter::once("dbs-localizer refine-normalization".to_owned()).chain(args),
    );
    let req = WarpRefineRequest::from_path(&args.request).map_err(|e| {
        let msg = e.to_string();
        eprintln!("dbs-localizer: {msg}");
        msg
    });
    let screenshot = std::env::var_os("DBSLOC_APP_SCREENSHOT_PNG")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from);
    let title = match &req {
        Ok(r) => format!("Refine normalization · sub-{}", r.subj_id),
        Err(_) => "Refine normalization".to_owned(),
    };
    let failed = Arc::new(AtomicBool::new(false));
    let failed_shell = Arc::clone(&failed);
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(title)
            .with_icon(crate::brand::window_icon())
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([900.0, 600.0]),
        persist_window: false,
        wgpu_options: crate::gpu_setup::native_wgpu_configuration(),
        ..Default::default()
    };
    let result = eframe::run_native(
        "dbsloc_warp_refine",
        options,
        Box::new(move |cc| {
            crate::brand::install_fonts(&cc.egui_ctx);
            crate::brand::apply_theme(&cc.egui_ctx);
            Ok(Box::new(Shell::start(
                req,
                hosts,
                screenshot,
                failed_shell,
                &cc.egui_ctx,
            )) as Box<dyn eframe::App>)
        }),
    );
    match result {
        Ok(()) if failed.load(Ordering::Acquire) => 1,
        Ok(()) => 0,
        Err(e) => {
            eprintln!("dbs-localizer: {e}");
            1
        }
    }
}

enum State {
    Loading(Receiver<VizResult<WarpRefinePanel>>),
    Ready(Box<WarpRefinePanel>),
    Failed(String),
}

struct Shell {
    state: State,
    progress: Arc<LoadProgress>,
    screenshot: Option<PathBuf>,
    failed: Arc<AtomicBool>,
    frames: u32,
    settled_frames: u32,
    requested: bool,
}

impl Shell {
    fn start(
        req: Result<WarpRefineRequest, String>,
        hosts: Option<HostFactory>,
        screenshot: Option<PathBuf>,
        failed: Arc<AtomicBool>,
        ctx: &egui::Context,
    ) -> Self {
        let progress = Arc::new(LoadProgress::default());
        let req = match req {
            Ok(r) => r,
            Err(msg) => {
                return Self {
                    state: State::Failed(msg),
                    progress,
                    screenshot,
                    failed,
                    frames: 0,
                    settled_frames: 0,
                    requested: false,
                }
            }
        };
        let (tx, rx) = channel();
        let p = Arc::clone(&progress);
        let ctx = ctx.clone();
        let host = hosts.as_ref().and_then(|f| f(&req));
        std::thread::spawn(move || {
            let loaded = WarpRefinePanel::load(req, &p).map(|mut panel| {
                panel.set_host(host);
                panel
            });
            let _ = tx.send(loaded);
            ctx.request_repaint();
        });
        Self {
            state: State::Loading(rx),
            progress,
            screenshot,
            failed,
            frames: 0,
            settled_frames: 0,
            requested: false,
        }
    }

    fn screenshot_hook(&mut self, ctx: &egui::Context) {
        let Some(path) = self.screenshot.clone() else {
            return;
        };
        self.frames += 1;
        ctx.request_repaint();
        let settled = match &self.state {
            State::Ready(p) => p.is_settled(),
            State::Failed(_) => true,
            State::Loading(_) => false,
        };
        if settled {
            self.settled_frames += 1;
        } else {
            self.settled_frames = 0;
        }
        if !self.requested
            && ((self.settled_frames >= 5 && self.frames >= SCREENSHOT_MIN_FRAMES)
                || self.frames >= SCREENSHOT_TIMEOUT_FRAMES)
        {
            self.requested = true;
            if let State::Failed(msg) = &self.state {
                eprintln!("dbs-localizer: refine-normalization: {msg}");
                self.failed.store(true, Ordering::Release);
            }
            if let State::Ready(p) = &self.state {
                if let Some(f) = p.fit_summary() {
                    eprintln!(
                        "dbs-localizer: refine-normalization: fit {:.1} ms, {} landmarks",
                        f.seconds * 1000.0,
                        f.landmarks
                    );
                }
                eprintln!(
                    "dbs-localizer: refine-normalization: {} · {}",
                    p.status_text(),
                    p.timing_text()
                );
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
            return;
        }
        let mut image = None;
        ctx.input(|i| {
            for ev in &i.events {
                if let egui::Event::Screenshot { image: img, .. } = ev {
                    image = Some(Arc::clone(img));
                }
            }
        });
        if let Some(img) = image {
            match crate::save_color_image(&img, &path) {
                Ok(()) => eprintln!("dbs-localizer: wrote {}", path.display()),
                Err(e) => {
                    eprintln!("dbs-localizer: {e}");
                    self.failed.store(true, Ordering::Release);
                }
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}

impl eframe::App for Shell {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        if let State::Loading(rx) = &self.state {
            match rx.try_recv() {
                Ok(Ok(panel)) => self.state = State::Ready(Box::new(panel)),
                Ok(Err(e)) => self.state = State::Failed(e.to_string()),
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => {
                    self.state = State::Failed("loading stopped unexpectedly".into())
                }
            }
        }
        match &mut self.state {
            State::Loading(_) => {
                let (done, total, item) = self.progress.snapshot();
                egui::CentralPanel::default().show(ui, |ui| {
                    ui.vertical_centered(|ui| {
                        ui.add_space(ui.available_height() * 0.4);
                        ui.label(format!("Loading {item} ({done} / {total})"));
                        ui.add(
                            egui::ProgressBar::new(done as f32 / total as f32)
                                .desired_width(ui.available_width() * 0.5),
                        );
                    });
                });
                ctx.request_repaint_after(std::time::Duration::from_millis(100));
            }
            State::Ready(panel) => {
                if panel.is_saving() && ctx.input(|i| i.viewport().close_requested()) {
                    ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                }
                let out = panel.show(ui);
                print_output(&out);
            }
            State::Failed(msg) => {
                let pal = ui_tokens::palette_for(ui);
                let msg = msg.clone();
                egui::CentralPanel::default().show(ui, |_| {});
                let em = ui.text_style_height(&egui::TextStyle::Body);
                egui::Window::new("Refine normalization cannot be shown")
                    .collapsible(false)
                    .resizable(false)
                    .min_width(28.0 * em)
                    .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
                    .show(&ctx, |ui| {
                        ui.colored_label(pal.err, &msg);
                        if ui
                            .button("Copy")
                            .on_hover_text("Copy the message to the clipboard.")
                            .clicked()
                        {
                            ctx.copy_text(msg.clone());
                        }
                    });
            }
        }
        self.screenshot_hook(&ctx);
    }
}

fn print_output(out: &WarpRefineOutput) {
    let value = match (&out.save, out.revert) {
        (Some(record), _) => serde_json::json!({ "save": record, "approve": out.approve }),
        (None, true) => serde_json::json!({ "revert": true }),
        _ => return,
    };
    println!("{value}");
}
