// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use eframe::egui;

use crate::gesture_zoom::{ZOOM_MAX, ZOOM_MIN};
use crate::refine_lead::{caption, norm, scale, V3};
use crate::ui_tokens::Palette;

const TITLE_INSET_EM: f32 = 0.45;
const TITLE_PAD_EM: f32 = 0.3;
const TITLE_CORNER_EM: f32 = 0.2;

#[derive(Clone, Copy)]
pub(crate) struct PaneGeo {
    pub(crate) img: egui::Rect,
    pub(crate) pts_per_mm: f32,
}

impl PaneGeo {
    pub(crate) fn new(
        rect: egui::Rect,
        tex: egui::Vec2,
        zoom: f32,
        pan: egui::Vec2,
        extent: (f64, f64),
    ) -> Self {
        let avail = rect.size();
        let fit = if avail.x < 1.0 || avail.y < 1.0 || tex.x < 1.0 || tex.y < 1.0 {
            0.0
        } else {
            (avail.x / tex.x).min(avail.y / tex.y)
        };
        let mut disp = tex * fit * zoom;
        disp.x = disp.x.max(1.0);
        disp.y = disp.y.max(1.0);
        let top_left = rect.min + (avail - disp) * 0.5 + pan;
        Self {
            img: egui::Rect::from_min_size(top_left, disp),
            pts_per_mm: disp.x / extent.0.max(1e-6) as f32,
        }
    }

    pub(crate) fn screen_pos(&self, u: f64, v: f64) -> egui::Pos2 {
        egui::pos2(
            self.img.min.x + u as f32 * self.img.width(),
            self.img.max.y - v as f32 * self.img.height(),
        )
    }

    pub(crate) fn uv_of(&self, p: egui::Pos2) -> (f64, f64) {
        (
            f64::from((p.x - self.img.min.x) / self.img.width().max(1e-6)),
            f64::from((self.img.max.y - p.y) / self.img.height().max(1e-6)),
        )
    }
}

pub(crate) fn fit_zoom_and_pan(
    rect: egui::Rect,
    tex: egui::Vec2,
    extent: (f64, f64),
    centre_uv: (f64, f64),
    fit_mm: f64,
) -> (f32, egui::Vec2) {
    let base = PaneGeo::new(rect, tex, 1.0, egui::Vec2::ZERO, extent);
    let short = rect.width().min(rect.height());
    let zoom = (short / (fit_mm as f32 * base.pts_per_mm.max(1e-6))).clamp(ZOOM_MIN, ZOOM_MAX);
    let geo = PaneGeo::new(rect, tex, zoom, egui::Vec2::ZERO, extent);
    let c = geo.screen_pos(centre_uv.0, centre_uv.1);
    (zoom, rect.center() - c)
}

pub(crate) fn paint_tag(
    painter: &egui::Painter,
    ui: &egui::Ui,
    pal: &Palette,
    em: f32,
    anchor: egui::Pos2,
    align: egui::Align2,
    text: String,
) {
    let galley = painter.layout_no_wrap(text, egui::TextStyle::Small.resolve(ui.style()), pal.text);
    let pad = TITLE_PAD_EM * em;
    let size = galley.size() + egui::vec2(2.0 * pad, 2.0 * pad);
    let rect = align.anchor_size(anchor, size);
    painter.rect_filled(rect, TITLE_CORNER_EM * em, pal.canvas.gamma_multiply(0.75));
    painter.galley(rect.min + egui::vec2(pad, pad), galley, pal.text);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_frame_labels(
    painter: &egui::Painter,
    ui: &egui::Ui,
    pal: &Palette,
    em: f32,
    rect: egui::Rect,
    img: egui::Rect,
    title: String,
    right: V3,
    up: Option<V3>,
) {
    let inset = TITLE_INSET_EM * em;
    paint_tag(
        painter,
        ui,
        pal,
        em,
        rect.min + egui::vec2(inset, inset),
        egui::Align2::LEFT_TOP,
        title,
    );
    let line = ui.text_style_height(&egui::TextStyle::Small) + 2.0 * TITLE_PAD_EM * em;
    let pane_top = rect.min.y + 2.0 * inset + line;
    let inner = img.intersect(rect);
    let rect = if inner.width() > 4.0 * line && inner.height() > 4.0 * line {
        inner
    } else {
        rect
    };
    let top = (rect.min.y + inset).max(pane_top);
    let mid = rect.center();
    let up = up.unwrap_or([0.0; 3]);
    let tags = [
        (
            egui::pos2(rect.min.x + inset, mid.y),
            egui::Align2::LEFT_CENTER,
            caption(scale(right, -1.0)),
        ),
        (
            egui::pos2(rect.max.x - inset, mid.y),
            egui::Align2::RIGHT_CENTER,
            caption(right),
        ),
        (
            egui::pos2(mid.x, top),
            egui::Align2::CENTER_TOP,
            caption(up),
        ),
        (
            egui::pos2(mid.x, rect.max.y - inset),
            egui::Align2::CENTER_BOTTOM,
            caption(scale(up, -1.0)),
        ),
    ];
    for (pos, align, text) in tags {
        if norm(up) > 0.0
            || matches!(
                align,
                egui::Align2::LEFT_CENTER | egui::Align2::RIGHT_CENTER
            )
        {
            paint_tag(painter, ui, pal, em, pos, align, text.to_owned());
        }
    }
}
