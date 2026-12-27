//! Quiet-luxury obsidian `egui 0.37` workbench for CoCut StageMap.

use egui::{
    Color32, ColorImage, CornerRadius, Margin, RichText, Stroke, TextureOptions, Ui, vec2,
};

use crate::commands::{StageMapMode, StageMapSession, render_preview_rgba};
use crate::portal_interactive::FakeWindowScene;

const BG_CANVAS: Color32 = Color32::from_rgb(0x0B, 0x0D, 0x12);
const BG_PANEL: Color32 = Color32::from_rgb(0x13, 0x16, 0x1E);
const BORDER: Color32 = Color32::from_rgb(0x22, 0x27, 0x35);
const INK: Color32 = Color32::from_rgb(0xEC, 0xEF, 0xF4);
const MUTED: Color32 = Color32::from_rgb(0x8C, 0x96, 0xA8);

/// Render the StageMap projection-mapping studio inside an `egui::Ui`.
pub fn show_stagemap_studio(ui: &mut Ui, session: &mut StageMapSession) {
    let _kb_free = !ui.ctx().egui_wants_keyboard_input();

    egui::Frame::new()
        .fill(BG_CANVAS)
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("STAGEMAP").strong().size(14.0).color(INK));
                ui.label(RichText::new(session.mode.label()).size(12.0).color(MUTED));
            });
            ui.add_space(6.0);
            show_mode_toolbar(ui, session);
            ui.add_space(8.0);
            let (w, h, rgba) = render_preview_rgba(session, 480, 270);
            let img = ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba);
            let tex = ui.ctx().load_texture("stagemap_preview", img, TextureOptions::LINEAR);
            egui::Frame::new()
                .fill(BG_PANEL)
                .corner_radius(CornerRadius::same(6))
                .stroke(Stroke::new(1.0, BORDER))
                .inner_margin(Margin::same(4))
                .show(ui, |ui| {
                    let avail = ui.available_width().min(560.0);
                    ui.image((tex.id(), vec2(avail, avail * 9.0 / 16.0)));
                });
            ui.add_space(6.0);
            show_calibration_strip(ui, session);
        });
}

fn show_mode_toolbar(ui: &mut Ui, session: &mut StageMapSession) {
    egui::Frame::new()
        .fill(BG_PANEL)
        .corner_radius(CornerRadius::same(6))
        .stroke(Stroke::new(1.0, BORDER))
        .inner_margin(Margin::same(8))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                for mode in StageMapMode::ALL {
                    if ui.selectable_label(session.mode == mode, mode.label()).clicked() {
                        session.mode = mode;
                    }
                }
            });
            if session.mode == StageMapMode::FakeWindowClock {
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    for scene in FakeWindowScene::ALL {
                        if ui
                            .selectable_label(session.fake_window.scene == scene, scene.label())
                            .clicked()
                        {
                            session.fake_window.scene = scene;
                        }
                    }
                });
                ui.add(egui::Slider::new(&mut session.fake_window.hour_f32, 0.0..=23.99).text("Hour"));
            }
        });
}

fn show_calibration_strip(ui: &mut Ui, session: &mut StageMapSession) {
    egui::Frame::new()
        .fill(BG_PANEL)
        .corner_radius(CornerRadius::same(6))
        .stroke(Stroke::new(1.0, BORDER))
        .inner_margin(Margin::same(8))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(&mut session.calibration.enabled, "Keystone Warp");
                ui.checkbox(&mut session.calibration.show_test_pattern, "Test Grid");
                ui.checkbox(&mut session.backdrop.enabled, "Anamorphic Backdrop");
                ui.add(egui::Slider::new(&mut session.calibration.brightness, 0.2..=1.5).text("Gain"));
            });
        });
}
