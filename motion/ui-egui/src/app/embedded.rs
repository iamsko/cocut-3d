//! Hosting the Motion workspace inside another app's window (CoCut's `Mode::Motion`).
//!
//! An embedded app shares its host's single `craft` runtime, egui context, theme, fonts and
//! window. It therefore never installs the runtime (`framework::install`), never runs the
//! runtime's per-pass hooks (`embed::before_input`, `embed::before_ui`, `embed::logic`), never
//! restyles the context, never sizes, titles or closes the window, and docks its panels under
//! its own dock key. The host calls [`EffectcraftApp::raw_input_embedded`],
//! [`EffectcraftApp::logic_embedded`] and [`EffectcraftApp::draw_embedded`] instead of the
//! `eframe::App` methods, and `on_exit` as usual.
//!
//! Every window request the app makes goes through [`EffectcraftApp::send_window_cmd`]: embedded,
//! a title is dropped and a close is kept for the host ([`EffectcraftApp::take_close_request`]),
//! which never closes its own window for it.

use super::*;

impl EffectcraftApp {
    /// Host the app inside another app's window (`true`) or run it in its own (`false`, the
    /// default).
    pub fn with_embedded(mut self, embedded: bool) -> Self {
        self.embedded = embedded;
        if embedded && self.host_theme.is_none() {
            self.host_theme = Some(theme::ThemeKind::Dark);
        }
        self
    }

    /// Send a window request. Embedded, the host owns the window: a title is dropped, and a close
    /// is recorded for [`Self::take_close_request`] instead of closing the host's window.
    pub(crate) fn send_window_cmd(&mut self, ctx: &egui::Context, cmd: egui::ViewportCommand) {
        if self.embedded {
            match cmd {
                egui::ViewportCommand::Title(_) => return,
                egui::ViewportCommand::Close => {
                    self.embedded_close_requested = true;
                    ctx.request_repaint();
                    return;
                }
                _ => {}
            }
        }
        ctx.send_viewport_cmd(cmd);
    }

    /// Embedded: whether the app asked to close since the last call (File ▸ Exit, `app.quit`, the
    /// control `quit`, a lost graphics device). The host decides what that means; the window
    /// stays open.
    pub fn take_close_request(&mut self) -> bool {
        std::mem::take(&mut self.embedded_close_requested)
    }

    /// The dock's key in the context's memory: the host's own dock uses "Panels".
    pub fn dock_key(&self) -> &'static str {
        crate::dock_ui::dock_key(self.embedded)
    }

    /// Embedded: follow the host's light (`dark == false`) or dark theme. Only the app's tokens
    /// change (on the next [`Self::apply_prefs`]); the context's style stays the host's.
    pub fn sync_host_theme(&mut self, dark: bool) {
        let kind = if dark { theme::ThemeKind::Dark } else { theme::ThemeKind::Light };
        if self.host_theme != Some(kind) {
            self.host_theme = Some(kind);
            self.applied_prefs = None;
        }
    }

    /// Embedded `raw_input_hook`: the app's input preparation without the runtime's
    /// `before_input` (the host ran it). Call it only while the app is shown.
    pub fn raw_input_embedded(&mut self, ctx: &egui::Context, raw_input: &mut egui::RawInput) {
        debug_assert!(self.embedded);
        eframe::App::raw_input_hook(self, ctx, raw_input);
    }

    /// Embedded `logic`: `tick` and the IME pass's close, without the root window's close path
    /// (the host's).
    pub fn logic_embedded(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        debug_assert!(self.embedded);
        self.logic_pass(ctx, frame);
    }

    /// Embedded `ui`: draw the whole workspace (menu bar, tools, dock) in `ui`'s rect, without
    /// the runtime's `before_ui` (the host ran it).
    pub fn draw_embedded(&mut self, ui: &mut egui::Ui, frame: &eframe::Frame) {
        debug_assert!(self.embedded);
        self.draw(ui, frame);
    }
}

#[cfg(test)]
mod tests {
    use crate::EffectcraftApp;
    use crate::theme::ThemeKind;
    use serde_json::json;

    fn app(embedded: bool) -> EffectcraftApp {
        EffectcraftApp::new(effectcraft_engine::Session::default()).with_embedded(embedded)
    }

    fn root_commands(ctx: &egui::Context, f: impl FnMut(&egui::Ui)) -> Vec<egui::ViewportCommand> {
        let mut f = f;
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| f(ui));
        out.textures_delta.clear();
        out.viewport_output.values().flat_map(|v| v.commands.iter().cloned()).collect()
    }

    /// The host owns the window: an embedded app neither titles it nor closes it. A close it asks
    /// for is kept for the host to answer (CoCut goes back to its editor).
    #[test]
    fn embedded_app_never_titles_or_closes_the_window() {
        let ctx = egui::Context::default();
        let mut app = app(true);
        assert!(app.embedded);
        let cmds = root_commands(&ctx, |ui| {
            app.send_window_cmd(ui.ctx(), egui::ViewportCommand::Title("Motion".into()));
            app.send_window_cmd(ui.ctx(), egui::ViewportCommand::Close);
        });
        assert!(!cmds.iter().any(|c| matches!(c, egui::ViewportCommand::Title(_) | egui::ViewportCommand::Close)), "{cmds:?}");
        assert!(app.take_close_request(), "the close request is handed to the host");
        assert!(!app.take_close_request(), "once");
        // The app's own quit command (File ▸ Exit) goes the same way.
        let cmds = root_commands(&ctx, |ui| {
            crate::menus::invoke(&mut app, ui.ctx(), "app.quit", json!({})).unwrap();
        });
        assert!(!cmds.iter().any(|c| matches!(c, egui::ViewportCommand::Close)), "{cmds:?}");
        assert!(app.take_close_request());
    }

    /// A standalone app still titles and closes its own window.
    #[test]
    fn standalone_app_titles_and_closes_its_window() {
        let ctx = egui::Context::default();
        let mut app = app(false);
        let cmds = root_commands(&ctx, |ui| {
            app.send_window_cmd(ui.ctx(), egui::ViewportCommand::Title("Motion".into()));
            app.send_window_cmd(ui.ctx(), egui::ViewportCommand::Close);
        });
        assert!(cmds.iter().any(|c| matches!(c, egui::ViewportCommand::Title(_))), "{cmds:?}");
        assert!(cmds.iter().any(|c| matches!(c, egui::ViewportCommand::Close)), "{cmds:?}");
        assert!(!app.take_close_request());
    }

    /// The host's dock uses the key "Panels" in the same context: the embedded dock must not.
    #[test]
    fn embedded_dock_has_its_own_key() {
        assert_eq!(crate::dock_ui::dock_key(false), "Panels");
        assert_eq!(crate::dock_ui::dock_key(true), "MotionPanels");
        assert_eq!(app(true).dock_key(), "MotionPanels");
        assert_eq!(app(false).dock_key(), "Panels");
    }

    /// Embedded settings never restyle the host's context; the tokens follow the host's theme.
    #[test]
    fn embedded_prefs_follow_the_host_theme_without_touching_the_context() {
        let ctx = egui::Context::default();
        let before = ctx.global_style().visuals.panel_fill;
        let pref_before = ctx.options(|o| o.theme_preference);
        let delay_before = ctx.global_style().interaction.tooltip_delay;
        let mut app = app(true);
        app.sync_host_theme(false);
        app.apply_prefs(&ctx);
        assert_eq!(app.ui.theme, ThemeKind::Light);
        assert_eq!(app.tokens.kind, ThemeKind::Light);
        app.sync_host_theme(true);
        app.apply_prefs(&ctx);
        assert_eq!(app.ui.theme, ThemeKind::Dark);
        assert_eq!(app.tokens.kind, ThemeKind::Dark);
        app.set_pref("appearance.appearanceMode", json!("light")).unwrap();
        app.apply_prefs(&ctx);
        assert_eq!(app.ui.theme, ThemeKind::Dark, "the host's theme wins over Motion's own setting");
        assert_eq!(ctx.global_style().visuals.panel_fill, before);
        assert_eq!(ctx.options(|o| o.theme_preference), pref_before);
        assert_eq!(ctx.global_style().interaction.tooltip_delay, delay_before);
    }

    /// The host already installed fonts: the first embedded pass can draw.
    #[test]
    fn embedded_setup_is_ready_at_once() {
        let ctx = egui::Context::default();
        let mut app = app(true);
        app.ui_setup(&ctx);
        assert!(app.fonts_ready);
    }
}
