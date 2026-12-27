//! CoCut 3D — Standalone Motion Compositor, 3D VFX Lab, Sculpt, NodeLab, Animate 2D & StageMap.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::unimplemented,
        clippy::todo,
        clippy::unreachable
    )
)]

mod app;
mod mcp_server;

use std::ffi::OsStr;

fn main() -> eframe::Result<()> {
    let first_arg = std::env::args_os().nth(1);
    if first_arg.as_deref() == Some(OsStr::new("mcp"))
        || first_arg.as_deref() == Some(OsStr::new("--mcp"))
    {
        if let Err(err) = mcp_server::run_stdio() {
            eprintln!("CoCut 3D MCP server error: {err}");
        }
        return Ok(());
    }

    let viewport = egui::ViewportBuilder::default()
        .with_title("CoCut 3D")
        .with_inner_size([1440.0, 900.0])
        .with_min_inner_size([1024.0, 640.0]);

    let native_options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    eframe::run_native(
        "CoCut 3D",
        native_options,
        Box::new(|cc| Ok(Box::new(app::CoCut3DApp::new(cc)))),
    )
}
