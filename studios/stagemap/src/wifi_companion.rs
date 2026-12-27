//! Pure-Rust WiFi browser / phone companion output view for CoCut StageMap.
//!
//! Generates the self-contained fullscreen HTML5 projector viewer (`#000000`
//! full-bleed canvas, touch-to-fullscreen, keystone overlay toggle), companion
//! connection descriptor URLs, and RFC `multipart/x-mixed-replace` MJPEG frame
//! packets for zero-app wireless casting to phones, tablets, and smart TVs.

use serde::{Deserialize, Serialize};

/// Default loopback/LAN port for the StageMap WiFi Browser Companion.
pub const DEFAULT_COMPANION_PORT: u16 = 18775;

/// Configuration for the wireless browser/phone companion projector view.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompanionServerConfig {
    pub port: u16,
    pub fps: u32,
    pub fullscreen: bool,
    pub title: String,
}

impl Default for CompanionServerConfig {
    fn default() -> Self {
        Self {
            port: DEFAULT_COMPANION_PORT,
            fps: 30,
            fullscreen: true,
            title: "CoCut StageMap Projection".into(),
        }
    }
}

impl CompanionServerConfig {
    /// Return sanitized copy with clamped FPS and non-empty title/port.
    pub fn sanitized(&self) -> Self {
        let port = if self.port == 0 {
            DEFAULT_COMPANION_PORT
        } else {
            self.port
        };
        let fps = self.fps.clamp(1, 60);
        let title = {
            let trimmed = self.title.trim();
            if trimmed.is_empty() {
                "CoCut StageMap Projection".to_string()
            } else {
                trimmed.to_string()
            }
        };
        Self {
            port,
            fps,
            fullscreen: self.fullscreen,
            title,
        }
    }

    /// Build connection endpoints and QR pairing payload for the given LAN host.
    pub fn session_info(&self, host: &str) -> CompanionSessionInfo {
        let cfg = self.sanitized();
        let clean_host = {
            let t = host.trim();
            if t.is_empty() { "127.0.0.1" } else { t }
        };
        let base = format!("http://{clean_host}:{}", cfg.port);
        let ws_control_endpoint = format!("ws://{clean_host}:{}/ws/control", cfg.port);
        let mjpeg_endpoint = format!("{base}/stream.mjpeg");
        let qr_payload = format!("{base}/?fs={}&fps={}", u8::from(cfg.fullscreen), cfg.fps);
        CompanionSessionInfo {
            url: base,
            mjpeg_endpoint,
            ws_control_endpoint,
            qr_payload,
        }
    }
}

/// Shareable connection metadata returned by `stagemap.companion.startSpec`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompanionSessionInfo {
    pub url: String,
    pub mjpeg_endpoint: String,
    pub ws_control_endpoint: String,
    pub qr_payload: String,
}

/// Generate a crisp full-bleed `#000000` fullscreen HTML5 companion viewer page
/// with touch-to-fullscreen and a keystone corner alignment overlay toggle.
pub fn build_companion_html(config: &CompanionServerConfig) -> String {
    let cfg = config.sanitized();
    let title = escape_html(&cfg.title);
    let auto_fs = if cfg.fullscreen { "true" } else { "false" };
    format!(
        r##"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<title>{title}</title>
<style>
  html,body{{margin:0;padding:0;width:100%;height:100%;background:#000000;overflow:hidden;touch-action:manipulation;font-family:system-ui,-apple-system,sans-serif;color:#eceff4}}
  #stage{{position:fixed;inset:0;width:100vw;height:100vh;object-fit:contain;background:#000000;display:block}}
  #grid{{position:fixed;inset:0;pointer-events:none;border:2px solid #3b82f6;box-sizing:border-box;background-image:linear-gradient(rgba(59,130,246,0.22) 1px,transparent 1px),linear-gradient(90deg,rgba(59,130,246,0.22) 1px,transparent 1px);background-size:10% 10%;display:none}}
  #hud{{position:fixed;top:12px;right:12px;display:flex;gap:8px;opacity:0.85;z-index:10}}
  button{{background:rgba(19,22,30,0.86);color:#eceff4;border:1px solid #222735;border-radius:6px;padding:7px 11px;font-size:12px;cursor:pointer}}
  .hidden{{display:none!important}}
</style>
</head>
<body>
  <img id="stage" src="/stream.mjpeg" alt="{title}">
  <div id="grid"></div>
  <div id="hud">
    <button id="btn-grid" type="button">Keystone Grid</button>
    <button id="btn-fs" type="button">Fullscreen</button>
  </div>
  <script>
    const stage=document.getElementById('stage');
    const grid=document.getElementById('grid');
    const hud=document.getElementById('hud');
    const toggleFs=()=>{{if(!document.fullscreenElement){{document.documentElement.requestFullscreen?.().catch(()=>{{}});}}else{{document.exitFullscreen?.().catch(()=>{{}});}}}};
    document.getElementById('btn-fs').addEventListener('click',(e)=>{{e.stopPropagation();toggleFs();}});
    document.getElementById('btn-grid').addEventListener('click',(e)=>{{e.stopPropagation();grid.style.display=grid.style.display==='block'?'none':'block';}});
    stage.addEventListener('click',()=>{{if({auto_fs}){{toggleFs();}}hud.classList.toggle('hidden');}});
    // Target cadence: {fps} fps on port {port}
  </script>
</body>
</html>
"##,
        title = title,
        auto_fs = auto_fs,
        fps = cfg.fps,
        port = cfg.port,
    )
}

/// Encode one JPEG frame as a `multipart/x-mixed-replace` MJPEG stream part.
pub fn encode_mjpeg_frame_part(boundary: &str, jpeg_bytes: &[u8]) -> Vec<u8> {
    let clean_boundary = {
        let t = boundary.trim().trim_start_matches('-');
        if t.is_empty() { "frame" } else { t }
    };
    let header = format!(
        "--{clean_boundary}\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n",
        jpeg_bytes.len()
    );
    let mut out = Vec::with_capacity(header.len() + jpeg_bytes.len() + 2);
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(jpeg_bytes);
    out.extend_from_slice(b"\r\n");
    out
}

fn escape_html(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            other => out.push(other),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use crate::wifi_companion::{
        CompanionServerConfig, DEFAULT_COMPANION_PORT, build_companion_html,
        encode_mjpeg_frame_part,
    };

    #[test]
    fn companion_html_and_session_info_are_well_formed() {
        let cfg = CompanionServerConfig {
            port: DEFAULT_COMPANION_PORT,
            fps: 30,
            fullscreen: true,
            title: "Main Wall <Test>".into(),
        };
        let info = cfg.session_info("192.168.1.42");
        assert_eq!(info.url, "http://192.168.1.42:18775");
        assert_eq!(info.mjpeg_endpoint, "http://192.168.1.42:18775/stream.mjpeg");
        assert_eq!(info.ws_control_endpoint, "ws://192.168.1.42:18775/ws/control");
        assert!(info.qr_payload.contains("fs=1"));

        let html = build_companion_html(&cfg);
        assert!(html.contains("#000000"));
        assert!(html.contains("requestFullscreen"));
        assert!(html.contains("Keystone Grid"));
        assert!(html.contains("Main Wall &lt;Test&gt;"));
        assert!(!html.contains("<Test>"));
    }

    #[test]
    fn encode_mjpeg_frame_part_matches_multipart_spec() {
        let fake_jpeg = [0xFFu8, 0xD8, 0x01, 0x02, 0xFF, 0xD9];
        let part = encode_mjpeg_frame_part("cocutframe", &fake_jpeg);
        let prefix = b"--cocutframe\r\nContent-Type: image/jpeg\r\nContent-Length: 6\r\n\r\n";
        assert!(part.starts_with(prefix));
        assert!(part.ends_with(b"\r\n"));
        assert_eq!(&part[prefix.len()..prefix.len() + fake_jpeg.len()], &fake_jpeg);
    }
}
