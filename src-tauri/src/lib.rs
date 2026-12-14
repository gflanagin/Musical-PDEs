// Musical PDEs desktop shell (Tauri 2). The app itself is the web build (index.html, copied to dist/ by
// dist.mjs); this file only adds what a webview doesn't do on its own:
// - the main window, created here so it can take the page's window.open (VJ pop-out) as a real window that
//   keeps its opener (the page moves a live DOM node into it);
// - file drops go to the page (Tauri's own drag-drop handler is off), as in a browser;
// - Web MIDI is allowed without a prompt (an installed app; the page asks only when Connect is clicked);
// - save_file: a native Save dialog for recordings and exports (raw bytes, no JSON encoding);
// - fullscreen: the window itself goes fullscreen (the page's own requestFullscreen isn't granted in WebView2).
use std::sync::atomic::{AtomicUsize, Ordering};
use tauri::{
    ipc::InvokeBody,
    webview::{PermissionKind, PermissionResponse},
    Manager, WebviewUrl, WebviewWindowBuilder,
};
use tauri_plugin_dialog::DialogExt;

static POPUPS: AtomicUsize = AtomicUsize::new(0);

/// Save the request body (raw bytes) to a file the user picks; the suggested name comes percent-encoded in the
/// `x-name` header. Returns the path, or None if the dialog was cancelled.
#[tauri::command]
async fn save_file(app: tauri::AppHandle, request: tauri::ipc::Request<'_>) -> Result<Option<String>, String> {
    let InvokeBody::Raw(data) = request.body() else {
        return Err("save_file expects raw bytes".into());
    };
    let name = request
        .headers()
        .get("x-name")
        .and_then(|v| v.to_str().ok())
        .map(|v| percent_encoding::percent_decode_str(v).decode_utf8_lossy().into_owned())
        .unwrap_or_else(|| "Musical PDEs".into());
    let mut dialog = app.dialog().file().set_file_name(&name);
    if let Some(ext) = name.rsplit_once('.').map(|(_, e)| e.to_string()) {
        dialog = dialog.add_filter(ext.to_uppercase(), &[ext.as_str()]);
    }
    if let Ok(dir) = app.path().download_dir() {
        dialog = dialog.set_directory(dir);
    }
    let Some(path) = dialog.blocking_save_file() else {
        return Ok(None);
    };
    let path = path.into_path().map_err(|e| e.to_string())?;
    std::fs::write(&path, data).map_err(|e| e.to_string())?;
    Ok(Some(path.display().to_string()))
}

/// Set the calling window's fullscreen state (`on` omitted: leave it) and return the state now.
#[tauri::command]
fn fullscreen(window: tauri::WebviewWindow, on: Option<bool>) -> Result<bool, String> {
    let now = window.is_fullscreen().map_err(|e| e.to_string())?;
    let want = on.unwrap_or(now);
    if want != now {
        window.set_fullscreen(want).map_err(|e| e.to_string())?;
    }
    Ok(want)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .invoke_handler(tauri::generate_handler![save_file, fullscreen])
        .setup(|app| {
            let handle = app.handle().clone();
            WebviewWindowBuilder::new(app, "main", WebviewUrl::App("index.html".into()))
                .title("Musical PDEs")
                .inner_size(1280.0, 800.0)
                .min_inner_size(640.0, 480.0)
                .disable_drag_drop_handler()
                .on_permission_request(|_, kind| match kind {
                    PermissionKind::Midi => PermissionResponse::Allow,
                    _ => PermissionResponse::Default,
                })
                .on_new_window(move |url, features| {
                    let label = format!("popup-{}", POPUPS.fetch_add(1, Ordering::Relaxed));
                    match WebviewWindowBuilder::new(&handle, label, WebviewUrl::External(url))
                        .window_features(features)
                        .title("Musical PDEs · VJ")
                        .disable_drag_drop_handler()
                        .build()
                    {
                        Ok(window) => tauri::webview::NewWindowResponse::Create { window },
                        Err(_) => tauri::webview::NewWindowResponse::Deny,
                    }
                })
                .build()?;
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running Musical PDEs");
}
