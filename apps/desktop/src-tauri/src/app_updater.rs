use crate::{
    discovery, parse_strict_json, update_download, AppUpdateInfo, AppUpdateInstallResult,
    DesktopDiagnostic,
};
use serde::Deserialize;
use serde_json::Value;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
#[cfg(any(target_os = "macos", target_os = "linux"))]
use std::process::Command;
#[cfg(target_os = "macos")]
use std::process::Stdio;
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;
use tauri::Manager;
use uuid::Uuid;

pub(super) const GITHUB_RELEASE_API_URL: &str =
    "https://api.github.com/repos/rikkurea-boop/DataForge/releases/latest";
const GITHUB_DOWNLOAD_PREFIX: &str =
    "https://github.com/rikkurea-boop/DataForge/releases/download/";
const GITHUB_RELEASE_URL_PREFIX: &str = "https://github.com/rikkurea-boop/DataForge/releases/";
const DATAFORGE_MINISIGN_PUBKEY: Option<&str> = option_env!("DATAFORGE_MINISIGN_PUBKEY");

fn parse_semver(raw: &str) -> Option<(u64, u64, u64)> {
    let trimmed = raw.trim().trim_start_matches(['v', 'V']);
    let core = trimmed.split(['-', '+']).next()?.trim();
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    let patch = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch))
}

fn is_newer_version(latest: &str, current: &str) -> bool {
    match (parse_semver(latest), parse_semver(current)) {
        (Some(l), Some(c)) => l > c,
        _ => false,
    }
}

fn extract_sha256_hex(asset: &Value) -> Option<String> {
    let raw = asset.get("digest")?.as_str()?.trim();
    let hex = raw.strip_prefix("sha256:").unwrap_or(raw).trim();
    if hex.len() == 64 && hex.chars().all(|ch| ch.is_ascii_hexdigit()) {
        Some(hex.to_ascii_lowercase())
    } else {
        None
    }
}

fn safe_release_filename(name: &str) -> bool {
    !name.is_empty() && !name.contains("..")
        && name.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-' | b'.'))
}

fn select_release_asset(
    assets: &[Value],
    os: &str,
    arch: &str,
) -> Option<(String, String, Option<String>)> {
    let mut candidates: Vec<(String, String, Option<String>)> = Vec::new();
    for asset in assets {
        let Some(name) = asset.get("name").and_then(Value::as_str) else {
            continue;
        };
        if !safe_release_filename(name) {
            continue;
        }
        let Some(url) = asset.get("browser_download_url").and_then(Value::as_str) else {
            continue;
        };
        if !url.starts_with(GITHUB_DOWNLOAD_PREFIX) {
            continue;
        }
        candidates.push((name.to_owned(), url.to_owned(), extract_sha256_hex(asset)));
    }

    let find_matching = |pred: &dyn Fn(&str) -> bool| -> Option<(String, String, Option<String>)> {
        candidates.iter().find(|(name, _, _)| pred(name)).cloned()
    };

    let arch_suffixes: &[&str] = match arch {
        "aarch64" | "arm64" => &["aarch64", "arm64"],
        "x86_64" | "x64" | "amd64" => &["x86_64", "x64", "amd64"],
        _ => return None,
    };
    let extensions: &[&str] = match os {
        "macos" => &[".dmg"],
        "windows" => &[".msi", ".exe"],
        "linux" => &[".AppImage", ".deb"],
        _ => return None,
    };
    for extension in extensions {
        if let Some(asset) = find_matching(&|name| {
            let Some(stem) = name.strip_suffix(extension) else {
                return false;
            };
            let stem = stem.strip_suffix("-setup").unwrap_or(stem);
            let stem = if *extension == ".msi" { stem.strip_suffix("_en-US").unwrap_or(stem) } else { stem };
            arch_suffixes.iter().any(|suffix| {
                stem.ends_with(&format!("_{suffix}")) || stem.ends_with(&format!("-{suffix}"))
            })
        }) {
            return Some(asset);
        }
    }
    None
}

fn fetch_latest_github_release() -> Result<Value, DesktopDiagnostic> {
    let bytes = update_download::metadata(GITHUB_RELEASE_API_URL, update_download::MAX_METADATA_BYTES)
        .map_err(|_| DesktopDiagnostic::new("DF630"))?;
    parse_strict_json(&bytes).map_err(|_| DesktopDiagnostic::new("DF630"))
}

fn find_release_asset_url(assets: &[Value], exact_name: &str) -> Option<String> {
    for asset in assets {
        let Some(name) = asset.get("name").and_then(Value::as_str) else {
            continue;
        };
        if name != exact_name {
            continue;
        }
        let Some(url) = asset.get("browser_download_url").and_then(Value::as_str) else {
            continue;
        };
        if url.starts_with(GITHUB_DOWNLOAD_PREFIX) {
            return Some(url.to_owned());
        }
    }
    None
}

#[cfg(test)]
fn parse_sha256sums_for_asset(sums_text: &str, asset_name: &str) -> Option<String> {
    for line in sums_text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.splitn(2, char::is_whitespace);
        let hex = parts.next()?.trim();
        let rest = parts.next()?.trim().trim_start_matches('*').trim();
        let file_name = rest.strip_prefix("./").unwrap_or(rest);
        if file_name == asset_name
            && hex.len() == 64
            && hex.chars().all(|ch| ch.is_ascii_hexdigit())
        {
            return Some(hex.to_ascii_lowercase());
        }
    }
    None
}

fn required_update_public_key(key: Option<&str>) -> Result<&str, DesktopDiagnostic> {
    let key = key
        .map(str::trim)
        .filter(|key| !key.is_empty())
        .ok_or_else(|| DesktopDiagnostic::new("DF632"))?;
    minisign_verify::PublicKey::from_base64(key).map_err(|_| DesktopDiagnostic::new("DF632"))?;
    Ok(key)
}

fn verify_minisign_bytes(
    public_key_str: &str,
    payload: &[u8],
    signature_str: &str,
) -> Result<(), DesktopDiagnostic> {
    let clean_pk = public_key_str.trim();
    if clean_pk.is_empty() {
        return Err(DesktopDiagnostic::new("DF632"));
    }
    let pk = minisign_verify::PublicKey::from_base64(clean_pk)
        .map_err(|_| DesktopDiagnostic::new("DF632"))?;
    let sig = minisign_verify::Signature::decode(signature_str.trim())
        .map_err(|_| DesktopDiagnostic::new("DF632"))?;
    pk.verify(payload, &sig, false)
        .map_err(|_| DesktopDiagnostic::new("DF632"))
}

fn verify_file_sha256(path: &Path, expected_hex: &str) -> Result<(), DesktopDiagnostic> {
    use sha2::{Digest, Sha256};
    let mut input = fs::File::open(path).map_err(|_| DesktopDiagnostic::new("DF632"))?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let count = input
            .read(&mut buffer)
            .map_err(|_| DesktopDiagnostic::new("DF632"))?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    let actual_hex = format!("{:x}", hasher.finalize());

    if actual_hex != expected_hex.to_ascii_lowercase() {
        return Err(DesktopDiagnostic::new("DF632"));
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SignedRelease {
    version: String,
    assets: Vec<SignedReleaseAsset>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SignedReleaseAsset {
    platform: String,
    arch: String,
    filename: String,
    sha256: String,
}

fn release_metadata_digest(
    bytes: &[u8],
    selected_version: &str,
    installed_version: &str,
    platform: &str,
    arch: &str,
    filename: &str,
) -> Result<String, DesktopDiagnostic> {
    let invalid = || DesktopDiagnostic::new("DF632");
    let value = parse_strict_json(bytes).map_err(|_| invalid())?;
    let release: SignedRelease = serde_json::from_value(value).map_err(|_| invalid())?;
    if release.version != selected_version || !is_newer_version(&release.version, installed_version)
    {
        return Err(invalid());
    }
    let mut names = std::collections::HashSet::new();
    let mut digest = None;
    for asset in release.assets {
        if !safe_release_filename(&asset.filename)
            || !names.insert(asset.filename.to_ascii_lowercase())
            || asset.sha256.len() != 64
            || !asset.sha256.bytes().all(|c| c.is_ascii_hexdigit())
        {
            return Err(invalid());
        }
        if asset.platform == platform && asset.arch == arch && asset.filename == filename {
            digest = Some(asset.sha256.to_ascii_lowercase());
        }
    }
    digest.ok_or_else(invalid)
}

fn copy_installer_exclusively(
    src: &Path,
    downloads: &Path,
    asset_name: &str,
) -> Result<PathBuf, DesktopDiagnostic> {
    let name = Path::new(asset_name);
    if !safe_release_filename(asset_name) || name.file_name().and_then(|part| part.to_str()) != Some(asset_name)
    {
        return Err(DesktopDiagnostic::new("DF631"));
    }
    let mut input = fs::File::open(src).map_err(|_| DesktopDiagnostic::new("DF631"))?;
    let mut dest = downloads.join(asset_name);
    for _ in 0..8 {
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&dest)
        {
            Ok(mut output) => {
                if io::copy(&mut input, &mut output)
                    .and_then(|_| output.sync_all())
                    .is_err()
                {
                    drop(output);
                    let _ = fs::remove_file(&dest);
                    return Err(DesktopDiagnostic::new("DF631"));
                }
                return Ok(dest);
            }
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                let stem = name
                    .file_stem()
                    .and_then(|part| part.to_str())
                    .unwrap_or("DataForge");
                let extension = name
                    .extension()
                    .and_then(|part| part.to_str())
                    .map(|ext| format!(".{ext}"))
                    .unwrap_or_default();
                dest = downloads.join(format!("{stem}-{}{extension}", Uuid::new_v4()));
            }
            Err(_) => return Err(DesktopDiagnostic::new("DF631")),
        }
    }
    Err(DesktopDiagnostic::new("DF631"))
}

fn save_installer_to_downloads(src: &Path, asset_name: &str) -> Result<(), DesktopDiagnostic> {
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .ok_or_else(|| DesktopDiagnostic::new("DF631"))?;
    let downloads = home.join("Downloads");
    fs::create_dir_all(&downloads).map_err(|_| DesktopDiagnostic::new("DF631"))?;
    let dest = copy_installer_exclusively(src, &downloads, asset_name)?;
    #[cfg(target_os = "macos")]
    {
        let _ = Command::new("open").arg(&dest).status();
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::ffi::OsStrExt;
        let path: Vec<u16> = dest.as_os_str().encode_wide().chain(Some(0)).collect();
        let open: Vec<u16> = "open".encode_utf16().chain(Some(0)).collect();
        // ShellExecute receives a filename, so profile path characters never become cmd syntax.
        unsafe {
            windows_sys::Win32::UI::Shell::ShellExecuteW(
                std::ptr::null_mut(), open.as_ptr(), path.as_ptr(),
                std::ptr::null(), std::ptr::null(), 1,
            );
        }
    }
    #[cfg(target_os = "linux")]
    {
        let _ = Command::new("xdg-open").arg(&downloads).status();
    }
    Ok(())
}

#[cfg(target_os = "macos")]
struct DmgMountGuard(PathBuf);

#[cfg(target_os = "macos")]
impl Drop for DmgMountGuard {
    fn drop(&mut self) {
        let _ = Command::new("hdiutil")
            .arg("detach")
            .arg(&self.0)
            .arg("-force")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

#[cfg(target_os = "macos")]
fn resolve_macos_install_target() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().take(4) {
            if ancestor.extension().and_then(|ext| ext.to_str()) == Some("app") {
                return ancestor.to_path_buf();
            }
        }
    }
    PathBuf::from("/Applications/DataForge.app")
}

// Held through download, verification, replacement and recording the installed version.
static UPDATE_INSTALL_STATE: Mutex<Option<String>> = Mutex::new(None);

struct UpdateInstallGuard<'a> {
    pending: MutexGuard<'a, Option<String>>,
    record: fs::File,
}

impl<'a> UpdateInstallGuard<'a> {
    fn acquire(
        state: &'a Mutex<Option<String>>,
        directory: &Path,
    ) -> Result<Self, DesktopDiagnostic> {
        let pending = state
            .try_lock()
            .map_err(|_| DesktopDiagnostic::new("DF631"))?;
        if pending.is_some() {
            return Err(DesktopDiagnostic::new("DF631"));
        }
        discovery::prepare_directory(directory).map_err(|_| DesktopDiagnostic::new("DF631"))?;
        let record_path = directory.join("highest-installed-version");
        match discovery::open_private(&record_path, true) {
            Ok(file) => drop(file),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => (),
            Err(_) => return Err(DesktopDiagnostic::new("DF631")),
        }
        let record = discovery::open_private_read_write(&record_path)
            .map_err(|_| DesktopDiagnostic::new("DF631"))?;
        record
            .try_lock()
            .map_err(|_| DesktopDiagnostic::new("DF631"))?;
        Ok(Self { pending, record })
    }

    fn check_version(
        &self,
        latest: &str,
        running: &str,
        installed: Option<&str>,
    ) -> Result<(), DesktopDiagnostic> {
        use std::io::Seek;
        let mut highest = String::new();
        let mut record = &self.record;
        record
            .rewind()
            .and_then(|()| record.read_to_string(&mut highest))
            .map_err(|_| DesktopDiagnostic::new("DF632"))?;
        for baseline in std::iter::once(running)
            .chain(installed)
            .chain((!highest.trim().is_empty()).then_some(highest.trim()))
        {
            if !is_newer_version(latest, baseline) {
                return Err(DesktopDiagnostic::new("DF632"));
            }
        }
        Ok(())
    }

    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    fn installed(&mut self, version: &str) -> Result<(), DesktopDiagnostic> {
        // Keep installs blocked even if recording the completed replacement fails.
        *self.pending = Some(version.to_owned());
        use std::io::Seek;
        self.record
            .rewind()
            .and_then(|()| self.record.set_len(0))
            .and_then(|()| self.record.write_all(version.as_bytes()))
            .and_then(|()| self.record.sync_all())
            .map_err(|_| DesktopDiagnostic::new("DF631"))
    }
}

#[cfg(target_os = "macos")]
fn macos_bundle_version(bundle: &Path) -> Result<Option<String>, DesktopDiagnostic> {
    if !bundle
        .try_exists()
        .map_err(|_| DesktopDiagnostic::new("DF632"))?
    {
        return Ok(None);
    }
    let output = Command::new("/usr/libexec/PlistBuddy")
        .args(["-c", "Print :CFBundleShortVersionString"])
        .arg(bundle.join("Contents/Info.plist"))
        .output()
        .map_err(|_| DesktopDiagnostic::new("DF632"))?;
    let version = String::from_utf8(output.stdout).map_err(|_| DesktopDiagnostic::new("DF632"))?;
    if !output.status.success() || parse_semver(version.trim()).is_none() {
        return Err(DesktopDiagnostic::new("DF632"));
    }
    Ok(Some(version.trim().to_owned()))
}

#[cfg(target_os = "macos")]
fn install_macos_dmg_atomic(dmg_path: &Path, asset_name: &str, latest: &str, guard: &mut UpdateInstallGuard<'_>) -> Result<&'static str, DesktopDiagnostic> {
    let parent_tmp = dmg_path.parent().ok_or_else(|| DesktopDiagnostic::new("DF631"))?;
    let mount_point = parent_tmp.join("mount");
    fs::create_dir_all(&mount_point).map_err(|_| DesktopDiagnostic::new("DF631"))?;

    let attach = Command::new("hdiutil")
        .args(["attach", "-readonly", "-nobrowse", "-noautoopen", "-mountpoint"])
        .arg(&mount_point)
        .arg(dmg_path)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map_err(|_| DesktopDiagnostic::new("DF631"))?;
    if !attach.success() {
        return Err(DesktopDiagnostic::new("DF631"));
    }
    let _mount_guard = DmgMountGuard(mount_point.clone());

    let mounted_app = mount_point.join("DataForge.app");
    if !mounted_app.is_dir() {
        return Err(DesktopDiagnostic::new("DF631"));
    }

    let verify = Command::new("codesign")
        .args(["--verify", "--deep", "--strict"])
        .arg(&mounted_app)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map_err(|_| DesktopDiagnostic::new("DF631"))?;
    if !verify.success() {
        return Err(DesktopDiagnostic::new("DF631"));
    }

    let target = resolve_macos_install_target();
    let target_parent = target.parent().ok_or_else(|| DesktopDiagnostic::new("DF631"))?;
    let nonce = Uuid::new_v4().to_string();
    let staging = target_parent.join(format!(".DataForge.app.staging-{nonce}"));
    let backup = target_parent.join(format!(".DataForge.app.backup-{nonce}"));

    let ditto_status = Command::new("ditto")
        .arg(&mounted_app)
        .arg(&staging)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();

    let Ok(status) = ditto_status else {
        let _ = fs::remove_dir_all(&staging);
        save_installer_to_downloads(dmg_path, asset_name)?;
        return Ok("downloaded");
    };
    if !status.success() {
        let _ = fs::remove_dir_all(&staging);
        save_installer_to_downloads(dmg_path, asset_name)?;
        return Ok("downloaded");
    }

    let version_check = (|| {
        if macos_bundle_version(&staging)?.as_deref() != Some(latest) {
            return Err(DesktopDiagnostic::new("DF632"));
        }
        // Re-read disk state at the replacement boundary, while both locks are held.
        guard.check_version(latest, env!("CARGO_PKG_VERSION"), macos_bundle_version(&target)?.as_deref())
    })();
    if let Err(error) = version_check {
        let _ = fs::remove_dir_all(&staging);
        return Err(error);
    }
    let had_existing = target.exists();
    if had_existing && fs::rename(&target, &backup).is_err() {
        let _ = fs::remove_dir_all(&staging);
        save_installer_to_downloads(dmg_path, asset_name)?;
        return Ok("downloaded");
    }

    if fs::rename(&staging, &target).is_err() {
        if had_existing {
            let _ = fs::rename(&backup, &target);
        }
        let _ = fs::remove_dir_all(&staging);
        save_installer_to_downloads(dmg_path, asset_name)?;
        return Ok("downloaded");
    }

    guard.installed(latest)?;
    if had_existing {
        let _ = fs::remove_dir_all(&backup);
    }
    Ok("installed")
}

pub(super) struct TempUpdateDir(pub(super) PathBuf);

impl TempUpdateDir {
    pub(super) fn new() -> Result<Self, DesktopDiagnostic> {
        let directory = std::env::temp_dir().join(format!("dataforge-update-{}", Uuid::new_v4()));
        discovery::prepare_directory(&directory).map_err(|_| DesktopDiagnostic::new("DF631"))?;
        Ok(Self(directory))
    }
}

impl Drop for TempUpdateDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn check_app_update_sync() -> Result<AppUpdateInfo, DesktopDiagnostic> {
    let current = env!("CARGO_PKG_VERSION").to_owned();
    let release = fetch_latest_github_release()?;
    let tag_name = release
        .get("tag_name")
        .and_then(Value::as_str)
        .map(|s| s.trim().trim_start_matches(['v', 'V']).to_owned())
        .filter(|s| !s.is_empty());
    let release_url = release
        .get("html_url")
        .and_then(Value::as_str)
        .filter(|url| url.starts_with(GITHUB_RELEASE_URL_PREFIX))
        .map(ToOwned::to_owned);
    let published_at = release
        .get("published_at")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let assets = release
        .get("assets")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let selected = select_release_asset(assets, std::env::consts::OS, std::env::consts::ARCH);
    let update_available = tag_name
        .as_deref()
        .map(|latest| is_newer_version(latest, &current))
        .unwrap_or(false);

    Ok(AppUpdateInfo {
        current_version: current,
        latest_version: tag_name,
        update_available,
        release_url,
        asset_name: selected.as_ref().map(|(name, _, _)| name.clone()),
        published_at,
        can_install_in_app: selected.is_some()
            && required_update_public_key(DATAFORGE_MINISIGN_PUBKEY).is_ok()
            && find_release_asset_url(assets, "RELEASE.json").is_some()
            && find_release_asset_url(assets, "RELEASE.json.minisig").is_some(),
    })
}

fn install_app_update_sync(state_directory: &Path) -> Result<AppUpdateInstallResult, DesktopDiagnostic> {
    install_app_update_with_key(DATAFORGE_MINISIGN_PUBKEY, state_directory)
}

fn install_app_update_with_key(
    public_key: Option<&str>,
    state_directory: &Path,
) -> Result<AppUpdateInstallResult, DesktopDiagnostic> {
    let pubkey = required_update_public_key(public_key)?;
    #[allow(unused_mut)]
    let mut install_guard = UpdateInstallGuard::acquire(&UPDATE_INSTALL_STATE, state_directory)?;
    let current = env!("CARGO_PKG_VERSION").to_owned();
    let release = fetch_latest_github_release()?;
    let latest = release
        .get("tag_name")
        .and_then(Value::as_str)
        .map(|s| s.trim().trim_start_matches(['v', 'V']).to_owned())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| DesktopDiagnostic::new("DF630"))?;

    if !is_newer_version(&latest, &current) {
        return Ok(AppUpdateInstallResult {
            status: "up_to_date".to_owned(),
            version: current,
            asset_name: String::new(),
            relaunch_required: false,
        });
    }

    let assets = release
        .get("assets")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let (asset_name, download_url, expected_sha256) =
        select_release_asset(assets, std::env::consts::OS, std::env::consts::ARCH)
            .ok_or_else(|| DesktopDiagnostic::new("DF631"))?;

    let temp_dir = TempUpdateDir::new()?;
    let downloaded_file = temp_dir.0.join(&asset_name);
    update_download::download(
        &download_url, &downloaded_file, update_download::MAX_INSTALLER_BYTES, Duration::from_secs(180),
    )?;

    let sums_url = find_release_asset_url(assets, "RELEASE.json")
        .ok_or_else(|| DesktopDiagnostic::new("DF632"))?;
    let sig_url = find_release_asset_url(assets, "RELEASE.json.minisig")
        .ok_or_else(|| DesktopDiagnostic::new("DF632"))?;
    let sums_bytes = update_download::metadata(&sums_url, update_download::MAX_METADATA_BYTES)?;
    let sig_bytes = update_download::metadata(&sig_url, update_download::MAX_SIGNATURE_BYTES)?;
    let sig_text = std::str::from_utf8(&sig_bytes).map_err(|_| DesktopDiagnostic::new("DF632"))?;
    verify_minisign_bytes(pubkey, &sums_bytes, &sig_text)?;
    let signed_hex = release_metadata_digest(
        &sums_bytes, &latest, &current, std::env::consts::OS, std::env::consts::ARCH, &asset_name,
    )?;
    if let Some(api_hex) = expected_sha256.as_deref() {
        if api_hex != signed_hex {
            return Err(DesktopDiagnostic::new("DF632"));
        }
    }
    verify_file_sha256(&downloaded_file, &signed_hex)?;
    install_guard.check_version(&latest, &current, None)?;

    #[cfg(target_os = "macos")]
    {
        if asset_name.ends_with(".dmg") {
            let status = install_macos_dmg_atomic(&downloaded_file, &asset_name, &latest, &mut install_guard)?;
            return Ok(AppUpdateInstallResult {
                status: status.to_owned(),
                version: latest,
                asset_name,
                relaunch_required: status == "installed",
            });
        }
    }

    save_installer_to_downloads(&downloaded_file, &asset_name)?;
    Ok(AppUpdateInstallResult {
        status: "downloaded".to_owned(),
        version: latest,
        asset_name,
        relaunch_required: false,
    })
}

#[tauri::command]
pub(super) async fn app_update_check() -> Result<AppUpdateInfo, DesktopDiagnostic> {
    tauri::async_runtime::spawn_blocking(check_app_update_sync)
        .await
        .map_err(|_| DesktopDiagnostic::new("DF630"))?
}

#[tauri::command]
pub(super) async fn app_update_install(app: tauri::AppHandle) -> Result<AppUpdateInstallResult, DesktopDiagnostic> {
    let config = app.path().app_config_dir().map_err(|_| DesktopDiagnostic::new("DF631"))?;
    fs::create_dir_all(&config).map_err(|_| DesktopDiagnostic::new("DF631"))?;
    let state_directory = config.join("updater");
    tauri::async_runtime::spawn_blocking(move || install_app_update_sync(&state_directory))
        .await
        .map_err(|_| DesktopDiagnostic::new("DF631"))?
}

#[tauri::command]
pub(super) fn app_relaunch(app: tauri::AppHandle) {
    app.restart();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn updater_requires_explicit_matching_architecture_for_each_os() {
        let asset = |name: &str| serde_json::json!({"name":name, "browser_download_url":format!("{GITHUB_DOWNLOAD_PREFIX}v1/{name}")});
        for (os, wrong, right) in [
            ("macos", "DataForge_1_x64.dmg", "DataForge_1_aarch64.dmg"),
            ("windows", "DataForge_1_x64.msi", "DataForge_1_arm64.msi"),
            (
                "linux",
                "DataForge_1_amd64.AppImage",
                "DataForge_1_aarch64.AppImage",
            ),
        ] {
            assert!(select_release_asset(&[asset(wrong)], os, "aarch64").is_none());
            let selected =
                select_release_asset(&[asset(wrong), asset(right)], os, "aarch64").unwrap();
            assert_eq!(selected.0, right);
        }
        for (os, name) in [
            ("macos", "DataForge.dmg"),
            ("linux", "DataForge.AppImage"),
            ("windows", "DataForge.exe"),
        ] {
            assert!(select_release_asset(&[asset(name)], os, "x86_64").is_none());
        }
        assert!(
            select_release_asset(&[asset("DataForge_x64-setup.exe")], "windows", "x86_64")
                .is_some()
        );
        assert!(
            select_release_asset(&[asset("DataForge_arm64.deb")], "linux", "aarch64").is_some()
        );
        assert!(select_release_asset(&[asset("DataForge_x64.msi")], "windows", "x86").is_none());
        assert!(select_release_asset(&[asset("DataForge_0.3.0_x64_en-US.msi")], "windows", "x86_64").is_some());
        assert!(select_release_asset(&[asset("DataForge_0.3.0_arm64_en-US.msi")], "windows", "x86_64").is_none());
    }

    #[test]
    fn native_sha256_streams_large_files_and_rejects_mismatch_or_missing_file() {
        use sha2::{Digest, Sha256};
        let path = std::env::temp_dir().join(format!("df-sha256-{}", Uuid::new_v4()));
        let data = vec![0x91; 200_000];
        fs::write(&path, &data).unwrap();
        let expected = format!("{:x}", Sha256::digest(&data));
        verify_file_sha256(&path, &expected.to_uppercase()).unwrap();
        assert_eq!(
            verify_file_sha256(&path, &"0".repeat(64)).unwrap_err().code,
            "DF632"
        );
        fs::remove_file(&path).unwrap();
        assert_eq!(
            verify_file_sha256(&path, &expected).unwrap_err().code,
            "DF632"
        );
    }

    #[test]
    fn installer_copy_preserves_collisions_and_rejects_path_components() {
        let directory = std::env::temp_dir().join(format!("df-installer-copy-{}", Uuid::new_v4()));
        fs::create_dir_all(&directory).unwrap();
        let source = directory.join("source");
        fs::write(&source, "verified installer").unwrap();
        let existing = directory.join("DataForge.msi");
        fs::write(&existing, "unrelated document").unwrap();
        let saved = copy_installer_exclusively(&source, &directory, "DataForge.msi").unwrap();
        assert_ne!(saved, existing);
        assert_eq!(saved.extension().unwrap(), "msi");
        assert_eq!(fs::read_to_string(existing).unwrap(), "unrelated document");
        assert_eq!(fs::read_to_string(saved).unwrap(), "verified installer");
        assert_eq!(
            copy_installer_exclusively(&source, &directory, "../DataForge.msi")
                .unwrap_err()
                .code,
            "DF631"
        );
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn installer_names_use_the_same_portable_alphabet_as_signed_ci_inventory() {
        for name in ["DataForge_0.4.0_x64-setup.exe", "DataForge_0.4.0_x64_en-US.msi", "DataForge_0.4.0_aarch64.dmg"] {
            assert!(safe_release_filename(name));
        }
        for name in ["", "../file.msi", "file:stream.msi", "file name.msi", "file\n.msi", "file%.exe", "file&.exe"] {
            assert!(!safe_release_filename(name));
        }
        // The installer opener must use a native filename API, never a command interpreter.
        let source = include_str!("app_updater.rs");
        let opener = source.split("fn save_installer_to_downloads").nth(1).unwrap().split("struct DmgMountGuard").next().unwrap();
        assert!(opener.contains("ShellExecuteW("));
        assert!(!opener.contains("Command::new(\"cmd\")"));
    }

    #[cfg(unix)]
    #[test]
    fn installer_copy_never_follows_an_existing_destination_symlink() {
        let directory = std::env::temp_dir().join(format!("df-installer-link-{}", Uuid::new_v4()));
        fs::create_dir_all(&directory).unwrap();
        let source = directory.join("source");
        let unrelated = directory.join("unrelated");
        fs::write(&source, "verified installer").unwrap();
        fs::write(&unrelated, "keep me").unwrap();
        let linked = directory.join("DataForge.dmg");
        std::os::unix::fs::symlink(&unrelated, &linked).unwrap();
        let saved = copy_installer_exclusively(&source, &directory, "DataForge.dmg").unwrap();
        assert_ne!(saved, linked);
        assert!(fs::symlink_metadata(&linked)
            .unwrap()
            .file_type()
            .is_symlink());
        assert_eq!(fs::read_to_string(unrelated).unwrap(), "keep me");
        assert_eq!(fs::read_to_string(saved).unwrap(), "verified installer");
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn updater_semver_and_asset_selection_stay_safe() {
        assert!(is_newer_version("0.2.0", "0.1.0"));
        assert!(is_newer_version("v0.1.1", "0.1.0"));
        assert!(!is_newer_version("0.1.0", "0.1.0"));
        assert!(!is_newer_version("0.0.9", "0.1.0"));

        let assets = vec![
            serde_json::json!({
                "name": "DataForge_0.2.0_aarch64.dmg",
                "browser_download_url": "https://github.com/rikkurea-boop/DataForge/releases/download/v0.2.0/DataForge_0.2.0_aarch64.dmg",
                "digest": "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
            }),
            serde_json::json!({
                "name": "DataForge_0.2.0_amd64.AppImage",
                "browser_download_url": "https://github.com/rikkurea-boop/DataForge/releases/download/v0.2.0/DataForge_0.2.0_amd64.AppImage"
            }),
            serde_json::json!({
                "name": "DataForge_0.2.0_x64.msi",
                "browser_download_url": "https://evil.example.com/DataForge.msi"
            }),
        ];

        let mac_arm = select_release_asset(&assets, "macos", "aarch64").unwrap();
        assert_eq!(mac_arm.0, "DataForge_0.2.0_aarch64.dmg");
        assert_eq!(
            mac_arm.2.as_deref(),
            Some("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
        );

        let linux = select_release_asset(&assets, "linux", "x86_64").unwrap();
        assert_eq!(linux.0, "DataForge_0.2.0_amd64.AppImage");
        assert_eq!(linux.2, None);

        // Rejects untrusted download host
        assert!(select_release_asset(&assets, "windows", "x86_64").is_none());

        let info = AppUpdateInfo {
            current_version: "0.1.0".to_owned(),
            latest_version: Some("0.2.0".to_owned()),
            update_available: true,
            release_url: Some("https://github.com/rikkurea-boop/DataForge/releases/tag/v0.2.0".to_owned()),
            asset_name: Some(mac_arm.0),
            published_at: None,
            can_install_in_app: true,
        };
        let wire = serde_json::to_string(&info).unwrap();
        assert!(wire.contains("\"updateAvailable\":true"));
        assert!(wire.contains("\"canInstallInApp\":true"));
    }

    #[test]
    fn signed_release_metadata_binds_version_platform_arch_name_and_digest() {
        let asset = serde_json::json!({"platform":"macos", "arch":"aarch64", "filename":"DataForge_0.4.0_aarch64.dmg", "sha256":"a".repeat(64)});
        let manifest = serde_json::json!({"version":"0.4.0", "assets":[asset.clone()]});
        let signed_bytes = serde_json::to_vec(&manifest).unwrap();
        let public_key = "RWTsxPlnt6ZrQuM9BVI2/VejXvjiTZdgNN9WZp6esubZgUAYFRk1BXI2";
        let signature = r#"untrusted comment: signature from minisign secret key
RUTsxPlnt6ZrQn6tluiAAjQ0q4oDAiLQH2ZJIvFwfs3ZFt13uzT6taMnRVXJaU2uQmgRtTuLyrRFzfINqA7XgJYRmTORg0D+LAw=
trusted comment: timestamp:1796367773	file:release.json	hashed
V+aCoorc8cp2qzAQMPbFoUV9TBZ76be4TEdF7vcfQAPKjVfgAG1pEDnP+el8Oq+9+EsvfAorzKvjIx+B/JUTDg==
"#;
        verify_minisign_bytes(public_key, &signed_bytes, signature).unwrap();
        let mut tampered = signed_bytes.clone();
        tampered.push(b' ');
        assert!(verify_minisign_bytes(public_key, &tampered, signature).is_err());
        let check =
            |m: &Value, selected: &str, installed: &str, os: &str, arch: &str, name: &str| {
                release_metadata_digest(
                    &serde_json::to_vec(m).unwrap(),
                    selected,
                    installed,
                    os,
                    arch,
                    name,
                )
            };
        assert_eq!(
            check(
                &manifest,
                "0.4.0",
                "0.3.0",
                "macos",
                "aarch64",
                "DataForge_0.4.0_aarch64.dmg"
            )
            .unwrap(),
            "a".repeat(64)
        );
        for (selected, installed, os, arch, name) in [
            (
                "0.5.0",
                "0.3.0",
                "macos",
                "aarch64",
                "DataForge_0.4.0_aarch64.dmg",
            ),
            (
                "0.4.0",
                "0.4.0",
                "macos",
                "aarch64",
                "DataForge_0.4.0_aarch64.dmg",
            ),
            (
                "0.4.0",
                "0.5.0",
                "macos",
                "aarch64",
                "DataForge_0.4.0_aarch64.dmg",
            ),
            (
                "0.4.0",
                "0.3.0",
                "linux",
                "aarch64",
                "DataForge_0.4.0_aarch64.dmg",
            ),
            (
                "0.4.0",
                "0.3.0",
                "macos",
                "x86_64",
                "DataForge_0.4.0_aarch64.dmg",
            ),
            ("0.4.0", "0.3.0", "macos", "aarch64", "other.dmg"),
        ] {
            assert!(check(&manifest, selected, installed, os, arch, name).is_err());
        }
        let mut invalid_asset = asset.clone();
        invalid_asset["sha256"] = serde_json::json!("broken");
        for assets in [
            serde_json::json!([asset.clone(), asset.clone()]),
            serde_json::json!([invalid_asset]),
        ] {
            let mut bad = manifest.clone();
            bad["assets"] = assets;
            assert!(check(
                &bad,
                "0.4.0",
                "0.3.0",
                "macos",
                "aarch64",
                "DataForge_0.4.0_aarch64.dmg"
            )
            .is_err());
        }
        assert!(release_metadata_digest(
            br#"{"version":"0.4.0","version":"0.5.0","assets":[]}"#,
            "0.5.0",
            "0.3.0",
            "macos",
            "aarch64",
            "file.dmg"
        )
        .is_err());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn updater_reads_installed_bundle_version_at_replacement_boundary() {
        let directory = std::env::temp_dir().join(format!("df-bundle-{}", Uuid::new_v4()));
        let state = Mutex::new(None);
        let guard = UpdateInstallGuard::acquire(&state, &directory).unwrap();
        let bundle = directory.join("DataForge.app");
        assert_eq!(macos_bundle_version(&bundle).unwrap(), None);
        fs::create_dir_all(bundle.join("Contents")).unwrap();
        let plist = bundle.join("Contents/Info.plist");
        for installed in ["0.4.0", "0.6.0"] {
            fs::write(&plist, format!(r#"<?xml version="1.0"?><plist version="1.0"><dict><key>CFBundleShortVersionString</key><string>{installed}</string></dict></plist>"#)).unwrap();
            let version = macos_bundle_version(&bundle).unwrap().unwrap();
            assert_eq!(version, installed);
            assert_eq!(
                guard
                    .check_version("0.5.0", "0.3.0", Some(&version))
                    .is_ok(),
                installed == "0.4.0"
            );
        }
        fs::write(&plist, "invalid plist").unwrap();
        assert!(macos_bundle_version(&bundle).is_err());
        drop(guard);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn updater_serializes_installs_and_blocks_replay_and_pending_relaunch() {
        let directory = std::env::temp_dir().join(format!("df-updater-{}", Uuid::new_v4()));
        let state = Mutex::new(None);
        let other_process = Mutex::new(None);
        let mut guard = UpdateInstallGuard::acquire(&state, &directory).unwrap();
        assert!(UpdateInstallGuard::acquire(&state, &directory).is_err());
        assert!(
            UpdateInstallGuard::acquire(&other_process, &directory).is_err(),
            "OS file lock must cover other processes"
        );
        assert!(guard.check_version("0.6.0", "0.3.0", Some("0.5.0")).is_ok());
        for (latest, running, installed) in [
            ("0.3.0", "0.3.0", "0.2.0"),
            ("0.4.0", "0.3.0", "0.5.0"),
            ("0.5.0", "0.3.0", "0.5.0"),
        ] {
            assert!(guard
                .check_version(latest, running, Some(installed))
                .is_err());
        }
        // Disk changes between release fetch and replacement must be seen.
        guard.record.write_all(b"0.7.0").unwrap();
        assert!(guard
            .check_version("0.6.0", "0.3.0", Some("0.5.0"))
            .is_err());
        guard.installed("0.8.0").unwrap();
        drop(guard);
        assert!(
            UpdateInstallGuard::acquire(&state, &directory).is_err(),
            "relaunch pending"
        );
        let fresh_process = Mutex::new(None);
        let guard = UpdateInstallGuard::acquire(&fresh_process, &directory).unwrap();
        assert!(guard.check_version("0.7.0", "0.3.0", None).is_err());
        assert!(guard.check_version("0.8.0", "0.3.0", None).is_err());
        assert!(guard.check_version("0.9.0", "0.8.0", None).is_ok());
        drop(guard);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn installer_policy_rejects_missing_empty_or_invalid_trusted_key() {
        for key in [None, Some(""), Some("  "), Some("invalid-key")] {
            assert_eq!(install_app_update_with_key(key, Path::new("unused")).unwrap_err().code, "DF632");
        }
        assert!(required_update_public_key(Some(
            "RWQf6LRCGA9i53mlYecO4IzT51TGPpvWucNSCh1CBM0QTaLn73Y7GFO3"
        ))
        .is_ok());
    }

    #[test]
    fn minisign_signature_verification_accepts_valid_and_rejects_tampered() {
        let pubkey = "RWQf6LRCGA9i53mlYecO4IzT51TGPpvWucNSCh1CBM0QTaLn73Y7GFO3";
        let sig = "untrusted comment: signature from minisign secret key\n\
                   RUQf6LRCGA9i559r3g7V1qNyJDApGip8MfqcadIgT9CuhV3EMhHoN1mGTkUidF/z7SrlQgXdy8ofjb7bNJJylDOocrCo8KLzZwo=\n\
                   trusted comment: timestamp:1633700835\tfile:test\tprehashed\n\
                   wLMDjy9FLAuxZ3q4NlEvkgtyhrr0gtTu6KC4KBJdITbbOeAi1zBIYo0v4iTgt8jJpIidRJnp94ABQkJAgAooBQ==";

        assert!(verify_minisign_bytes(pubkey, b"test", sig).is_ok());
        assert_eq!(
            verify_minisign_bytes(pubkey, b"tampered", sig).unwrap_err().code,
            "DF632"
        );
        assert_eq!(
            verify_minisign_bytes("", b"test", sig).unwrap_err().code,
            "DF632"
        );
        for invalid_signature in ["", "corrupt"] {
            assert_eq!(
                verify_minisign_bytes(pubkey, b"test", invalid_signature).unwrap_err().code,
                "DF632"
            );
        }

        let sums = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef  DataForge_0.3.0_aarch64.dmg\n\
                    fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210 *./DataForge_0.3.0_x64.msi\n";
        assert_eq!(
            parse_sha256sums_for_asset(sums, "DataForge_0.3.0_aarch64.dmg").as_deref(),
            Some("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
        );
        assert_eq!(
            parse_sha256sums_for_asset(sums, "DataForge_0.3.0_x64.msi").as_deref(),
            Some("fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210")
        );
        assert!(parse_sha256sums_for_asset(sums, "missing.dmg").is_none());
    }
}
