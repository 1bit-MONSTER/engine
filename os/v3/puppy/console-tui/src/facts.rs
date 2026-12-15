// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Everything the screen shows, read where the rest of the image reads it: /proc, /sys, Lemonade's own API and
//! the two files the boot writes. No second source of truth, and nothing that a stale file can fake.
//!
//! The parsers are free functions on purpose: they are the part that has to keep working when the appliance
//! changes shape (a new `llama-server` line, a chunked HTTP body, a firmware path), so each one is fed a
//! recorded sample in the tests below rather than trusted.
//!
//! Two rules inherited from the cycle-13/16 board boots, both paid for on hardware:
//!   * the GPU question is asked of the RUNTIME (`llama-server --list-devices`), not of `/dev/kfd`: a device node
//!     with no HRX0 registered is exactly the failure "no menu system ... GPU no HRX device" while chat-hrx
//!     served 303 tok/s. So that probe is spawned with the environment `/etc/1bit/libhsa.env` gives lemond,
//!     because an inittab respawn inherits neither `LD_LIBRARY_PATH` nor the no-SVM trio.
//!   * no line is cut in the middle of a word ("firmware prese"). `wrap_words` is the only place text is
//!     shortened and the renderer never clips what it produces.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::Path;
use std::process::Command;
use std::time::Duration;

pub const API_HOST: &str = "127.0.0.1:13305";
pub const CONF: &str = "/etc/1bit/lemond.conf";
pub const LEMLOG: &str = "/var/log/lemond-onebit.log";
pub const MENU: &str = "/usr/local/bin/1bit-console-menu";
pub const ENVFILE: &str = "/etc/1bit/libhsa.env";
pub const LIBHSA_FILE: &str = "/etc/1bit/libhsa";
const HRX_SERVER: &str = "/opt/1bit-llama/llama-server";
const GPU_CACHE: &str = "/tmp/1bit-console-tui-gpu";
// The cached runtime answer is only re-asked when it is at least this old AND the box is idle (see gpu_reprobe).
const GPU_CACHE_S: u64 = 120;
const LOG_LINES: usize = 400;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SecureBoot {
    Enabled,
    Disabled,
    #[default]
    Unknown,
}

/// Which system is running: the live stick (everything in RAM, nothing installed) or this machine's own disk.
///
/// `init.sh` already decides this at boot - `grep -q " /data " /proc/mounts && [ -e /data/.installed ]` - and
/// leaves the answer in `/etc/1bit` (`installed` or `live`, touched beside the MODE banner). The console reads those
/// markers rather than re-deriving the rule, and falls back to the same test when they are absent (a box whose
/// marker write failed, or a console started by hand). #711 is why the screen says it at all: the owner saw
/// "live usb is loaded up" while the banner facts came from the NVMe, and the console is the screen a person
/// looks at all day - after the install it must not still look like a stick.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    Live,
    Installed,
    #[default]
    Unknown,
}

impl Mode {
    pub fn word(self) -> Option<&'static str> {
        match self {
            Mode::Live => Some("LIVE"),
            Mode::Installed => Some("INSTALLED"),
            Mode::Unknown => None,
        }
    }
}

/// `mode_in` against the real root. Read-only, and cheap enough for the once-a-second frame.
pub fn mode() -> Mode {
    let mounted = data_mounted();
    resolve(mode_in(Path::new("/"), mounted), mounted)
}

/// Is `/data` the mounted data partition? init.sh's rule is `grep -q " /data " /proc/mounts`, and that half matters on
/// its own: a boot with /data mounted and no `.installed` on it is LIVE in init's own words.
fn data_mounted() -> bool {
    fs::read_to_string("/proc/mounts")
        .map(|s| {
            s.lines()
                .any(|l| l.split_whitespace().nth(1) == Some("/data"))
        })
        .unwrap_or(false)
}

/// init's ELSE branch. When no marker exists (an init that could not write one, or a console started by hand on the
/// appliance), the header said nothing while init's banner would have said LIVE - measured: the `(none)` row of the
/// marker matrix, where the menu said live and the header was silent. With /data mounted and no `.installed`, LIVE is
/// the faithful answer; with /data not mounted the box cannot say, and still says nothing.
fn resolve(seen: Mode, data_mounted: bool) -> Mode {
    match seen {
        Mode::Unknown if data_mounted => Mode::Live,
        m => m,
    }
}

/// The installed-state decision, from a root and whether `/data` is a mounted partition.
///
/// `data_mounted` is a parameter for init's sake: its whole rule is `grep -q " /data " /proc/mounts && [ -e
/// /data/.installed ]`, and the first half is not decoration. Without it, a `/data/.installed` file left visible while
/// `/data` is NOT mounted read as INSTALLED here while the console menu - which asks the mount first - offered an
/// install: measured with `~/wt/os3i/tui-menu-mode-probe.sh`, one row outside the marker matrix that both halves
/// otherwise agree on. A boot cannot reach that state (`/data/.installed` only exists on the mounted partition, and
/// `/data` on the RAM root is mkdir'd empty), but the rule is init's and is now implemented once, in init's shape.
pub fn mode_in(root: &Path, data_mounted: bool) -> Mode {
    let bit = |p: &str| root.join(p).exists();
    // init's OWN rule first, because that is the decision: /data mounted with .installed on it is an installed boot,
    // and the markers below are written FROM that decision. Marker-first ordering let a stale `live` marker outrank a
    // real installed data partition - the console then said live on an installed box (measured in QEMU).
    if data_mounted && bit("data/.installed") {
        return Mode::Installed;
    }
    if bit("etc/1bit/installed") {
        return Mode::Installed;
    }
    if bit("etc/1bit/live") {
        return Mode::Live;
    }
    Mode::Unknown
}

#[derive(Clone, Debug, Default)]
pub struct Gpu {
    /// false until the runtime has answered (the probe is cached and may still be running on the first draw)
    pub asked: bool,
    pub device: Option<String>,
    pub free_mib: Option<u64>,
    pub note: String,
    pub vram_used: u64,
    pub vram_total: u64,
    pub gtt_used: u64,
    pub gtt_total: u64,
    pub temp_c: Option<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct Npu {
    pub module: bool,
    pub firmware: bool,
    pub device: Option<String>,
    pub busy: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Models {
    pub downloaded: Vec<String>,
    pub loaded: Vec<String>,
    /// one entry per model /v1/models carries a recipe for: what Lemonade says serves it, verbatim
    pub engines: Vec<Engine>,
}

/// What Lemonade reports about the engine behind a model: its `recipe` and, when it has one, the backend from
/// `recipe_options` (`onebit_backend` on this image, `<recipe>_backend` on stock Lemonade).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Engine {
    pub model: String,
    pub recipe: String,
    pub backend: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub tps: Option<f64>,
    pub ttft_s: Option<f64>,
    pub requests: Option<u64>,
    pub active: Option<u64>,
}

#[derive(Clone, Debug, Default)]
pub struct Facts {
    pub release: String,
    pub mode: Mode,
    pub hostname: String,
    pub uptime_s: u64,
    pub secure_boot: SecureBoot,
    pub ips: Vec<String>,
    pub key: Option<String>,
    /// avahi-daemon is running, i.e. the `1bit-os.local` name the CONNECT block prints can answer
    pub mdns: bool,
    pub lemond_pid: Option<u32>,
    pub lemond_listening: bool,
    /// the port is listed in `netstat -lnt` (true while the socket exists, even if nothing answers on it)
    pub lemond_listed: bool,
    pub gpu: Gpu,
    pub npu: Npu,
    pub models: Models,
    pub fans: String,
    pub temp_c: Option<u32>,
    /// (total, free) bytes of the data partition
    pub data: Option<(u64, u64)>,
    pub stats: Stats,
    /// what Lemonade says is serving the loaded model, e.g. `llamacpp (gpu)` - the console's one-line answer to
    /// "which engine is answering?". `None` when nothing is loaded.
    pub engine: Option<String>,
    /// "LEM " / "KRN " prefixed, oldest first
    pub logs: Vec<String>,
    /// Painted from [`Facts::idle`], i.e. before any probe has answered. The screen says so instead of
    /// reading the empty defaults as facts: a first frame that announced "LEMONADE DOWN" or "DATA not
    /// mounted" about a box that is merely still starting would be the same defect as the `web UI
    /// http://-:13305` row the console used to print before a lease (engine#1040).
    pub idle: bool,
}

impl Facts {
    /// The CONNECT block's own question: can a person reach this box yet?
    pub fn reachable(&self) -> bool {
        !self.ips.is_empty() && self.lemond_listening
    }

    pub fn ip(&self) -> Option<&str> {
        self.ips.first().map(String::as_str)
    }

    /// The facts a screen can be painted with immediately: what the box answers from a file read, plus
    /// one `ip` call, and nothing that waits on another process. `main` paints this frame before the
    /// collector thread's first result arrives, because `collect()` waits on lemond's HTTP endpoints
    /// (three gets, 2 s timeout each), on `llama-server --list-devices` and on `ps`/`netstat` - so at
    /// boot, while the payload is still starting, the first frame could arrive too late and a scrape of
    /// tty1 read an empty screen (cycle 31's `tty1-screen-empty`, one of two identical boots).
    ///
    /// Deliberately NOT the values a probe answers (Lemonade/models/GPU/NPU/fans/logs): those stay empty
    /// until `collect()` lands, which is what the panels already draw for "starting".
    pub fn idle() -> Facts {
        Facts {
            release: release_tag(),
            mode: mode(),
            hostname: hostname(),
            uptime_s: uptime_s(),
            secure_boot: secure_boot(),
            ips: ips(),
            key: api_key(),
            temp_c: max_temp(),
            idle: true,
            ..Facts::default()
        }
    }

    pub fn collect() -> Facts {
        Self::collect_with(false)
    }

    /// `force` re-asks the runtime for the GPU device -- the explicit `r` refresh. A scheduled collect only re-asks
    /// when the cache is old AND the box is idle (see `gpu_reprobe`): the probe opens the device.
    pub fn collect_with(force: bool) -> Facts {
        let mut f = Facts {
            release: release_tag(),
            mode: mode(),
            hostname: hostname(),
            uptime_s: uptime_s(),
            secure_boot: secure_boot(),
            ips: ips(),
            key: api_key(),
            mdns: false,
            lemond_pid: None,
            lemond_listening: lemond_listening(),
            lemond_listed: false,
            gpu: Gpu::default(),
            npu: Npu::default(),
            models: Models::default(),
            fans: String::new(),
            temp_c: max_temp(),
            data: data_partition(),
            stats: Stats::default(),
            engine: None,
            logs: Vec::new(),
            idle: false,
        };
        // one `ps` for both questions: lemond and the mDNS responder are looked up in the same snapshot
        let ps = ps_snapshot();
        f.lemond_pid = pid_of(&ps, "lemond");
        f.mdns = pid_of(&ps, "avahi-daemon").is_some();
        f.lemond_listed = Command::new("netstat")
            .args(["-lnt"])
            .output()
            .map(|o| listens_on_13305(&String::from_utf8_lossy(&o.stdout)))
            .unwrap_or(false);
        let key = f.key.clone();

        if f.lemond_listening {
            if let Some(body) = get("/api/v1/models", key.as_deref(), Duration::from_secs(2)) {
                f.models = models_from(&body);
            }
            if let Some(body) = get("/api/v1/health", key.as_deref(), Duration::from_secs(2)) {
                let (loaded, busy_npu) = health_from(&body);
                if !loaded.is_empty() {
                    f.models.loaded = loaded;
                }
                f.npu.busy = busy_npu;
                f.engine = engine_of(
                    &f.models.loaded,
                    llm_model_of(&body).as_deref(),
                    &f.models.engines,
                    &health_devices(&body),
                );
            }
            if let Some(body) = get("/api/v1/stats", key.as_deref(), Duration::from_secs(2)) {
                f.stats = stats_from(&body);
            }
        }

        // the GPU question last, once "is anything using it" is known: an idle box (no model loaded in Lemonade, no
        // llama-server / 1bit serve process, and NO other process with /dev/kfd open) may re-ask the runtime, a busy
        // one never opens the device again. The /proc walk is done only when the cheap conditions say idle AND the
        // cache is old enough that gpu_reprobe would ask anyway.
        let server_running = pid_of(&ps, "llama-server").is_some() || pid_of(&ps, "1bit").is_some();
        let idle = f.models.loaded.is_empty()
            && !server_running
            && (!gpu_cache_old(force) || kfd_idle("/proc", "/dev/kfd", &[std::process::id()]));
        f.gpu = gpu_probe(force, idle);
        f.gpu.temp_c = f.temp_c;

        f.npu.module = fs::read_to_string("/proc/modules")
            .map(|m| m.lines().any(|l| l.starts_with("amdxdna ")))
            .unwrap_or(false);
        f.npu.firmware = Path::new("/lib/firmware/amdnpu").exists();
        f.npu.device = fs::read_dir("/dev/accel").ok().and_then(|d| {
            d.filter_map(|e| e.ok())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .next()
        });

        f.fans = fans_line();
        f.logs = logs();
        f
    }
}

// ── the pieces, each reading what the image already writes ────────────────────────────────────────────────

fn first_line(path: &str) -> Option<String> {
    fs::read_to_string(path)
        .ok()?
        .lines()
        .next()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
}

pub fn release_tag() -> String {
    for p in ["/data/RELEASE-TAG", "/etc/1bit/release-identity"] {
        if let Some(v) = first_line(p) {
            if p.ends_with("release-identity") {
                if let Some(v) = v.strip_prefix("payload=") {
                    return v.to_string();
                }
            } else {
                return v;
            }
        }
    }
    "unknown".to_string()
}

pub fn hostname() -> String {
    first_line("/proc/sys/kernel/hostname").unwrap_or_else(|| "1bit-os".to_string())
}

pub fn uptime_s() -> u64 {
    fs::read_to_string("/proc/uptime")
        .ok()
        .and_then(|s| {
            s.split_whitespace()
                .next()
                .and_then(|v| v.parse::<f64>().ok())
        })
        .map(|v| v as u64)
        .unwrap_or(0)
}

/// efivarfs does not support partial reads, so the whole variable is read and the value byte (index 4, after
/// the four attribute bytes) is taken. The measured variable on a Secure Boot machine is `06 00 00 00 01`.
pub fn secure_boot_from(bytes: &[u8]) -> SecureBoot {
    match bytes.get(4) {
        Some(1) => SecureBoot::Enabled,
        Some(_) => SecureBoot::Disabled,
        None => SecureBoot::Unknown,
    }
}

fn secure_boot() -> SecureBoot {
    let dir = Path::new("/sys/firmware/efi/efivars");
    let Ok(rd) = fs::read_dir(dir) else {
        return SecureBoot::Unknown;
    };
    for e in rd.flatten() {
        if e.file_name().to_string_lossy().starts_with("SecureBoot-") {
            if let Ok(b) = fs::read(e.path()) {
                return secure_boot_from(&b);
            }
        }
    }
    SecureBoot::Unknown
}

pub fn ips_from(ip_out: &str) -> Vec<String> {
    let mut v: Vec<String> = ip_out
        .lines()
        .filter_map(|l| l.split_whitespace().nth(3))
        .map(|c| c.split('/').next().unwrap_or(c).to_string())
        .collect();
    v.dedup();
    v
}

fn ips() -> Vec<String> {
    let out = Command::new("ip")
        .args(["-4", "-o", "addr", "show", "scope", "global"])
        .output();
    match out {
        Ok(o) => ips_from(&String::from_utf8_lossy(&o.stdout)),
        Err(_) => Vec::new(),
    }
}

pub fn api_key_from(conf: &str) -> Option<String> {
    conf.lines()
        .find_map(|l| {
            l.trim()
                .strip_prefix("LEMONADE_API_KEY=")
                .map(|k| k.trim().to_string())
        })
        .filter(|k| !k.is_empty())
}

fn api_key() -> Option<String> {
    let target = fs::read_link(CONF)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| CONF.to_string());
    let text = fs::read_to_string(&target)
        .or_else(|_| fs::read_to_string(CONF))
        .ok()?;
    api_key_from(&text)
}

pub fn pid_of(ps_out: &str, name: &str) -> Option<u32> {
    ps_out.lines().find_map(|l| {
        let mut it = l.split_whitespace();
        let pid = it.next()?;
        let cmd = it.next()?;
        let base = cmd.rsplit('/').next().unwrap_or(cmd);
        if base == name {
            pid.parse().ok()
        } else {
            None
        }
    })
}

/// `ps -eo pid=,comm=` once per refresh; a box without `ps` gets an empty string, not a panic.
fn ps_snapshot() -> String {
    Command::new("ps")
        .args(["-eo", "pid=,comm="])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default()
}

pub fn listens_on_13305(netstat: &str) -> bool {
    netstat
        .lines()
        .any(|l| matches!(l.split_whitespace().nth(3), Some(a) if a.ends_with(":13305")))
}

fn lemond_listening() -> bool {
    // the connect IS the question: a listed socket nothing can talk to is not "up", and on a host with no
    // netstat the listing is not even available (measured on this box: lemond running, netstat absent, the panel
    // said "not listening" while curl answered 200)
    connect_ok()
}

fn connect_ok() -> bool {
    let Ok(mut addrs) = API_HOST.to_socket_addrs() else {
        return false;
    };
    match addrs.next() {
        Some(a) => TcpStream::connect_timeout(&a, Duration::from_millis(400)).is_ok(),
        None => false,
    }
}

// ── GPU: the runtime's own answer, with Lemonade's environment ────────────────────────────────────────────

/// `llama-server --list-devices` prints one `HRXn: <name> (<node>) (<isa>) (<total> MiB, <free> MiB free)` line
/// per device. The measured board line is
/// `HRX0: AMD Radeon 8060S Graphics (Node 1) (gfx1151) (122880 MiB, 74158 MiB free)`.
pub fn hrx_device(text: &str) -> Option<(String, Option<u64>)> {
    let line = text.lines().map(str::trim).find(|l| {
        l.starts_with("HRX") && l.contains(':') && !l.to_ascii_uppercase().contains("INCOMPATIBLE")
    })?;
    let id = line.split(':').next()?.to_string();
    let rest = line.split_once(':')?.1.trim();
    // "<name> (<node>) (<isa>) (<total> MiB, <free> MiB free)" -> name is what precedes the first " (" that
    // opens a group; take the free figure from the last "N MiB free" so a name in parentheses cannot fool it
    let name = rest.split(" (").next().unwrap_or(rest).trim().to_string();
    let free = rest
        .rsplit_once("MiB free")
        .and_then(|(head, _)| {
            head.rsplit(|c: char| !c.is_ascii_digit())
                .find(|s| !s.is_empty())
        })
        .and_then(|n| n.parse::<u64>().ok());
    Some((format!("{id}: {name}"), free))
}

/// The environment lemond gets, obtained by sourcing the very file it reads rather than by re-implementing it:
/// the file uses `${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}`, and a parser that guessed would be a second source of
/// truth for the thing the cycle-13 board boot got wrong.
pub fn lemonade_env() -> Vec<(String, String)> {
    let script = format!(". {ENVFILE} 2>/dev/null; [ -r {LIBHSA_FILE} ] && export IREE_HAL_AMDGPU_LIBHSA_PATH=$([ -s {LIBHSA_FILE} ] && cat {LIBHSA_FILE}); env -0");
    let mut cmd = Command::new("/bin/sh");
    cmd.arg("-c").arg(script);
    cmd.env_clear();
    cmd.env("PATH", "/usr/bin:/bin:/usr/sbin:/sbin");
    match cmd.output() {
        Ok(o) => parse_env0(&o.stdout).into_iter().collect(),
        Err(_) => Vec::new(),
    }
}

pub fn parse_env0(bytes: &[u8]) -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    for field in bytes.split(|&b| b == 0) {
        let Ok(s) = std::str::from_utf8(field) else {
            continue;
        };
        if let Some((k, v)) = s.split_once('=') {
            if !k.is_empty() {
                m.insert(k.to_string(), v.to_string());
            }
        }
    }
    m
}

pub fn sysfs_u64(path: &str) -> u64 {
    fs::read_to_string(path)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0)
}

/// The first DRM card that reports VRAM at all. The cards are READ from the directory rather than assumed to be
/// `card0..card2`: the node's number depends on probe order, and a machine with a display controller that reports
/// nothing (or a fourth card) would otherwise show the wrong device's memory or none (pi-prs' first focus area).
pub fn gpu_mem_in(drm: &str, gpu: &mut Gpu) {
    let Ok(rd) = fs::read_dir(drm) else { return };
    let mut cards: Vec<std::path::PathBuf> = rd
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("card"))
        .map(|e| e.path())
        .collect();
    cards.sort();
    for card in cards {
        let base = card.join("device");
        let p = |n: &str| base.join(n).to_string_lossy().into_owned();
        let total = sysfs_u64(&p("mem_info_vram_total"));
        if total == 0 {
            continue;
        }
        gpu.vram_total = total;
        gpu.vram_used = sysfs_u64(&p("mem_info_vram_used"));
        gpu.gtt_total = sysfs_u64(&p("mem_info_gtt_total"));
        gpu.gtt_used = sysfs_u64(&p("mem_info_gtt_used"));
        return;
    }
}

fn gpu_mem(gpu: &mut Gpu) {
    gpu_mem_in("/sys/class/drm", gpu);
}

/// Whether the runtime may be asked again (`llama-server --list-devices`), which OPENS THE GPU.
///
/// The appliance must not do that on a clock: `gpu_probe` used to re-ask once the cached answer was 120 s old, so
/// the console opened the device every two minutes for a line of text. Measured 12-15 (cl-strixguide): the 121 s
/// HRX kernel-publication stalls start within 0.3-2.5 s of this probe, every new publication then sticks until the
/// next probe, and 40 servers with no probe in their life had 0 stalls. The root cause in the runtime (a second
/// process's device open wedging the first's publication queue) stays open with the hrx-system owner; the console
/// side is: ask once (no cache in this boot), on an explicit `r` refresh (`force`), or when the cached answer is
/// older than GPU_CACHE_S AND nothing can be using the device -- no model loaded in Lemonade, no
/// `llama-server` / `1bit` serve process, and no other process with `/dev/kfd` open (see `kfd_users`; an old
/// answer is still the answer while a model is up). VRAM/GTT keep coming from sysfs (`gpu_mem`), which opens
/// nothing.
pub fn gpu_reprobe(force: bool, cache_age_s: Option<u64>, idle: bool) -> bool {
    if force {
        return true;
    }
    match cache_age_s {
        None => true,
        Some(age) => age >= GPU_CACHE_S && idle,
    }
}

/// Whether the cached GPU answer is old enough (or absent, or `force`) that `gpu_reprobe` could ask again.
fn gpu_cache_old(force: bool) -> bool {
    if force {
        return true;
    }
    fs::metadata(GPU_CACHE)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.elapsed().ok())
        .map_or(true, |age| age.as_secs() >= GPU_CACHE_S)
}

/// Processes that have `/dev/kfd` open, read from `/proc/<pid>/fd/*` symlinks: cheap, and it OPENS NOTHING.
///
/// Returns `(openers, unreadable)` -- `(pid, comm)` for each process whose fd table names the device (pids in
/// `skip`, i.e. this TUI itself, excluded), and how many fd tables could not be read (another user's, when not
/// root). Name checks (`llama-server`, `1bit`) miss every other GPU user -- the hw-gate ops step's
/// test-backend-ops, llama-bench, loom-serve, a lane's ticket -- which is what this catches.
pub fn kfd_users(proc_root: &str, kfd: &str, skip: &[u32]) -> (Vec<(u32, String)>, usize) {
    let mut users = Vec::new();
    let mut unreadable = 0;
    let Ok(rd) = fs::read_dir(proc_root) else {
        return (users, unreadable);
    };
    for e in rd.flatten() {
        let Some(pid) = e.file_name().to_str().and_then(|s| s.parse::<u32>().ok()) else {
            continue;
        };
        if skip.contains(&pid) {
            continue;
        }
        let fds = match fs::read_dir(e.path().join("fd")) {
            Ok(d) => d,
            Err(err) => {
                if err.kind() != std::io::ErrorKind::NotFound {
                    unreadable += 1;
                }
                continue;
            }
        };
        for fd in fds.flatten() {
            if fs::read_link(fd.path())
                .ok()
                .and_then(|t| t.to_str().map(str::to_string))
                .as_deref()
                == Some(kfd)
            {
                let comm = fs::read_to_string(e.path().join("comm")).unwrap_or_default();
                users.push((pid, comm.trim().to_string()));
                break;
            }
        }
    }
    users.sort();
    (users, unreadable)
}

/// No process other than this TUI has `/dev/kfd` open, and every fd table could be read (a box we cannot see is
/// not idle: a non-root TUI stops re-probing rather than risking a stall in another process).
fn kfd_idle(proc_root: &str, kfd: &str, skip: &[u32]) -> bool {
    let (users, unreadable) = kfd_users(proc_root, kfd, skip);
    users.is_empty() && unreadable == 0
}

fn gpu_probe(force: bool, idle: bool) -> Gpu {
    let mut g = Gpu::default();
    gpu_mem(&mut g);

    // stale-while-in-use: an old cached answer is used unless gpu_reprobe says the runtime may be asked again
    let age = fs::metadata(GPU_CACHE)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.elapsed().ok())
        .map(|age| age.as_secs());
    if !gpu_reprobe(force, age, idle) {
        if let Ok(text) = fs::read_to_string(GPU_CACHE) {
            apply_hrx(&mut g, &text);
            return g;
        }
    }

    if !Path::new("/dev/kfd").exists() {
        g.asked = true;
        g.note = "no /dev/kfd on this machine".to_string();
        return g;
    }
    if !Path::new(HRX_SERVER).exists() {
        g.asked = true;
        g.note = format!("no llama-server at {HRX_SERVER}");
        return g;
    }
    let env = lemonade_env();
    let mut cmd = Command::new(HRX_SERVER);
    cmd.arg("--list-devices");
    cmd.env_clear();
    for (k, v) in &env {
        cmd.env(k, v);
    }
    if !env.iter().any(|(k, _)| k == "PATH") {
        cmd.env("PATH", "/usr/bin:/bin:/usr/sbin:/sbin");
    }
    let text = match cmd.output() {
        Ok(o) => {
            let mut t = String::from_utf8_lossy(&o.stdout).into_owned();
            t.push_str(&String::from_utf8_lossy(&o.stderr));
            t
        }
        Err(e) => format!("llama-server did not run: {e}"),
    };
    let _ = fs::write(GPU_CACHE, &text);
    apply_hrx(&mut g, &text);
    g
}

fn apply_hrx(g: &mut Gpu, text: &str) {
    g.asked = true;
    match hrx_device(text) {
        Some((name, free)) => {
            g.device = Some(name);
            g.free_mib = free;
            g.note = match free {
                Some(mib) => format!("{mib} MiB free"),
                None => String::new(),
            };
        }
        None => {
            // the two shapes the cycle-13 board produced, named instead of guessed at
            g.note = if text.trim().is_empty() {
                "the runtime printed nothing".to_string()
            } else if text.contains("(none)") {
                "the runtime registered no device (no libhsa in the probe's environment)"
                    .to_string()
            } else {
                "no HRX device (the runtime registered none)".to_string()
            };
        }
    }
}

// ── NPU, fans, temps, data ──────────────────────────────────────────────────────────────────────────────────

fn max_temp() -> Option<u32> {
    let mut max = 0u32;
    let rd = fs::read_dir("/sys/class/hwmon").ok()?;
    for h in rd.flatten() {
        let Ok(inner) = fs::read_dir(h.path()) else {
            continue;
        };
        for f in inner.flatten() {
            let name = f.file_name().to_string_lossy().into_owned();
            if name.starts_with("temp") && name.ends_with("_input") {
                let t = sysfs_u64(&f.path().to_string_lossy()) / 1000;
                if t as u32 > max {
                    max = t as u32;
                }
            }
        }
    }
    (max > 0).then_some(max)
}

pub fn fans_from(board: &str, hwmon: &[(String, u64)]) -> String {
    if let Some(l) = board
        .lines()
        .next()
        .map(str::trim)
        .filter(|l| !l.is_empty())
    {
        return l.to_string();
    }
    if hwmon.is_empty() {
        return "not readable (no EC driver, no hwmon fan)".to_string();
    }
    let list: Vec<String> = hwmon.iter().map(|(n, v)| format!("{n}={v}")).collect();
    format!("fans: {}", list.join(" "))
}

fn fans_line() -> String {
    let board = Command::new("/usr/sbin/1bit-board")
        .arg("status")
        .output()
        .ok();
    let board = board
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();
    let mut hwmon = Vec::new();
    if let Ok(rd) = fs::read_dir("/sys/class/hwmon") {
        for h in rd.flatten() {
            let Ok(inner) = fs::read_dir(h.path()) else {
                continue;
            };
            for f in inner.flatten() {
                let name = f.file_name().to_string_lossy().into_owned();
                if name.starts_with("fan") && name.ends_with("_input") {
                    let stem = name.trim_end_matches("_input").to_string();
                    hwmon.push((stem, sysfs_u64(&f.path().to_string_lossy())));
                }
            }
        }
    }
    fans_from(&board, &hwmon)
}

pub fn df_from(df: &str) -> Option<(u64, u64)> {
    // `df -B1 /data` -> header + one row: Filesystem 1B-blocks Used Available Use% Mounted
    let row = df.lines().nth(1)?;
    let mut f = row.split_whitespace();
    f.next()?;
    let total: u64 = f.next()?.parse().ok()?;
    f.next()?;
    let free: u64 = f.next()?.parse().ok()?;
    Some((total, free))
}

fn data_partition() -> Option<(u64, u64)> {
    let out = Command::new("df").args(["-B1", "/data"]).output().ok()?;
    df_from(&String::from_utf8_lossy(&out.stdout))
}

// ── Lemonade's API: models, health, stats ─────────────────────────────────────────────────────────────────

/// The `{...}` objects inside the array that follows `"key":`, at depth 1. Enough JSON for three read-only
/// endpoints without pulling a parser (and its dependencies) into a console that must fit on a 9 MB image.
pub fn json_objects(json: &str, key: &str) -> Vec<String> {
    let needle = format!("\"{key}\"");
    let Some(start) = json.find(&needle) else {
        return Vec::new();
    };
    let Some(open) = json[start..].find('[').map(|i| start + i) else {
        return Vec::new();
    };
    let b = json.as_bytes();
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut obj_start = None;
    let mut in_str = false;
    let mut esc = false;
    for i in open + 1..b.len() {
        let c = b[i] as char;
        if in_str {
            if esc {
                esc = false;
            } else if c == '\\' {
                esc = true;
            } else if c == '"' {
                in_str = false;
            }
            continue;
        }
        match c {
            '"' => in_str = true,
            '{' => {
                depth += 1;
                if depth == 1 {
                    obj_start = Some(i);
                }
            }
            '}' => {
                if depth == 1 {
                    if let Some(s) = obj_start.take() {
                        out.push(json[s..=i].to_string());
                    }
                }
                depth -= 1;
            }
            ']' if depth == 0 => break,
            _ => {}
        }
    }
    out
}

/// The value after `"key":` - a quoted string decoded, or a bare token trimmed. Small on purpose: the three
/// endpoints below are read-only and flat, and a JSON crate would cost more than the whole screen.
pub fn json_raw(obj: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let at = obj.find(&needle)? + needle.len();
    let rest = obj[at..].trim_start().strip_prefix(':')?.trim_start();
    if rest.is_empty() {
        return None;
    }
    let Some(s) = rest.strip_prefix('"') else {
        let end = rest.find([',', '}']).unwrap_or(rest.len());
        return Some(rest[..end].trim().to_string());
    };
    let mut out = String::new();
    let mut it = s.chars();
    while let Some(c) = it.next() {
        match c {
            '"' => return Some(out),
            '\\' => match it.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some('b') => out.push('\u{8}'),
                Some('f') => out.push('\u{c}'),
                Some('u') => out.push_str(&json_unicode(&mut it)),
                Some(other) => out.push(other),
                None => out.push('\\'),
            },
            other => out.push(other),
        }
    }
    None
}

/// The `\uXXXX` escape (and a surrogate pair, which is two of them). A serialiser that escapes non-ASCII delivers
/// `caf\u00e9` - Python's `json.dumps` does that by default - and a model name or a recipe from the catalogue is DRAWN,
/// so before this the screen said `cafu00e9`. A code point that is not a character (a lone surrogate) becomes U+FFFD, and
/// a truncated escape keeps the bytes it actually had and consumes only the hex digits it took.
fn json_unicode(it: &mut std::str::Chars) -> String {
    let mut probe = it.clone();
    let mut digits = String::new();
    for _ in 0..4 {
        match probe.next() {
            Some(d) if d.is_ascii_hexdigit() => digits.push(d),
            // not a hex digit: it is the next character of the string, not part of this escape
            _ => break,
        }
    }
    if digits.len() != 4 {
        for _ in 0..digits.chars().count() {
            it.next();
        }
        return format!("u{digits}");
    }
    *it = probe;
    let Ok(v) = u32::from_str_radix(&digits, 16) else {
        return format!("u{digits}");
    };
    let cp = if (0xD800..0xDC00).contains(&v) {
        // a high surrogate is one half of a pair: take the low one with it, or say so
        let mut peek = it.clone();
        let mut lo = String::new();
        if peek.next() == Some('\\') && peek.next() == Some('u') {
            for _ in 0..4 {
                match peek.next() {
                    Some(d) if d.is_ascii_hexdigit() => lo.push(d),
                    _ => break,
                }
            }
        }
        match u32::from_str_radix(&lo, 16) {
            Ok(w) if lo.len() == 4 && (0xDC00..0xE000).contains(&w) => {
                *it = peek;
                0x10000 + ((v - 0xD800) << 10) + (w - 0xDC00)
            }
            _ => 0xFFFD,
        }
    } else if (0xDC00..0xE000).contains(&v) {
        0xFFFD
    } else {
        v
    };
    char::from_u32(cp).unwrap_or('\u{FFFD}').to_string()
}

pub fn json_str(obj: &str, key: &str) -> Option<String> {
    json_raw(obj, key)
}

pub fn json_num(obj: &str, key: &str) -> Option<f64> {
    json_raw(obj, key)?.parse().ok()
}

pub fn json_bool(obj: &str, key: &str) -> Option<bool> {
    match json_raw(obj, key)?.as_str() {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    }
}

/// Text from a log line or an API answer, made safe to put in a cell.
///
/// A cell's symbol is written through to the terminal unchanged, so an escape sequence that arrives as *data* becomes an
/// escape sequence on the console's own screen - measured: a log line containing `\x1b[2J\x1b[31m` put both sequences into the
/// rendered frame byte for byte, and the engine's own progress bars end every line with `\x1b[K` (it reached the pane as a
/// literal `[K`). Lemonade's log carries chat prompts, model names and engine output, so this is not hypothetical for a box
/// someone is talking to.
///
/// CSI and OSC sequences are removed whole (the bytes after an escape are control, not text), a TAB becomes a space because
/// the panes have no tab stops, and every other control character is dropped. Nothing else is touched: `°C`, `é` and the
/// box-drawing the panes use are text and stay.
pub fn screen_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        match c {
            '\t' => out.push(' '),
            '\x1b' => match it.peek() {
                // CSI: ESC '[' then params, ending on a final byte in '@'..='~'
                Some('[') => {
                    it.next();
                    for f in it.by_ref() {
                        if ('@'..='~').contains(&f) {
                            break;
                        }
                    }
                }
                // OSC: ESC ']' then text, ending on BEL or ST
                Some(']') => {
                    it.next();
                    while let Some(f) = it.next() {
                        if f == '\x07' {
                            break;
                        }
                        if f == '\x1b' && matches!(it.peek(), Some('\\')) {
                            it.next();
                            break;
                        }
                    }
                }
                // any other escape is short: drop the character after it too
                Some(_) => {
                    it.next();
                }
                None => {}
            },
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

/// `/api/v1/models`: keep what is on the machine. The catalogue lists undownloaded entries too, and a picker
/// that offered them would name a model this box cannot run.
pub fn models_from(json: &str) -> Models {
    let mut m = Models::default();
    for obj in json_objects(json, "data") {
        let Some(id) = json_str(&obj, "id") else {
            continue;
        };
        // a catalogue name comes from a Hub and is drawn: see screen_text
        let id = screen_text(&id);
        if json_bool(&obj, "downloaded").unwrap_or(false) {
            m.downloaded.push(id.clone());
        }
        if let Some(recipe) = json_str(&obj, "recipe") {
            // the backend lives in recipe_options: `onebit_backend` on this image, `<recipe>_backend` on stock
            let backend = json_str(&obj, "onebit_backend")
                .or_else(|| json_str(&obj, &format!("{recipe}_backend")))
                .map(|b| screen_text(&b));
            m.engines.push(Engine {
                model: id,
                recipe: screen_text(&recipe),
                backend,
            });
        }
    }
    m
}

/// The loaded model's engine, in the words Lemonade uses: `<recipe> (<backend>)`. The device from `/v1/health`
/// (`npu`, `gpu`) wins over the configured backend, because it is what is answering right now; with no device and
/// no configured backend the recipe stands alone.
pub fn engine_of(
    loaded: &[String],
    serving: Option<&str>,
    engines: &[Engine],
    devices: &[(String, String)],
) -> Option<String> {
    // Lemonade loads one model per type (`max_models`: llm, embedding, …), so `loaded` is load order and its first
    // entry can be an embedding while the llm is the one answering: `model_loaded` is the box's "last used".
    let e = serving
        .and_then(|n| engines.iter().find(|e| e.model == n))
        .or_else(|| {
            loaded
                .iter()
                .find_map(|n| engines.iter().find(|e| &e.model == n))
        })?;
    let device = devices
        .iter()
        .find(|(n, _)| n == &e.model)
        .map(|(_, d)| d.as_str());
    Some(match device.or(e.backend.as_deref()) {
        Some(backend) => format!("{} ({backend})", e.recipe),
        None => e.recipe.clone(),
    })
}

/// The model behind the CHAT engine: the `all_models_loaded[]` entry Lemonade types `llm` (it keeps one per type),
/// falling back to `model_loaded` where the type is not reported. `model_loaded` alone is "the most recently
/// accessed" model, which a request to the embedding model moves - and the `engine:` row is about who answers chat.
pub fn llm_model_of(json: &str) -> Option<String> {
    for obj in json_objects(json, "all_models_loaded") {
        if json_str(&obj, "type").as_deref() == Some("llm") {
            if let Some(n) = json_str(&obj, "model_name").or_else(|| json_str(&obj, "checkpoint")) {
                return Some(n);
            }
        }
    }
    json_str(json, "model_loaded")
}

/// `/v1/health`'s `all_models_loaded[]`: model name and the device each is on (`npu`, `gpu`).
pub fn health_devices(json: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for obj in json_objects(json, "all_models_loaded") {
        let name = json_str(&obj, "model_name").or_else(|| json_str(&obj, "checkpoint"));
        if let (Some(n), Some(d)) = (name, json_str(&obj, "device")) {
            out.push((n, d));
        }
    }
    out
}

/// `/api/v1/health`: the models actually LOADED, and whether an NPU one is busy (that is the NPU panel's
/// busy/idle question - the module being loaded says nothing about whether the device is working).
pub fn health_from(json: &str) -> (Vec<String>, bool) {
    let mut loaded = Vec::new();
    let mut npu_busy = false;
    for obj in json_objects(json, "all_models_loaded") {
        let name = json_str(&obj, "model_name").or_else(|| json_str(&obj, "checkpoint"));
        if let Some(n) = name {
            loaded.push(n);
        }
        let device = json_str(&obj, "device").unwrap_or_default();
        let busy = json_bool(&obj, "is_busy").unwrap_or(false)
            || json_bool(&obj, "is_streaming").unwrap_or(false);
        if device.contains("npu") && busy {
            npu_busy = true;
        }
    }
    (loaded, npu_busy)
}

/// `/api/v1/stats`: the last request's rate. This is the number release-check's chat rows quote, so the screen
/// and the acceptance run cannot disagree about how fast the box is.
pub fn stats_from(json: &str) -> Stats {
    Stats {
        tps: json_num(json, "tokens_per_second").filter(|v| *v > 0.0),
        ttft_s: json_num(json, "time_to_first_token"),
        requests: json_num(json, "request_count_total").map(|v| v as u64),
        active: json_num(json, "active_requests").map(|v| v as u64),
    }
}

// ── a GET that cannot hang the screen ─────────────────────────────────────────────────────────────────────

pub fn parse_http(buf: &[u8]) -> Option<String> {
    let split = buf.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = String::from_utf8_lossy(&buf[..split]).to_ascii_lowercase();
    let body = &buf[split + 4..];
    let status: u16 = head.split_whitespace().nth(1)?.parse().ok()?;
    if status != 200 {
        return None;
    }
    if head.contains("transfer-encoding: chunked") {
        return Some(String::from_utf8_lossy(&dechunk(body)).into_owned());
    }
    Some(String::from_utf8_lossy(body).into_owned())
}

pub fn dechunk(body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < body.len() {
        let Some(nl) = body[i..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let line = String::from_utf8_lossy(&body[i..i + nl]).into_owned();
        let size_hex = line.split(';').next().unwrap_or("").trim();
        let Ok(size) = usize::from_str_radix(size_hex, 16) else {
            break;
        };
        i += nl + 2;
        if size == 0 {
            break;
        }
        let end = (i + size).min(body.len());
        out.extend_from_slice(&body[i..end]);
        i = end + 2;
    }
    out
}

pub fn get(path: &str, key: Option<&str>, timeout: Duration) -> Option<String> {
    let addr = API_HOST.to_socket_addrs().ok()?.next()?;
    let mut s = TcpStream::connect_timeout(&addr, timeout).ok()?;
    s.set_read_timeout(Some(timeout)).ok()?;
    s.set_write_timeout(Some(timeout)).ok()?;
    let mut req = format!("GET {path} HTTP/1.1\r\nHost: {API_HOST}\r\nAccept: application/json\r\nConnection: close\r\n");
    if let Some(k) = key {
        req.push_str(&format!("Authorization: Bearer {k}\r\n"));
    }
    req.push_str("\r\n");
    s.write_all(req.as_bytes()).ok()?;
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match s.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if buf.len() > 1 << 20 {
                    break;
                }
            }
            // a slow or half-closed server is not worth blocking the screen for: keep what arrived
            Err(_) => break,
        }
    }
    parse_http(&buf)
}

// ── the log pane ──────────────────────────────────────────────────────────────────────────────────────────

/// The tail of Lemonade's log and the kernel's own amdgpu/amdxdna lines. Read by offset, so a 40 MB log costs
/// what the last 256 KiB costs.
pub fn tail_file(path: &str, bytes: u64, max_lines: usize) -> Vec<String> {
    let Ok(mut f) = fs::File::open(path) else {
        return Vec::new();
    };
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    let start = len.saturating_sub(bytes);
    use std::io::Seek;
    if f.seek(std::io::SeekFrom::Start(start)).is_err() {
        return Vec::new();
    }
    let mut buf = Vec::new();
    if f.read_to_end(&mut buf).is_err() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&buf);
    let mut lines: Vec<&str> = text.lines().collect();
    if start > 0 && lines.len() > 1 {
        lines.remove(0); // first line is a partial one
    }
    let skip = lines.len().saturating_sub(max_lines);
    lines[skip..]
        .iter()
        .map(|l| l.trim_end().to_string())
        .collect()
}

pub fn kernel_lines(dmesg: &str) -> Vec<String> {
    dmesg
        .lines()
        .filter(|l| {
            let l = l.to_ascii_lowercase();
            l.contains("amdgpu")
                || l.contains("amdxdna")
                || l.contains("hrx")
                || l.contains("accel")
        })
        .map(|l| l.trim_end().to_string())
        .collect()
}

fn logs() -> Vec<String> {
    let mut out = Vec::new();
    let dmesg = Command::new("dmesg").output().ok();
    if let Some(o) = dmesg {
        for l in kernel_lines(&String::from_utf8_lossy(&o.stdout)) {
            out.push(format!("KRN {}", screen_text(&l)));
        }
    }
    // Read more than the pane shows, because the filter below removes most of it: at log_level=debug (the c25
    // decision) every demo page open in a browser polls `GET /api/v1/models` about every 3 s, and each poll is
    // one [Debug] line. Measured on the c25 take: 553 of them, and on a booted c25 image the pane was 100 %
    // polling lines with a chat nowhere in sight (c26 item 1). The chats, the loads and the errors are kept.
    for l in tail_file(LEMLOG, 256 * 1024, LOG_LINES * 8) {
        out.push(format!("LEM {}", screen_text(&l)));
    }
    pane_lines(out, LOG_LINES)
}

/// The pane's own rule, as a function so a row can check it without a running appliance.
pub fn pane_lines(all: Vec<String>, max: usize) -> Vec<String> {
    let mut polls = 0usize;
    let mut kept: Vec<String> = all
        .into_iter()
        .filter(|l| {
            let noise = is_poll_noise(l);
            if noise {
                polls += 1;
            }
            !noise
        })
        .collect();
    let keep = kept.len().saturating_sub(max - (polls > 0) as usize);
    let mut kept = kept.split_off(keep);
    if polls > 0 {
        kept.push(format!(
            "LEM ({polls} debug lines hidden: GET /api/v1 polling)"
        ));
    }
    kept
}

/// A page poll, not an event: a debug-level HTTP **GET** of the API. POSTs (the chats), model loads, engine lines and
/// every warning/error pass through - none of them is debug level.
pub fn is_poll_noise(line: &str) -> bool {
    line.contains("[Debug]") && line.contains(" GET /api/v1/")
}

// ── formatting helpers, all of them word-safe ─────────────────────────────────────────────────────────────

/// Wrap on spaces so nothing is ever cut inside a word. A single word longer than `width` is cut as a last
/// resort (it is a path or a token, not prose).
pub fn wrap_words(text: &str, width: usize) -> Vec<String> {
    wrap_hanging(text, width, width)
}

/// `wrap_words`, but the lines after the first get `rest` cells instead of `first`.
///
/// A caller that draws a continuation row with an indent (`"  …"`) must take those cells out of the wrap:
/// wrapping to the pane width and THEN indenting makes the row two cells wider than the pane, and the widget
/// clips the end of it - measured at 80x25 on a wrapped Lemonade record, which lost `a38` and drew `a3` (both
/// a lost word and a word cut in the middle, the two things this module promises never happen). `rest` is the
/// room left after the indent, so `wrap_hanging(t, w, w - 2)` is the shape every indenting caller wants.
///
/// Widths are counted in CHARS, not in terminal cells: a log or a model name that carries double-width glyphs
/// can still overrun its row by one cell per glyph. Upgrade to a width table if a box carries CJK log text.
pub fn wrap_hanging(text: &str, first: usize, rest: usize) -> Vec<String> {
    let first = first.max(1);
    let rest = rest.max(1);
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    for word in text.split_whitespace() {
        let mut todo = word.to_string();
        loop {
            // the limit of the row `cur` is being packed onto: the opening one, or one a caller will indent
            let width = if out.is_empty() { first } else { rest };
            let space = usize::from(!cur.is_empty());
            if cur.chars().count() + space + todo.chars().count() <= width {
                if space == 1 {
                    cur.push(' ');
                }
                cur.push_str(&todo);
                break;
            }
            if !cur.is_empty() {
                // it may still fit a line of its own, and that line's limit is the narrower one
                out.push(std::mem::take(&mut cur));
                continue;
            }
            // `cur` is empty and the word is wider than a whole line: cut it, as a last resort
            let mut it = todo.chars();
            let piece: String = it.by_ref().take(width).collect();
            let tail: String = it.collect();
            if tail.is_empty() {
                cur = piece;
                break;
            }
            out.push(piece);
            todo = tail;
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

pub fn human_uptime(s: u64) -> String {
    let d = s / 86400;
    let h = (s % 86400) / 3600;
    let m = (s % 3600) / 60;
    if d > 0 {
        format!("{d}d {h}h {m}m")
    } else if h > 0 {
        format!("{h}h {m}m")
    } else {
        format!("{m}m")
    }
}

pub fn human_bytes(b: u64) -> String {
    const G: f64 = 1024.0 * 1024.0 * 1024.0;
    const M: f64 = 1024.0 * 1024.0;
    let b = b as f64;
    if b >= G {
        format!("{:.0}G", b / G)
    } else if b >= M {
        format!("{:.0}M", b / M)
    } else {
        format!("{b}B")
    }
}

pub fn token(page: usize) -> &'static str {
    const SPIN: [&str; 4] = ["|", "/", "-", "\\"];
    SPIN[page % SPIN.len()]
}

/// The recorded c16 board boot (the brief's own lines, plus the two measured strings from TOS3-STATE.md). Used by
/// the snapshot regression tests and by `--snapshot ... --fixture`, so the two renders in a PR are the same frame
/// the tests compare - not a hand-typed mock that drifts.
pub fn c16_board() -> Facts {
    Facts {
        release: "rc-2026-11-03-c16".into(),
        // the c16 boot the fixtures freeze is the stick's (the demo path); INSTALLED is the other branch
        mode: Mode::Live,
        hostname: "strix".into(),
        uptime_s: 2 * 3600 + 13 * 60,
        secure_boot: SecureBoot::Enabled,
        ips: vec!["192.168.50.110".into()],
        key: Some("93112a22cafee2ad".into()),
        // the c16 payload shipped no avahi, which is why the recorded sample shows the name as not answering
        mdns: false,
        lemond_pid: Some(8882),
        lemond_listening: true,
        lemond_listed: true,
        gpu: Gpu {
            asked: true,
            device: Some("HRX0: AMD Radeon 8060S Graphics".into()),
            free_mib: Some(74158),
            note: "74158 MiB free".into(),
            vram_used: 2 * 1024 * 1024 * 1024,
            vram_total: 122880 * 1024 * 1024,
            gtt_used: 512 * 1024 * 1024,
            gtt_total: 61 * 1024 * 1024 * 1024,
            temp_c: Some(43),
        },
        npu: Npu { module: true, firmware: true, device: Some("accel0".into()), busy: false },
        models: Models {
            downloaded: vec!["Qwen3-0.6B-NPU-1bit".into(), "qwen3-0.6b-q4_k_m-1bit".into()],
            loaded: vec!["qwen3-0.6b-q4_k_m-1bit".into()],
            // the c16 board's catalogue: the NPU model on the `flm` recipe, the loaded GGUF on `llamacpp`, with the
            // backend our image records in recipe_options (the same values `models_keep_only_downloaded` parses)
            engines: vec![
                Engine {
                    model: "Qwen3-0.6B-NPU-1bit".into(),
                    recipe: "flm".into(),
                    backend: Some("npu".into()),
                },
                Engine {
                    model: "qwen3-0.6b-q4_k_m-1bit".into(),
                    recipe: "llamacpp".into(),
                    backend: Some("gpu".into()),
                },
            ],
        },
        engine: Some("llamacpp (gpu)".into()),
        fans: "fans: controlled (fan1 0 rpm fan2 0 rpm)".into(),
        temp_c: Some(43),
        data: Some((62277025792, 55800000000)),
        stats: Stats { tps: Some(330.75), ttft_s: Some(0.0103), requests: Some(4), active: Some(0) },
        logs: vec![
            "KRN [    1.100000] amdgpu 0000:c7:00.0: HRX runtime registered HRX0".into(),
            "KRN [    1.200000] amdxdna 0000:c7:00.1: firmware loaded".into(),
            "LEM 2026-11-03 12:07:38 llama-server: listening on 127.0.0.1:8001".into(),
            "LEM 2026-11-03 12:07:41 lemond: POST /api/v1/chat/completions 200 (327 tokens, 330.75 tok/s)".into(),
        ],
        idle: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Every fixture below is either a sample the board produced (quoted in ~/briefs/TCONSOLE-TUI.md and
    // TOS3-STATE.md) or the payload's own documented response body. None of them was invented to make a parser
    // pass: each is the shape the appliance really answers.

    #[test]
    fn hrx_line_from_the_board() {
        // measured on strixhalo: `llama-server --list-devices` with libhsa.env in the environment
        let text = "\nAvailable devices:\n  HRX0: AMD Radeon 8060S Graphics (Node 1) (gfx1151) (122880 MiB, 74158 MiB free)\n";
        let (name, free) = hrx_device(text).expect("the board's own line");
        assert_eq!(name, "HRX0: AMD Radeon 8060S Graphics");
        assert_eq!(free, Some(74158));
    }

    #[test]
    fn hrx_absent_when_nothing_loaded() {
        // run A and run D of the measurement in TOS3-STATE.md (no libhsa, then the no-SVM trio alone)
        assert!(hrx_device("Available devices:\n  (none)\n").is_none());
    }

    #[test]
    fn hrx_ignores_incompatible_and_takes_the_first_device() {
        let text = "HRX1: AMD Radeon 8060S Graphics (INCOMPATIBLE)\nHRX0: AMD Radeon 8060S Graphics (Node 1) (gfx1151) (122880 MiB, 74158 MiB free)\n";
        let (name, free) = hrx_device(text).expect("second line");
        assert_eq!(name, "HRX0: AMD Radeon 8060S Graphics");
        assert_eq!(free, Some(74158));
    }

    #[test]
    fn env0_from_the_shipped_file() {
        // `sh -c '. /etc/1bit/libhsa.env; env -0'` on the appliance: the exported trio plus the loader path
        let raw = b"HSA_USE_SVM=0\0HSA_USERPTR_FOR_PAGED_MEM=0\0HRX_ALLOW_NO_SVM=1\0LD_LIBRARY_PATH=/opt/rocm-therock/lib\0PATH=/usr/bin:/bin:/usr/sbin:/sbin\0";
        let env = parse_env0(raw);
        assert_eq!(
            env.get("LD_LIBRARY_PATH").map(String::as_str),
            Some("/opt/rocm-therock/lib")
        );
        assert_eq!(env.get("HRX_ALLOW_NO_SVM").map(String::as_str), Some("1"));
        assert_eq!(env.len(), 5);
    }

    #[test]
    fn the_mode_is_what_init_wrote() {
        // init.sh is the one that decides (its own rule: /data mounted and /data/.installed present), and it leaves
        // the answer in /etc/1bit. The console reads that instead of re-deriving it, and falls back to init's rule
        // when the marker is not there. Measured against dirs, not against this dev box.
        let root = std::env::temp_dir().join(format!("mode-in-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("etc/1bit")).unwrap();
        assert_eq!(
            mode_in(&root, true),
            Mode::Unknown,
            "an empty box has no mode to report"
        );
        fs::write(root.join("etc/1bit/live"), "").unwrap();
        assert_eq!(mode_in(&root, true), Mode::Live);
        // ... and a real installed data partition outranks a stale `live` marker: init's own rule is the decision,
        // the markers are written from it (this ordering was wrong in the first version - measured in QEMU)
        fs::create_dir_all(root.join("data")).unwrap();
        fs::write(root.join("data/.installed"), "").unwrap();
        assert_eq!(
            mode_in(&root, true),
            Mode::Installed,
            "a stale live marker outranked /data/.installed"
        );
        // the mount half of init's rule, which this function used to drop: the same file with /data NOT mounted is
        // not an installed boot (init would not have written the marker), and the menu agrees - measured in
        // ~/wt/os3i/tui-menu-mode-probe.sh, where the header said INSTALLED and the menu offered an install.
        assert_eq!(
            mode_in(&root, false),
            Mode::Live,
            "/data/.installed without /data mounted read as INSTALLED"
        );
        fs::remove_file(root.join("data/.installed")).unwrap();
        // an installed boot that somehow kept the live marker still reads installed: the marker init writes wins,
        // and it writes `installed` after the MODE banner
        fs::write(root.join("etc/1bit/installed"), "").unwrap();
        assert_eq!(mode_in(&root, true), Mode::Installed);
        // no markers at all (an init that could not write them) -> init's own fallback, /data/.installed
        let root2 = std::env::temp_dir().join(format!("mode-in2-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root2);
        fs::create_dir_all(root2.join("data")).unwrap();
        fs::write(root2.join("data/.installed"), "").unwrap();
        assert_eq!(mode_in(&root2, true), Mode::Installed);
        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&root2);
    }

    #[test]
    fn a_boot_with_data_mounted_and_no_marker_is_live() {
        // init.sh's else branch: INSTALLED needs /data + .installed; anything else is LIVE. The reason this matters is
        // the `(none)` row of ~/wt/tui-vm/mode-agreement-check.sh: the menu said live, the header was silent.
        assert_eq!(resolve(Mode::Unknown, true), Mode::Live);
        assert_eq!(resolve(Mode::Unknown, false), Mode::Unknown); // no /data: the box cannot say, so it does not invent
        assert_eq!(resolve(Mode::Installed, true), Mode::Installed);
        assert_eq!(resolve(Mode::Installed, false), Mode::Installed); // the marker alone is still an answer
        assert_eq!(resolve(Mode::Live, true), Mode::Live);
    }

    #[test]
    fn secure_boot_byte_is_the_fifth() {
        // measured efivarfs content of SecureBoot-* on a Secure Boot machine (rc.sysinit's own check agrees)
        assert_eq!(secure_boot_from(&[6, 0, 0, 0, 1]), SecureBoot::Enabled);
        assert_eq!(secure_boot_from(&[6, 0, 0, 0, 0]), SecureBoot::Disabled);
        assert_eq!(secure_boot_from(&[]), SecureBoot::Unknown);
    }

    #[test]
    fn the_engine_is_what_lemonade_reports() {
        // the recipe comes from /v1/models, the backend from /v1/health's device (what is answering right now) and
        // falls back to recipe_options (`onebit_backend` on our image, `<recipe>_backend` on stock Lemonade)
        let models = r#"{"data":[
            {"id":"qwen3-0.6b-q4_k_m-1bit","recipe":"llamacpp","downloaded":true,"recipe_options":{"onebit_backend":"gpu"}},
            {"id":"Qwen3-0.6B-NPU-1bit","recipe":"flm","downloaded":true,"recipe_options":{"onebit_backend":"npu"}},
            {"id":"qwen3-8b","recipe":"llamacpp","downloaded":true,"recipe_options":{"llamacpp_backend":"vulkan"}}
        ],"object":"list"}"#;
        let m = models_from(models);
        assert_eq!(m.engines.len(), 3);
        assert_eq!(m.engines[0].recipe, "llamacpp");
        assert_eq!(m.engines[0].backend.as_deref(), Some("gpu"));
        // stock Lemonade spells the backend `<recipe>_backend`
        assert_eq!(m.engines[2].backend.as_deref(), Some("vulkan"));

        let loaded = vec!["qwen3-0.6b-q4_k_m-1bit".to_string()];
        let health = r#"{"all_models_loaded":[
            {"model_name":"qwen3-0.6b-q4_k_m-1bit","device":"gpu","is_busy":false}
        ],"status":"ok"}"#;
        // health's device wins over the configured backend: it is what is answering
        assert_eq!(
            engine_of(&loaded, None, &m.engines, &health_devices(health)).as_deref(),
            Some("llamacpp (gpu)")
        );
        // no health entry -> the configured backend
        assert_eq!(
            engine_of(&loaded, None, &m.engines, &[]).as_deref(),
            Some("llamacpp (gpu)")
        );
        // a model the catalogue does not know, or nothing loaded at all
        let unknown = vec!["not-in-the-catalogue".to_string()];
        assert_eq!(engine_of(&unknown, None, &m.engines, &[]), None);
        assert_eq!(engine_of(&[], None, &m.engines, &[]), None);
        // a recipe with no backend reported at all: the recipe stands alone, nothing is invented
        let bare = r#"{"data":[{"id":"x","recipe":"llamacpp","downloaded":true}],"object":"list"}"#;
        let bm = models_from(bare);
        assert_eq!(bm.engines[0].backend, None);
        assert_eq!(
            engine_of(&["x".to_string()], None, &bm.engines, &[]).as_deref(),
            Some("llamacpp")
        );
    }

    #[test]
    fn the_engine_is_the_model_answering_not_the_first_loaded() {
        // Lemonade's own /v1/health shape: `max_models` allows one model per type, `all_models_loaded[]` carries
        // the embedding beside the llm in load order, and `model_loaded` names the one last accessed.
        let models = r#"{"data":[
            {"id":"nomic-embed","recipe":"llamacpp","downloaded":true,"recipe_options":{"llamacpp_backend":"cpu"}},
            {"id":"qwen3-0.6b-1bit","recipe":"flm","downloaded":true,"recipe_options":{"onebit_backend":"npu"}}
        ],"object":"list"}"#;
        let m = models_from(models);
        let loaded = vec!["nomic-embed".to_string(), "qwen3-0.6b-1bit".to_string()];
        let health = r#"{"model_loaded":"qwen3-0.6b-1bit","all_models_loaded":[
            {"model_name":"nomic-embed","type":"embedding","device":"cpu"},
            {"model_name":"qwen3-0.6b-1bit","type":"llm","device":"npu"}
        ],"status":"ok"}"#;
        let devices = health_devices(health);
        // load order says embedding; the box says the NPU chat model is the one answering
        assert_eq!(
            engine_of(
                &loaded,
                llm_model_of(health).as_deref(),
                &m.engines,
                &devices
            )
            .as_deref(),
            Some("flm (npu)")
        );
        // and `model_loaded` is only "most recently accessed": an embedding request moves it, the `llm` type does
        // not - the row must still name the chat engine
        let embed_last = r#"{"model_loaded":"nomic-embed","all_models_loaded":[
            {"model_name":"nomic-embed","type":"embedding","device":"cpu"},
            {"model_name":"qwen3-0.6b-1bit","type":"llm","device":"npu"}
        ],"status":"ok"}"#;
        assert_eq!(
            engine_of(
                &loaded,
                llm_model_of(embed_last).as_deref(),
                &m.engines,
                &health_devices(embed_last)
            )
            .as_deref(),
            Some("flm (npu)")
        );
        // a `model_loaded` the catalogue no longer knows must not blank the row: the loaded list still resolves
        let stale = r#"{"model_loaded":"gone","all_models_loaded":[]}"#;
        assert_eq!(
            engine_of(
                &loaded,
                llm_model_of(stale).as_deref(),
                &m.engines,
                &devices
            )
            .as_deref(),
            Some("llamacpp (cpu)")
        );
    }

    #[test]
    fn a_log_line_or_a_model_name_cannot_carry_an_escape_into_the_screen() {
        // measured before this: a log line containing ESC[2J ESC[31m put both sequences into the rendered frame byte for
        // byte, and the engine's progress bars end every line with ESC[K (which reached the pane as a literal `[K`)
        assert_eq!(
            screen_text("|=====| 9/9 - 1.24s/it\x1b[K"),
            "|=====| 9/9 - 1.24s/it"
        );
        assert_eq!(
            screen_text("name \"evil\x1b[2J\x1b[31mRED\" loaded"),
            "name \"evilRED\" loaded"
        );
        // OSC 8 (what a terminal uses for links: ESC ] 8 ; ; uri ST, ST being ESC backslash) and the short two-byte escapes
        assert_eq!(
            screen_text("\x1b]8;;http://x\x1b\\seen\x1b]8;;\x1b\\"),
            "seen"
        );
        assert_eq!(screen_text("\x1b]0;title\x07after-bel"), "after-bel");
        assert_eq!(screen_text("a\x1bMb"), "ab");
        // TAB has no tab stop in a pane; the rest of C0 and DEL are dropped
        assert_eq!(screen_text("a\tb"), "a b");
        assert_eq!(screen_text("a\x00\x07\x7fb"), "ab");
        // text is left alone, including the non-ASCII a pane uses every day
        for keep in ["SoC 78°C", "FANS 1200 rpm", "café", "┌─┐", "plain"] {
            assert_eq!(screen_text(keep), keep);
        }
        assert_eq!(screen_text(""), "");
        // and the catalogue is sanitised where it enters, because a model name is drawn: whatever bytes the JSON hands
        // over, what is DRAWN is cleaned - first the escape is decoded (`\uXXXX`, see json_unicode), then the control
        // bytes it decodes to are stripped, which is the order a real body arrives in.
        let esc = '\u{1b}';
        let json = format!(
            "{{\"data\":[{{\"id\":\"evil{esc}[2Jmodel\",\"created\":0,\"object\":\"model\",\"recipe\":\"llamacpp\",\"downloaded\":true,\"recipe_options\":{{\"onebit_backend\":\"gpu{esc}[31m\"}}}}]}}"
        );
        let m = models_from(&json);
        // the whole CSI goes, not just its ESC: those bytes are control, not text
        assert_eq!(m.downloaded, vec!["evilmodel"]);
        assert_eq!(m.engines[0].backend.as_deref(), Some("gpu"));
    }

    #[test]
    fn a_json_escape_is_decoded_before_it_becomes_a_cell() {
        // The shape a serialiser actually produces for a non-ASCII name: Python's `json.dumps` escapes by default, so
        // Lemonade's catalogue hands over `\u00e9` rather than the UTF-8 byte. Before this the row said `cafu00e9`.
        assert_eq!(
            json_str(r#"{"id":"caf\u00e9","recipe":"x"}"#, "id").as_deref(),
            Some("café")
        );
        assert_eq!(
            json_str(r#"{"id":"x","recipe":"\u65e5\u672c\u8a9e"}"#, "recipe").as_deref(),
            Some("日本語")
        );
        // a surrogate pair is ONE character; a lone half of one is not a character at all
        assert_eq!(
            json_str(r#"{"id":"\ud83d\ude00"}"#, "id").as_deref(),
            Some("\u{1F600}")
        );
        assert_eq!(
            json_str(r#"{"id":"a\ud83db"}"#, "id").as_deref(),
            Some("a\u{FFFD}b")
        );
        // escapes that are characters in their own right, which used to come through as the letter
        assert_eq!(
            json_str(r#"{"id":"a\rb\bc\fd"}"#, "id").as_deref(),
            Some("a\rb\u{8}c\u{c}d")
        );
        // an escape this reader does not know, and a truncated one, keep what the bytes said
        assert_eq!(json_str(r#"{"id":"a\qb"}"#, "id").as_deref(), Some("aqb"));
        assert_eq!(json_str(r#"{"id":"a\u12"}"#, "id").as_deref(), Some("au12"));
        // and nothing else moved
        assert_eq!(
            json_str(r#"{"id":"plain-1bit","recipe":"llamacpp"}"#, "id").as_deref(),
            Some("plain-1bit")
        );
    }

    #[test]
    fn an_escaped_catalogue_name_reaches_the_engine_row_decoded() {
        // The unit test above is about the reader; this is about the row a person reads: the escape is decoded, the
        // sanitiser then has real bytes to clean, and what is drawn is the name the catalogue meant.
        let json = r#"{"data":[{"id":"qwen3-caf\u00e9","created":0,"object":"model","recipe":"llamacpp","downloaded":true,
            "recipe_options":{"onebit_backend":"gpu"}}]}"#;
        let m = models_from(json);
        assert_eq!(m.downloaded, vec!["qwen3-café"]);
        assert_eq!(m.engines[0].recipe, "llamacpp");
        assert_eq!(m.engines[0].backend.as_deref(), Some("gpu"));
        // (loaded: the catalogue's own names; serving: what /api/v1/health says answered)
        let loaded = m.downloaded.clone();
        assert_eq!(
            engine_of(&loaded, Some("qwen3-café"), &m.engines, &[]),
            Some("llamacpp (gpu)".into())
        );
        // and a body that escapes a CONTROL character is decoded first and then stripped, in that order: the cell never
        // sees the ESC. (`\u001b` used to arrive here as the four characters `u001b`, so the sanitiser had nothing to do.)
        let evil = r#"{"data":[{"id":"evil\u001b[2Jmodel","created":0,"object":"model","recipe":"llamacpp","downloaded":true,
            "recipe_options":{"onebit_backend":"gpu\u001b[31m"}}]}"#;
        let e = models_from(evil);
        assert_eq!(e.downloaded, vec!["evilmodel"]);
        assert_eq!(e.engines[0].backend.as_deref(), Some("gpu"));
    }

    #[test]
    fn models_keep_only_downloaded() {
        // the shape /api/v1/models documents, with the catalogue's undownloaded entry alongside
        let json = r#"{"data":[
            {"id":"Qwen3-0.6B-NPU-1bit","created":0,"object":"model","recipe":"flm","downloaded":true,"recipe_options":{"onebit_backend":"npu"}},
            {"id":"Qwen3-8B-1bit","created":0,"object":"model","recipe":"llamacpp","downloaded":false,"recipe_options":{}},
            {"id":"qwen3-0.6b-q4_k_m-1bit","created":0,"object":"model","recipe":"llamacpp","downloaded":true,"recipe_options":{"onebit_backend":"gpu"}}
        ],"object":"list"}"#;
        let m = models_from(json);
        assert_eq!(
            m.downloaded,
            vec!["Qwen3-0.6B-NPU-1bit", "qwen3-0.6b-q4_k_m-1bit"]
        );
    }

    #[test]
    fn health_loads_and_npu_busy() {
        let json = r#"{"status":"ok","version":"2026.43.0","model_loaded":"Qwen3-0.6B-NPU-1bit","all_models_loaded":[
            {"model_name":"Qwen3-0.6B-NPU-1bit","device":"npu","is_busy":false,"is_streaming":false,"status":"ready"},
            {"model_name":"qwen3-0.6b-q4_k_m-1bit","device":"gpu","is_busy":true,"is_streaming":true,"status":"in_use"}
        ],"websocket_port":9001}"#;
        let (loaded, npu_busy) = health_from(json);
        assert_eq!(loaded.len(), 2);
        assert!(!npu_busy, "the busy model is the GPU one");
    }

    #[test]
    fn stats_reads_the_last_request() {
        // the documented /v1/stats body, which carries the same rate the c17 board measured (330.75 tok/s)
        let json = r#"{"time_to_first_token":0.010258,"tokens_per_second":330.7515771574438,"output_tokens":327,"request_count_total":4,"live":{"active_requests":2,"estimated_tokens_per_second":0.0}}"#;
        let s = stats_from(json);
        assert_eq!(s.tps.map(|v| v.round()), Some(331.0));
        assert_eq!(s.requests, Some(4));
        assert_eq!(s.active, Some(2));
    }

    #[test]
    fn http_body_plain_and_chunked() {
        let plain = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello";
        assert_eq!(parse_http(plain).as_deref(), Some("hello"));
        let chunked = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        assert_eq!(parse_http(chunked).as_deref(), Some("hello world"));
        // the appliance answers 401 without the key; that is "no data", not "no models"
        let unauth = b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 2\r\n\r\n{}";
        assert!(parse_http(unauth).is_none());
    }

    #[test]
    fn ips_from_the_c16_board() {
        let out = "2: enp1s0    inet 192.168.50.110/24 brd 192.168.50.255 scope global dynamic enp1s0\\       valid_lft 86390sec preferred_lft 86390sec\n";
        assert_eq!(ips_from(out), vec!["192.168.50.110"]);
    }

    #[test]
    fn api_key_from_lemond_conf() {
        let conf = "LEMONADE_PORT=13305\nLEMONADE_API_KEY=93112a22cafee2ad0f3\n";
        assert_eq!(api_key_from(conf).as_deref(), Some("93112a22cafee2ad0f3"));
        assert_eq!(api_key_from("LEMONADE_API_KEY=\n"), None);
    }

    #[test]
    fn netstat_listing_is_only_a_hint() {
        let net = "Active Internet connections\ntcp        0      0 127.0.0.1:13305         0.0.0.0:*               LISTEN\n";
        assert!(listens_on_13305(net));
        assert!(!listens_on_13305("tcp 0 0 127.0.0.1:22 0.0.0.0:* LISTEN\n"));
    }

    #[test]
    fn pid_of_lemond() {
        let ps = "  1 systemd\n 8882 lemond\n 9001 llama-server\n";
        assert_eq!(pid_of(ps, "lemond"), Some(8882));
    }

    #[test]
    fn df_row_is_total_and_free() {
        let df = "Filesystem      1B-blocks       Used   Available Use% Mounted on\n/dev/sda2    62277025792 6000000000 55800000000  10% /data\n";
        assert_eq!(df_from(df), Some((62277025792, 55800000000)));
    }

    #[test]
    fn the_gpu_probe_is_not_on_a_clock() {
        // 12-15: `llama-server --list-devices` opens the device; re-asking every 120 s is what wedged a running
        // server's HRX publication queue (121 s stalls starting within 0.3-2.5 s of this probe; 0 stalls in 40
        // servers with no probe). Once a cache exists, only an explicit refresh or an IDLE box may ask again.
        assert!(gpu_reprobe(false, None, false)); // no cache yet in this boot: the once-at-start probe
        assert!(!gpu_reprobe(false, Some(0), false)); // fresh cache
        assert!(!gpu_reprobe(false, Some(119), true)); // fresh cache, idle or not
        assert!(!gpu_reprobe(false, Some(120), false)); // old cache while a model may be up: stale-while-in-use
        assert!(gpu_reprobe(false, Some(120), true)); // old cache on an idle box: nothing to wedge
        assert!(gpu_reprobe(true, Some(1), false)); // `r`: the explicit refresh always asks
        assert!(gpu_reprobe(true, None, false)); // and so does it with no cache
    }

    #[test]
    fn kfd_openers_are_found_and_this_process_is_skipped() {
        // a recorded /proc tree: 100 is a running llama-bench with /dev/kfd open, 200 has only card0, 300's fd
        // table sits in the skip list (this TUI's own pid)
        let root = std::env::temp_dir().join(format!("1bit-tui-kfd-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        for (pid, comm, links) in [
            (
                "100",
                "llama-bench",
                vec![("3", "/dev/kfd"), ("4", "/dev/dri/card0")],
            ),
            (
                "200",
                "loom-serve",
                vec![("0", "/dev/null"), ("2", "/dev/kfd")],
            ),
            ("300", "1bit-console-tui", vec![("3", "/dev/kfd")]),
        ] {
            fs::create_dir_all(root.join(pid).join("fd")).unwrap();
            fs::write(root.join(pid).join("comm"), format!("{comm}\n")).unwrap();
            for (fd, target) in links {
                std::os::unix::fs::symlink(target, root.join(pid).join("fd").join(fd)).unwrap();
            }
        }
        let (users, unreadable) = kfd_users(root.to_str().unwrap(), "/dev/kfd", &[300]);
        assert_eq!(unreadable, 0);
        assert_eq!(
            users,
            vec![
                (100, "llama-bench".to_string()),
                (200, "loom-serve".to_string())
            ]
        );
        assert!(!kfd_idle(root.to_str().unwrap(), "/dev/kfd", &[300]));
        // skipping both openers leaves the box idle; a box with no kfd opener at all is idle too
        assert!(kfd_idle(
            root.to_str().unwrap(),
            "/dev/kfd",
            &[100, 200, 300]
        ));
        fs::remove_dir_all(root.join("100")).unwrap();
        fs::remove_dir_all(root.join("200")).unwrap();
        assert!(kfd_idle(root.to_str().unwrap(), "/dev/kfd", &[300]));
        // an fd table that cannot be read (here: a regular file where the directory should be) is "cannot see",
        // which is not idle: a non-root TUI must not re-probe on the guess that nobody is using the GPU
        fs::remove_file(root.join("300/comm")).ok();
        fs::remove_dir_all(root.join("300/fd")).unwrap();
        fs::write(root.join("300/fd"), "unreadable").unwrap();
        let (users, unreadable) = kfd_users(root.to_str().unwrap(), "/dev/kfd", &[]);
        assert!(users.is_empty());
        assert_eq!(unreadable, 1);
        assert!(!kfd_idle(root.to_str().unwrap(), "/dev/kfd", &[]));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn gpu_mem_reads_whichever_card_reports_vram() {
        // a machine whose first DRM node reports nothing (the appliance's own layout: card0 is the display
        // controller, the APU reports VRAM) - a hardcoded card0..card2 list would show 0 there
        let root = std::env::temp_dir().join(format!("1bit-tui-drm-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("card0/device")).unwrap();
        fs::create_dir_all(root.join("card1/device")).unwrap();
        fs::write(root.join("card0/device/mem_info_vram_total"), "0\n").unwrap();
        fs::write(
            root.join("card1/device/mem_info_vram_total"),
            "128849018880\n",
        )
        .unwrap();
        fs::write(root.join("card1/device/mem_info_vram_used"), "2147483648\n").unwrap();
        fs::write(
            root.join("card1/device/mem_info_gtt_total"),
            "65498251264\n",
        )
        .unwrap();
        fs::write(root.join("card1/device/mem_info_gtt_used"), "536870912\n").unwrap();
        let mut g = Gpu::default();
        gpu_mem_in(&root.to_string_lossy(), &mut g);
        assert_eq!(g.vram_total, 128849018880);
        assert_eq!(g.vram_used, 2147483648);
        assert_eq!(g.gtt_total, 65498251264);
        // and a directory with no card at all leaves the struct alone rather than inventing numbers
        let empty = root.join("none");
        fs::create_dir_all(&empty).unwrap();
        let mut g2 = Gpu::default();
        gpu_mem_in(&empty.to_string_lossy(), &mut g2);
        assert_eq!(g2.vram_total, 0);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn fans_prefer_the_board() {
        // the c16 board's own line
        let board = "fans: controlled (fan1 0 rpm fan2 0 rpm)\n";
        assert_eq!(
            fans_from(board, &[]),
            "fans: controlled (fan1 0 rpm fan2 0 rpm)"
        );
        assert_eq!(fans_from("", &[("fan1".into(), 1234)]), "fans: fan1=1234");
        assert!(fans_from("", &[]).contains("not readable"));
    }

    #[test]
    fn log_pane_hides_polls_and_keeps_the_chats() {
        // c26 item 1, the shape of the c25 take: the pages poll, a chat happens, something loads, something fails.
        let mut all: Vec<String> = (0..40)
            .map(|i| {
                format!(
                    "LEM 2026-11-05 05:21:{:02}.000 [Debug] (Server) GET /api/v1/models",
                    i % 60
                )
            })
            .collect();
        all.push(
            "LEM 2026-11-05 05:21:41.000 [Debug] (Server) POST /api/v1/chat/completions".into(),
        );
        all.push("LEM 2026-11-05 05:21:52.000 [Info] (ModelManager) Loading model".into());
        all.push("LEM 2026-11-05 05:21:53.000 [Error] (Server) backend exited 1".into());
        all.push("KRN [   12.1] amdxdna 0000:c6:00.1: TDR timeout detected".into());

        let pane = pane_lines(all.clone(), 400);
        assert!(
            !pane.iter().any(|l| is_poll_noise(l)),
            "a poll reached the pane: {pane:?}"
        );
        assert!(
            pane.iter()
                .any(|l| l.contains("POST /api/v1/chat/completions")),
            "the chat is gone"
        );
        assert!(pane.iter().any(|l| l.contains("Loading model")));
        assert!(
            pane.iter().any(|l| l.contains("backend exited 1")),
            "an error is never hidden"
        );
        assert!(
            pane.iter().any(|l| l.contains("TDR timeout")),
            "a kernel line is never hidden"
        );
        assert_eq!(
            pane.last().unwrap(),
            "LEM (40 debug lines hidden: GET /api/v1 polling)"
        );

        // no polls, no marker: an honest pane says nothing about noise that never happened
        let quiet = pane_lines(
            vec!["KRN [ 1.0] amdgpu: HRX runtime registered".into()],
            400,
        );
        assert_eq!(quiet.len(), 1);
        // and the cap counts the marker, so the pane never grows by a line when there is noise
        let many: Vec<String> = (0..50).map(|i| format!("LEM event {i}")).collect();
        assert_eq!(pane_lines(many, 10).len(), 10);
    }

    #[test]
    fn human_sizes() {
        assert_eq!(human_uptime(2 * 3600 + 13 * 60), "2h 13m");
        assert_eq!(human_uptime(3 * 86400 + 60), "3d 0h 1m");
        assert_eq!(human_bytes(62277025792), "58G");
    }

    #[test]
    fn a_continuation_fits_the_row_it_is_drawn_on() {
        // The indent a caller adds to a continuation row is part of that row's budget. Wrapping to the full
        // width and indenting afterwards put the row two cells past the pane, and the widget clipped the end:
        // at 80x25 a wrapped Lemonade record lost `a38` and drew `a3`. This holds the two widths apart.
        let text = "LEM a01 a02 a03 a04 a05 a06 a07 a08 a09 a10 a11 a12 a13 a14 a15 a16 a17 a18 a19 a20 a21 a22";
        for w in 8..=120usize {
            let lines = wrap_hanging(text, w, w.saturating_sub(2));
            for (i, line) in lines.iter().enumerate() {
                let room = if i == 0 { w } else { w.saturating_sub(2) };
                assert!(
                    line.chars().count() <= room.max(1),
                    "width {w}: row {i} is {} cells in a {room}-cell row: {line:?}",
                    line.chars().count()
                );
            }
            // and nothing is lost on the way, which is the half the width check cannot see
            let joined: Vec<&str> = lines.iter().flat_map(|l| l.split_whitespace()).collect();
            assert_eq!(joined.join(" "), text, "width {w} lost or reordered text");
        }
        // the shape is unchanged when the two agree (every caller that does not indent keeps wrap_words)
        for w in 1..=40usize {
            assert_eq!(
                wrap_words("alpha beta gamma delta", w),
                wrap_hanging("alpha beta gamma delta", w, w)
            );
        }
    }

    #[test]
    fn wrap_never_cuts_a_word() {
        // the c16 board's defect: "NPU amdxdna loaded, firmware prese|" - "present" must survive at any width
        let text = "NPU amdxdna loaded, firmware present, accel0";
        for w in 8..=60 {
            for line in wrap_words(text, w) {
                assert!(
                    line.chars().count() <= w.max(1),
                    "width {w}: {line:?} too long"
                );
                for word in line.split_whitespace() {
                    assert!(
                        text.split_whitespace().any(|t| t == word),
                        "width {w}: {word:?} is a cut word"
                    );
                }
            }
            let lines = wrap_words(text, w);
            let joined: Vec<&str> = lines.iter().flat_map(|l| l.split_whitespace()).collect();
            assert_eq!(joined.join(" "), text, "width {w} lost or reordered text");
        }
    }

    #[test]
    fn kernel_filter_keeps_the_gpu_and_npu() {
        let dmesg = "[    1.1] amdgpu: HRX runtime registered no device\n[    1.2] usb 1-1: new high-speed USB device\n[    1.3] amdxdna 0000:c7:00.1: bound\n";
        let kept = kernel_lines(dmesg);
        assert_eq!(kept.len(), 2);
        assert!(kept[0].contains("amdgpu") && kept[1].contains("amdxdna"));
    }
}
