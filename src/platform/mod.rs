//! Backend discovery: which platform-specific parsers apply to the machine we're running on.
//!
//! `detect` never picks a single winner. The portable backend (CPU, memory, processes, disks,
//! network -- everything `/proc` gives you on any Linux box) always applies and fills the
//! baseline `Sample`; accelerator backends such as `axera` layer their own fields (NPU, encoder,
//! media memory) onto that same `Sample` afterward, and only when they recognise the machine.
//! The reference device therefore gets both the generic panels and the accelerator panels from
//! one `detect()` call, while a plain Linux box just gets the generic ones.

pub mod axera;
pub mod portable;

use std::path::Path;

use crate::model::Platform;

/// Base path for Axera's `/proc` extension. A named `const` rather than a literal scattered
/// through the module, so the reference device's layout has one spelling; tests point
/// `Axera::new` / `Axera::is_present` at `samples/axera`-shaped directories instead of touching
/// this path.
pub const AX_ROOT: &str = "/proc/ax_proc";

/// Returns every backend that recognises this machine, portable first.
///
/// Called once at startup, not per refresh: the returned platforms are held for the process's
/// lifetime and each has `sample` called on it every tick, in order, writing into the same
/// `Sample`.
pub fn detect() -> Vec<Box<dyn Platform>> {
    detect_at(Path::new("/proc"), Path::new(AX_ROOT))
}

/// The testable core of `detect`: takes both roots explicitly so a test can point them at
/// fixture directories instead of a real `/proc`.
pub fn detect_at(proc_root: &Path, ax_root: &Path) -> Vec<Box<dyn Platform>> {
    let mut platforms: Vec<Box<dyn Platform>> = vec![Box::new(portable::Portable::with_root(proc_root))];
    if axera::Axera::is_present(ax_root) {
        platforms.push(Box::new(axera::Axera::new(ax_root)));
    }
    platforms
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn detect_at_includes_only_portable_when_axera_absent() {
        let dir = std::env::temp_dir().join(format!("ntop-detect-absent-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let platforms = detect_at(&dir, &dir.join("ax_proc_missing"));

        assert_eq!(platforms.len(), 1);
        assert_eq!(platforms[0].name(), "Generic Linux");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn detect_at_includes_axera_when_npu_dir_present() {
        let dir = std::env::temp_dir().join(format!("ntop-detect-present-{}", std::process::id()));
        let ax_root = dir.join("ax_proc");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(ax_root.join("npu")).unwrap();

        let platforms = detect_at(&dir, &ax_root);

        assert_eq!(platforms.len(), 2);
        assert_eq!(platforms[0].name(), "Generic Linux");
        assert_eq!(platforms[1].name(), "Axera");
        let _ = fs::remove_dir_all(&dir);
    }
}
