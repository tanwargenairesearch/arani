//! Environment switches.
//!
//! Arani's runtime switches are named `ARANI_*`. For one release after the rename, the `MUSE_*` name
//! a switch had before is still read: on its own it works and warns once, and when both names are
//! set the `ARANI_*` value wins. Paths to Muse's own files (`MUSE_DIR`, `DFLASH_DIR`) belong to the
//! model, not the engine, and keep their names.

use std::env::VarError;
use std::sync::Mutex;

/// `std::env::var(name)` for an `ARANI_*` switch, falling back to its old `MUSE_*` name.
pub fn var(name: &str) -> Result<String, VarError> {
    resolve(name, |n| std::env::var(n), warn_once)
}

fn resolve(
    name: &str,
    get: impl Fn(&str) -> Result<String, VarError>,
    warn: impl Fn(&str, String),
) -> Result<String, VarError> {
    let new = get(name);
    let Some(rest) = name.strip_prefix("ARANI_") else {
        return new;
    };
    let old = format!("MUSE_{rest}");
    match (new, get(old.as_str())) {
        (Ok(v), Ok(o)) => {
            if v != o {
                warn(old.as_str(), format!("{old}={o} is ignored: {name}={v} is set"));
            }
            Ok(v)
        }
        (Ok(v), Err(_)) => Ok(v),
        (Err(_), Ok(o)) => {
            warn(old.as_str(), format!("{old} is deprecated: use {name}"));
            Ok(o)
        }
        (Err(e), Err(_)) => Err(e),
    }
}

/// Prints each old name's warning once per process.
fn warn_once(old: &str, message: String) {
    static WARNED: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut warned = WARNED.lock().unwrap_or_else(|e| e.into_inner());
    if !warned.iter().any(|w| w == old) {
        warned.push(old.to_string());
        eprintln!("warning: {message}");
    }
}

#[cfg(test)]
mod tests {
    use super::resolve;
    use std::cell::RefCell;
    use std::env::VarError;

    /// Resolves `name` against `set` rather than the process environment, which tests on parallel
    /// threads would share. Returns the value and the warnings.
    fn run(set: &[(&str, &str)], name: &str) -> (Result<String, VarError>, Vec<String>) {
        let warned = RefCell::new(Vec::new());
        let got = resolve(
            name,
            |n| set.iter().find(|(k, _)| *k == n).map(|(_, v)| v.to_string()).ok_or(VarError::NotPresent),
            |_, m| warned.borrow_mut().push(m),
        );
        (got, warned.into_inner())
    }

    #[test]
    fn the_new_name_is_read() {
        let (got, warned) = run(&[("ARANI_X", "1")], "ARANI_X");
        assert_eq!(got, Ok("1".to_string()));
        assert!(warned.is_empty());
    }

    #[test]
    fn the_old_name_still_works_and_warns() {
        let (got, warned) = run(&[("MUSE_X", "0")], "ARANI_X");
        assert_eq!(got, Ok("0".to_string()));
        assert_eq!(warned.len(), 1);
        assert!(warned[0].contains("MUSE_X is deprecated"), "{warned:?}");
    }

    #[test]
    fn the_new_name_wins_over_a_different_old_one() {
        let (got, warned) = run(&[("ARANI_X", "64x64"), ("MUSE_X", "32x32")], "ARANI_X");
        assert_eq!(got, Ok("64x64".to_string()));
        assert_eq!(warned.len(), 1);
    }

    #[test]
    fn the_same_value_under_both_names_is_quiet() {
        let (got, warned) = run(&[("ARANI_X", "0"), ("MUSE_X", "0")], "ARANI_X");
        assert_eq!(got, Ok("0".to_string()));
        assert!(warned.is_empty());
    }

    #[test]
    fn neither_name_is_not_present() {
        let (got, warned) = run(&[], "ARANI_X");
        assert_eq!(got, Err(VarError::NotPresent));
        assert!(warned.is_empty());
    }

    #[test]
    fn other_names_are_read_as_they_are() {
        let (got, warned) = run(&[("MUSE_DIR", "/m")], "MUSE_DIR");
        assert_eq!(got, Ok("/m".to_string()));
        assert!(warned.is_empty());
    }
}
