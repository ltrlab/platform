//! Keep a receiver's pages in RAM (mlockall), so a tick never waits for the kernel to read a page back in.
//!
//! In soak 7 (2026-12-21) the arms' receiver took one major page fault: a page of its own, dropped from RAM while
//! the session's logs filled the page cache, read back from the SD card. In that minute Helm saw drive feedback
//! 25.4 ms old, against the receiver's 30 ms feedback timeout, and the receiver's log for the 4 h holds one tick of
//! 7.57 ms work, its one missed deadline (soak 6: 0.62 ms at most over 2 h).
//!
//! It locks only where the robot user's locked-memory limit is unlimited (ops.realtime installs it): with a
//! finite limit, locking future mappings too would make the receiver's own allocations fail once it reached the
//! limit, which is worse than a page fault. Without the limit it runs as before and says so in its summary.

static STATUS: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Lock once, at the receiver's start: "locked", or why not (also kept for status()).
pub fn lock_memory() -> String {
    STATUS.get_or_init(attempt).clone()
}

/// What lock_memory() did, for the receiver's summary line; "not tried" before it ran.
pub fn status() -> &'static str {
    STATUS.get().map(String::as_str).unwrap_or("not tried")
}

fn attempt() -> String {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    if unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut limit) } != 0 {
        return "not locked: the locked-memory limit could not be read".into();
    }
    if !should_lock(limit.rlim_cur) {
        return format!(
            "not locked: the locked-memory limit is {} bytes, not unlimited (ops.realtime install)",
            limit.rlim_cur
        );
    }
    if unsafe { libc::mlockall(libc::MCL_CURRENT | libc::MCL_FUTURE) } != 0 {
        return format!(
            "not locked: mlockall failed ({})",
            std::io::Error::last_os_error()
        );
    }
    "locked".into()
}

/// Lock only under an unlimited limit, where locking every later mapping can never fail against it.
pub fn should_lock(soft_limit: libc::rlim_t) -> bool {
    soft_limit == libc::RLIM_INFINITY
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locks_only_under_an_unlimited_limit() {
        assert!(should_lock(libc::RLIM_INFINITY));
        assert!(!should_lock(8 * 1024 * 1024)); // A login's usual default.
        assert!(!should_lock(0));
    }
}
