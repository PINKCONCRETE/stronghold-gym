//! Negative controls for the Windows offline acceptance runner (separate from ash-field).
#[cfg(windows)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::{
        env,
        ffi::c_void,
        net::{Ipv4Addr, SocketAddrV4, TcpStream},
        process::Command,
        time::Duration,
    };
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetProcessMitigationPolicy(
            process: *mut c_void,
            policy: i32,
            out: *mut u32,
            size: usize,
        ) -> i32;
    }
    fn policy(id: i32) -> std::io::Result<u32> {
        let mut value = 0;
        // SAFETY: a process pseudo-handle and a writable DWORD of the required size.
        let ok = unsafe { GetProcessMitigationPolicy(GetCurrentProcess(), id, &mut value, 4) };
        if ok == 0 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(value)
        }
    }
    let port = env::args().nth(1).ok_or("missing loopback listener port")?;
    if port == "child" {
        return Ok(());
    }
    let child_policy = policy(13)?;
    let dynamic_policy = policy(2)?;
    let child_error = Command::new(env::current_exe()?)
        .arg("child")
        .status()
        .err()
        .and_then(|e| e.raw_os_error());
    let addr = SocketAddrV4::new(Ipv4Addr::LOCALHOST, port.parse()?);
    let socket_error = TcpStream::connect_timeout(&addr.into(), Duration::from_secs(2)).err();
    let socket_kind = socket_error.as_ref().map(|e| e.kind());
    println!(
        "{}",
        serde_json::json!({"childPolicy":child_policy,"childError":child_error,
        "dynamicCodePolicy":dynamic_policy,"loopbackError":socket_kind.map(|k|format!("{k:?}"))})
    );
    if child_policy & 1 == 0
        || dynamic_policy & 1 == 0
        || !matches!(child_error, Some(5 | 1260))
        || !matches!(
            socket_kind,
            Some(std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::TimedOut)
        )
    {
        return Err("Windows negative control failed".into());
    }
    Ok(())
}

#[cfg(not(windows))]
fn main() {
    eprintln!("This probe requires Windows");
    std::process::exit(1);
}
