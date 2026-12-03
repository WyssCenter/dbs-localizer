// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

//! Network path of a download (`specs/15` §4.4 rule 9): proxy choice per URL, direct fallback
//! when a system proxy fails, and the certificate roots.

use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const CACHE_TTL: Duration = Duration::from_secs(600);

pub(crate) fn root_certs() -> ureq::tls::RootCerts {
    static PLATFORM: OnceLock<bool> = OnceLock::new();
    if *PLATFORM.get_or_init(platform_roots_usable) {
        ureq::tls::RootCerts::PlatformVerifier
    } else {
        ureq::tls::RootCerts::WebPki
    }
}

pub(crate) fn use_platform_roots(os_trust_api: bool, native_certs_found: usize) -> bool {
    os_trust_api || native_certs_found > 0
}

#[cfg(any(windows, target_vendor = "apple"))]
fn platform_roots_usable() -> bool {
    use_platform_roots(true, 0)
}

#[cfg(not(any(windows, target_vendor = "apple")))]
fn platform_roots_usable() -> bool {
    use_platform_roots(false, rustls_native_certs::load_native_certs().certs.len())
}

pub(crate) fn proxy_for(url: &str) -> Option<ureq::Proxy> {
    if let Some(p) = ureq::Proxy::try_from_env() {
        return Some(p);
    }
    let proxy = system_proxy_for(url)?;
    ureq::Proxy::new(&proxy).ok()
}

fn env_no_proxy() -> Option<String> {
    ["NO_PROXY", "no_proxy"]
        .iter()
        .find_map(|k| std::env::var(k).ok().filter(|v| !v.trim().is_empty()))
}

fn uses_system_proxy(url: &str) -> bool {
    ureq::Proxy::try_from_env().is_none() && system_proxy_for(url).is_some()
}

fn system_proxy_for(url: &str) -> Option<String> {
    let (scheme, host) = scheme_and_host(url)?;
    if scheme != "https" || is_loopback(&host) {
        return None;
    }
    if env_no_proxy().is_some_and(|list| no_proxy_matches(&list, &host)) {
        return None;
    }
    let key = format!("{scheme}://{host}");
    let now = Instant::now();
    if let Some(hit) = cache()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(&key, now)
    {
        return hit;
    }
    let found = platform::lookup(&scheme, &host);
    cache()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .put(key, now, found.clone());
    found
}

#[derive(Default)]
struct TtlCache {
    entries: HashMap<String, (Instant, Option<String>)>,
}

impl TtlCache {
    fn get(&self, key: &str, now: Instant) -> Option<Option<String>> {
        let (at, value) = self.entries.get(key)?;
        (now.saturating_duration_since(*at) < CACHE_TTL).then(|| value.clone())
    }

    fn put(&mut self, key: String, now: Instant, value: Option<String>) {
        self.entries.insert(key, (now, value));
    }

    fn forget(&mut self, key: &str) {
        self.entries.remove(key);
    }
}

fn cache() -> &'static Mutex<TtlCache> {
    static CACHE: OnceLock<Mutex<TtlCache>> = OnceLock::new();
    CACHE.get_or_init(Default::default)
}

fn cache_key(url: &str) -> Option<String> {
    scheme_and_host(url).map(|(s, h)| format!("{s}://{h}"))
}

fn proxy_unusable(e: &ureq::Error) -> bool {
    match e {
        ureq::Error::ConnectProxyFailed(reason) => {
            reason.contains("did not respond") || reason.contains("responded 407")
        }
        ureq::Error::Io(_) | ureq::Error::HostNotFound => true,
        ureq::Error::Timeout(t) => matches!(t, ureq::Timeout::Connect),
        _ => false,
    }
}

pub(crate) fn call_direct_fallback(
    url: &str,
    run: impl FnMut(bool) -> Result<ureq::http::Response<ureq::Body>, ureq::Error>,
) -> Result<ureq::http::Response<ureq::Body>, ureq::Error> {
    let key = if uses_system_proxy(url) {
        cache_key(url)
    } else {
        None
    };
    fallback_with(key, cache(), |r| r.status().as_u16(), run)
}

fn fallback_with<T>(
    key: Option<String>,
    cache: &Mutex<TtlCache>,
    status: impl Fn(&T) -> u16,
    mut run: impl FnMut(bool) -> Result<T, ureq::Error>,
) -> Result<T, ureq::Error> {
    let Some(key) = key else {
        return run(false);
    };
    match run(false) {
        Err(via_proxy) if proxy_unusable(&via_proxy) => {
            let previous = {
                let mut c = cache.lock().unwrap_or_else(|p| p.into_inner());
                let previous = c.entries.get(&key).cloned();
                c.put(key.clone(), Instant::now(), None);
                previous
            };
            match run(true) {
                Ok(v) if (200..400).contains(&status(&v)) => Ok(v),
                _ => {
                    let mut c = cache.lock().unwrap_or_else(|p| p.into_inner());
                    match previous {
                        Some(entry) => {
                            c.entries.insert(key, entry);
                        }
                        None => c.forget(&key),
                    }
                    Err(via_proxy)
                }
            }
        }
        other => other,
    }
}

pub(crate) fn no_proxy_matches(list: &str, host: &str) -> bool {
    let host = host.to_ascii_lowercase();
    list_items(list).any(|entry| {
        let entry = entry.to_ascii_lowercase();
        if entry == "*" {
            return true;
        }
        match entry.strip_prefix("*.").or_else(|| entry.strip_prefix('.')) {
            Some(suffix) => host.ends_with(&format!(".{suffix}")),
            None => host == entry,
        }
    })
}

pub(crate) fn scheme_and_host(url: &str) -> Option<(String, String)> {
    let (scheme, rest) = url.split_once("://")?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or(rest);
    let authority = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    let host = if let Some(v6) = authority.strip_prefix('[') {
        v6.split_once(']').map_or(v6, |(h, _)| h)
    } else {
        authority.split_once(':').map_or(authority, |(h, _)| h)
    };
    if scheme.is_empty() || host.is_empty() {
        return None;
    }
    Some((scheme.to_ascii_lowercase(), host.to_ascii_lowercase()))
}

fn is_loopback(host: &str) -> bool {
    host == "localhost"
        || host.ends_with(".localhost")
        || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

fn list_items(list: &str) -> impl Iterator<Item = &str> {
    list.split(|c: char| c == ';' || c == ',' || c.is_whitespace())
        .map(str::trim)
        .filter(|e| !e.is_empty())
}

#[cfg(any(windows, test))]
pub(crate) fn choose_proxy(list: &str, scheme: &str) -> Option<String> {
    let mut fallback = None;
    for entry in list_items(list) {
        let (for_scheme, server) = match entry.split_once('=') {
            Some((s, v)) => (Some(s.trim().to_ascii_lowercase()), v.trim()),
            None => (None, entry),
        };
        match for_scheme {
            Some(s) if s == scheme => {
                if let Some(p) = proxy_uri(server) {
                    return Some(p);
                }
            }
            Some(_) => {}
            None => {
                if fallback.is_none() {
                    fallback = proxy_uri(server);
                }
            }
        }
    }
    fallback
}

#[cfg(any(windows, test))]
fn proxy_uri(server: &str) -> Option<String> {
    let server = server.trim_end_matches('/');
    if server.is_empty() {
        return None;
    }
    let lower = server.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        Some(server.to_owned())
    } else if lower.contains("://") {
        None
    } else {
        Some(format!("http://{server}"))
    }
}

#[cfg(any(windows, test))]
pub(crate) fn bypassed(bypass: &str, host: &str) -> bool {
    let host = host.to_ascii_lowercase();
    list_items(bypass).any(|entry| {
        let entry = entry.to_ascii_lowercase();
        if entry == "<local>" {
            return !host.contains('.');
        }
        let pattern = entry.split_once("://").map_or(entry.as_str(), |(_, r)| r);
        glob(pattern.as_bytes(), host.as_bytes())
    })
}

#[cfg(any(windows, test))]
fn glob(pattern: &[u8], text: &[u8]) -> bool {
    let (mut p, mut t) = (0usize, 0usize);
    let mut star: Option<(usize, usize)> = None;
    while t < text.len() {
        if p < pattern.len() && pattern[p] == b'*' {
            star = Some((p, t));
            p += 1;
        } else if p < pattern.len() && pattern[p] == text[t] {
            p += 1;
            t += 1;
        } else if let Some((sp, st)) = star {
            p = sp + 1;
            t = st + 1;
            star = Some((sp, st + 1));
        } else {
            return false;
        }
    }
    pattern[p..].iter().all(|&c| c == b'*')
}

#[cfg(not(windows))]
mod platform {
    pub(super) fn lookup(_scheme: &str, _host: &str) -> Option<String> {
        None
    }
}

#[cfg(windows)]
mod platform {
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};

    use windows_sys::Win32::Foundation::GlobalFree;
    use windows_sys::Win32::Networking::WinHttp::{
        WinHttpCloseHandle, WinHttpGetIEProxyConfigForCurrentUser, WinHttpGetProxyForUrl,
        WinHttpOpen, WinHttpSetTimeouts, WINHTTP_ACCESS_TYPE_NO_PROXY,
        WINHTTP_AUTOPROXY_AUTO_DETECT, WINHTTP_AUTOPROXY_CONFIG_URL, WINHTTP_AUTOPROXY_OPTIONS,
        WINHTTP_AUTO_DETECT_TYPE_DHCP, WINHTTP_AUTO_DETECT_TYPE_DNS_A,
        WINHTTP_CURRENT_USER_IE_PROXY_CONFIG, WINHTTP_PROXY_INFO,
    };

    use super::{bypassed, choose_proxy};

    const LOOKUP_TIMEOUT_MS: i32 = 10_000;

    struct WinString(*mut u16);

    impl WinString {
        fn get(&self) -> Option<String> {
            if self.0.is_null() {
                return None;
            }
            let mut len = 0usize;
            // SAFETY: WinHTTP returns NUL-terminated UTF-16 strings; the walk stops at the NUL.
            while unsafe { *self.0.add(len) } != 0 {
                len += 1;
            }
            // SAFETY: `len` code units before the NUL are initialised and owned by this value.
            let units = unsafe { std::slice::from_raw_parts(self.0, len) };
            let s = String::from_utf16_lossy(units);
            let s = s.trim();
            (!s.is_empty()).then(|| s.to_owned())
        }
    }

    impl Drop for WinString {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: WinHTTP allocates these strings with GlobalAlloc and the caller frees
                // them with GlobalFree, once; the pointer is not used afterwards.
                unsafe { GlobalFree(self.0.cast::<c_void>()) };
            }
        }
    }

    struct Session(*mut c_void);

    impl Drop for Session {
        fn drop(&mut self) {
            // SAFETY: the handle came from WinHttpOpen, is non-null and is closed once.
            unsafe { WinHttpCloseHandle(self.0) };
        }
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    pub(super) fn lookup(scheme: &str, host: &str) -> Option<String> {
        let mut cfg = WINHTTP_CURRENT_USER_IE_PROXY_CONFIG::default();
        // SAFETY: `cfg` is a live, zeroed struct that WinHTTP fills in; its strings are owned
        // by the WinString guards below.
        let ok = unsafe { WinHttpGetIEProxyConfigForCurrentUser(&mut cfg) };
        let auto_url = WinString(cfg.lpszAutoConfigUrl);
        let proxy = WinString(cfg.lpszProxy);
        let bypass = WinString(cfg.lpszProxyBypass);
        if ok == 0 {
            return None;
        }
        let auto_url = auto_url.get();
        let detect = cfg.fAutoDetect != 0;
        if detect || auto_url.is_some() {
            if let Some(found) = auto_proxy(scheme, host, detect, auto_url.as_deref()) {
                return found;
            }
        }
        let list = proxy.get()?;
        if bypass.get().is_some_and(|b| bypassed(&b, host)) {
            return None;
        }
        choose_proxy(&list, scheme)
    }

    fn auto_proxy(
        scheme: &str,
        host: &str,
        detect: bool,
        config_url: Option<&str>,
    ) -> Option<Option<String>> {
        let agent = wide("dbsloc");
        // SAFETY: `agent` is NUL-terminated; null proxy and bypass pointers are allowed with
        // WINHTTP_ACCESS_TYPE_NO_PROXY.
        let handle = unsafe {
            WinHttpOpen(
                agent.as_ptr(),
                WINHTTP_ACCESS_TYPE_NO_PROXY,
                null(),
                null(),
                0,
            )
        };
        if handle.is_null() {
            return None;
        }
        let session = Session(handle);
        // SAFETY: `session.0` is an open WinHTTP session handle.
        unsafe {
            WinHttpSetTimeouts(
                session.0,
                LOOKUP_TIMEOUT_MS,
                LOOKUP_TIMEOUT_MS,
                LOOKUP_TIMEOUT_MS,
                LOOKUP_TIMEOUT_MS,
            )
        };
        let config_wide = config_url.map(wide);
        let mut opts = WINHTTP_AUTOPROXY_OPTIONS {
            dwFlags: 0,
            dwAutoDetectFlags: 0,
            lpszAutoConfigUrl: null(),
            lpvReserved: null_mut(),
            dwReserved: 0,
            fAutoLogonIfChallenged: 1,
        };
        if detect {
            opts.dwFlags |= WINHTTP_AUTOPROXY_AUTO_DETECT;
            opts.dwAutoDetectFlags = WINHTTP_AUTO_DETECT_TYPE_DHCP | WINHTTP_AUTO_DETECT_TYPE_DNS_A;
        }
        if let Some(w) = &config_wide {
            opts.dwFlags |= WINHTTP_AUTOPROXY_CONFIG_URL;
            opts.lpszAutoConfigUrl = w.as_ptr();
        }
        let target = if host.contains(':') {
            format!("{scheme}://[{host}]/")
        } else {
            format!("{scheme}://{host}/")
        };
        let target = wide(&target);
        let mut info = WINHTTP_PROXY_INFO::default();
        // SAFETY: the session is open, `target` and the auto-config URL in `opts` are
        // NUL-terminated and outlive the call, and `info` is a live struct whose strings are
        // owned by the WinString guards below.
        let ok = unsafe { WinHttpGetProxyForUrl(session.0, target.as_ptr(), &mut opts, &mut info) };
        let proxy = WinString(info.lpszProxy);
        let bypass = WinString(info.lpszProxyBypass);
        if ok == 0 {
            return None;
        }
        if info.dwAccessType == WINHTTP_ACCESS_TYPE_NO_PROXY {
            return Some(None);
        }
        let Some(list) = proxy.get() else {
            return Some(None);
        };
        if bypass.get().is_some_and(|b| bypassed(&b, host)) {
            return Some(None);
        }
        Some(choose_proxy(&list, scheme))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_single_entry_serves_every_scheme() {
        assert_eq!(
            choose_proxy("proxy.example.org:8080", "https").as_deref(),
            Some("http://proxy.example.org:8080")
        );
        assert_eq!(
            choose_proxy(" proxy:3128 ", "http").as_deref(),
            Some("http://proxy:3128")
        );
    }

    #[test]
    fn a_scheme_entry_wins_over_a_plain_one() {
        let list = "plain:1;http=h1:80;HTTPS=h2:443";
        assert_eq!(
            choose_proxy(list, "https").as_deref(),
            Some("http://h2:443")
        );
        assert_eq!(choose_proxy(list, "http").as_deref(), Some("http://h1:80"));
        assert_eq!(choose_proxy(list, "ftp").as_deref(), Some("http://plain:1"));
    }

    #[test]
    fn an_entry_for_another_scheme_only_means_direct() {
        assert_eq!(choose_proxy("http=h1:80", "https"), None);
        assert_eq!(choose_proxy("socks=s:1080", "https"), None);
        assert_eq!(choose_proxy("", "https"), None);
    }

    #[test]
    fn several_entries_use_the_first_usable_one() {
        assert_eq!(
            choose_proxy("p1:8080 p2:8080", "https").as_deref(),
            Some("http://p1:8080")
        );
        assert_eq!(
            choose_proxy("socks://s:1080; p2:8080", "https").as_deref(),
            Some("http://p2:8080")
        );
    }

    #[test]
    fn a_proxy_scheme_prefix_is_kept() {
        assert_eq!(
            choose_proxy("https=https://secure:443/", "https").as_deref(),
            Some("https://secure:443")
        );
        assert_eq!(
            choose_proxy("http://p:8080", "https").as_deref(),
            Some("http://p:8080")
        );
    }

    #[test]
    fn local_bypasses_hosts_without_a_dot() {
        assert!(bypassed("<local>", "intranet"));
        assert!(!bypassed("<local>", "dataverse.harvard.edu"));
        assert!(bypassed("foo.org;<LOCAL>", "server"));
    }

    #[test]
    fn globs_and_plain_hosts_match_case_insensitively() {
        let list = "*.Example.org; 10.*, intranet.local";
        assert!(bypassed(list, "files.example.org"));
        assert!(bypassed(list, "A.B.EXAMPLE.ORG"));
        assert!(!bypassed(list, "example.org"));
        assert!(bypassed(list, "10.1.2.3"));
        assert!(bypassed(list, "Intranet.Local"));
        assert!(!bypassed(list, "intranet.local.evil.com"));
        assert!(!bypassed(list, "www.lead-dbs.org"));
        assert!(bypassed("*", "anything.org"));
        assert!(bypassed("http://*.harvard.edu", "dataverse.harvard.edu"));
        assert!(!bypassed("", "dataverse.harvard.edu"));
    }

    #[test]
    fn scheme_and_host_strip_port_user_and_path() {
        assert_eq!(
            scheme_and_host("HTTPS://User@Dataverse.Harvard.edu:443/api/x?y=1"),
            Some(("https".to_owned(), "dataverse.harvard.edu".to_owned()))
        );
        assert_eq!(
            scheme_and_host("http://[::1]:8080/a"),
            Some(("http".to_owned(), "::1".to_owned()))
        );
        assert_eq!(scheme_and_host("no-scheme"), None);
    }

    #[test]
    fn no_proxy_follows_the_environment_variable_syntax() {
        let list = ".harvard.edu, *.example.org,figshare.com";
        assert!(no_proxy_matches(list, "dataverse.harvard.edu"));
        assert!(!no_proxy_matches(list, "harvard.edu"));
        assert!(no_proxy_matches(list, "A.Example.org"));
        assert!(no_proxy_matches(list, "FIGSHARE.com"));
        assert!(!no_proxy_matches(list, "ndownloader.figshare.com"));
        assert!(!no_proxy_matches(list, "www.lead-dbs.org"));
        assert!(no_proxy_matches("*", "www.lead-dbs.org"));
        assert!(!no_proxy_matches("", "www.lead-dbs.org"));
    }

    #[test]
    fn web_pki_roots_are_the_fallback_without_a_system_store() {
        assert!(use_platform_roots(true, 0));
        assert!(use_platform_roots(false, 140));
        assert!(!use_platform_roots(false, 0));
    }

    #[test]
    fn plain_http_never_uses_a_system_proxy() {
        assert_eq!(system_proxy_for("http://tutor.lead-dbs.org:8000/x"), None);
    }

    #[test]
    fn cache_entries_expire_after_ten_minutes() {
        let mut c = TtlCache::default();
        let t0 = Instant::now();
        c.put("https://a".to_owned(), t0, Some("http://p:1".to_owned()));
        assert_eq!(
            c.get("https://a", t0 + Duration::from_secs(599)),
            Some(Some("http://p:1".to_owned()))
        );
        assert_eq!(c.get("https://a", t0 + CACHE_TTL), None);
        c.put("https://b".to_owned(), t0, None);
        assert_eq!(c.get("https://b", t0), Some(None));
        c.forget("https://b");
        assert_eq!(c.get("https://b", t0), None);
    }

    fn refused() -> ureq::Error {
        ureq::Error::Io(std::io::Error::from(std::io::ErrorKind::ConnectionRefused))
    }

    fn auth_required() -> ureq::Error {
        ureq::Error::ConnectProxyFailed(
            "proxy server responded 407/Proxy Authentication Required".to_owned(),
        )
    }

    fn seeded() -> Mutex<TtlCache> {
        let mut c = TtlCache::default();
        c.put(
            "https://h".to_owned(),
            Instant::now(),
            Some("http://p:8080".to_owned()),
        );
        Mutex::new(c)
    }

    fn cached(cache: &Mutex<TtlCache>) -> Option<Option<String>> {
        cache.lock().unwrap().get("https://h", Instant::now())
    }

    fn run_with(
        cache: &Mutex<TtlCache>,
        via_proxy: fn() -> ureq::Error,
        direct: fn() -> Result<u16, ureq::Error>,
    ) -> (Result<u16, ureq::Error>, Vec<bool>) {
        let mut calls = Vec::new();
        let out = fallback_with(
            Some("https://h".to_owned()),
            cache,
            |s| *s,
            |d| {
                calls.push(d);
                if d {
                    direct()
                } else {
                    Err(via_proxy())
                }
            },
        );
        (out, calls)
    }

    #[test]
    fn a_failing_system_proxy_is_retried_directly_once_and_remembered() {
        let cache = seeded();
        let (out, calls) = run_with(&cache, auth_required, || Ok(200));
        assert_eq!(out.unwrap(), 200);
        assert_eq!(calls, vec![false, true]);
        assert_eq!(cached(&cache), Some(None));
        let cache = seeded();
        let (out, _) = run_with(&cache, refused, || Ok(302));
        assert_eq!(out.unwrap(), 302);
        assert_eq!(cached(&cache), Some(None));
    }

    #[test]
    fn a_direct_retry_without_a_good_answer_keeps_the_proxy() {
        let outcomes: [fn() -> Result<u16, ureq::Error>; 4] = [
            || Ok(403),
            || Err(ureq::Error::StatusCode(503)),
            || Err(refused()),
            || Err(ureq::Error::Timeout(ureq::Timeout::RecvResponse)),
        ];
        for direct in outcomes {
            let cache = seeded();
            let (out, calls) = run_with(&cache, auth_required, direct);
            assert!(matches!(out, Err(ureq::Error::ConnectProxyFailed(_))));
            assert_eq!(calls, vec![false, true]);
            assert_eq!(cached(&cache), Some(Some("http://p:8080".to_owned())));
        }
    }

    #[test]
    fn a_proxy_that_answers_with_a_server_error_is_not_bypassed() {
        let cache = seeded();
        let (out, calls) = run_with(
            &cache,
            || ureq::Error::ConnectProxyFailed("proxy server responded 502/Bad Gateway".to_owned()),
            || Ok(200),
        );
        assert!(matches!(out, Err(ureq::Error::ConnectProxyFailed(_))));
        assert_eq!(calls, vec![false]);
        assert_eq!(cached(&cache), Some(Some("http://p:8080".to_owned())));
        let (_, calls) = run_with(
            &cache,
            || ureq::Error::ConnectProxyFailed("proxy server did not respond".to_owned()),
            || Ok(200),
        );
        assert_eq!(calls, vec![false, true]);
    }

    #[test]
    fn without_a_system_proxy_or_on_a_server_error_there_is_no_second_call() {
        let cache = Mutex::new(TtlCache::default());
        let mut calls = 0;
        let _: Result<u16, _> = fallback_with(
            None,
            &cache,
            |s| *s,
            |_| {
                calls += 1;
                Err(refused())
            },
        );
        assert_eq!(calls, 1);
        let mut calls = 0;
        let _: Result<u16, _> = fallback_with(
            Some("https://h".to_owned()),
            &cache,
            |s| *s,
            |_| {
                calls += 1;
                Err(ureq::Error::StatusCode(403))
            },
        );
        assert_eq!(calls, 1);
    }

    #[test]
    fn loopback_never_uses_a_system_proxy() {
        assert!(is_loopback("localhost"));
        assert!(is_loopback("127.0.0.1"));
        assert!(is_loopback("::1"));
        assert!(!is_loopback("www.lead-dbs.org"));
        assert_eq!(system_proxy_for("http://127.0.0.1:1234/x"), None);
    }
}
