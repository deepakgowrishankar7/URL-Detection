"""Layer 3: SSRF-hardened live network, DNS, RDAP, TLS, and redirect telemetry."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import re
import socket
import ssl
from typing import Any
from urllib.parse import urljoin

from cryptography import x509
from cryptography.hazmat.backends import default_backend
import dns.resolver
import requests

from src.config import get_config
from src.security.url_safety import defang_url, normalize_url, parse_url_parts, validate_public_target
from src.storage.database import Database


def _parse_iso_dt(value: str) -> datetime | None:
    if not value:
        return None
    cleaned = value.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def probe_dns(hostname: str, registered_domain: str, timeout_sec: float, db: Database | None) -> dict[str, Any]:
    """Query DNS records (A, AAAA, MX, NS, TXT) with SQLite TTL caching."""
    cache_key = f"dns:{hostname}"
    if db is not None:
        cached = db.cache_get(cache_key)
        if cached is not None:
            return cached

    # Use fast public resolvers directly so stale local/VPN adapters in Windows registry do not stall lookups
    resolver = dns.resolver.Resolver(configure=False)
    resolver.nameservers = ["1.1.1.1", "8.8.8.8", "9.9.9.9"]
    resolver.lifetime = min(timeout_sec, 1.5)
    resolver.timeout = min(timeout_sec, 1.2)

    result: dict[str, Any] = {
        "ok": False,
        "a_records": [],
        "aaaa_records": [],
        "mx_records": [],
        "ns_records": [],
        "has_spf": False,
        "min_ttl": None,
        "error": "",
    }

    ttls: list[int] = []
    try:
        for rtype, key in (("A", "a_records"), ("AAAA", "aaaa_records")):
            try:
                ans = resolver.resolve(hostname, rtype)
                result[key] = [r.to_text() for r in ans]
                if ans.rrset is not None:
                    ttls.append(int(ans.rrset.ttl))
            except Exception:
                pass

        domain_target = registered_domain or hostname
        for rtype, key in (("MX", "mx_records"), ("NS", "ns_records")):
            try:
                ans = resolver.resolve(domain_target, rtype)
                result[key] = [r.to_text() for r in ans][:5]
            except Exception:
                pass

        try:
            txt_ans = resolver.resolve(domain_target, "TXT")
            txt_vals = [r.to_text() for r in txt_ans]
            result["has_spf"] = any("v=spf1" in val.lower() for val in txt_vals)
        except Exception:
            pass

        result["min_ttl"] = min(ttls) if ttls else None
        result["ok"] = bool(result["a_records"] or result["aaaa_records"] or result["ns_records"])
    except Exception as exc:
        result["error"] = str(exc)

    if db is not None and result["ok"]:
        ttl = int(get_config()["telemetry"]["cache_ttl_sec"]["dns"])
        db.cache_set(cache_key, "dns", result, ttl)
    return result


def probe_rdap(registered_domain: str, timeout_sec: float, db: Database | None) -> dict[str, Any]:
    """Fetch registration age and registrar via RDAP JSON API."""
    if not registered_domain or "." not in registered_domain:
        return {"ok": False, "error": "No registrable domain"}

    cache_key = f"rdap:{registered_domain}"
    if db is not None:
        cached = db.cache_get(cache_key)
        if cached is not None:
            return cached

    result: dict[str, Any] = {
        "ok": False,
        "domain_age_days": None,
        "creation_date": None,
        "registrar": "",
        "error": "",
    }
    try:
        resp = requests.get(
            f"https://rdap.org/domain/{registered_domain}",
            timeout=timeout_sec,
            headers={"Accept": "application/rdap+json, application/json", "User-Agent": "PhishGuardML/1.0"},
        )
        if resp.status_code == 200:
            data = resp.json()
            for ev in data.get("events", []):
                if ev.get("eventAction") == "registration":
                    dt = _parse_iso_dt(ev.get("eventDate", ""))
                    if dt is not None:
                        age = max(0, (datetime.now(timezone.utc) - dt).days)
                        result["domain_age_days"] = age
                        result["creation_date"] = dt.date().isoformat()
                        break

            for ent in data.get("entities", []):
                if "registrar" in (ent.get("roles") or []):
                    vcard = ent.get("vcardArray", [])
                    if isinstance(vcard, list) and len(vcard) > 1:
                        for item in vcard[1]:
                            if isinstance(item, list) and len(item) >= 4 and item[0] == "fn":
                                result["registrar"] = str(item[3])
                                break
                    if result["registrar"]:
                        break
            result["ok"] = result["domain_age_days"] is not None or bool(result["registrar"])
        else:
            result["error"] = f"RDAP HTTP {resp.status_code}"
    except Exception as exc:
        result["error"] = str(exc)

    if db is not None and result["ok"]:
        ttl = int(get_config()["telemetry"]["cache_ttl_sec"]["rdap"])
        db.cache_set(cache_key, "rdap", result, ttl)
    return result


def probe_tls(hostname: str, resolved_ip: str, port: int, timeout_sec: float, db: Database | None) -> dict[str, Any]:
    """Inspect X.509 certificate by connecting directly to the SSRF-validated IP."""
    cache_key = f"tls:{hostname}:{port}"
    if db is not None:
        cached = db.cache_get(cache_key)
        if cached is not None:
            return cached

    result: dict[str, Any] = {
        "ok": False,
        "tls_valid": False,
        "self_signed": False,
        "issuer": "",
        "cert_age_days": None,
        "days_remaining": None,
        "san_count": 0,
        "error": "",
    }

    ctx = ssl.create_default_context()
    try:
        with socket.create_connection((resolved_ip, port), timeout=timeout_sec) as raw_sock:
            with ctx.wrap_socket(raw_sock, server_hostname=hostname) as tls_sock:
                der_bytes = tls_sock.getpeercert(binary_form=True)
                result["tls_valid"] = True
    except ssl.SSLCertVerificationError as exc:
        result["error"] = f"TLS verification failed: {exc}"
        # Still try reading unverified peer cert to inspect self-signed metadata safely
        unverified_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        unverified_ctx.check_hostname = False
        unverified_ctx.verify_mode = ssl.CERT_NONE
        try:
            with socket.create_connection((resolved_ip, port), timeout=timeout_sec) as raw_sock:
                with unverified_ctx.wrap_socket(raw_sock, server_hostname=hostname) as tls_sock:
                    der_bytes = tls_sock.getpeercert(binary_form=True)
        except Exception:
            return result
    except Exception as exc:
        result["error"] = str(exc)
        return result

    try:
        cert = x509.load_der_x509_certificate(der_bytes, default_backend())
        now = datetime.now(timezone.utc)
        not_before = cert.not_valid_before_utc
        not_after = cert.not_valid_after_utc
        result["cert_age_days"] = max(0, (now - not_before).days)
        result["days_remaining"] = (not_after - now).days
        result["issuer"] = cert.issuer.rfc4514_string()
        result["self_signed"] = cert.issuer == cert.subject
        try:
            san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
            result["san_count"] = len(san)
        except x509.ExtensionNotFound:
            result["san_count"] = 0
        result["ok"] = True
    except Exception as exc:
        result["error"] = str(exc)

    if db is not None and result["ok"]:
        ttl = int(get_config()["telemetry"]["cache_ttl_sec"]["tls"])
        db.cache_set(cache_key, "tls", result, ttl)
    return result


def trace_redirects(
    normalized_url: str,
    timeout_sec: float,
    max_redirects: int,
    db: Database | None,
) -> dict[str, Any]:
    """Safely unroll HTTP redirects with SSRF validation on every hop."""
    cache_key = f"redirect:{normalized_url}"
    if db is not None:
        cached = db.cache_get(cache_key)
        if cached is not None:
            return cached

    hops: list[dict[str, Any]] = []
    current = normalized_url
    start_domain = parse_url_parts(current).registered_domain
    blocked_reason = ""

    for hop_idx in range(max_redirects + 1):
        safe, reason, _ = validate_public_target(current)
        if not safe:
            blocked_reason = reason
            break

        cur_parts = parse_url_parts(current)
        try:
            resp = requests.head(
                current,
                allow_redirects=False,
                timeout=timeout_sec,
                headers={"User-Agent": "PhishGuardML/1.0 (Security Header Probe)"},
            )
            if resp.status_code == 405:
                resp = requests.get(
                    current,
                    allow_redirects=False,
                    stream=True,
                    timeout=timeout_sec,
                    headers={"User-Agent": "PhishGuardML/1.0", "Range": "bytes=0-512"},
                )
                resp.close()
        except Exception as exc:
            hops.append({
                "hop": hop_idx,
                "status": None,
                "defanged_url": defang_url(current),
                "registered_domain": cur_parts.registered_domain,
                "error": str(exc),
            })
            break

        hops.append({
            "hop": hop_idx,
            "status": resp.status_code,
            "defanged_url": defang_url(current),
            "registered_domain": cur_parts.registered_domain,
        })

        if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("Location"):
            next_url = normalize_url(urljoin(current, resp.headers["Location"]))
            if next_url == current:
                break
            current = next_url
        else:
            break

    final_domain = hops[-1]["registered_domain"] if hops else start_domain
    result = {
        "ok": len(hops) > 0 and not blocked_reason,
        "redirect_count": max(0, len(hops) - 1),
        "cross_domain_redirect": bool(final_domain and start_domain and final_domain != start_domain),
        "final_domain": final_domain,
        "blocked_reason": blocked_reason,
        "hops": hops,
    }
    if db is not None and result["ok"]:
        ttl = int(get_config()["telemetry"]["cache_ttl_sec"]["redirect"])
        db.cache_set(cache_key, "redirect", result, ttl)
    return result


def enrich_url_live(raw_url: str, db: Database | None = None) -> dict[str, Any]:
    """
    Perform SSRF-validated Layer 3 enrichment (threat feeds, DNS, RDAP, TLS, redirects).
    Degrades gracefully if offline or blocked.
    """
    cfg = get_config()["telemetry"]
    parts = parse_url_parts(raw_url)
    normalized = parts.normalized_url

    feed_info = (
        db.lookup_indicators(normalized, parts.registered_domain)
        if db is not None
        else {"threat_matches": [], "tranco_rank": None}
    )

    safe, reason, resolved_ips = validate_public_target(normalized)
    if not safe:
        return {
            "ssrf_blocked": "SSRF" in reason or "Blocked" in reason,
            "safety_reason": reason,
            "feed_info": feed_info,
            "dns": {"ok": False, "error": reason},
            "rdap": {"ok": False, "error": reason},
            "tls": {"ok": False, "error": reason},
            "redirects": {"ok": False, "redirect_count": 0, "cross_domain_redirect": False, "hops": [], "blocked_reason": reason},
            "coverage_ratio": 0.0,
        }

    tls_port = parts.port or 443
    with ThreadPoolExecutor(max_workers=4) as pool:
        f_dns = pool.submit(probe_dns, parts.hostname, parts.registered_domain, float(cfg["dns_timeout_sec"]), db)
        f_rdap = pool.submit(probe_rdap, parts.registered_domain, float(cfg["rdap_timeout_sec"]), db)
        f_tls = pool.submit(probe_tls, parts.hostname, resolved_ips[0], tls_port, float(cfg["tls_timeout_sec"]), db)
        f_redir = pool.submit(
            trace_redirects,
            normalized,
            float(cfg["http_timeout_sec"]),
            int(cfg["max_redirects"]),
            db,
        )
        dns_res = f_dns.result()
        rdap_res = f_rdap.result()
        tls_res = f_tls.result()
        redir_res = f_redir.result()

    checks = [dns_res["ok"], rdap_res["ok"], tls_res["ok"], redir_res["ok"]]
    coverage_ratio = round(sum(1 for c in checks if c) / len(checks), 2)

    return {
        "ssrf_blocked": False,
        "safety_reason": "ok",
        "resolved_ips": resolved_ips,
        "feed_info": feed_info,
        "dns": dns_res,
        "rdap": rdap_res,
        "tls": tls_res,
        "redirects": redir_res,
        "coverage_ratio": coverage_ratio,
    }
