"""URL parsing, canonicalization, defanging, and SSRF validation helpers."""

from dataclasses import dataclass
import ipaddress
import re
import socket
from typing import Optional
from urllib.parse import urlparse, urlunparse
import tldextract

# Use bundled Public Suffix List snapshot so extraction is deterministic and zero-latency offline.
_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())

_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_URL_IN_TEXT_RE = re.compile(
    r"(?:hxxps?|https?)://[^\s<>'\"\]\)]+|www\.[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}(?:/[^\s<>'\"\]\)]*)?",
    re.IGNORECASE,
)
_BARE_DOMAIN_RE = re.compile(
    r"\b(?:[a-zA-Z0-9-]+\.)+(?:com|in|org|net|co\.in|edu|gov|io|xyz|top|online|site|info|biz|me|app|dev|club|icu|shop|live|link|uk|de|ru|cn)(?:/[^\s<>'\"\]\)]*)?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedURL:
    """Structured anatomy of a normalized URL."""

    raw_url: str
    normalized_url: str
    scheme: str
    username: str
    password: str
    hostname: str
    port: Optional[int]
    subdomain: str
    domain: str
    suffix: str
    registered_domain: str
    path: str
    query: str
    fragment: str
    is_ip_literal: bool


def refang_url(url: str) -> str:
    """Convert defanged URL syntax (hxxps://evil[.]com) back into standard form."""
    cleaned = (url or "").strip()
    cleaned = re.sub(r"^hxxps://", "https://", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^hxxp://", "http://", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.replace("[.]", ".").replace("(.)", ".")
    return cleaned


def normalize_url(raw_url: str) -> str:
    """Normalize whitespace, defanged syntax, and missing scheme."""
    url = refang_url(raw_url)
    if not url:
        return ""
    if "://" not in url and not url.startswith("//"):
        url = f"http://{url}"
    try:
        parsed = urlparse(url)
    except ValueError:
        return ""
    scheme = (parsed.scheme or "http").lower()
    netloc = parsed.netloc
    if not netloc and parsed.path:
        # Handle inputs like 'example.com/login' if urlparse mis-assigned netloc
        try:
            reparsed = urlparse(f"{scheme}://{url.lstrip('/')}")
        except ValueError:
            return ""
        parsed = reparsed
        netloc = parsed.netloc

    # Lowercase only the host portion while preserving path/query casing (case signals matter)
    if "@" in netloc:
        userinfo, hostpart = netloc.rsplit("@", 1)
        netloc = f"{userinfo}@{hostpart.lower()}"
    else:
        netloc = netloc.lower()

    return urlunparse((scheme, netloc, parsed.path or "", parsed.params or "", parsed.query or "", parsed.fragment or ""))


def defang_url(url: str) -> str:
    """Defang a URL so it is safe to log, display in tables, and export."""
    if not url:
        return ""
    normalized = normalize_url(url)
    parsed = urlparse(normalized)
    scheme = parsed.scheme.replace("https", "hxxps").replace("http", "hxxp")
    host = (parsed.hostname or "").replace(".", "[.]")
    port = f":{parsed.port}" if parsed.port else ""
    auth = ""
    if parsed.username:
        auth = f"{parsed.username}@"
    netloc = f"{auth}{host}{port}"
    return urlunparse((scheme, netloc, parsed.path, parsed.params, parsed.query, parsed.fragment))


def is_ip_literal(host: str) -> bool:
    """Check whether a hostname is a standard IPv4 or IPv6 literal."""
    if not host:
        return False
    stripped = host.strip("[]")
    try:
        ipaddress.ip_address(stripped)
        return True
    except ValueError:
        return False


def parse_url_parts(raw_url: str) -> ParsedURL:
    """Parse normalized URL into lexical and registered-domain components."""
    normalized = normalize_url(raw_url)
    try:
        parsed = urlparse(normalized) if normalized else urlparse("")
    except ValueError:
        parsed = urlparse("")
    hostname = (parsed.hostname or "").lower().strip(".")
    ip_flag = is_ip_literal(hostname)

    if ip_flag:
        subdomain, domain, suffix, reg_domain = "", hostname, "", hostname
    else:
        ext = _EXTRACTOR(hostname)
        subdomain = ext.subdomain or ""
        domain = ext.domain or ""
        suffix = ext.suffix or ""
        reg_domain = ext.top_domain_under_public_suffix or hostname

    try:
        port = parsed.port
    except ValueError:
        port = None

    return ParsedURL(
        raw_url=raw_url,
        normalized_url=normalized,
        scheme=(parsed.scheme or "").lower(),
        username=parsed.username or "",
        password=parsed.password or "",
        hostname=hostname,
        port=port,
        subdomain=subdomain,
        domain=domain,
        suffix=suffix,
        registered_domain=reg_domain,
        path=parsed.path or "",
        query=parsed.query or "",
        fragment=parsed.fragment or "",
        is_ip_literal=ip_flag,
    )


def is_ip_disallowed(ip_str: str) -> bool:
    """Return True if IP falls into loopback, private, link-local, metadata, or reserved ranges."""
    try:
        ip_obj = ipaddress.ip_address(ip_str.strip("[]"))
    except ValueError:
        return True

    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped

    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    ):
        return True

    if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _CGNAT_NET:
        return True

    return False


def validate_public_target(raw_url: str) -> tuple[bool, str, list[str]]:
    """
    Validate that a URL is safe for live network probing (SSRF defense).

    Returns (is_safe, reason, resolved_public_ips).
    """
    parts = parse_url_parts(raw_url)
    if parts.scheme not in {"http", "https"}:
        return False, f"Blocked unsupported scheme '{parts.scheme}'", []

    if not parts.hostname:
        return False, "Missing hostname", []

    if parts.hostname in {"localhost", "localhost.localdomain"} or parts.hostname.endswith(".local"):
        return False, f"Blocked internal hostname '{parts.hostname}'", []

    if parts.is_ip_literal:
        if is_ip_disallowed(parts.hostname):
            return False, f"Blocked non-public IP literal '{parts.hostname}'", []
        return True, "ok", [parts.hostname]

    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        addr_info = socket.getaddrinfo(parts.hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        return False, f"DNS resolution failed: {exc}", []

    resolved_ips: list[str] = []
    for entry in addr_info:
        ip_str = entry[4][0]
        if is_ip_disallowed(ip_str):
            return False, f"SSRF guard blocked resolved non-public IP '{ip_str}'", []
        if ip_str not in resolved_ips:
            resolved_ips.append(ip_str)

    if not resolved_ips:
        return False, "No IP addresses resolved", []

    return True, "ok", resolved_ips


def extract_urls_from_text(text: str) -> list[str]:
    """Extract and deduplicate HTTP/HTTPS and bare-domain URLs from unstructured text."""
    if not text:
        return []

    # Pre-normalize defanged dots so bracketed indicators stay intact during regex extraction
    prepared = text.replace("[.]", ".").replace("(.)", ".")
    found: list[str] = []
    seen: set[str] = set()

    def _add(candidate: str) -> None:
        cleaned = candidate.rstrip(".,;:!?\"')")
        norm = normalize_url(cleaned)
        if norm and norm not in seen:
            seen.add(norm)
            found.append(norm)

    for match in _URL_IN_TEXT_RE.findall(prepared):
        _add(match)

    # Also catch bare links in SMS/emails when no explicit scheme was included
    masked = _URL_IN_TEXT_RE.sub(" ", prepared)
    for match in _BARE_DOMAIN_RE.findall(masked):
        _add(match)

    return found
