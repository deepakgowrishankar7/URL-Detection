"""Layer 1: Zero-network lexical, structural, homoglyph, and brand-impersonation features."""

from collections import Counter
import math
import re
from typing import Any
import unicodedata
from rapidfuzz import fuzz

from src.config import get_config, get_trusted_brands
from src.security.url_safety import ParsedURL, parse_url_parts

# Confusable non-ASCII characters commonly abused in homoglyph / IDN phishing attacks.
_CONFUSABLES: dict[str, str] = {
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c",
    "\u0443": "y", "\u0445": "x", "\u0456": "i", "\u0458": "j", "\u04bb": "h",
    "\u0410": "a", "\u0412": "b", "\u0415": "e", "\u041a": "k", "\u041c": "m",
    "\u041d": "h", "\u041e": "o", "\u0420": "p", "\u0421": "c", "\u0422": "t",
    "\u0425": "x", "\u03b1": "a", "\u03b5": "e", "\u03b9": "i", "\u03bf": "o",
    "\u03c1": "p", "\u03c5": "u", "\u03ba": "k", "\u03bd": "v", "\u0131": "i",
    "\u0142": "l", "\u00f8": "o", "\u00e0": "a", "\u00e1": "a", "\u00e4": "a",
    "\u00e8": "e", "\u00e9": "e", "\u00ed": "i", "\u00f3": "o", "\u00fa": "u",
}

_LEET_MAP = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "$": "s", "@": "a"})
_HEX_IP_RE = re.compile(r"^(?:0x[0-9a-f]+|0[0-7]+|\d{8,10})$", re.IGNORECASE)
_ENCODED_CHAR_RE = re.compile(r"%[0-9a-fA-F]{2}")
_CONSONANT_RUN_RE = re.compile(r"[bcdfghjklmnpqrstvwxyz]{5,}", re.IGNORECASE)
_DIGIT_RUN_RE = re.compile(r"\d{4,}")

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "url_length": "Total URL character length",
    "host_length": "Hostname character length",
    "path_length": "URL path character length",
    "query_length": "Query string character length",
    "path_to_url_ratio": "Proportion of URL occupied by path",
    "subdomain_count": "Number of subdomain levels before registered domain",
    "host_dot_count": "Number of dots in hostname",
    "host_hyphen_count": "Number of hyphens in hostname",
    "path_slash_count": "Directory depth (slashes in path)",
    "query_param_count": "Number of query parameters",
    "digit_count": "Total digits across URL",
    "digit_ratio": "Fraction of URL characters that are digits",
    "host_digit_ratio": "Fraction of hostname characters that are digits",
    "special_char_count": "Count of special punctuation characters",
    "percent_encoded_count": "Count of percent-encoded sequences (%XX)",
    "has_at_symbol": "Contains '@' credential-masking trick",
    "has_double_slash_in_path": "Contains '//' redirect trick inside path",
    "has_non_standard_port": "Specifies explicit non-80/443 port",
    "is_https": "Uses HTTPS scheme",
    "is_ip_literal": "Uses raw IP address instead of domain name",
    "is_obfuscated_ip": "Uses hex/octal/integer obfuscated IP host",
    "url_entropy": "Shannon character entropy of full URL",
    "host_entropy": "Shannon character entropy of hostname",
    "path_entropy": "Shannon character entropy of path",
    "has_punycode": "Contains Punycode IDN label (xn--)",
    "homoglyph_char_count": "Contains Unicode lookalike/confusable characters",
    "mixed_script_host": "Mixes multiple Unicode scripts in hostname",
    "suspicious_keyword_count": "Count of phishing lure words (login, verify, kyc, etc.)",
    "keyword_in_subdomain": "Phishing lure word placed inside subdomain",
    "has_suspicious_tld": "Uses high-abuse TLD (e.g., .xyz, .top, .icu)",
    "is_url_shortener": "Uses known URL shortener domain",
    "is_free_hosting": "Hosted on free dynamic/tunnel/cloud-app suffix",
    "has_executable_ext": "Path references executable or script extension",
    "brand_impersonation_score": "Similarity to high-value target brand on non-official domain",
    "brand_in_subdomain_or_path": "Target brand name appears in subdomain or path of unrelated domain",
    "longest_token_length": "Length of longest alphanumeric token in URL",
    "long_consonant_runs": "Count of 5+ consecutive consonant sequences (DGA signal)",
}

FEATURE_ORDER: list[str] = list(FEATURE_DESCRIPTIONS.keys())


def shannon_entropy(text: str) -> float:
    """Compute base-2 Shannon entropy for a string."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _unicode_script_family(ch: str) -> str:
    if not ch.isalpha():
        return ""
    name = unicodedata.name(ch, "")
    for script in ("LATIN", "CYRILLIC", "GREEK", "ARABIC", "HEBREW", "CJK", "DEVANAGARI"):
        if script in name:
            return script
    return "OTHER"


def _normalize_confusables(text: str) -> tuple[str, int, bool]:
    """Map Unicode confusables to ASCII equivalents and report anomalies."""
    out: list[str] = []
    homoglyph_count = 0
    scripts: set[str] = set()
    for ch in text:
        if ch in _CONFUSABLES:
            out.append(_CONFUSABLES[ch])
            homoglyph_count += 1
        else:
            if ord(ch) > 127 and ch.isalpha():
                homoglyph_count += 1
            out.append(ch)
        script = _unicode_script_family(ch)
        if script:
            scripts.add(script)
    return "".join(out), homoglyph_count, len(scripts) > 1


def _decode_punycode_host(hostname: str) -> str:
    """Safely decode xn-- Punycode labels back into Unicode for homoglyph inspection."""
    if "xn--" not in hostname:
        return hostname
    labels = []
    for label in hostname.split("."):
        if label.startswith("xn--"):
            try:
                labels.append(label.encode("ascii").decode("idna"))
            except UnicodeError:
                labels.append(label)
        else:
            labels.append(label)
    return ".".join(labels)


def _check_brand_impersonation(
    parts: ParsedURL,
    host_ascii_folded: str,
    brands_map: dict[str, list[str]],
) -> tuple[float, int, str]:
    """
    Detect brand spoofing in registered domain, subdomains, or path.

    Returns (similarity_score_0_to_1, brand_in_sub_or_path_flag, matched_brand_name).
    """
    reg_domain = parts.registered_domain
    if not reg_domain:
        return 0.0, 0, ""

    # Fold leetspeak and hyphens in host tokens to catch paypa1, micro-soft, etc.
    sub_folded = re.sub(r"[^a-z0-9]", "", parts.subdomain.lower().translate(_LEET_MAP))
    stem_folded = re.sub(r"[^a-z0-9]", "", parts.domain.lower().translate(_LEET_MAP))
    host_tokens = [
        t.translate(_LEET_MAP)
        for t in re.split(r"[.\-_]", host_ascii_folded.lower())
        if len(t) >= 3
    ]
    path_tokens = [
        t.translate(_LEET_MAP)
        for t in re.split(r"[/.\-_?&=]", parts.path.lower())
        if len(t) >= 3
    ]

    best_score = 0.0
    in_sub_or_path = 0
    matched_brand = ""

    for brand, official_domains in brands_map.items():
        if reg_domain in official_domains:
            continue

        # Exact token presence in subdomain or path of a third-party domain
        sub_match = brand in host_tokens[:-1] if len(host_tokens) > 1 else False
        if not sub_match and len(brand) >= 5 and brand in sub_folded:
            sub_match = True
        path_match = brand in path_tokens

        if sub_match or path_match:
            in_sub_or_path = 1
            best_score = max(best_score, 0.92 if sub_match else 0.78)
            matched_brand = matched_brand or brand

        # Lookalike check against the registered domain stem (e.g., paypa1-verify -> paypal)
        if len(brand) >= 5 and stem_folded:
            if brand in stem_folded:
                score = 0.95
            else:
                score = fuzz.ratio(brand, stem_folded) / 100.0
                for tok in host_tokens:
                    if len(tok) >= 4:
                        score = max(score, fuzz.ratio(brand, tok) / 100.0)
            if score >= 0.80 and score > best_score:
                best_score = score
                matched_brand = brand

    return round(best_score, 4), in_sub_or_path, matched_brand


def extract_lexical_features(
    raw_url: str,
    parsed: ParsedURL | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """
    Extract deterministic Layer 1 features and human-readable metadata for a URL.

    Returns (numeric_features_dict, metadata_dict).
    """
    cfg = get_config()
    brands_map = get_trusted_brands()
    parts = parsed or parse_url_parts(raw_url)
    url = parts.normalized_url
    host = parts.hostname
    path = parts.path
    query = parts.query

    decoded_host = _decode_punycode_host(host)
    folded_host, homoglyph_count, mixed_script = _normalize_confusables(decoded_host)
    folded_url, url_homoglyphs, _ = _normalize_confusables(url)
    homoglyph_count = max(homoglyph_count, url_homoglyphs)

    url_len = len(url)
    host_len = len(host)
    path_len = len(path)
    query_len = len(query)

    sub_labels = [s for s in parts.subdomain.split(".") if s]
    subdomain_count = len(sub_labels)
    host_dots = host.count(".")
    host_hyphens = host.count("-")
    path_slashes = path.count("/")
    query_params = len([p for p in query.split("&") if p]) if query else 0

    digits_url = sum(ch.isdigit() for ch in url)
    digits_host = sum(ch.isdigit() for ch in host)
    special_chars = sum(url.count(ch) for ch in ("?", "=", "&", "%", "_", "-", "~", "!", "$", ","))
    pct_encoded = len(_ENCODED_CHAR_RE.findall(url))

    has_at = 1.0 if ("@" in url or bool(parts.username)) else 0.0
    has_double_slash_path = 1.0 if "//" in path else 0.0
    non_std_port = 1.0 if (parts.port is not None and parts.port not in (80, 443)) else 0.0
    is_https = 1.0 if parts.scheme == "https" else 0.0
    is_ip = 1.0 if parts.is_ip_literal else 0.0

    # Detect hex / octal / single-integer obfuscated IPv4 hosts (e.g., http://0x7f000001/ or http://2130706433/)
    is_obfuscated_ip = 1.0 if (not is_ip and bool(host) and bool(_HEX_IP_RE.match(host.split(".")[0]))) else 0.0
    if not is_obfuscated_ip and not is_ip and host:
        labels = host.split(".")
        if len(labels) == 4 and all(_HEX_IP_RE.match(lbl) or lbl.isdigit() for lbl in labels):
            is_obfuscated_ip = 1.0

    has_punycode = 1.0 if "xn--" in host else 0.0

    keywords = set(cfg.get("suspicious_keywords", []))
    url_tokens = [tok for tok in re.split(r"[/.\-_?&=:+]+", folded_url.lower()) if tok]
    sub_tokens = [tok for tok in re.split(r"[.\-_]+", parts.subdomain.lower()) if tok]
    matched_keywords = sorted({tok for tok in url_tokens if tok in keywords})
    keyword_in_sub = 1.0 if any(tok in keywords for tok in sub_tokens) else 0.0

    suspicious_tlds = set(cfg.get("suspicious_tlds", []))
    tld_lower = parts.suffix.lower().split(".")[-1] if parts.suffix else ""
    has_suspicious_tld = 1.0 if tld_lower in suspicious_tlds else 0.0

    shorteners = set(cfg.get("url_shorteners", []))
    is_shortener = 1.0 if (parts.registered_domain in shorteners or host in shorteners) else 0.0

    free_hosts = set(cfg.get("free_hosting_suffixes", []))
    is_free_host = 1.0 if any(host == fh or host.endswith(f".{fh}") for fh in free_hosts) else 0.0

    exec_exts = tuple(cfg.get("executable_extensions", []))
    path_lower = path.lower()
    has_exec_ext = 1.0 if any(path_lower.endswith(ext) or f"{ext}?" in path_lower for ext in exec_exts) else 0.0

    brand_score, brand_sub_path, matched_brand = _check_brand_impersonation(parts, folded_host, brands_map)

    longest_token = max((len(t) for t in url_tokens), default=0)
    consonant_runs = len(_CONSONANT_RUN_RE.findall(host + path))

    features: dict[str, float] = {
        "url_length": float(url_len),
        "host_length": float(host_len),
        "path_length": float(path_len),
        "query_length": float(query_len),
        "path_to_url_ratio": round(path_len / max(url_len, 1), 4),
        "subdomain_count": float(subdomain_count),
        "host_dot_count": float(host_dots),
        "host_hyphen_count": float(host_hyphens),
        "path_slash_count": float(path_slashes),
        "query_param_count": float(query_params),
        "digit_count": float(digits_url),
        "digit_ratio": round(digits_url / max(url_len, 1), 4),
        "host_digit_ratio": round(digits_host / max(host_len, 1), 4),
        "special_char_count": float(special_chars),
        "percent_encoded_count": float(pct_encoded),
        "has_at_symbol": has_at,
        "has_double_slash_in_path": has_double_slash_path,
        "has_non_standard_port": non_std_port,
        "is_https": is_https,
        "is_ip_literal": is_ip,
        "is_obfuscated_ip": is_obfuscated_ip,
        "url_entropy": round(shannon_entropy(url), 4),
        "host_entropy": round(shannon_entropy(host), 4),
        "path_entropy": round(shannon_entropy(path), 4),
        "has_punycode": has_punycode,
        "homoglyph_char_count": float(homoglyph_count),
        "mixed_script_host": 1.0 if mixed_script else 0.0,
        "suspicious_keyword_count": float(len(matched_keywords)),
        "keyword_in_subdomain": keyword_in_sub,
        "has_suspicious_tld": has_suspicious_tld,
        "is_url_shortener": is_shortener,
        "is_free_hosting": is_free_host,
        "has_executable_ext": has_exec_ext,
        "brand_impersonation_score": float(brand_score),
        "brand_in_subdomain_or_path": float(brand_sub_path),
        "longest_token_length": float(longest_token),
        "long_consonant_runs": float(consonant_runs),
    }

    metadata = {
        "matched_brand": matched_brand,
        "matched_keywords": matched_keywords,
        "decoded_host": decoded_host,
        "registered_domain": parts.registered_domain,
        "tld": tld_lower,
        "is_official_brand_domain": any(parts.registered_domain in doms for doms in brands_map.values()),
    }
    return features, metadata


def build_url_anatomy(raw_url: str) -> list[dict[str, str]]:
    """
    Break a URL into color-coded visual segments with plain-English risk annotations
    for the interactive URL Anatomy Highlighter in the dashboard.
    """
    parts = parse_url_parts(raw_url)
    features, meta = extract_lexical_features(raw_url, parsed=parts)
    segments: list[dict[str, str]] = []

    if parts.scheme:
        status = "neutral" if parts.scheme == "https" else "warn"
        note = "Encrypted HTTPS transport (common on both safe & phishing sites)" if parts.scheme == "https" else "Unencrypted HTTP transport"
        segments.append({"role": "Scheme", "text": f"{parts.scheme}://", "status": status, "note": note})

    if parts.username:
        segments.append({
            "role": "UserInfo (@ Trick)",
            "text": f"{parts.username}@",
            "status": "danger",
            "note": "Credential-masking '@' syntax tries to hide the true destination host.",
        })

    if parts.subdomain:
        sub_risk = "danger" if (features["brand_in_subdomain_or_path"] or features["keyword_in_subdomain"] or features["subdomain_count"] >= 3) else "warn" if features["subdomain_count"] >= 2 else "safe"
        sub_notes = []
        if meta["matched_brand"] and features["brand_in_subdomain_or_path"]:
            sub_notes.append(f"Mentions brand '{meta['matched_brand']}' inside subdomain")
        if features["keyword_in_subdomain"]:
            sub_notes.append("Contains login/verification lure tokens")
        if features["subdomain_count"] >= 3:
            sub_notes.append(f"Deeply nested ({int(features['subdomain_count'])} levels)")
        segments.append({
            "role": "Subdomain",
            "text": f"{parts.subdomain}.",
            "status": sub_risk,
            "note": "; ".join(sub_notes) if sub_notes else "Standard subdomain prefix",
        })

    dom_status = "danger" if (
        features["is_ip_literal"]
        or features["is_obfuscated_ip"]
        or features["homoglyph_char_count"] > 0
        or features["has_punycode"] > 0
        or features["brand_impersonation_score"] >= 0.80
    ) else "warn" if (features["is_free_hosting"] or features["is_url_shortener"] or features["has_suspicious_tld"]) else "safe"

    dom_notes = []
    if meta["is_official_brand_domain"]:
        dom_notes.append("Verified official brand domain")
    if features["is_ip_literal"] or features["is_obfuscated_ip"]:
        dom_notes.append("Raw or obfuscated IP used instead of domain name")
    if features["has_punycode"] or features["homoglyph_char_count"] > 0:
        dom_notes.append(f"IDN/homoglyph characters detected ({meta['decoded_host']})")
    if meta["matched_brand"] and features["brand_impersonation_score"] >= 0.80:
        dom_notes.append(f"Lookalike domain mimicking '{meta['matched_brand']}'")
    if features["is_free_hosting"]:
        dom_notes.append("Hosted on free/shared app or tunnel platform")
    if features["is_url_shortener"]:
        dom_notes.append("URL shortener hides final destination")

    dom_text = parts.domain if not parts.suffix else f"{parts.domain}.{parts.suffix}"
    segments.append({
        "role": "Registered Domain (True Owner)",
        "text": dom_text or parts.hostname,
        "status": dom_status,
        "note": "; ".join(dom_notes) if dom_notes else "Actual domain controlling this destination",
    })

    if parts.port:
        segments.append({
            "role": "Port",
            "text": f":{parts.port}",
            "status": "warn" if parts.port not in (80, 443) else "safe",
            "note": "Explicit non-standard service port" if parts.port not in (80, 443) else "Standard web port",
        })

    if parts.path:
        path_status = "danger" if (features["has_executable_ext"] or features["has_double_slash_in_path"]) else "warn" if (meta["matched_keywords"] or features["path_length"] > 60) else "neutral"
        path_notes = []
        if features["has_executable_ext"]:
            path_notes.append("Points to executable/script payload")
        if features["has_double_slash_in_path"]:
            path_notes.append("Contains '//' path redirect trick")
        if meta["matched_keywords"]:
            path_notes.append(f"Keywords: {', '.join(meta['matched_keywords'][:4])}")
        segments.append({
            "role": "Path",
            "text": parts.path,
            "status": path_status,
            "note": "; ".join(path_notes) if path_notes else "Resource path on destination host",
        })

    if parts.query:
        q_status = "warn" if (features["query_length"] > 90 or features["percent_encoded_count"] >= 4) else "neutral"
        segments.append({
            "role": "Query",
            "text": f"?{parts.query}",
            "status": q_status,
            "note": f"{int(features['query_param_count'])} parameter(s), length {len(parts.query)}",
        })

    return segments
