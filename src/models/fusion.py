"""Calibrated risk-score fusion and plain-English SHAP + telemetry explainability."""

import math
from typing import Any

from src.config import get_config
from src.features.lexical import FEATURE_DESCRIPTIONS


def _logit(p: float) -> float:
    p_clipped = min(max(float(p), 1e-4), 1.0 - 1e-4)
    return math.log(p_clipped / (1.0 - p_clipped))


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


def assign_risk_tier(risk_score: float) -> tuple[str, str]:
    """Map calibrated 0-100 risk score into tier and verdict label."""
    cfg = get_config()["risk_tiers"]
    if risk_score <= float(cfg["low_max"]):
        return "Low", "Benign"
    if risk_score <= float(cfg["moderate_max"]):
        return "Moderate", "Suspicious"
    if risk_score <= float(cfg["high_max"]):
        return "High", "Likely Phishing"
    return "Critical", "Phishing"


def _plain_english_reason(feat_name: str, feat_val: float, is_risk: bool, lexical_meta: dict[str, Any]) -> tuple[str, str]:
    """Return (category_label, natural_plain_english_sentence) for a SHAP feature."""
    n = int(round(feat_val))
    if feat_name == "ngram_log_odds":
        return (
            "Subword Pattern",
            "Domain & path character sequences match known phishing patterns"
            if is_risk
            else "Domain & path character patterns resemble legitimate websites",
        )
    if feat_name == "brand_impersonation_score" and is_risk:
        brand = lexical_meta.get("matched_brand") or "a known brand"
        return ("Brand Spoofing", f"Domain closely impersonates protected brand '{brand}'")
    if feat_name == "brand_in_subdomain_or_path" and is_risk:
        brand = lexical_meta.get("matched_brand") or "a protected brand"
        return ("Brand Spoofing", f"Embeds '{brand}' inside subdomain or path of an unrelated domain")
    if feat_name in ("has_punycode", "homoglyph_char_count", "mixed_script_host") and is_risk:
        return ("Homoglyph / IDN", "Uses Punycode or Unicode lookalike characters to disguise the domain")
    if feat_name in ("is_ip_literal", "is_obfuscated_ip") and is_risk:
        return ("IP Obfuscation", "Uses a raw or obfuscated IP address instead of a domain name")
    if feat_name in ("suspicious_keyword_count", "keyword_in_subdomain") and is_risk:
        kws = ", ".join(lexical_meta.get("matched_keywords", [])[:4]) or "login/verify"
        return ("Lure Keywords", f"Contains phishing lure words ({kws})")
    if feat_name == "is_free_hosting" and is_risk:
        return ("Free Hosting", "Hosted on a shared cloud or tunnel platform often used for quick lures")
    if feat_name == "has_suspicious_tld" and is_risk:
        return ("High-Risk TLD", f"Uses high-abuse top-level domain '.{lexical_meta.get('tld', '')}'")
    if feat_name == "is_url_shortener" and is_risk:
        return ("URL Shortener", "Link shortener hides the true landing destination")

    # Natural plain-English mapping for structural & entropy features
    if feat_name == "host_entropy":
        return (
            "Domain Spelling",
            f"Unusual randomness in domain name (entropy {feat_val:.2f}), typical of generated hosts"
            if is_risk
            else f"Clean, natural domain spelling (low randomness {feat_val:.2f})",
        )
    if feat_name == "url_entropy":
        return (
            "URL Complexity",
            f"High randomness across full URL ({feat_val:.2f}), suggesting obfuscated tokens"
            if is_risk
            else f"Predictable, readable URL characters ({feat_val:.2f})",
        )
    if feat_name == "path_entropy":
        return (
            "URL Path",
            f"Randomized or encoded path string (entropy {feat_val:.2f})"
            if is_risk
            else "Simple, readable page path",
        )
    if feat_name == "subdomain_count":
        if is_risk:
            if n == 0:
                return ("Subdomains", "Bare domain with no 'www' or subdomain prefix")
            if n == 1:
                return ("Subdomains", "Single subdomain prefix in hostname")
            return ("Subdomains", f"Deeply nested subdomains ({n} levels) often used to mimic trusted sites")
        return ("Subdomains", "Clean domain with standard single subdomain" if n == 1 else f"Simple subdomain structure ({n})")
    if feat_name == "path_slash_count":
        return (
            "URL Path",
            f"Deep URL directory depth ({n} path levels)" if is_risk else f"Clean URL directory depth ({n} path levels)",
        )
    if feat_name == "host_dot_count":
        return (
            "Hostname Structure",
            f"Excessive dots in hostname ({n}), common in deceptive subdomains"
            if is_risk
            else f"Standard domain dot structure ({n} dots)",
        )
    if feat_name == "host_hyphen_count":
        return (
            "Domain Hyphens",
            f"Multiple hyphens in domain name ({n}), often seen in lookalike URLs"
            if is_risk
            else ("Zero hyphens in domain name (clean)" if n == 0 else f"Normal hyphen usage ({n})"),
        )
    if feat_name == "host_length":
        return (
            "Domain Length",
            f"Unusually long hostname ({n} chars)"
            if is_risk
            else f"Short, concise hostname ({n} chars)",
        )
    if feat_name == "url_length":
        return (
            "URL Length",
            f"Long URL ({n} chars) often used to bury deceptive parameters"
            if is_risk
            else f"Short, clean URL length ({n} chars)",
        )
    if feat_name == "path_length":
        return (
            "URL Path",
            f"Unusually long path ({n} chars)" if is_risk else f"Compact path length ({n} chars)",
        )
    if feat_name == "path_to_url_ratio":
        return (
            "URL Balance",
            f"Path occupies a large share of the URL ({feat_val:.0%})"
            if is_risk
            else f"Balanced domain-to-path proportion ({feat_val:.0%} path)",
        )
    if feat_name in ("digit_count", "digit_ratio", "host_digit_ratio"):
        return (
            "Digit Pattern",
            "Elevated number/digit usage inside URL or hostname"
            if is_risk
            else "Minimal or zero digits in domain name",
        )
    if feat_name in ("special_char_count", "percent_encoded_count", "query_param_count", "query_length"):
        return (
            "Query & Symbols",
            f"High density of special characters or query parameters ({n})"
            if is_risk
            else f"Low, normal punctuation and query count ({n})",
        )
    if feat_name in ("longest_token_length", "long_consonant_runs"):
        return (
            "Token Pattern",
            "Contains suspiciously long or random character sequences"
            if is_risk
            else "Natural, readable word lengths across URL",
        )

    desc = FEATURE_DESCRIPTIONS.get(feat_name, feat_name)
    return ("URL Structure", f"{desc} ({feat_val:.2f})")


def _humanize_shap_feature(
    feat_name: str,
    feat_val: float,
    shap_val: float,
    lexical_meta: dict[str, Any],
) -> dict[str, Any] | None:
    """Convert raw SHAP contribution into an analyst-friendly explanation chip."""
    if abs(shap_val) < 0.04:
        return None

    # Suppress counter-intuitive tree interaction shrinkage on active attack indicators
    attack_only_features = {
        "brand_impersonation_score",
        "brand_in_subdomain_or_path",
        "suspicious_keyword_count",
        "keyword_in_subdomain",
        "has_punycode",
        "homoglyph_char_count",
        "mixed_script_host",
        "is_ip_literal",
        "is_obfuscated_ip",
        "has_at_symbol",
        "has_executable_ext",
    }
    if feat_name in attack_only_features and feat_val > 0 and shap_val < 0:
        return None

    is_risk = shap_val > 0
    direction = "risk" if is_risk else "trust"
    pts = round(shap_val * 14.0, 1)
    cat, summary = _plain_english_reason(feat_name, feat_val, is_risk, lexical_meta)

    return {
        "feature": feat_name,
        "category": cat,
        "direction": direction,
        "shap_value": round(float(shap_val), 4),
        "impact_points": pts,
        "summary": summary,
    }


def fuse_risk_and_explain(
    ml_prob: float,
    shap_contribs: dict[str, float],
    lexical_features: dict[str, float],
    lexical_meta: dict[str, Any],
    live_telemetry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Combine Layer 1+2 calibrated ML probability with optional Layer 3 live telemetry
    and produce unified SHAP + live-evidence explanations.
    """
    logit = _logit(ml_prob)
    reasons: list[dict[str, Any]] = []

    for feat_name, shap_val in sorted(shap_contribs.items(), key=lambda x: abs(x[1]), reverse=True):
        val = 0.0 if feat_name == "ngram_log_odds" else float(lexical_features.get(feat_name, 0.0))
        item = _humanize_shap_feature(feat_name, val, shap_val, lexical_meta)
        if item is not None:
            reasons.append(item)

    # Deterministic zero-day security guardrails for rare structural attacks underrepresented in CSVs
    existing_cats = {r["category"] for r in reasons if r["direction"] == "risk"}
    if (
        lexical_features.get("homoglyph_char_count", 0.0) > 0
        or lexical_features.get("mixed_script_host", 0.0) > 0
        or lexical_features.get("has_punycode", 0.0) > 0
    ):
        if "Homoglyph / IDN" not in existing_cats:
            logit += 2.2
            reasons.insert(0, {
                "feature": "homoglyph_guard",
                "category": "Homoglyph / IDN",
                "direction": "risk",
                "shap_value": 2.2,
                "impact_points": 28.0,
                "summary": "Unicode confusable / Punycode homoglyph characters detected in hostname",
            })

    if lexical_features.get("brand_impersonation_score", 0.0) >= 0.85 and "Brand Spoofing" not in existing_cats:
        brand = lexical_meta.get("matched_brand") or "known brand"
        logit += 1.6
        reasons.insert(0, {
            "feature": "brand_spoofing_guard",
            "category": "Brand Spoofing",
            "direction": "risk",
            "shap_value": 1.6,
            "impact_points": 21.0,
            "summary": f"Domain/host closely impersonates protected brand '{brand}' ({lexical_features['brand_impersonation_score']:.2f})",
        })

    if lexical_features.get("has_at_symbol", 0.0) > 0 and "Lexical Structure" not in existing_cats:
        logit += 1.4
        reasons.insert(0, {
            "feature": "at_symbol_guard",
            "category": "Credential Masking",
            "direction": "risk",
            "shap_value": 1.4,
            "impact_points": 18.0,
            "summary": "Contains '@' credential-masking syntax hiding the true host",
        })

    if lexical_features.get("is_obfuscated_ip", 0.0) > 0 and "IP Obfuscation" not in existing_cats:
        logit += 1.8
        reasons.insert(0, {
            "feature": "obfuscated_ip_guard",
            "category": "IP Obfuscation",
            "direction": "risk",
            "shap_value": 1.8,
            "impact_points": 23.0,
            "summary": "Uses hex/octal/integer obfuscated IP address as host",
        })

    coverage_ratio = 0.0
    if live_telemetry is not None:
        coverage_ratio = float(live_telemetry.get("coverage_ratio", 0.0))
        feed_info = live_telemetry.get("feed_info", {})
        threat_matches = feed_info.get("threat_matches", [])
        tranco_rank = feed_info.get("tranco_rank")

        if live_telemetry.get("ssrf_blocked"):
            reasons.insert(0, {
                "feature": "ssrf_guard",
                "category": "SSRF Defense",
                "direction": "risk",
                "shap_value": 0.0,
                "impact_points": 0.0,
                "summary": f"Live network probing blocked safely: {live_telemetry.get('safety_reason')}",
            })

        for match in threat_matches:
            if match["indicator_type"] == "url":
                logit += 4.5
                reasons.insert(0, {
                    "feature": "threat_feed_url",
                    "category": "Threat Intel",
                    "direction": "risk",
                    "shap_value": 4.5,
                    "impact_points": 42.0,
                    "summary": f"Exact URL matched active threat feed ({match['source']})",
                })
                break
            else:
                logit += 2.2
                reasons.insert(0, {
                    "feature": "threat_feed_domain",
                    "category": "Threat Intel",
                    "direction": "risk",
                    "shap_value": 2.2,
                    "impact_points": 24.0,
                    "summary": f"Registered domain flagged in threat feed ({match['source']})",
                })

        rdap = live_telemetry.get("rdap", {})
        age_days = rdap.get("domain_age_days")
        if age_days is not None:
            if age_days < 7:
                logit += 1.65
                reasons.append({
                    "feature": "rdap_domain_age",
                    "category": "Domain Age",
                    "direction": "risk",
                    "shap_value": 1.65,
                    "impact_points": 21.0,
                    "summary": f"Newly registered domain ({age_days} day(s) old via RDAP)",
                })
            elif age_days < 30:
                logit += 0.95
                reasons.append({
                    "feature": "rdap_domain_age",
                    "category": "Domain Age",
                    "direction": "risk",
                    "shap_value": 0.95,
                    "impact_points": 13.0,
                    "summary": f"Young domain registered {age_days} days ago via RDAP",
                })
            elif age_days >= 730 and lexical_features.get("brand_impersonation_score", 0.0) < 0.75:
                logit -= 0.55
                reasons.append({
                    "feature": "rdap_domain_age",
                    "category": "Domain Age",
                    "direction": "trust",
                    "shap_value": -0.55,
                    "impact_points": -8.0,
                    "summary": f"Established domain age ({age_days} days old via RDAP)",
                })

        tls = live_telemetry.get("tls", {})
        if tls.get("ok"):
            if tls.get("self_signed") or not tls.get("tls_valid"):
                logit += 1.3
                reasons.append({
                    "feature": "tls_validity",
                    "category": "SSL / TLS",
                    "direction": "risk",
                    "shap_value": 1.3,
                    "impact_points": 17.0,
                    "summary": "Invalid or self-signed TLS certificate observed",
                })
            elif tls.get("cert_age_days") is not None and tls["cert_age_days"] <= 7 and (age_days is None or age_days < 60):
                logit += 0.45
                reasons.append({
                    "feature": "tls_cert_age",
                    "category": "SSL / TLS",
                    "direction": "risk",
                    "shap_value": 0.45,
                    "impact_points": 6.0,
                    "summary": f"Very fresh SSL certificate issued {tls['cert_age_days']} day(s) ago",
                })

        redir = live_telemetry.get("redirects", {})
        if redir.get("cross_domain_redirect"):
            logit += 0.85
            reasons.append({
                "feature": "cross_domain_redirect",
                "category": "Redirects",
                "direction": "risk",
                "shap_value": 0.85,
                "impact_points": 11.0,
                "summary": f"Redirects across domains to '{redir.get('final_domain', '')}' ({redir.get('redirect_count', 0)} hop(s))",
            })
        elif redir.get("redirect_count", 0) >= 3:
            logit += 0.45
            reasons.append({
                "feature": "redirect_hops",
                "category": "Redirects",
                "direction": "risk",
                "shap_value": 0.45,
                "impact_points": 6.0,
                "summary": f"Multi-hop redirect chain ({redir['redirect_count']} hops)",
            })

        dns_info = live_telemetry.get("dns", {})
        if not live_telemetry.get("ssrf_blocked") and not dns_info.get("ok"):
            logit += 0.35
            reasons.append({
                "feature": "dns_unresolved",
                "category": "DNS Telemetry",
                "direction": "risk",
                "shap_value": 0.35,
                "impact_points": 5.0,
                "summary": "Hostname failed public DNS resolution (dead or ephemeral host)",
            })
        elif dns_info.get("min_ttl") is not None and dns_info["min_ttl"] <= 60:
            logit += 0.35
            reasons.append({
                "feature": "dns_low_ttl",
                "category": "DNS Telemetry",
                "direction": "risk",
                "shap_value": 0.35,
                "impact_points": 5.0,
                "summary": f"Very low DNS TTL ({dns_info['min_ttl']}s), common in fast-flux hosting",
            })

        # Reputation trust prior applies ONLY to non-free-hosting, non-shortener, non-spoofed hosts
        has_suspicious_override = (
            lexical_features.get("is_free_hosting", 0.0) > 0
            or lexical_features.get("is_url_shortener", 0.0) > 0
            or lexical_features.get("brand_impersonation_score", 0.0) >= 0.75
            or lexical_features.get("has_at_symbol", 0.0) > 0
            or lexical_features.get("has_executable_ext", 0.0) > 0
        )
        if tranco_rank is not None and not has_suspicious_override:
            if tranco_rank <= 5000:
                logit -= 1.8
                reasons.append({
                    "feature": "tranco_rank",
                    "category": "Reputation",
                    "direction": "trust",
                    "shap_value": -1.8,
                    "impact_points": -22.0,
                    "summary": f"Registered domain ranks #{tranco_rank:,} in Tranco Top 1M",
                })
            elif tranco_rank <= 50000:
                logit -= 0.9
                reasons.append({
                    "feature": "tranco_rank",
                    "category": "Reputation",
                    "direction": "trust",
                    "shap_value": -0.9,
                    "impact_points": -11.0,
                    "summary": f"Registered domain ranks #{tranco_rank:,} in Tranco Top 1M",
                })

    # Re-sort reasons so the biggest drivers appear first
    reasons.sort(key=lambda r: abs(r["impact_points"]), reverse=True)

    final_prob = min(max(_sigmoid(logit), 0.001), 0.999)
    risk_score = round(final_prob * 100.0, 1)
    risk_tier, label = assign_risk_tier(risk_score)

    return {
        "ml_probability": round(float(ml_prob), 4),
        "fused_probability": round(float(final_prob), 4),
        "risk_score": risk_score,
        "risk_tier": risk_tier,
        "label": label,
        "coverage_ratio": coverage_ratio,
        "reasons": reasons[:10],
    }
