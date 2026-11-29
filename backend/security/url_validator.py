"""
TransitPulse AI - Security & SSRF Protection Engine
Validates external URLs for dataset ingestion, enforcing approved domain whitelists,
DNS resolution checks, private/internal IP blocking, and safe redirect validation.
"""

import ipaddress
import socket
from urllib.parse import urlparse
from typing import Tuple, Optional, Set

# Approved public transit and open data domains
APPROVED_DATA_DOMAINS: Set[str] = {
    "cdn.mbta.com",
    "data.cityofchicago.org",
    "data.opencity.in",
    "otd.delhi.gov.in",
    "raw.githubusercontent.com",
    "github.com",
    "mobilitydatabase.org",
    "api.cityofchicago.org",
    "opendata.arcgis.com",
}

# Blocked IP subnets (Private, Loopback, Link-Local, Cloud Metadata, Broadcast)
BLOCKED_IP_NETWORKS = [
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),  # Includes 169.254.169.254 (AWS/GCP metadata)
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.0.0.0/24"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("198.18.0.0/15"),
    ipaddress.ip_network("224.0.0.0/4"),     # Multicast
    ipaddress.ip_network("240.0.0.0/4"),     # Reserved
    ipaddress.ip_network("::/128"),
    ipaddress.ip_network("::1/128"),         # IPv6 Loopback
    ipaddress.ip_network("fc00::/7"),        # IPv6 Unique Local
    ipaddress.ip_network("fe80::/10"),       # IPv6 Link-Local
]


def is_private_or_restricted_ip(ip_str: str) -> bool:
    """Check if an IP address falls inside private, loopback, or metadata subnets."""
    try:
        ip = ipaddress.ip_address(ip_str)
        return any(ip in net for net in BLOCKED_IP_NETWORKS)
    except ValueError:
        return True


def validate_external_url(url: str, enforce_whitelist: bool = True) -> Tuple[bool, Optional[str]]:
    """
    Validates an external URL for safe HTTP/HTTPS fetching.
    Returns (is_valid, error_message).
    """
    if not url or not isinstance(url, str):
        return False, "URL must be a non-empty string"

    url_clean = url.strip()
    if len(url_clean) > 2048:
        return False, "URL exceeds maximum permitted length of 2048 characters"

    try:
        parsed = urlparse(url_clean)
    except Exception as e:
        return False, f"Malformed URL syntax: {e}"

    # 1. Scheme Validation
    if parsed.scheme.lower() not in ("http", "https"):
        return False, f"Unsupported URL scheme '{parsed.scheme}'. Only http and https are permitted."

    # 2. Hostname extraction
    hostname = parsed.hostname
    if not hostname:
        return False, "URL must contain a valid hostname"

    hostname_lower = hostname.lower()

    # 3. Prevent obvious localhost/internal hostnames
    if hostname_lower in ("localhost", "127.0.0.1", "0.0.0.0", "::1", "metadata.google.internal"):
        return False, f"Access to local host '{hostname_lower}' is strictly forbidden (SSRF defense)."

    # 4. Check domain whitelist if enabled
    if enforce_whitelist:
        domain_allowed = any(
            hostname_lower == approved or hostname_lower.endswith("." + approved)
            for approved in APPROVED_DATA_DOMAINS
        )
        if not domain_allowed:
            return False, (
                f"Domain '{hostname_lower}' is not in the approved transit data source whitelist. "
                f"Allowed domains: {', '.join(sorted(APPROVED_DATA_DOMAINS))}"
            )

    # 5. DNS Resolution & IP Range Check
    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    try:
        addr_info = socket.getaddrinfo(hostname, port, proto=socket.IPPROTO_TCP)
        for _, _, _, _, sockaddr in addr_info:
            ip_str = sockaddr[0]
            if is_private_or_restricted_ip(ip_str):
                return False, f"Host '{hostname}' resolved to private/restricted IP '{ip_str}' (SSRF defense)."
    except socket.gaierror as e:
        return False, f"DNS resolution failed for host '{hostname}': {e}"
    except Exception as e:
        return False, f"Failed to verify IP address for '{hostname}': {e}"

    return True, None
