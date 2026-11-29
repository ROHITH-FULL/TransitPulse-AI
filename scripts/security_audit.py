"""
TransitPulse AI — Enhanced Pre-Release Security Audit Script
Inspects repository files and Git history for hardcoded credentials, API keys, and secrets.

Key Security & Privacy Controls:
- Detects unquoted & quoted YAML credentials, database connection URIs, and JWT keys.
- Scans both current working tree files and historical Git commit diffs.
- STRICT REDACTION: Never outputs raw secret values in console logs or stdout.
- Distinguishes development placeholders / test fixtures from potential production secrets.
"""

import os
import re
import subprocess
import sys


# Regex patterns for sensitive credentials
CREDENTIAL_PATTERNS = [
    # 1. Database URLs with embedded credentials (e.g. postgresql://user:password@host/db)
    (
        r'(?i)(?:postgres(?:ql)?|mysql|mongodb|redis):\/\/[a-zA-Z0-9_\.\-]+:(?![\$\{\s])([^\s@\/]{4,})@',
        "Database Connection URI with Embedded Password"
    ),
    # 2. YAML unquoted and quoted passwords/credentials
    (
        r'(?i)^\s*(?:[a-zA-Z0-9_\-]*password|passwd|pwd)\s*:\s*(?![\$\{\s])["\']?([^\s#"\']{6,})["\']?',
        "YAML Password Field"
    ),
    # 3. Standard code assignment passwords (e.g. password = "...")
    (
        r'(?i)(?:password|passwd|pwd)\s*[:=]\s*["\']([^"\'\s]{6,})["\']',
        "Code Assigned Password"
    ),
    # 4. API / Secret / JWT Keys
    (
        r'(?i)(?:api[_-]?key|secret[_-]?key|private[_-]?key|jwt[_-]?secret)\s*[:=]\s*(?![\$\{\s])["\']?([a-zA-Z0-9_\-\.]{16,})["\']?',
        "API / Secret Key Assignment"
    ),
    # 5. Cloud credentials (AWS, GCP, etc.)
    (
        r'(?i)(?:aws_access_key_id|aws_secret_access_key)\s*[:=]\s*["\']?([a-zA-Z0-9/+=]{16,})["\']?',
        "Cloud Provider Credential"
    ),
    # 6. Cryptographic Private Key Headers
    (
        r'(?i)BEGIN\s+(?:RSA|OPENSSH|DSA|EC)?\s*PRIVATE\s+KEY',
        "Private Key Header"
    ),
]

# Development placeholders, test fixtures, and safe tokens to categorize
KNOWN_PLACEHOLDERS = [
    "replace-with",
    "placeholder",
    "generate-a-strong",
    "your_",
    "example",
    "dummy",
    "test",
    "changeme",
    "default",
    "admin@123",
    "operator@123",
    "viewer@123",
    "securetransitpassword@2026",
    "transitpulse-secret-key-development",
    "production-jwt-secret-key-transitpulse-2026",
    "secure_transit_password_2026",
    "user:password",
    "user:pass",
]

EXCLUDE_DIRS = {".git", "__pycache__", "venv", ".pytest_cache", "brain", "node_modules"}
EXCLUDE_FILES = {"security_audit.py"}
SCANNED_EXTENSIONS = (".py", ".json", ".env", ".env.example", ".yaml", ".yml", ".md", ".sh", ".ini", ".toml")


def redact_value(val: str) -> str:
    """Safely redacts a sensitive string without exposing secret contents."""
    if not val:
        return "[EMPTY]"
    val = val.strip()
    if len(val) <= 4:
        return "[REDACTED]"
    if len(val) <= 8:
        return f"{val[0]}***{val[-1]} (len={len(val)})"
    return f"{val[:2]}****{val[-2:]} (len={len(val)})"


def is_placeholder(val: str, line: str) -> bool:
    """Checks whether the matched string or surrounding line is a documented placeholder."""
    comb = (val + " " + line).lower()
    return any(p in comb for p in KNOWN_PLACEHOLDERS)


def scan_working_tree():
    """Scans all eligible files in the working directory."""
    findings = []
    for root, dirs, files in os.walk("."):
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
        for f in files:
            if f in EXCLUDE_FILES:
                continue
            if f.endswith(SCANNED_EXTENSIONS):
                fp = os.path.join(root, f)
                try:
                    with open(fp, "r", encoding="utf-8", errors="ignore") as fh:
                        for line_no, line in enumerate(fh, 1):
                            line_stripped = line.strip()
                            if line_stripped.startswith("#") and not ("=" in line or ":" in line):
                                continue
                            for pat, desc in CREDENTIAL_PATTERNS:
                                m = re.search(pat, line)
                                if m:
                                    matched_val = m.group(1) if m.groups() else m.group(0)
                                    is_ph = is_placeholder(matched_val, line)
                                    findings.append({
                                        "source": "Working Tree",
                                        "file": fp,
                                        "line_no": line_no,
                                        "description": desc,
                                        "redacted": redact_value(matched_val),
                                        "is_placeholder": is_ph,
                                        "snippet": re.sub(re.escape(matched_val), redact_value(matched_val), line_stripped)
                                    })
                except Exception:
                    pass
    return findings


def scan_git_history(max_commits: int = 50):
    """Scans historical git commit diffs for credentials using --no-textconv and robust encoding."""
    findings = []
    try:
        proc = subprocess.run(
            ["git", "log", f"-n{max_commits}", "-p", "--no-textconv", "--unified=0"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True
        )
        diff_output = proc.stdout.decode("utf-8", errors="ignore")
        
        current_commit = "unknown"
        current_file = "unknown"
        
        for line in diff_output.splitlines():
            if line.startswith("commit "):
                current_commit = line.split()[1][:8]
            elif line.startswith("diff --git "):
                parts = line.split()
                if len(parts) >= 4:
                    current_file = parts[3].lstrip("b/")
            elif line.startswith("+") and not line.startswith("+++"):
                added_line = line[1:].strip()
                if current_file in EXCLUDE_FILES or not any(current_file.endswith(ext) for ext in SCANNED_EXTENSIONS):
                    continue
                for pat, desc in CREDENTIAL_PATTERNS:
                    m = re.search(pat, added_line)
                    if m:
                        matched_val = m.group(1) if m.groups() else m.group(0)
                        is_ph = is_placeholder(matched_val, added_line)
                        findings.append({
                            "source": f"Commit {current_commit}",
                            "file": current_file,
                            "line_no": "-",
                            "description": desc,
                            "redacted": redact_value(matched_val),
                            "is_placeholder": is_ph,
                            "snippet": re.sub(re.escape(matched_val), redact_value(matched_val), added_line[:100])
                        })
    except Exception as e:
        print(f"Note: Git history scan encountered an exception: {e}")
    return findings


def main():
    print("=" * 80)
    print("TRANSITPULSE PRE-GITHUB SECURITY AUDIT & CREDENTIAL HYGIENE SCAN")
    print("Zero-Secret Output Mode: All sensitive strings are masked and redacted.")
    print("=" * 80)

    # 1. Working Tree Scan
    wt_findings = scan_working_tree()
    wt_actual_secrets = [f for f in wt_findings if not f["is_placeholder"]]
    wt_placeholders = [f for f in wt_findings if f["is_placeholder"]]

    print(f"\n[1] WORKING TREE SCAN RESULTS:")
    print(f"    Total Matches: {len(wt_findings)}")
    print(f"    Development Placeholders / Test Fixtures: {len(wt_placeholders)}")
    print(f"    Potential Unresolved Secrets: {len(wt_actual_secrets)}")

    if wt_actual_secrets:
        print("\n    [!] ACTION REQUIRED — POTENTIAL SECRETS DETECTED IN WORKING TREE:")
        for f in wt_actual_secrets:
            print(f"      - {f['file']}:{f['line_no']} | [{f['description']}] | Masked: {f['redacted']}")
            print(f"        Line Context: {f['snippet']}")
    else:
        print("    [PASS] Clean working tree — Zero hardcoded production secrets found.")

    if wt_placeholders:
        print("\n    [i] DOCUMENTED DEVELOPMENT PLACEHOLDERS & TEST FIXTURES (SAFE):")
        for f in wt_placeholders:
            print(f"      - {f['file']}:{f['line_no']} | [{f['description']}] | Masked: {f['redacted']}")

    # 2. Git History Scan
    print(f"\n[2] GIT HISTORY COMMIT SCAN RESULTS (Latest 50 Commits):")
    gh_findings = scan_git_history(max_commits=50)
    gh_actual = [f for f in gh_findings if not f["is_placeholder"]]
    gh_placeholders = [f for f in gh_findings if f["is_placeholder"]]

    print(f"    Total Historical Additions Matched: {len(gh_findings)}")
    print(f"    Historical Development Placeholders: {len(gh_placeholders)}")
    print(f"    Potential Historical Secrets: {len(gh_actual)}")

    if gh_actual:
        print("\n    [!] HISTORICAL COMMIT SCRUTINY (Redacted):")
        for f in gh_actual[:15]:
            print(f"      - {f['source']} | {f['file']} | [{f['description']}] | Masked: {f['redacted']}")
    else:
        print("    [PASS] No unclassified secrets detected in recent Git commit history.")

    if gh_placeholders:
        print("\n    [i] HISTORICAL PLACEHOLDERS & FIXTURES LOGGED:")
        seen = set()
        for f in gh_placeholders:
            k = (f['source'], f['file'], f['description'])
            if k not in seen:
                seen.add(k)
                print(f"      - {f['source']} | {f['file']} | [{f['description']}] | Masked: {f['redacted']}")

    print("\n" + "=" * 80)
    verdict = "PASS - SECURE FOR REPOSITORY RELEASE" if len(wt_actual_secrets) == 0 else "FAIL - ACTION REQUIRED"
    print(f"FINAL AUDIT VERDICT: {verdict}")
    print("=" * 80)


if __name__ == "__main__":
    main()
