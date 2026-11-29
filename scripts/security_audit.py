import os
import re
import sys

SECRET_PATTERNS = [
    (r'(?i)(?:api[_-]?key|secret[_-]?key|private[_-]?key)\s*[:=]\s*["\']([a-zA-Z0-9_\-\.]{16,})["\']', "Hardcoded API/Secret Key"),
    (r'(?i)(?:aws_access_key_id|aws_secret_access_key)\s*[:=]\s*["\']([a-zA-Z0-9/+=]{16,})["\']', "AWS Credential"),
    (r'(?i)BEGIN\s+(?:RSA|OPENSSH|DSA|EC)?\s*PRIVATE\s+KEY', "Private Key Header"),
    (r'(?i)password\s*[:=]\s*["\']([^"\'\s]{8,})["\']', "Potential Hardcoded Password"),
]

EXCLUDE_DIRS = {".git", "__pycache__", "venv", ".pytest_cache", "verification", "brain"}

findings = []
for root, dirs, files in os.walk("."):
    dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
    for f in files:
        if f.endswith((".py", ".json", ".env", ".yaml", ".yml", ".md", ".sh")):
            fp = os.path.join(root, f)
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as fh:
                    for line_no, line in enumerate(fh, 1):
                        for pat, desc in SECRET_PATTERNS:
                            m = re.search(pat, line)
                            if m:
                                val = m.group(0)
                                val_lower = val.lower()
                                # Allow development defaults, placeholders, and test fixtures
                                benign = ["test", "dummy", "placeholder", "your_", "default", "secret_key_dev", "example", "none", "secret-key", "change-in-production"]
                                if not any(b in val_lower for b in benign):
                                    findings.append((fp, line_no, desc, line.strip()[:80]))
            except Exception:
                pass

print("=" * 80)
print(f"TransitPulse Security Audit — Secret & Credential Scan")
print(f"Potential Sensitive Findings: {len(findings)}")
print("=" * 80)

for fp, lno, desc, snippet in findings:
    print(f"{fp}:{lno} | [{desc}] -> {snippet}")

print("=" * 80)
