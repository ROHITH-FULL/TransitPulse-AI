import os
import sys
import glob
import time
import subprocess

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

out_path = os.path.join("verification", "final_audit", "test_inventory_baseline.txt")
os.makedirs(os.path.dirname(out_path), exist_ok=True)

test_files = sorted(glob.glob("tests/test_*.py"))

with open(out_path, "w", encoding="utf-8") as out:
    header = f"TransitPulse Automated Test Inventory — Audit Baseline\n{'='*70}\nTotal test suites discovered: {len(test_files)}\n"
    print(header)
    out.write(header + "\n")
    out.flush()
    
    total_passed = 0
    total_failed = 0
    total_warnings = 0
    suite_results = []
    
    for tf in test_files:
        t0 = time.time()
        try:
            res = subprocess.run(
                [sys.executable, "-u", "-m", "pytest", tf, "-q", "--tb=short"],
                capture_output=True,
                text=True,
                timeout=45
            )
            elapsed = time.time() - t0
            stdout_lines = [line.strip() for line in res.stdout.strip().split("\n") if line.strip()]
            summary_line = stdout_lines[-1] if stdout_lines else "NO_OUTPUT"
            stderr_line = res.stderr.strip()[:200] if res.stderr.strip() else ""
            
            line = f"{os.path.basename(tf):35s} | ReturnCode: {res.returncode} | Time: {elapsed:5.2f}s | {summary_line}"
            print(line, flush=True)
            out.write(line + "\n")
            if res.returncode != 0 and stderr_line:
                out.write(f"  STDERR: {stderr_line}\n")
            out.flush()
            suite_results.append((tf, res.returncode, elapsed, summary_line))
        except subprocess.TimeoutExpired:
            line = f"{os.path.basename(tf):35s} | TIMEOUT (>45s) | FAILED"
            print(line, flush=True)
            out.write(line + "\n")
            out.flush()
            suite_results.append((tf, -1, 45.0, "TIMEOUT"))

    footer = f"\n{'='*70}\nAudit Test Inventory Baseline Completed.\n"
    print(footer, flush=True)
    out.write(footer)
    out.flush()
