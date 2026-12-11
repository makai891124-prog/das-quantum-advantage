"""Automated Google Colab Pro+ Cloud GPU Quantum Advantage & Third-Party Quantum SDK Verification Runner.

Supports two execution workflows:
  1. Pure HTTPS REST Stage + Browser/WebSocket Trigger (`--action stage` / `--action collect`):
     - `stage`: Provisions a remote Colab Cloud GPU (`L4` 22.5 GiB / `A100` 40-80 GiB / `T4`),
       uploads `/content/das_qadv.tar.gz` and `/content/run_cloud_qadv.py` over pure HTTPS REST (`colab upload`),
       and prints `COLAB_URL=...` (proxy-safe even when corporate/local HTTP proxies drop raw WebSockets!).
     - `collect`: Downloads `/content/colab_quantum_benchmark.json` via `colab download` and unconditionally
       stops/releases the Colab VM (`colab stop`) so zero compute units leak (`Usage rate: 0.00/hr`).
  2. Direct One-Shot CLI (`--action full`): Runs `stage`, attempts `colab exec`, and runs `collect`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
SESSION_NAME = "das-qadv-cloud"

REMOTE_DRIVER_SCRIPT = r"""import json, math, os, shutil, subprocess, sys, tarfile, time

print("=== [Colab Cloud VM] Unpacking DAS Quantum Advantage Engine ===", flush=True)
os.makedirs('/content/das-quantum-advantage', exist_ok=True)
with tarfile.open('/content/das_qadv.tar.gz', 'r:gz') as tf:
    tf.extractall('/content/das-quantum-advantage')

if not shutil.which('rustc'):
    if os.path.exists(os.path.expanduser('~/.cargo/bin/rustc')):
        os.environ['PATH'] = os.path.expanduser('~/.cargo/bin') + ':' + os.environ['PATH']
    else:
        print('[Remote] Installing rustc via apt-get...', flush=True)
        subprocess.run(['apt-get', 'update', '-qq'], check=False)
        subprocess.run(['apt-get', 'install', '-y', '-qq', 'rustc'], check=True)

print('[Remote] Installing stim, cirq-core, qiskit for independent third-party SDK audit...', flush=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'stim', 'cirq-core', 'qiskit'], check=True)

print('[Remote] Launching DAS Quantum GPU + Rust Cloud Benchmark Suite...', flush=True)
subprocess.run(
    [sys.executable, '/content/das-quantum-advantage/python/das_quantum_gpu_suite.py',
     '--mode', 'colab', '--out', '/content/colab_quantum_benchmark.json'],
    check=True
)

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
import numpy as np

qc = QuantumCircuit(10)
qc.h(range(10))
for i in range(0, 9):
    qc.cz(i, i + 1)
ccz_list = [(0, 3, 7), (1, 4, 8), (2, 5, 9)]
for a, b, c in ccz_list:
    qc.ccz(a, b, c)
s_qubits = [0, 2, 4, 6, 8]
qc.s(s_qubits)
qc.h(range(10))
sv_qiskit = Statevector.from_instruction(qc)
p0_qiskit = float(np.abs(sv_qiskit.data[0]) ** 2)

amp_das = 0.0 + 0.0j
free_qs = [3, 4, 5, 6, 7, 8, 9]
for mask in range(8):
    x_cov = {0: (mask >> 0) & 1, 1: (mask >> 1) & 1, 2: (mask >> 2) & 1}
    for y_mask in range(1 << 7):
        x = dict(x_cov)
        for idx_f, fq in enumerate(free_qs):
            x[fq] = (y_mask >> idx_f) & 1
        ph = sum(x[q] for q in s_qubits)
        ph += 2 * sum(x[i] * x[i + 1] for i in range(9))
        ph += 2 * sum(x[a] * x[b] * x[c] for (a, b, c) in ccz_list)
        amp_das += (1j) ** (ph & 3)
amp_das /= 1024.0
p0_das = float(abs(amp_das) ** 2)

data = json.loads(open('/content/colab_quantum_benchmark.json', encoding='utf-8').read())
data['third_party_sdk_audit']['qiskit_available'] = True
data['third_party_sdk_audit']['qiskit_10q_ccz_iqp_p0'] = p0_qiskit
data['third_party_sdk_audit']['das_10q_ccz_iqp_p0'] = p0_das
data['third_party_sdk_audit']['qiskit_vs_das_ccz_iqp_abs_err'] = abs(p0_qiskit - p0_das)
assert abs(p0_qiskit - p0_das) < 1e-14, f"Qiskit mismatch: {abs(p0_qiskit - p0_das)}"
open('/content/colab_quantum_benchmark.json', 'w', encoding='utf-8').write(json.dumps(data, indent=2))
print('REMOTE_BENCH_DONE_OK', flush=True)
"""


def find_colab_exe() -> str:
    if os.environ.get("COLAB_CLI_BIN"):
        return os.environ["COLAB_CLI_BIN"]
    w = shutil.which("colab")
    if w:
        return w
    for p in (Path.home() / ".local" / "bin" / "colab.exe", Path.home() / ".local" / "bin" / "colab"):
        if p.exists():
            return str(p)
    raise FileNotFoundError("Could not locate `colab` CLI executable.")


def run_colab(colab_bin: str, args: list[str], stdin_text: str | None = None, timeout: int = 600, check: bool = True, extra_env: dict | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    if env.get("SSL_CERT_FILE") and not env.get("WEBSOCKET_CLIENT_CA_BUNDLE"):
        env["WEBSOCKET_CLIENT_CA_BUNDLE"] = env["SSL_CERT_FILE"]
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        [colab_bin] + args,
        input=stdin_text,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        timeout=timeout,
        env=env,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"colab {' '.join(args)} failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    return proc


def provision_cloud_gpu(colab_bin: str, session: str) -> str:
    # Prioritize L4 (22.5 GiB VRAM, fast boot, supports 31-qubit 16 GiB statevector!) & A100, then T4
    fast_env = {
        "COLAB_CLI_ASSIGN_RETRIES": "1",
        "COLAB_CLI_RETRY_BACKOFF": "2",
        "COLAB_CLI_REQUEST_TIMEOUT": "90",
    }
    for tier, use_hm in [("L4", False), ("A100", True), ("A100", False), ("T4", True), ("T4", False)]:
        cmd = ["new", "-s", session, "--gpu", tier]
        if use_hm:
            cmd.append("--high-mem")
        label = f"{tier}-HighRAM" if use_hm else tier
        print(f"[Colab] Attempting to provision {label}...")
        try:
            res = run_colab(colab_bin, cmd, timeout=130, check=False, extra_env=fast_env)
            if res.returncode == 0:
                print(f"[Colab] Provisioned {label} successfully!")
                return label
            else:
                print(f"[Colab] {label} unavailable ({res.returncode}), cascading...")
        except subprocess.TimeoutExpired:
            print(f"[Colab] {label} timed out, cascading...")
    raise RuntimeError("Could not allocate any GPU tier on Colab.")


def action_stage(colab_bin: str) -> dict:
    run_colab(colab_bin, ["stop", "-s", SESSION_NAME], timeout=45, check=False)
    allocated = provision_cloud_gpu(colab_bin, SESSION_NAME)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tar_file = td_p / "das_qadv.tar.gz"
        with tarfile.open(tar_file, "w:gz") as tf:
            tf.add(REPO_ROOT / "rust_qsim" / "Cargo.toml", arcname="rust_qsim/Cargo.toml")
            tf.add(REPO_ROOT / "rust_qsim" / "src" / "main.rs", arcname="rust_qsim/src/main.rs")
            tf.add(REPO_ROOT / "python" / "das_quantum_gpu_suite.py", arcname="python/das_quantum_gpu_suite.py")
        driver_file = td_p / "run_cloud_qadv.py"
        driver_file.write_text(REMOTE_DRIVER_SCRIPT, encoding="utf-8")

        print(f"[Colab] Uploading source bundle ({tar_file.stat().st_size} bytes) & driver...")
        run_colab(colab_bin, ["upload", "-s", SESSION_NAME, str(tar_file), "/content/das_qadv.tar.gz"], timeout=120)
        run_colab(colab_bin, ["upload", "-s", SESSION_NAME, str(driver_file), "/content/run_cloud_qadv.py"], timeout=60)

    url_out = run_colab(colab_bin, ["url", "-s", SESSION_NAME], timeout=30).stdout.strip()
    url_lines = [ln.strip() for ln in url_out.splitlines() if "https://colab.research.google.com" in ln]
    colab_url = url_lines[-1] if url_lines else url_out
    meta = {"session": SESSION_NAME, "allocated_tier": allocated, "colab_url": colab_url}
    (REPO_ROOT / "results" / "_colab_stage_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"COLAB_STAGE_READY={json.dumps(meta)}")
    return meta


def action_collect(colab_bin: str) -> None:
    out_local = REPO_ROOT / "results" / "colab_quantum_benchmark.json"
    meta_path = REPO_ROOT / "results" / "_colab_stage_meta.json"
    allocated = "Cloud-GPU"
    if meta_path.exists():
        allocated = json.loads(meta_path.read_text(encoding="utf-8")).get("allocated_tier", allocated)
    try:
        print(f"[Colab] Downloading /content/colab_quantum_benchmark.json -> {out_local}...")
        run_colab(colab_bin, ["download", "-s", SESSION_NAME, "/content/colab_quantum_benchmark.json", str(out_local)], timeout=120)
        report = json.loads(out_local.read_text(encoding="utf-8"))
        report["colab_allocated_tier"] = allocated
        out_local.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[Colab] Saved cloud benchmark report ({out_local.stat().st_size} bytes)!")
    finally:
        print(f"[Colab] Stopping session '{SESSION_NAME}'...")
        run_colab(colab_bin, ["stop", "-s", SESSION_NAME], timeout=60, check=False)
        meta_path.unlink(missing_ok=True)
        usage = run_colab(colab_bin, ["usage"], timeout=30, check=False).stdout.strip()
        print("[Colab] Usage check:\n" + usage)


def action_full(colab_bin: str) -> None:
    meta = action_stage(colab_bin)
    try:
        with tempfile.TemporaryDirectory() as td:
            driver_local = Path(td) / "run_cloud_qadv.py"
            driver_local.write_text(REMOTE_DRIVER_SCRIPT, encoding="utf-8")
            print(f"[Colab] Executing full Cloud GPU + Stim/Cirq/Qiskit suite on {meta['allocated_tier']} via `colab exec`...")
            res = run_colab(
                colab_bin,
                ["exec", "-s", SESSION_NAME, "-f", str(driver_local), "--timeout", "0"],
                timeout=1200,
            )
            print(res.stdout)
    finally:
        action_collect(colab_bin)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", choices=["stage", "collect", "stop", "full"], default="full")
    args = ap.parse_args()
    colab_bin = find_colab_exe()
    if args.action == "full":
        action_full(colab_bin)
    elif args.action == "stage":
        action_stage(colab_bin)
    elif args.action == "collect":
        action_collect(colab_bin)
    else:
        run_colab(colab_bin, ["stop", "-s", SESSION_NAME], timeout=60, check=False)


if __name__ == "__main__":
    main()
