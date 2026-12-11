"""Run the six frozen cells sequentially on one GPU; charge retries and model loading."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from infer import indexed_rows, write_atomic


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--private", type=Path, required=True)
    cli.add_argument("--models", type=Path, required=True)
    cli.add_argument("--cells", nargs="+", choices=["direct", "independent", "relay", "relay_a", "relay_b", "strong"],
                     default=["direct", "independent", "relay", "relay_a", "relay_b", "strong"])
    cli.add_argument("--strong-precision", choices=["none", "nf4"], default="none")
    cli.add_argument("--preflight-seconds", required=True, type=float)
    cli.add_argument("--budget-seconds", default=10800, type=float,
                     help="Remaining GPU process budget for this panel, including its own preflight")
    args = cli.parse_args()
    if not 0 <= args.preflight_seconds < args.budget_seconds <= 10800:
        cli.error("invalid preflight accounting")
    root = args.private
    panel = root / "panel.jsonl"
    ids = set(indexed_rows(panel))
    if len(ids) != 64:
        raise ValueError("incomplete input")
    ledger_path = root / "execution.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else {
        "max_gpu_seconds": args.budget_seconds, "preflight_seconds": args.preflight_seconds, "attempts": []}
    if (ledger["preflight_seconds"] != args.preflight_seconds
            or ledger["max_gpu_seconds"] != args.budget_seconds):
        raise ValueError("cannot silently change the registered budget or preflight costs")
    def save():
        write_atomic(ledger_path, json.dumps(ledger, indent=2) + "\n")
    for cell in args.cells:
        output = root / (cell + ".jsonl")
        if any(x["cell"] == cell and x.get("returncode") == 0 for x in ledger["attempts"]):
            if set(indexed_rows(output)) != ids:
                raise ValueError("previously completed cell has missing IDs")
            continue
        if any("seconds" not in x for x in ledger["attempts"]):
            raise RuntimeError("prior worker cost must be reconciled before restart")
        remaining = ledger["max_gpu_seconds"] - ledger["preflight_seconds"] - sum(x["seconds"] for x in ledger["attempts"])
        if remaining <= 0:
            raise RuntimeError("stage GPU budget exhausted")
        strong = cell == "strong"
        model = args.models / ("Qwen2.5-3B-Instruct" if strong else "Qwen2.5-0.5B-Instruct")
        command = [sys.executable, str(Path(__file__).with_name("infer.py")), "--input", str(panel),
                   "--output", str(output), "--model", str(model), "--strategy", "direct" if strong else cell,
                   "--quantization", args.strong_precision if strong else "none"]
        if cell in ("relay_a", "relay_b"):
            command += ["--relay-input", str(root / "relay.jsonl")]
        attempt = {"cell": cell, "start_unix": time.time(), "precision": args.strong_precision if strong else "none"}
        ledger["attempts"].append(attempt)
        save()
        started = time.monotonic()
        try:
            with (root / (cell + ".log")).open("ab") as log:
                proc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=remaining)
            attempt["returncode"] = proc.returncode
            if proc.returncode != 0:
                raise RuntimeError(f"{cell} exited {proc.returncode}, see its log")
            if set(indexed_rows(output)) != ids:
                raise RuntimeError(f"{cell} lacks full coverage")
        finally:
            attempt["seconds"] = time.monotonic() - started
            save()
        print(f"{cell} completed 64/64, {attempt['seconds']:.1f} seconds", flush=True)


if __name__ == "__main__":
    main()
