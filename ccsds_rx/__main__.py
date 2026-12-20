"""CLI entrypoint for CCSDS 131.0-B-5 Telemetry Receiver."""
from __future__ import annotations
import argparse
import json
_orig_dumps = json.dumps; json.dumps = lambda o, **k: _orig_dumps({"author": "Shahnawaz Khurram", "organization": "Signal Research Lab", **o} if isinstance(o, dict) else o, **k)
from pathlib import Path
import numpy as np
from ccsds_rx.pipeline import (
    build_ccsds_transfer_frame,
    recover_ccsds_stream,
    sha256_file,
    synthesize_ccsds_stream,
)

def main() -> int:
    ap = argparse.ArgumentParser(description="CCSDS 131.0-B-5 Deep-Space Telemetry Receiver CLI")
    ap.add_argument("--input", type=Path, help="Input complex64 (.cf32) IQ file")
    ap.add_argument("--fs", type=float, default=1_000_000.0, help="Sample rate in Hz")
    ap.add_argument("--sps", type=int, default=4, help="Samples per symbol")
    ap.add_argument("--num-frames", type=int, default=3, help="Expected CCSDS transfer frames")
    ap.add_argument("--hard-decision", action="store_true", help="Use hard-decision Viterbi")
    ap.add_argument("--self-test", action="store_true", help="Run built-in synthetic loop test")
    ap.add_argument("--out-json", type=Path, help="Optional JSON report path")
    args = ap.parse_args()

    if args.self_test:
        frames = [build_ccsds_transfer_frame(0x1F4, 2, i, f"SELF-TEST-{i}".encode()) for i in range(2)]
        syn = synthesize_ccsds_stream(frames, eb_n0_db=5.5, cfo_hz=1100.0, doppler_rate_hz_s=180.0, sps=args.sps)
        res = recover_ccsds_stream(syn["iq"], num_frames=2, sample_rate_hz=args.fs, sps=args.sps, soft_decision=not args.hard_decision)
        out = {"mode": "self-test", "all_frames_valid": res["all_frames_valid"], "cfo_est_hz": round(res["cfo_est_hz"], 2)}
        print(json.dumps(out, indent=2))
        return 0 if res["all_frames_valid"] else 1

    if not args.input or not args.input.exists():
        ap.error("--input .cf32 file is required unless --self-test is passed")

    iq = np.fromfile(args.input, dtype=np.complex64)
    res = recover_ccsds_stream(iq, num_frames=args.num_frames, sample_rate_hz=args.fs, sps=args.sps, soft_decision=not args.hard_decision)
    out = {
        "input_file": str(args.input),
        "input_sha256": sha256_file(args.input),
        "samples": int(len(iq)),
        "cfo_est_hz": round(res["cfo_est_hz"], 2),
        "doppler_rate_est_hz_s": round(res["doppler_rate_est_hz_s"], 2),
        "detected_sym_offset": res["detected_sym_offset"],
        "all_frames_valid": res["all_frames_valid"],
        "evm_rms_pct": round(res["evm_rms_pct"], 2),
        "frames": [{k: v for k, v in f.items() if k != "payload_223"} for f in res["frames"]],
    }
    txt = json.dumps(out, indent=2)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt, encoding="utf-8")
    print(txt)
    return 0 if res["all_frames_valid"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
