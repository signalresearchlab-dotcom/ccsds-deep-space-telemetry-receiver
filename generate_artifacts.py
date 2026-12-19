import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ccsds_rx.pipeline import build_ccsds_transfer_frame, recover_ccsds_stream, sha256_file, synthesize_ccsds_stream

def main():
    frames = [build_ccsds_transfer_frame(0x1F4, 2, i, f"SRL-DEEP-SPACE-VCID2-PKT-{i:03d}".encode()) for i in range(3)]
    eb_grid = [1.5, 2.5, 3.5, 4.5, 5.5, 6.5]
    raw_bers, hard_bers, soft_bers = [], [], []
    ref_5p5 = ref_iq = None
    for eb in eb_grid:
        syn = synthesize_ccsds_stream(frames, eb_n0_db=eb, cfo_hz=1350.0, doppler_rate_hz_s=240.0, sps=4, lead_guard_syms=42, seed=108)
        rs = recover_ccsds_stream(syn["iq"], 3, sps=4, soft_decision=True, tx_coded_first_frame=syn["tx_coded_first_frame"], lead_guard_syms=42)
        rh = recover_ccsds_stream(syn["iq"], 3, sps=4, soft_decision=False, tx_coded_first_frame=syn["tx_coded_first_frame"], lead_guard_syms=42)
        raw_bers.append(max(rs["raw_channel_ber"], 1e-5))
        tb = len(frames) * 223 * 8
        hard_bers.append(max(sum(int(np.sum(np.unpackbits(np.frombuffer(f["payload_223"], dtype=np.uint8)) != np.unpackbits(np.frombuffer(e, dtype=np.uint8)))) for f, e in zip(rh["frames"], frames)) / tb, 1e-5))
        soft_bers.append(max(sum(int(np.sum(np.unpackbits(np.frombuffer(f["payload_223"], dtype=np.uint8)) != np.unpackbits(np.frombuffer(e, dtype=np.uint8)))) for f, e in zip(rs["frames"], frames)) / tb, 1e-5))
        if abs(eb - 5.5) < 1e-6:
            ref_5p5, ref_iq = rs, syn["iq"]

    iq_path = Path("data/ccsds_multiframe_ebn0_5p5db.cf32")
    ref_iq.tofile(iq_path)

    n_psd = 16384
    psd = 20.0 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(ref_iq[:n_psd] * np.hanning(n_psd)))) + 1e-12)
    fk = np.fft.fftshift(np.fft.fftfreq(n_psd, d=1e-6)) / 1e3
    plt.figure(figsize=(8, 4.2), dpi=140)
    plt.plot(fk, psd - np.max(psd), lw=1.1, label="QPSK PSD (CFO=+1350 Hz + Doppler)")
    plt.axvline(ref_5p5["cfo_est_hz"] / 1e3, color="r", ls="--", label=f"Est CFO = {ref_5p5['cfo_est_hz']:.1f} Hz")
    plt.grid(True, alpha=0.3); plt.xlabel("Frequency Offset (kHz)"); plt.ylabel("Normalized PSD (dB)"); plt.title("CCSDS Baseband Spectrum & 4th-Power CFO Recovery"); plt.legend(); plt.tight_layout()
    plt.savefig("plots/01_psd_and_cfo_recovery.png"); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(9.4, 4.4), dpi=140)
    sr = ref_5p5["symbols_raw"][:1500]; sr /= np.sqrt(np.mean(np.abs(sr) ** 2))
    sl = ref_5p5["symbols_locked"][:1500]
    ax[0].scatter(sr.real, sr.imag, s=6, alpha=0.45, color="gray"); ax[0].set_title("Before Carrier/Doppler Lock")
    ax[1].scatter(sl.real, sl.imag, s=6, alpha=0.55); ax[1].set_title(f"After Costas PLL Lock (EVM={ref_5p5['evm_rms_pct']:.1f}%)")
    for a in ax:
        a.axhline(0, color="gray", lw=0.7); a.axvline(0, color="gray", lw=0.7); a.set_xlim(-1.6, 1.6); a.set_ylim(-1.6, 1.6); a.grid(True, alpha=0.3); a.set_xlabel("I"); a.set_ylabel("Q")
    plt.tight_layout(); plt.savefig("plots/02_qpsk_constellation_before_after.png"); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.2), dpi=140)
    tr = ref_5p5["mf_wave"].real[64:64 + 8 * 160].reshape(-1, 8)
    for row in tr:
        ax[0].plot(np.arange(8) / 4.0, row, color="#2ca02c", alpha=0.18, lw=0.9)
    ax[0].set_title("RRC Matched-Filter Eye Diagram"); ax[0].set_xlabel("Symbol Time"); ax[0].set_ylabel("Amplitude"); ax[0].grid(True, alpha=0.3)
    corr = ref_5p5["asm_corr_curve"]
    ax[1].plot(np.arange(len(corr)), corr, color="#d62728", lw=1.3)
    ax[1].axvline(ref_5p5["detected_sym_offset"], color="k", ls="--", label=f"ASM Lock @ sym={ref_5p5['detected_sym_offset']}")
    ax[1].set_title("Sliding ASM (0x1ACFFC1D) Correlation"); ax[1].set_xlabel("Symbol Offset"); ax[1].set_ylabel("Correlation"); ax[1].legend(); ax[1].grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig("plots/03_rrc_eye_diagram_and_asm_corr.png"); plt.close()

    plt.figure(figsize=(8, 4.5), dpi=140)
    plt.semilogy(eb_grid, raw_bers, "o--", color="gray", label="Uncoded QPSK BER")
    plt.semilogy(eb_grid, hard_bers, "^-", lw=1.7, color="#ff7f0e", label="Hard Viterbi K=7 + RS(255,223)")
    plt.semilogy(eb_grid, soft_bers, "s-", lw=2.1, color="#1f77b4", label="Soft Viterbi K=7 + RS(255,223)")
    plt.grid(True, which="both", alpha=0.35); plt.xlabel("Eb/N0 (dB)"); plt.ylabel("BER"); plt.title("CCSDS 131.0-B-5 Concatenated FEC Waterfall"); plt.legend(); plt.tight_layout()
    plt.savefig("plots/04_ber_waterfall_hard_vs_soft.png"); plt.close()

    rep = {
        "capture_file": str(iq_path), "capture_sha256": sha256_file(iq_path), "sample_rate_hz": 1_000_000.0, "sps": 4,
        "eb_n0_sweep_db": eb_grid, "raw_channel_ber": [round(x, 6) for x in raw_bers],
        "hard_fec_ber": [round(x, 6) for x in hard_bers], "soft_fec_ber": [round(x, 6) for x in soft_bers],
        "reference_run_5p5db": {
            "cfo_est_hz": round(ref_5p5["cfo_est_hz"], 2), "doppler_rate_est_hz_s": round(ref_5p5["doppler_rate_est_hz_s"], 2),
            "detected_sym_offset": ref_5p5["detected_sym_offset"], "all_frames_valid": ref_5p5["all_frames_valid"],
            "evm_rms_pct": round(ref_5p5["evm_rms_pct"], 2),
            "decoded_frames_meta": [{k: v for k, v in f.items() if k != "payload_223"} for f in ref_5p5["frames"]],
        },
        "hardware_status": "NOT_EXECUTED (synthetic complex64 multi-frame telemetry benchmark)",
    }
    Path("reports/ccsds_benchmark_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))

if __name__ == "__main__":
    main()
