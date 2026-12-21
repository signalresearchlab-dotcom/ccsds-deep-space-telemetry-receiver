# CCSDS 131.0-B-5 Deep-Space Telemetry Receiver & Concatenated FEC Engine

End-to-end Python baseband receiver, Doppler/Costas carrier tracker, sliding-window ASM synchronizer, and concatenated **Viterbi `K=7` + Reed-Solomon `RS(255,223)`** decoder for multi-frame CCSDS telemetry captures.

## Receiver & Protocol Stack
1. **RRC Matched Filtering (`beta = 0.35`, `4 sps`) & 4th-Power CFO + Doppler-Rate Estimator:** Estimates initial carrier offset and linear LEO/deep-space Doppler drift (`Hz/s`).
2. **2nd-Order Decision-Directed QPSK Costas Loop:** Tracks residual phase/frequency drift across multi-frame bursts.
3. **Sliding-Window ASM Frame Synchronization (`0x1ACFFC1D`):** Resolves 4-fold QPSK phase ambiguity and finds exact frame boundaries after random leading guard samples.
4. **Block De-Interleaving (`16 x 130`) & Soft/Hard `K=7` Viterbi (`G1=0o171, G2=0o133`):** Euclidean soft-decision LLR trellis decoding benchmarked against hard-decision decoding.
5. **CCSDS LFSR Derandomizer (`x^8 + x^7 + x^5 + x^3 + 1`) & Full `GF(2^8)` `RS(255,223)` Decoder:** Berlekamp-Massey + Chien search + Forney error evaluator correcting up to **16 byte errors** per 255-byte codeblock.
6. **CCSDS Primary Header & CRC-16 CCITT Parser:** Extracts `SCID`, `VCID`, `MC Frame Count`, and verifies frame CRC-16.

## Diagnostic Visualizations
![PSD and CFO Recovery](plots/01_psd_and_cfo_recovery.png)
![QPSK Constellation](plots/02_qpsk_constellation_before_after.png)
![Eye Diagram and ASM Correlation](plots/03_rrc_eye_diagram_and_asm_corr.png)
![BER Waterfall](plots/04_ber_waterfall_hard_vs_soft.png)

## Quickstart & Verification
```bash
pip install numpy matplotlib pytest
pytest -v
python3 generate_artifacts.py
```

## Sample Capture & Provenance
- **IQ File:** `data/ccsds_multiframe_ebn0_5p5db.cf32` (`complex64`, `1 MSPS`, `4 sps`, 3 back-to-back CCSDS transfer frames with `CFO = +1350 Hz` and `Doppler drift = +240 Hz/s`)
- **Audit Report & SHA-256:** `reports/ccsds_benchmark_report.json`
- **Verification Status:** `5/5 pytest` passing on synthetic `complex64` streams (`hardware_status: NOT_EXECUTED`).

## CLI & CI
- CLI: `python3 -m ccsds_rx --input data/ccsds_multiframe_ebn0_5p5db.cf32 --num-frames 3`
- Architecture: `docs/architecture.md` | CI: `.github/workflows/ci.yml`

---

## Author & License

- **Author:** Shahnawaz Khurram — Principal RF & DSP Engineer
- **Organization:** [Signal Research Lab](https://github.com/signalresearchlab-dotcom)
- **License:** MIT License (`Copyright (c) 2026 Shahnawaz Khurram — Signal Research Lab`)

## Consulting, Custom R&D & Collaboration

![Signal Research Lab — Consulting & Collaboration](https://raw.githubusercontent.com/signalresearchlab-dotcom/ccsds-deep-space-telemetry-receiver/main/SIGNAL_RESEARCH_LAB_SERVICES.png)
