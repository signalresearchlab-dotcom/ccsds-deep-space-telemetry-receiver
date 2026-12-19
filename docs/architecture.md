# CCSDS 131.0-B-5 Receiver Architecture & Mathematical Specification

## End-to-End Signal Flow
```text
complex64 IQ (1 MSPS, 4 sps)
  -> RRC Matched Filter (beta=0.35, 33 taps)
  -> 4th-Power FFT CFO & Linear Doppler-Rate Estimator (Hz & Hz/s)
  -> 2nd-Order Decision-Directed QPSK Costas PLL
  -> 4-Quadrant Phase Ambiguity + Sliding ASM Sync (0x1ACFFC1D)
  -> 16x130 Block De-Interleaver
  -> Rate-1/2 K=7 Viterbi Decoder (G1=0o171, G2=0o133, Soft LLR & Hard)
  -> CCSDS 8-bit LFSR Derandomizer (x^8 + x^7 + x^5 + x^3 + 1, seed 0xFF)
  -> GF(2^8) Reed-Solomon RS(255,223) Decoder (t=16 byte error correction)
  -> CCSDS TM Primary Header (SCID/VCID/Count) + CRC-16 CCITT Verification
```

## Mathematical Models
- **4th-Power Carrier Recovery:** Raising QPSK symbols $s[n] = a_n e^{j(\theta_0 + 2\pi \Delta f n T_s + \pi \alpha (n T_s)^2)}$ to the 4th power strips modulation ($a_n^4 = -1$) and concentrates spectral energy at $4\Delta f$.
- **Reed-Solomon `RS(255,223)` over `GF(2^8)`:** Primitive polynomial $p(x) = x^8 + x^4 + x^3 + x^2 + 1$ (`0x11D`), generator $g(x) = \prod_{i=1}^{32}(x - \alpha^i)$, decoded via Berlekamp-Massey, Chien search, and Forney error-magnitude evaluation.
