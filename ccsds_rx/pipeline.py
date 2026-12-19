from __future__ import annotations
import cmath, hashlib, math, struct
from pathlib import Path
import numpy as np
from ccsds_rx.codec import (
    ASM_BITS, ASM_BYTES, apply_ccsds_randomizer, block_deinterleave,
    block_interleave, conv_encode_k7, rs_decode_255_223, rs_encode_255_223, viterbi_decode_k7, _par
)

def crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
    return crc

def build_ccsds_transfer_frame(scid: int, vcid: int, frame_cnt: int, user_data: bytes) -> bytes:
    hdr = struct.pack(">HBBBB", (scid & 0x3FF) << 4 | (vcid & 0x07) << 1, frame_cnt & 0xFF, frame_cnt & 0xFF, 0x00, 0x00)
    body = (user_data + b"\x00" * 215)[:215]
    return hdr + body + struct.pack(">H", crc16_ccitt(hdr + body))

def parse_ccsds_transfer_frame(frame_223: bytes) -> dict:
    w0, mc_cnt, vc_cnt, _, _ = struct.unpack(">HBBBB", frame_223[:6])
    rx_crc = struct.unpack(">H", frame_223[221:223])[0]
    return {
        "scid": (w0 >> 4) & 0x3FF, "vcid": (w0 >> 1) & 0x07, "mc_frame_count": mc_cnt,
        "crc_valid": rx_crc == crc16_ccitt(frame_223[:221]), "user_data": frame_223[6:221]
    }

_S_IDX = np.arange(64, dtype=np.int32)
_PREV0 = (_S_IDX << 1) & 0x3F
_PREV1 = ((_S_IDX << 1) | 1) & 0x3F
_IN_BIT = (_S_IDX >> 5) & 1
_REG0 = (_IN_BIT << 6) | _PREV0
_REG1 = (_IN_BIT << 6) | _PREV1
_EXP0_0 = np.array([1.0 if _par(int(r) & 0o171) == 0 else -1.0 for r in _REG0], dtype=np.float64)
_EXP0_1 = np.array([1.0 if _par(int(r) & 0o133) == 0 else -1.0 for r in _REG0], dtype=np.float64)
_EXP1_0 = np.array([1.0 if _par(int(r) & 0o171) == 0 else -1.0 for r in _REG1], dtype=np.float64)
_EXP1_1 = np.array([1.0 if _par(int(r) & 0o133) == 0 else -1.0 for r in _REG1], dtype=np.float64)

def soft_viterbi_decode_k7(soft_llr: np.ndarray) -> np.ndarray:
    llrs = np.asarray(soft_llr, dtype=np.float64).reshape(-1)
    n_steps = len(llrs) // 2
    metrics = np.full(64, 1e18, dtype=np.float64)
    metrics[0] = 0.0
    prev_state = np.empty((n_steps, 64), dtype=np.int16)
    for t in range(n_steps):
        y0, y1 = float(llrs[2 * t]), float(llrs[2 * t + 1])
        c0 = metrics[_PREV0] - (y0 * _EXP0_0 + y1 * _EXP0_1)
        c1 = metrics[_PREV1] - (y0 * _EXP1_0 + y1 * _EXP1_1)
        choose1 = c1 < c0
        metrics = np.where(choose1, c1, c0)
        prev_state[t] = np.where(choose1, _PREV1, _PREV0)
    state = 0
    dec = np.empty(n_steps, dtype=np.uint8)
    for t in range(n_steps - 1, -1, -1):
        dec[t] = (state >> 5) & 1
        state = int(prev_state[t, state])
    return dec[:-6]

def rrc_taps(num_taps: int, sps: int, beta: float = 0.35) -> np.ndarray:
    t = (np.arange(num_taps, dtype=np.float64) - (num_taps - 1) / 2.0) / float(sps)
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[i] = 1.0 + beta * (4.0 / math.pi - 1.0)
        elif abs(abs(ti) - 1.0 / (4.0 * beta)) < 1e-12:
            h[i] = (beta / math.sqrt(2.0)) * ((1.0 + 2.0 / math.pi) * math.sin(math.pi / (4.0 * beta)) + (1.0 - 2.0 / math.pi) * math.cos(math.pi / (4.0 * beta)))
        else:
            num = math.sin(math.pi * ti * (1.0 - beta)) + 4.0 * beta * ti * math.cos(math.pi * ti * (1.0 + beta))
            den = math.pi * ti * (1.0 - (4.0 * beta * ti) ** 2)
            h[i] = num / den
    return h / math.sqrt(float(np.sum(h ** 2)))

def synthesize_ccsds_stream(
    frames_223: list[bytes], eb_n0_db: float = 6.0, cfo_hz: float = 1350.0,
    doppler_rate_hz_s: float = 250.0, sample_rate_hz: float = 1_000_000.0,
    sps: int = 4, lead_guard_syms: int = 48, seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    all_coded = []
    for f_msg in frames_223:
        rs_cw = rs_encode_255_223(f_msg)
        frame_bytes = ASM_BYTES + apply_ccsds_randomizer(rs_cw)
        frame_bits = np.unpackbits(np.frombuffer(frame_bytes, dtype=np.uint8))
        all_coded.append(conv_encode_k7(block_interleave(frame_bits, rows=16, cols=130)))
    guard_bits = rng.integers(0, 2, size=lead_guard_syms * 2, dtype=np.uint8)
    tail_bits = rng.integers(0, 2, size=32 * 2, dtype=np.uint8)
    stream_bits = np.concatenate([guard_bits] + all_coded + [tail_bits])
    syms = ((1.0 - 2.0 * stream_bits[0::2]) + 1j * (1.0 - 2.0 * stream_bits[1::2])) / math.sqrt(2.0)
    h_rrc = rrc_taps(8 * sps + 1, sps=sps)
    up = np.zeros(len(syms) * sps, dtype=np.complex128)
    up[::sps] = syms
    tx_wave = np.convolve(up, h_rrc, mode="full")
    tx_wave /= math.sqrt(float(np.mean(np.abs(tx_wave) ** 2)))
    t = np.arange(len(tx_wave), dtype=np.float64) / sample_rate_hz
    rx_wave = tx_wave * np.exp(1j * 2.0 * math.pi * (cfo_hz * t + 0.5 * doppler_rate_hz_s * (t ** 2)))
    sigma = math.sqrt(float(sps) / (2.0 * (10.0 ** (eb_n0_db / 10.0))))
    rx_wave += rng.normal(0.0, sigma, len(rx_wave)) + 1j * rng.normal(0.0, sigma, len(rx_wave))
    return {"iq": rx_wave.astype(np.complex64), "tx_coded_first_frame": all_coded[0], "lead_guard_syms": lead_guard_syms}

def recover_ccsds_stream(
    iq: np.ndarray, num_frames: int = 3, sample_rate_hz: float = 1_000_000.0,
    sps: int = 4, soft_decision: bool = True, tx_coded_first_frame: np.ndarray | None = None,
    lead_guard_syms: int = 48,
) -> dict:
    x = np.asarray(iq, dtype=np.complex128)
    h_rrc = rrc_taps(8 * sps + 1, sps=sps)
    mf = np.convolve(x, h_rrc, mode="full")
    gd = len(h_rrc) - 1
    syms_raw = mf[gd : gd + (len(x) - gd) // sps * sps : sps]
    half = len(mf) // 2
    n_fft = int(2 ** math.ceil(math.log2(max(half, 256)) + 3))
    f_grid = np.fft.fftfreq(n_fft, d=1.0 / sample_rate_hz)
    f1 = float(0.25 * f_grid[int(np.argmax(np.abs(np.fft.fft(mf[:half] ** 4, n=n_fft))))])
    f2 = float(0.25 * f_grid[int(np.argmax(np.abs(np.fft.fft(mf[half:] ** 4, n=n_fft))))])
    dt_half = float(half) / sample_rate_hz
    doppler_est = (f2 - f1) / max(dt_half, 1e-6)
    cfo_est = f1 - 0.5 * doppler_est * dt_half
    sym_rate = sample_rate_hz / float(sps)
    ts = np.arange(len(syms_raw), dtype=np.float64) / sym_rate
    syms_derot = syms_raw * np.exp(-1j * 2.0 * math.pi * (cfo_est * ts + 0.5 * doppler_est * (ts ** 2)))
    syms_derot /= math.sqrt(float(np.mean(np.abs(syms_derot) ** 2)) + 1e-30)

    phase = 0.25 * cmath.phase(complex(np.mean(syms_derot[:128] ** 4)))
    freq = 0.0
    syms_locked = np.empty_like(syms_derot)
    for idx, s in enumerate(syms_derot):
        z = s * np.exp(-1j * phase)
        syms_locked[idx] = z
        dec_i = 1.0 if z.real >= 0.0 else -1.0
        dec_q = 1.0 if z.imag >= 0.0 else -1.0
        err = (z.imag * dec_i - z.real * dec_q) / math.sqrt(2.0)
        freq += 0.0008 * err
        phase += freq + 0.04 * err

    asm_bipolar = 1.0 - 2.0 * ASM_BITS.astype(np.float64)
    best_quad = None
    for k in range(4):
        rot = syms_locked * np.exp(-1j * k * math.pi / 2.0)
        soft_bits = np.empty(len(rot) * 2, dtype=np.float64)
        soft_bits[0::2] = rot.real * math.sqrt(2.0)
        soft_bits[1::2] = rot.imag * math.sqrt(2.0)
        hard_bits = (soft_bits < 0.0).astype(np.uint8)
        max_off = min(80, len(rot) - 2086 * num_frames)
        for sym_off in range(0, max(1, max_off)):
            vit = soft_viterbi_decode_k7(soft_bits[sym_off * 2 : sym_off * 2 + 4172]) if soft_decision else viterbi_decode_k7(hard_bits[sym_off * 2 : sym_off * 2 + 4172])
            deint = block_deinterleave(vit, rows=16, cols=130, orig_len=2072)
            asm_err = int(np.sum(deint[:32] != ASM_BITS))
            if best_quad is None or asm_err < best_quad[0]:
                best_quad = (asm_err, k, sym_off, rot, soft_bits, hard_bits)
            if asm_err == 0:
                break
        if best_quad is not None and best_quad[0] == 0:
            break

    asm_err0, rot_idx, sym_off0, rot_syms, soft_bits, hard_bits = best_quad
    corr_curve = []
    for so in range(0, min(80, len(rot_syms) - 2086)):
        di = block_deinterleave(viterbi_decode_k7(hard_bits[so * 2 : so * 2 + 4172]), rows=16, cols=130, orig_len=2072)
        corr_curve.append(float(np.mean((1.0 - 2.0 * di[:32]) * asm_bipolar)))

    recovered_frames = []
    total_rs_corr = 0
    for f_idx in range(num_frames):
        b_start = (sym_off0 + f_idx * 2086) * 2
        vit = soft_viterbi_decode_k7(soft_bits[b_start : b_start + 4172]) if soft_decision else viterbi_decode_k7(hard_bits[b_start : b_start + 4172])
        deint = block_deinterleave(vit, rows=16, cols=130, orig_len=2072)
        f_asm_err = int(np.sum(deint[:32] != ASM_BITS))
        rx_bytes = np.packbits(deint).tobytes()
        payload_223, rs_corr, rs_ok = rs_decode_255_223(apply_ccsds_randomizer(rx_bytes[4:259]))
        parsed = parse_ccsds_transfer_frame(payload_223) if rs_ok else {"crc_valid": False}
        if rs_corr > 0:
            total_rs_corr += rs_corr
        recovered_frames.append({
            "frame_index": f_idx, "asm_bit_errors": f_asm_err, "rs_bytes_corrected": rs_corr,
            "rs_valid": rs_ok, "tm_crc16_valid": parsed.get("crc_valid", False),
            "scid": parsed.get("scid"), "vcid": parsed.get("vcid"),
            "mc_frame_count": parsed.get("mc_frame_count"), "payload_223": payload_223,
        })

    raw_ber = float(np.mean(hard_bits[lead_guard_syms * 2 : lead_guard_syms * 2 + len(tx_coded_first_frame)] != tx_coded_first_frame)) if tx_coded_first_frame is not None else float("nan")
    ideal = (np.sign(rot_syms.real) + 1j * np.sign(rot_syms.imag)) / math.sqrt(2.0)
    evm_pct = float(100.0 * math.sqrt(np.mean(np.abs(rot_syms - ideal) ** 2)))
    return {
        "cfo_est_hz": cfo_est, "doppler_rate_est_hz_s": doppler_est, "detected_sym_offset": sym_off0,
        "asm_bit_errors_frame0": asm_err0, "raw_channel_ber": raw_ber, "total_rs_bytes_corrected": total_rs_corr,
        "all_frames_valid": all(f["rs_valid"] and f["tm_crc16_valid"] for f in recovered_frames),
        "evm_rms_pct": evm_pct, "frames": recovered_frames, "symbols_raw": syms_raw,
        "symbols_locked": rot_syms, "mf_wave": mf, "asm_corr_curve": np.array(corr_curve, dtype=np.float64),
    }

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()
