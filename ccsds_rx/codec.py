from __future__ import annotations
import numpy as np

ASM_BYTES = bytes.fromhex("1ACFFC1D")
ASM_BITS = np.unpackbits(np.frombuffer(ASM_BYTES, dtype=np.uint8))

_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]

def _gf_mul(a: int, b: int) -> int:
    return 0 if (a == 0 or b == 0) else _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]

def _gf_div(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError("GF(2^8) division by zero")
    return 0 if a == 0 else _GF_EXP[(_GF_LOG[a] - _GF_LOG[b]) % 255]

def _gf_poly_mul(p: list[int], q: list[int]) -> list[int]:
    r = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            r[i + j] ^= _gf_mul(a, b)
    return r

def _rs_gen(nsym: int = 32, fcr: int = 1) -> list[int]:
    g = [1]
    for i in range(nsym):
        g = _gf_poly_mul(g, [1, _GF_EXP[(fcr + i) % 255]])
    return g

_RS_GEN_32 = _rs_gen(32, 1)

def rs_encode_255_223(msg: bytes) -> bytes:
    if len(msg) != 223:
        raise ValueError("Expected 223 bytes")
    buf = list(msg) + [0] * 32
    for i in range(223):
        c = buf[i]
        if c != 0:
            for j in range(1, 33):
                buf[i + j] ^= _gf_mul(_RS_GEN_32[j], c)
    return bytes(msg) + bytes(buf[223:])

def rs_decode_255_223(codeword: bytes, nsym: int = 32, fcr: int = 1) -> tuple[bytes, int, bool]:
    if len(codeword) != 255:
        raise ValueError("Expected 255 bytes")
    cw = bytearray(codeword)
    syns = [0] * nsym
    for i in range(nsym):
        root = _GF_EXP[(fcr + i) % 255]
        acc = 0
        for b in cw:
            acc = _gf_mul(acc, root) ^ b
        syns[i] = acc
    if max(syns) == 0:
        return bytes(cw[:223]), 0, True

    err_loc = [1]
    old_loc = [1]
    for i in range(nsym):
        delta = syns[i]
        for j in range(1, len(err_loc)):
            delta ^= _gf_mul(err_loc[j], syns[i - j])
        old_loc = [0] + old_loc
        if delta != 0:
            if len(old_loc) > len(err_loc):
                new_loc = [_gf_mul(x, delta) for x in old_loc]
                old_loc = [_gf_div(x, delta) for x in err_loc]
                err_loc = new_loc
            for j, val in enumerate(old_loc):
                err_loc[j] ^= _gf_mul(delta, val)

    errs = len(err_loc) - 1
    if errs == 0 or errs > nsym // 2:
        return bytes(cw[:223]), -1, False

    err_pos = []
    for deg in range(255):
        x_inv = _GF_EXP[(255 - deg) % 255]
        acc = 0
        for coef in reversed(err_loc):
            acc = _gf_mul(acc, x_inv) ^ coef
        if acc == 0:
            err_pos.append(254 - deg)
    if len(err_pos) != errs:
        return bytes(cw[:223]), -1, False

    omega = _gf_poly_mul(syns, err_loc)[:nsym]
    for pos in err_pos:
        deg = 254 - pos
        x_inv = _GF_EXP[(255 - deg) % 255]
        num = 0
        for coef in reversed(omega):
            num = _gf_mul(num, x_inv) ^ coef
        den = 0
        for j in range(1, len(err_loc), 2):
            den ^= _gf_mul(err_loc[j], _GF_EXP[((j - 1) * (255 - deg)) % 255])
        if den == 0:
            return bytes(cw[:223]), -1, False
        mag = _gf_mul(_gf_div(num, den), _GF_EXP[((1 - fcr) * deg) % 255])
        cw[pos] ^= mag

    for i in range(nsym):
        root = _GF_EXP[(fcr + i) % 255]
        acc = 0
        for b in cw:
            acc = _gf_mul(acc, root) ^ b
        if acc != 0:
            return bytes(cw[:223]), -1, False
    return bytes(cw[:223]), errs, True

def apply_ccsds_randomizer(data: bytes) -> bytes:
    arr = np.frombuffer(data, dtype=np.uint8)
    reg = 0xFF
    pn = np.zeros(len(arr), dtype=np.uint8)
    for b_idx in range(len(arr)):
        bv = 0
        for bi in range(8):
            bv |= (reg & 1) << (7 - bi)
            fb = ((reg >> 0) ^ (reg >> 3) ^ (reg >> 5) ^ (reg >> 7)) & 1
            reg = (reg >> 1) | (fb << 7)
        pn[b_idx] = bv
    return np.bitwise_xor(arr, pn).tobytes()

def block_interleave(bits: np.ndarray, rows: int = 16, cols: int = 130) -> np.ndarray:
    b = np.asarray(bits, dtype=np.uint8).reshape(-1)
    pad = (-len(b)) % (rows * cols)
    if pad:
        b = np.concatenate([b, np.zeros(pad, dtype=np.uint8)])
    return np.transpose(b.reshape(-1, rows, cols), (0, 2, 1)).reshape(-1)

def block_deinterleave(bits: np.ndarray, rows: int = 16, cols: int = 130, orig_len: int | None = None) -> np.ndarray:
    b = np.asarray(bits, dtype=np.uint8).reshape(-1)
    out = np.transpose(b.reshape(-1, cols, rows), (0, 2, 1)).reshape(-1)
    return out[:orig_len] if orig_len is not None else out

def _par(v: int) -> int:
    return bin(v).count("1") & 1

def conv_encode_k7(bits: np.ndarray) -> np.ndarray:
    src = np.concatenate([np.asarray(bits, dtype=np.uint8).reshape(-1), np.zeros(6, dtype=np.uint8)])
    reg = 0
    out = np.empty(len(src) * 2, dtype=np.uint8)
    for i, b in enumerate(src):
        reg = ((int(b) << 6) | (reg >> 1)) & 0x7F
        out[2 * i] = _par(reg & 0o171)
        out[2 * i + 1] = _par(reg & 0o133)
    return out

def viterbi_decode_k7(coded_bits: np.ndarray) -> np.ndarray:
    cb = np.asarray(coded_bits, dtype=np.uint8).reshape(-1)
    n_steps = len(cb) // 2
    inf = 10**9
    metrics = np.full(64, inf, dtype=np.int32)
    metrics[0] = 0
    prev_state = np.zeros((n_steps, 64), dtype=np.int16)
    prev_bit = np.zeros((n_steps, 64), dtype=np.uint8)
    next_st = np.empty((64, 2), dtype=np.int16)
    exp_out = np.empty((64, 2, 2), dtype=np.uint8)
    for s in range(64):
        for b in (0, 1):
            reg = (b << 6) | s
            next_st[s, b] = reg >> 1
            exp_out[s, b, 0] = _par(reg & 0o171)
            exp_out[s, b, 1] = _par(reg & 0o133)
    for t in range(n_steps):
        r0, r1 = int(cb[2 * t]), int(cb[2 * t + 1])
        new_m = np.full(64, inf, dtype=np.int32)
        for s in range(64):
            m = int(metrics[s])
            if m >= inf:
                continue
            for b in (0, 1):
                ns = int(next_st[s, b])
                cand = m + (r0 ^ int(exp_out[s, b, 0])) + (r1 ^ int(exp_out[s, b, 1]))
                if cand < new_m[ns]:
                    new_m[ns] = cand
                    prev_state[t, ns] = s
                    prev_bit[t, ns] = b
        metrics = new_m
    state = 0
    dec = np.empty(n_steps, dtype=np.uint8)
    for t in range(n_steps - 1, -1, -1):
        dec[t] = prev_bit[t, state]
        state = int(prev_state[t, state])
    return dec[:-6]
