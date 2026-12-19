import pytest
from ccsds_rx.codec import apply_ccsds_randomizer, rs_decode_255_223, rs_encode_255_223
from ccsds_rx.pipeline import (
build_ccsds_transfer_frame,
parse_ccsds_transfer_frame,
recover_ccsds_stream,
synthesize_ccsds_stream,
)
@pytest.mark.unit
def test_rs_255_223_corrects_max_16_byte_errors():
msg = bytes((i * 11 + 5) & 0xFF for i in range(223))
cw = bytearray(rs_encode_255_223(msg))
for idx in range(0, 160, 10):
cw[idx] ^= 0x5A
dec, n_corr, ok = rs_decode_255_223(bytes(cw))
assert ok is True and n_corr == 16 and dec == msg
@pytest.mark.unit
def test_ccsds_transfer_frame_crc16_and_randomizer():
tf = build_ccsds_transfer_frame(scid=0x1A5, vcid=3, frame_cnt=17, user_data=b"SRL-TM-PAYLOAD-2026")
parsed = parse_ccsds_transfer_frame(tf)
assert parsed["crc_valid"] is True and parsed["scid"] == 0x1A5 and parsed["vcid"] == 3
assert apply_ccsds_randomizer(apply_ccsds_randomizer(tf)) == tf
@pytest.mark.integration
def test_multi_frame_doppler_ramp_soft_viterbi_recovery():
frames = [
build_ccsds_transfer_frame(scid=0x2B, vcid=1, frame_cnt=i, user_data=f"SRL-FRAME-{i}-TELEMETRY".encode())
for i in range(3)
]
syn = synthesize_ccsds_stream(frames, eb_n0_db=4.8, cfo_hz=1200.0, doppler_rate_hz_s=220.0, sps=4, lead_guard_syms=36, seed=77)
res = recover_ccsds_stream(syn["iq"], num_frames=3, sps=4, soft_decision=True, tx_coded_first_frame=syn["tx_coded_first_frame"], lead_guard_syms=36)
assert res["all_frames_valid"] is True
assert res["detected_sym_offset"] == 36
assert [f["payload_223"] for f in res["frames"]] == frames
