import numpy as np

from rt_wm.data.rotation6d import (
    canonicalize_quat_np,
    decode_rover_obs_np,
    encode_rover_obs_np,
    quat_to_rot6d_np,
    rot6d_to_quat_np,
)


def test_quat_rot6d_roundtrip_and_antipodal_invariance():
    rng = np.random.default_rng(123)
    raw_q = rng.normal(size=(256, 4)).astype(np.float32)
    q = canonicalize_quat_np(raw_q)

    r6_pos = quat_to_rot6d_np(q)
    r6_neg = quat_to_rot6d_np(-q)

    # Double-cover invariance: q and -q map to identical 6D representation
    np.testing.assert_allclose(r6_pos, r6_neg, atol=1e-6)

    q_rec = rot6d_to_quat_np(r6_pos)
    assert np.all(q_rec[:, 3] >= -1e-6)

    # Account for near-w=0 numerical sign flips via |dot(q, q_rec)| == 1
    dots = np.abs(np.sum(q * q_rec, axis=-1))
    np.testing.assert_allclose(dots, np.ones_like(dots), atol=1e-5)


def test_rover_obs_encode_decode_roundtrip():
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(16, 30)).astype(np.float32)
    raw[:, 3:7] = canonicalize_quat_np(raw[:, 3:7])
    raw[:, 16:20] = canonicalize_quat_np(raw[:, 16:20])

    enc = encode_rover_obs_np(raw)
    assert enc.shape == (16, 34)
    dec = decode_rover_obs_np(enc)
    assert dec.shape == (16, 30)

    # Non-quaternion fields match identically
    np.testing.assert_allclose(dec[:, 0:3], raw[:, 0:3], atol=1e-6)
    np.testing.assert_allclose(dec[:, 7:16], raw[:, 7:16], atol=1e-6)
    np.testing.assert_allclose(dec[:, 20:30], raw[:, 20:30], atol=1e-6)
    # Quaternions match up to sign
    assert np.allclose(np.abs(np.sum(dec[:, 3:7] * raw[:, 3:7], axis=-1)), 1.0, atol=1e-5)
    assert np.allclose(np.abs(np.sum(dec[:, 16:20] * raw[:, 16:20], axis=-1)), 1.0, atol=1e-5)
