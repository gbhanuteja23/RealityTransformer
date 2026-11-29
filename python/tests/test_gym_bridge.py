import time

import numpy as np

from rt_wm.envs.gym_wrapper import RTVectorEnv


def test_zero_copy_pointer_and_determinism():
    env_a = RTVectorEnv("cartpole3d", num_envs=8, num_threads=4, regime="nominal")
    env_b = RTVectorEnv("cartpole3d", num_envs=8, num_threads=4, regime="nominal")

    # Verify raw_obs_view shares exact C++ memory pointer across repeated calls
    ptr_before = env_a.raw_obs_view.__array_interface__["data"][0]
    obs_a, _ = env_a.reset(seed=99)
    obs_b, _ = env_b.reset(seed=99)
    ptr_after = env_a.core.obs_view().__array_interface__["data"][0]
    assert ptr_before == ptr_after, "Expected zero-copy persistent C++ buffer pointer"
    np.testing.assert_array_equal(obs_a, obs_b)

    for step in range(40):
        act = np.full((8, 1), 0.4 * np.sin(0.2 * step), dtype=np.float32)
        oa, ra, ta, tra, _ = env_a.step(act)
        ob, rb, tb, trb, _ = env_b.step(act)
        np.testing.assert_array_equal(oa, ob)
        np.testing.assert_array_equal(ra, rb)
        np.testing.assert_array_equal(ta, tb)
        np.testing.assert_array_equal(tra, trb)


def test_rover_pusher_rot6d_and_snapshot():
    env = RTVectorEnv("rover_pusher3d", num_envs=4, num_threads=4, regime="high_fidelity", use_rot6d=True)
    obs, _ = env.reset(seed=123)
    assert obs.shape == (4, 34)
    assert np.all(np.isfinite(obs))

    act = np.tile(np.array([[0.8, 0.2]], dtype=np.float32), (4, 1))
    for _ in range(30):
        obs, rew, term, trunc, _ = env.step(act)
        assert obs.shape == (4, 34)
        assert rew.shape == (4,)
        assert np.all(np.isfinite(obs))

    snap = env.capture_snapshot(0)
    assert snap.step_index > 0
    assert len(snap.ground_truth) >= 8
    labels = {b.label for b in snap.ground_truth}
    assert {"rover", "target_block", "arena_floor", "goal_zone"}.issubset(labels)


def test_python_bridge_throughput():
    env = RTVectorEnv("rover_pusher3d", num_envs=32, num_threads=16, regime="nominal", use_rot6d=False)
    env.reset(seed=7)
    act = np.full((32, 2), 0.3, dtype=np.float32)
    t0 = time.perf_counter()
    steps = 300
    for _ in range(steps):
        env.step(act)
    elapsed = time.perf_counter() - t0
    sps = (32 * steps) / elapsed
    assert sps > 3000.0, f"Throughput too low: {sps:.1f} env-steps/sec"
