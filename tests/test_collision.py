import numpy as np
import pytest
import yaml
from test_hand_dex import _fd_check, _require_urdf, synthetic_right_hand

from py_airglove_sdk.retarget.dex import (
    DexEngine,
    DexHandConfig,
    hand_config_names,
    resolve_hand_config,
)
from py_airglove_sdk.retarget.dex.collision import CollisionSpec, parse_collision, segment_closest


def _config(name, collision):
    _require_urdf(name)
    with open(resolve_hand_config(name)) as f:
        raw = yaml.safe_load(f)
    raw.pop("self_collision", None)
    if collision is not None:
        raw["self_collision"] = collision
    return DexHandConfig.from_dict(raw)


def _min_distance(eng, collision, x):
    kin = eng.kinematics
    pos = kin.link_placements(eng.full_qpos(x))[kin.frame_ids(collision.links), :3, 3]
    return collision.distances(pos).min()


def test_segment_closest_matches_brute_force():
    rng = np.random.default_rng(0)
    a0, a1, b0, b1 = rng.normal(size=(4, 200, 3))
    b1[:20] = b0[:20] + 2.0 * (a1[:20] - a0[:20])
    s, t = segment_closest(a0, a1, b0, b1)
    best = np.linalg.norm((a0 + s[:, None] * (a1 - a0)) - (b0 + t[:, None] * (b1 - b0)), axis=1)
    grid = np.linspace(0.0, 1.0, 201)
    p = a0[:, None, None] + grid[None, :, None, None] * (a1 - a0)[:, None, None]
    q = b0[:, None, None] + grid[None, None, :, None] * (b1 - b0)[:, None, None]
    brute = np.linalg.norm(p - q, axis=-1).min(axis=(1, 2))
    assert np.all(best <= brute + 1e-9)
    assert np.allclose(best, brute, atol=1e-2)


def test_penalty_gradient_matches_finite_difference():
    eng = DexEngine(_config("allegro_right", {"radius": 0.02, "weight": 100.0}))
    collision = eng.self_collision
    kin = eng.kinematics
    lim = eng.joint_limits
    x = lim.mean(1) + 0.3 * (lim[:, 1] - lim[:, 0])
    pos = kin.link_placements(eng.full_qpos(x))[kin.frame_ids(collision.links), :3, 3]
    loss, grad = collision.penalty(pos)
    assert loss > 0.0
    shape = pos.shape
    _fd_check(lambda v: collision.penalty(v.reshape(shape))[0], pos.ravel(), grad.ravel())


def test_objective_gradient_with_collision_matches_finite_difference():
    eng = DexEngine(_config("dg5f_right", {"radius": 0.012, "weight": 1000.0}), normal_delta=0.0)
    ref = eng.reference(eng.human_keypoints(synthetic_right_hand(0.6)))
    lim = eng.joint_limits
    x = lim[:, 0] + np.random.default_rng(1).uniform(0.2, 0.8, len(lim)) * (lim[:, 1] - lim[:, 0])
    assert _min_distance(eng, eng.self_collision, x) < 2.0 * 0.012
    f = eng.optimizer.objective(ref, x)
    _fd_check(lambda v: f(v)[0], x, f(x)[1])


def test_pairs_skip_pinch_tips_same_finger_and_neutral_contacts():
    eng = DexEngine(_config("allegro_right", {"radius": 0.0098, "weight": 1.0}))
    collision = eng.self_collision
    names = [tuple(collision.links[i] for i in seg) for seg in collision.segments]
    pairs = {frozenset((names[i], names[k])) for i, k in collision.pairs}
    thumb_tip = next(s for s in names if s[1] == eng.tip_frames[0])
    for tip in eng.tip_frames[1:]:
        finger_tip = next(s for s in names if s[1] == tip)
        assert frozenset((thumb_tip, finger_tip)) not in pairs
    assert frozenset((("link_5.0", "link_6.0"), ("link_6.0", "link_7.0"))) not in pairs
    assert frozenset((thumb_tip, ("link_6.0", "link_7.0"))) in pairs
    kin = eng.kinematics
    q0 = kin.forward_qpos(kin.neutral())
    pos = kin.link_placements(q0)[kin.frame_ids(collision.links), :3, 3]
    assert np.all(collision.distances(pos) >= 2.0 * collision.radius)


def test_penalty_keeps_fingers_apart():
    frame = synthetic_right_hand(0.6)
    spec = {"radius": 0.0098, "weight": 1000.0}
    plain = DexEngine(_config("allegro_right", None))
    guarded = DexEngine(_config("allegro_right", spec))
    for _ in range(25):
        plain.solve(frame)
        guarded.solve(frame)
    collision = guarded.self_collision
    assert _min_distance(plain, collision, plain._last) < 2.0 * spec["radius"] - 0.005
    assert _min_distance(guarded, collision, guarded._last) > 2.0 * spec["radius"] - 0.001


def test_every_shipped_config_enables_collision():
    for name in hand_config_names():
        assert DexHandConfig.load(name).self_collision is not None, name


def test_parse_collision():
    assert parse_collision(None) is None
    assert parse_collision({"radius": 0.01, "weight": 5}) == CollisionSpec(0.01, 5.0)
    with pytest.raises(ValueError, match="모르는 키"):
        parse_collision({"radius": 0.01, "weight": 1, "margin": 0.0})
    with pytest.raises(ValueError, match="필요한 키"):
        parse_collision({"radius": 0.01})
    with pytest.raises(ValueError, match="0 보다"):
        parse_collision({"radius": 0.0, "weight": 1})
    with pytest.raises(ValueError, match="키-값"):
        parse_collision([0.01, 1])


def test_pinch_skips_every_segment_ending_near_the_tips():
    eng = DexEngine(_config("brainco_revo3_right", {"radius": 0.0101, "weight": 1.0}))
    collision = eng.self_collision
    names = [tuple(collision.links[i] for i in seg) for seg in collision.segments]
    pairs = {frozenset((names[i], names[k])) for i, k in collision.pairs}
    thumb_tip = ("right_thumb_DIP_Link", "right_thumb_tip_Link")
    assert frozenset((thumb_tip, ("right_index_PIP_Link", "right_index_DIP_Link"))) not in pairs
    assert frozenset((thumb_tip, ("right_index_MCP_Link", "right_index_PIP_Link"))) in pairs
