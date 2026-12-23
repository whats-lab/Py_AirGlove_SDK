from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from py_airglove_sdk.kinematics import Kinematics

COLLISION_KEY = "self_collision"
MIN_SEGMENT = 1e-3
_KEYS = frozenset({"radius", "weight"})


@dataclass(frozen=True)
class CollisionSpec:
    radius: float
    weight: float


def parse_collision(raw) -> Optional[CollisionSpec]:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{COLLISION_KEY}: 키-값 목록이어야 한다 — 받은 값 {raw!r}")
    unknown = set(raw) - _KEYS
    if unknown:
        raise ValueError(f"{COLLISION_KEY}: 모르는 키 {sorted(unknown)}")
    missing = sorted(_KEYS - set(raw))
    if missing:
        raise ValueError(f"{COLLISION_KEY}: 필요한 키가 없다 {missing}")
    values = {k: float(raw[k]) for k in _KEYS}
    bad = sorted(k for k, v in values.items() if not v > 0.0)
    if bad:
        raise ValueError(f"{COLLISION_KEY}: {bad} 는 0 보다 커야 한다")
    return CollisionSpec(**values)


def segment_closest(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray,
                    b1: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    d1, d2, r = a1 - a0, b1 - b0, a0 - b0
    a = np.einsum("ij,ij->i", d1, d1)
    e = np.einsum("ij,ij->i", d2, d2)
    b = np.einsum("ij,ij->i", d1, d2)
    c = np.einsum("ij,ij->i", d1, r)
    f = np.einsum("ij,ij->i", d2, r)
    denom = a * e - b * b
    s = np.where(denom > 1e-12, np.clip((b * f - c * e) / np.maximum(denom, 1e-12), 0.0, 1.0),
                 0.0)
    t = (b * s + f) / e
    s = np.where(t < 0.0, np.clip(-c / a, 0.0, 1.0),
                 np.where(t > 1.0, np.clip((b - c) / a, 0.0, 1.0), s))
    return s, np.clip(t, 0.0, 1.0)


def _finger_joints(kin: Kinematics, wrist: str, tips: Sequence[str]) -> List[List[int]]:
    parents = kin.joint_parents
    lj = kin.link_joints

    def ancestors(link: str) -> List[int]:
        j, out = lj[kin.frame_ids([link])[0]], []
        while j >= 0:
            out.append(j)
            j = parents[j]
        return out[::-1]

    chains = [ancestors(t) for t in tips]
    counts = Counter(j for c in chains for j in c)
    excluded = set(ancestors(wrist)) | {j for j, n in counts.items() if n > 1}
    return [[j for j in c if j not in excluded] for c in chains]


class SelfCollision:
    def __init__(self, spec: CollisionSpec, kin: Kinematics, qpos: np.ndarray, wrist: str,
                 tips: Sequence[str]):
        self.radius = spec.radius
        self.weight = spec.weight
        lj = kin.link_joints
        child = {j: kin.link_names[int(np.flatnonzero(lj == j)[0])] for j in range(kin.dof)}
        tf = kin.link_placements(qpos)
        self.links: List[str] = [wrist]

        def point(name: str) -> int:
            if name not in self.links:
                self.links.append(name)
            return self.links.index(name)

        def where(i: int) -> np.ndarray:
            return tf[kin.frame_ids([self.links[i]])[0], :3, 3]

        segments, groups, distal = [], [], []
        fingers = _finger_joints(kin, wrist, tips)
        for g, (joints, tip) in enumerate(zip(fingers, tips)):
            pts = [point(child[j]) for j in joints] + [point(tip)]
            kept = [pts[0]]
            for p in pts[1:]:
                if np.linalg.norm(where(p) - where(kept[-1])) >= MIN_SEGMENT:
                    kept.append(p)
            near_tip = set()
            for a, b in zip(kept[:-1], kept[1:]):
                if np.linalg.norm(where(b) - where(kept[-1])) < 2.0 * self.radius:
                    near_tip.add(len(segments))
                segments.append((a, b))
                groups.append(g)
            distal.append(near_tip)
            if g > 0:
                segments.append((0, kept[0]))
                groups.append(-1)
        self.segments = np.array(segments, dtype=int)
        groups = np.array(groups)
        finger_distal = set().union(*distal[1:])
        pinch = {p for i in distal[0] for k in finger_distal for p in ((i, k), (k, i))}

        def checked(i: int, k: int) -> bool:
            gi, gk = groups[i], groups[k]
            if (i, k) in pinch or gi == gk:
                return False
            return min(gi, gk) >= 0 or {gi, gk} == {-1, 0}

        n = len(segments)
        self.pairs = np.array([(i, k) for i in range(n) for k in range(i + 1, n) if checked(i, k)],
                              dtype=int).reshape(-1, 2)
        pos = np.array([where(i) for i in range(len(self.links))])
        clear = self.distances(pos) >= 2.0 * self.radius
        self.pairs = self.pairs[clear]

    def _closest(self, pos: np.ndarray):
        a = self.segments[self.pairs[:, 0]]
        b = self.segments[self.pairs[:, 1]]
        a0, a1, b0, b1 = pos[a[:, 0]], pos[a[:, 1]], pos[b[:, 0]], pos[b[:, 1]]
        s, t = segment_closest(a0, a1, b0, b1)
        diff = (a0 + s[:, None] * (a1 - a0)) - (b0 + t[:, None] * (b1 - b0))
        return a, b, s, t, diff, np.linalg.norm(diff, axis=1)

    def distances(self, pos: np.ndarray) -> np.ndarray:
        return self._closest(pos)[-1]

    def penalty(self, pos: np.ndarray) -> Tuple[float, np.ndarray]:
        a, b, s, t, diff, dist = self._closest(pos)
        depth = np.maximum(2.0 * self.radius - dist, 0.0)
        d_pos = np.zeros_like(pos)
        if not depth.any():
            return 0.0, d_pos
        g = (-2.0 * self.weight * depth / np.maximum(dist, 1e-9))[:, None] * diff
        np.add.at(d_pos, a[:, 0], (1.0 - s)[:, None] * g)
        np.add.at(d_pos, a[:, 1], s[:, None] * g)
        np.add.at(d_pos, b[:, 0], -(1.0 - t)[:, None] * g)
        np.add.at(d_pos, b[:, 1], -t[:, None] * g)
        return float(self.weight * np.sum(depth * depth)), d_pos
