#!/usr/bin/env python3
import argparse
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
import yaml

from py_airglove_sdk.kinematics import origin_matrix
from py_airglove_sdk.paths import mesh_urdf
from py_airglove_sdk.retarget.dex import (
    DexEngine,
    DexHandConfig,
    hand_config_names,
    resolve_hand_config,
)
from py_airglove_sdk.retarget.dex.collision import COLLISION_KEY
from py_airglove_sdk.viz.scene import _mesh_path

DEFAULT_WEIGHT = 1000.0
SAMPLES = 500
SPAN = (0.15, 0.85)
EXTENT = (5.0, 95.0)
MIN_POINTS = 30


def _primitive(geom) -> trimesh.Trimesh:
    if geom.tag == "box":
        return trimesh.creation.box(extents=[float(v) for v in geom.get("size").split()])
    if geom.tag == "sphere":
        return trimesh.creation.icosphere(radius=float(geom.get("radius")))
    return trimesh.creation.cylinder(radius=float(geom.get("radius")),
                                     height=float(geom.get("length")))


def _shapes(urdf: str, tag: str):
    urdf_dir = os.path.dirname(os.path.abspath(urdf))
    out = {}
    for link in ET.parse(urdf).getroot().findall("link"):
        for el in link.findall(tag):
            geom = el.find("geometry")[0]
            if geom.tag == "mesh":
                path = _mesh_path(geom.get("filename"), urdf_dir, [urdf_dir])
                if path is None:
                    return None
                mesh = trimesh.load(path, force="mesh")
                mesh.apply_scale([float(v) for v in geom.get("scale", "1 1 1").split()])
            else:
                mesh = _primitive(geom)
            pts = trimesh.sample.sample_surface(mesh, SAMPLES, seed=0)[0]
            pts = pts @ origin_matrix(el.find("origin"))[:3, :3].T
            pts += origin_matrix(el.find("origin"))[:3, 3]
            out.setdefault(link.get("name"), []).append(pts)
    return {k: np.concatenate(v) for k, v in out.items()} or None


def _surface_points(eng: DexEngine):
    urdf = mesh_urdf(eng.urdf_path)
    shapes = _shapes(urdf, "collision") or _shapes(urdf, "visual")
    if shapes is None:
        raise ValueError(f"{eng.config.name}: 메쉬를 읽을 수 없다 ({urdf})")
    kin = eng.kinematics
    tf = kin.link_placements(eng.full_qpos(np.zeros(len(eng.joint_names))))
    body = {}
    for link, pts in shapes.items():
        t = tf[kin.frame_ids([link])[0]]
        body.setdefault(int(kin.link_joints[kin.frame_ids([link])[0]]), []).append(
            pts @ t[:3, :3].T + t[:3, 3])
    return tf, {j: np.concatenate(v) for j, v in body.items()}


def segment_half_width(p0: np.ndarray, p1: np.ndarray, pts: np.ndarray):
    axis = p1 - p0
    length = np.linalg.norm(axis)
    axis /= length
    rel = pts - p0
    t = rel @ axis / length
    radial = rel[(t > SPAN[0]) & (t < SPAN[1])]
    if len(radial) < MIN_POINTS:
        return None
    radial = radial - np.outer(radial @ axis, axis)
    basis = np.linalg.svd(radial - radial.mean(0), full_matrices=False)[2][:2]
    lo, hi = np.percentile(radial @ basis.T, EXTENT, axis=0)
    return float(np.min(hi - lo) / 2.0)


def fit(name: str):
    with open(resolve_hand_config(name)) as f:
        raw = yaml.safe_load(f)
    raw[COLLISION_KEY] = {"radius": 1e-6, "weight": 1.0}
    eng = DexEngine(DexHandConfig.from_dict(raw))
    collision = eng.self_collision
    kin = eng.kinematics
    tf, body = _surface_points(eng)
    rows = []
    for a, b in collision.segments:
        if a == 0:
            continue
        start, end = collision.links[a], collision.links[b]
        joint = int(kin.link_joints[kin.frame_ids([start])[0]])
        pos = [tf[kin.frame_ids([n])[0], :3, 3] for n in (start, end)]
        width = None if joint not in body else segment_half_width(*pos, body[joint])
        rows.append((start, end, width))
    widths = [w for _, _, w in rows if w is not None]
    if not widths:
        raise ValueError(f"{name}: 손가락 선분 근처에 메쉬 점이 없다")
    return round(float(np.median(widths)), 4), rows


def write(name: str, radius: float) -> None:
    path = resolve_hand_config(name)
    with open(path) as f:
        current = f.read()
    if COLLISION_KEY in (yaml.safe_load(current) or {}):
        raise ValueError(f"{name}: 이미 {COLLISION_KEY} 가 있다 — 지우고 다시 만든다")
    with open(path, "w") as f:
        f.write(current.rstrip("\n")
                + f"\n{COLLISION_KEY}: {{radius: {radius}, weight: {DEFAULT_WEIGHT:g}}}\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="URDF 메쉬로 self_collision 캡슐 반지름을 정한다")
    ap.add_argument("names", nargs="*", help="hand config 이름 (없으면 --all)")
    ap.add_argument("--all", action="store_true", help="self_collision 이 없는 동봉 config 전부")
    ap.add_argument("--write", action="store_true", help="config 파일 끝에 블록을 붙인다")
    args = ap.parse_args()
    names = args.names or (hand_config_names() if args.all else [])
    if not names:
        ap.error("config 이름이나 --all 을 준다")
    for name in names:
        with open(resolve_hand_config(name)) as f:
            if args.all and COLLISION_KEY in (yaml.safe_load(f) or {}):
                continue
        radius, rows = fit(name)
        if args.write:
            write(name, radius)
            print(f"{name}: radius {radius} 썼다")
            continue
        print(f"# {name}: radius {radius}")
        for start, end, width in rows:
            shown = "점 없음" if width is None else f"{width * 1000:.1f}mm"
            print(f"  {start} → {end}: {shown}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
