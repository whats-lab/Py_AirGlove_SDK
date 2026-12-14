import hashlib
import io
import os
import sys
import zipfile

import pytest

from py_airglove_sdk import paths
from py_airglove_sdk.retarget.dex import engine
from py_airglove_sdk.retarget.dex.engine import DexHandConfig, hand_urdf_path

PKG = paths.HANDS_PACKAGE
FAKE_INIT = "def hand_dir(hand):\n    return None\n"


def _fake_wheel() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as whl:
        whl.writestr(f"{PKG}/__init__.py", FAKE_INIT)
        whl.writestr(f"{PKG}-{paths.HANDS_VERSION}.data/data/share/{PKG}/leap_hand/right.urdf",
                     "<robot/>")
        whl.writestr(f"{PKG}-{paths.HANDS_VERSION}.dist-info/METADATA", "")
    return buf.getvalue()


def _no_download(url):
    raise AssertionError(f"unexpected download: {url}")


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, PKG, raising=False)
    monkeypatch.setattr(paths, "_download", _no_download)
    return tmp_path


def test_models_root_uses_existing_folder_without_download(cache):
    pkg = os.path.join(paths.hands_dir(), "lib", "python", "site-packages", PKG)
    os.makedirs(pkg)
    with open(os.path.join(pkg, "__init__.py"), "w") as f:
        f.write(FAKE_INIT)
    expected = os.path.join(paths.hands_dir(), "share", PKG)
    assert paths.models_root() == expected


def test_models_root_downloads_and_unpacks_when_missing(cache, monkeypatch):
    data = _fake_wheel()
    monkeypatch.setattr(paths, "_download", lambda url: data)
    monkeypatch.setattr(paths, "HANDS_SHA256", hashlib.sha256(data).hexdigest())
    root = paths.models_root()
    assert os.path.isfile(os.path.join(root, "leap_hand", "right.urdf"))
    assert sys.modules[PKG].hand_dir("leap_hand") is None
    assert not [n for n in os.listdir(os.path.dirname(paths.hands_dir())) if n.startswith(".tmp-")]


def test_models_root_rejects_checksum_mismatch(cache, monkeypatch):
    monkeypatch.setattr(paths, "_download", lambda url: _fake_wheel())
    with pytest.raises(RuntimeError, match="SHA-256"):
        paths.models_root()
    assert not os.path.exists(paths.hands_dir())


def test_mesh_urdf_maps_builtin_urdf_to_fetched_hand(cache, monkeypatch):
    fetched = cache / "meshes"
    module = type(sys)("fake")
    module.hand_dir = lambda hand: fetched / hand if hand == "leap_hand" else None
    monkeypatch.setattr(paths, "_hands_package", lambda: module)
    share = os.path.join(paths.hands_dir(), "share", PKG)
    assert paths.mesh_urdf(os.path.join(share, "leap_hand", "urdf", "right.urdf")) == str(
        fetched / "leap_hand" / "urdf" / "right.urdf")
    failed = os.path.join(share, "orca_hand_v2", "right.urdf")
    assert paths.mesh_urdf(failed) == failed


def test_mesh_urdf_keeps_own_urdf_without_download(cache):
    own = str(cache / "mine" / "hand.urdf")
    assert not paths.is_builtin_urdf(own)
    assert paths.mesh_urdf(own) == own


def test_own_hand_config_resolves_urdf_next_to_it_without_download(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "models_root", lambda: _no_download("models_root"))
    cfg = DexHandConfig(name="mine", side="right", urdf="mine/hand.urdf", retargeting={},
                        palm_links=(("a",), ("b",), ("c",)), path=str(tmp_path / "mine.yaml"))
    assert hand_urdf_path(cfg) == str(tmp_path / "mine" / "hand.urdf")
    cfg.urdf = str(tmp_path / "abs.urdf")
    assert hand_urdf_path(cfg) == str(tmp_path / "abs.urdf")


def test_builtin_hand_config_resolves_urdf_in_hand_assets(monkeypatch):
    monkeypatch.setattr(engine, "models_root", lambda: "/assets")
    cfg = DexHandConfig.load("dex:orca", "right")
    assert hand_urdf_path(cfg) == os.path.join("/assets", cfg.urdf)
    assert hand_urdf_path(cfg, urdf_root="/other") == os.path.join("/other", cfg.urdf)
