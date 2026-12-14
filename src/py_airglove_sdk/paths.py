import hashlib
import importlib
import io
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))

HANDS_PACKAGE = "dexhand_description"
HANDS_VERSION = "1.0.0"
HANDS_SHA256 = "5489f1b922d0c9570881501fd1f370b6339ff9d06b0870792c3e5d76f4dc8191"
HANDS_URL = (
    "https://github.com/whats-lab/RoboticsHandURDF_Assets/releases/download/"
    f"v{HANDS_VERSION}/{HANDS_PACKAGE}-{HANDS_VERSION}-py3-none-any.whl"
)
# get_share() of the package finds the share folder four levels above the package folder.
_SITE_DIR = os.path.join("lib", "python", "site-packages")
_DOWNLOAD_TIMEOUT_S = 60


def hands_dir() -> str:
    """Return the fixed folder that holds the hand assets (URDFs and their package)."""
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "py_airglove_sdk", f"{HANDS_PACKAGE}-{HANDS_VERSION}")


def models_root() -> str:
    """Return the URDF root of the built-in hands, downloading the assets on first use."""
    _hands_package()
    return _share_dir()


def is_builtin_urdf(urdf: str) -> bool:
    """Tell whether a URDF lies in the built-in hand assets."""
    return not _share_rel(urdf).startswith(os.pardir)


def mesh_urdf(urdf: str) -> str:
    """Map a built-in hand URDF to its copy whose meshes are fetched; other URDFs pass through."""
    if not is_builtin_urdf(urdf):
        return urdf
    hand, _, inner = _share_rel(urdf).partition(os.sep)
    folder = _hands_package().hand_dir(hand)
    return urdf if folder is None else os.path.join(folder, inner)


def configs_root() -> str:
    return os.environ.get("WHATSLAB_CONFIGS_ROOT") or os.path.join(_PKG_DIR, "configs")


def _share_dir() -> str:
    return os.path.join(hands_dir(), "share", HANDS_PACKAGE)


def _share_rel(urdf: str) -> str:
    return os.path.relpath(os.path.abspath(urdf), _share_dir())


def _hands_package():
    root = hands_dir()
    if not os.path.isdir(root):
        _install_hands(root)
    site = os.path.join(root, _SITE_DIR)
    if site not in sys.path:
        sys.path.insert(0, site)
    return importlib.import_module(HANDS_PACKAGE)


def _download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT_S) as resp:
        return resp.read()


def _install_hands(root: str) -> None:
    try:
        data = _download(HANDS_URL)
    except OSError as e:
        raise RuntimeError(
            f"손 모델을 받지 못했다: {HANDS_URL} ({e}). 오프라인이면 다른 PC의 {root} 폴더를 "
            "같은 위치에 복사한다"
        ) from e
    digest = hashlib.sha256(data).hexdigest()
    if digest != HANDS_SHA256:
        raise RuntimeError(f"손 모델 SHA-256 불일치: {HANDS_URL} (받은 값 {digest})")
    os.makedirs(os.path.dirname(root), exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=".tmp-", dir=os.path.dirname(root))
    try:
        _extract_wheel(data, tmp)
        os.rename(tmp, root)
    except OSError:
        # Another process finished the same download first.
        if not os.path.isdir(root):
            raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _extract_wheel(data: bytes, dest: str) -> None:
    share = f"{HANDS_PACKAGE}-{HANDS_VERSION}.data/data/"
    with zipfile.ZipFile(io.BytesIO(data)) as whl:
        for name in whl.namelist():
            if name.endswith("/"):
                continue
            if name.startswith(share):
                target = os.path.join(dest, name[len(share):])
            elif name.startswith(f"{HANDS_PACKAGE}/"):
                target = os.path.join(dest, _SITE_DIR, name)
            else:
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "wb") as f:
                f.write(whl.read(name))
