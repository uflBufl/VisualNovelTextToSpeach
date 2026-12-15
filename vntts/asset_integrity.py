from functools import lru_cache
from os import name as os_name
from pathlib import Path
from typing import NamedTuple

from vntts.document_identity import sha256_file

asset_manifest_name = "vntts-asset.json"


class AssetError(RuntimeError):
    pass


class ModelIntegrityError(AssetError):
    pass


class ModelFileIdentity(NamedTuple):
    # Field order is also the on-disk ZONOS verification record.
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int

    @property
    def reusable(self) -> bool:
        # Windows ctime records creation, and coarse clocks can miss a rewrite.
        return os_name == "posix" and self.inode != 0 and self.ctime_ns % 1_000_000 != 0


def model_file_identity(path: Path) -> ModelFileIdentity:
    info = path.stat()
    return ModelFileIdentity(
        info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
    )


@lru_cache(maxsize=64)
def _cached_sha256(path: Path, identity: ModelFileIdentity) -> str:
    return sha256_file(path)


def model_file_sha256(path: Path, identity: ModelFileIdentity) -> str:
    if not identity.reusable:
        return sha256_file(path)
    return _cached_sha256(path, identity)
