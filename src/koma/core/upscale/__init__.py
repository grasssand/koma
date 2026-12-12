"""漫画高清化的公共资源契约。"""

from koma.core.upscale.catalog import Asset, Model, ResourceFile, Weight, catalog
from koma.core.upscale.models import ModelStatus, ModelStore

__all__ = [
    "Asset",
    "Model",
    "ModelStatus",
    "ModelStore",
    "ResourceFile",
    "Weight",
    "catalog",
]
