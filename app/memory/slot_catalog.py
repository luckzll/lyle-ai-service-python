"""Published memory slot definitions shared by extraction, editing and recall."""
import logging
from threading import RLock
from time import monotonic
from typing import Annotated

from psycopg import Error as PostgresError
from psycopg.types.json import Jsonb
from psycopg_pool import PoolTimeout
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.core.config import settings
from app.core.database import postgres_connection
from app.memory.profile_schema import BUILTIN_SCHEMA, ProfileSchemaItem


TABLE_DDL = """
CREATE TABLE IF NOT EXISTS memory_slot_catalog (
    singleton BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (singleton),
    revision INTEGER NOT NULL,
    document JSONB NOT NULL
)
"""
Identifier = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*){0,2}$", max_length=128)]
SlotPath = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*){1,2}$", max_length=128)]
Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60)]
Example = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]


class Category(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: Identifier
    label: Label
    parentId: Identifier | None = None
    sortOrder: int = Field(default=0, ge=0, le=10000)


class Slot(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: SlotPath
    categoryId: Identifier
    label: Label
    description: str = Field(default="", max_length=300)
    examples: list[Example] = Field(default_factory=list, max_length=3)
    sortOrder: int = Field(default=0, ge=0, le=10000)
    enabled: bool = True
    multiValue: bool = False


class PublishCatalog(BaseModel):
    expectedRevision: int = Field(ge=1)
    categories: list[Category] = Field(min_length=1, max_length=100)
    slots: list[Slot] = Field(min_length=1, max_length=200)


class CatalogConflict(ValueError):
    pass


def seed_document():
    display_labels = {
        "preferences.general.likes": "个人喜好",
        "preferences.general.dislikes": "不喜欢的事物",
    }
    second_level = {
        "food": "饮食", "sport": "运动", "visual": "视觉", "travel": "旅行",
        "entertainment": "娱乐", "general": "一般偏好",
    }
    categories = {}
    slots = []
    for order, (path, definition) in enumerate(BUILTIN_SCHEMA.items()):
        parts = path.split(".")
        root = parts[0]
        categories.setdefault(root, Category(id=root, label=definition.group, sortOrder=order))
        category = root
        if len(parts) == 3:
            category = ".".join(parts[:2])
            categories.setdefault(category, Category(
                id=category, parentId=root, label=second_level[parts[1]], sortOrder=order,
            ))
        slots.append({
            **Slot(path=path, categoryId=category, label=display_labels.get(path, definition.label), sortOrder=order,
                   multiValue=definition.multi_value).model_dump(),
            "indexLabel": definition.label,
        })
    return {"categories": [item.model_dump() for item in categories.values()], "slots": slots}


logger = logging.getLogger(__name__)
_lock = RLock()
_snapshot = None
_refresh_at = 0.0


def _build_snapshot(revision, document):
    categories = {item["id"]: item for item in document["categories"]}
    schema = {}
    slots = []
    for item in sorted(document["slots"], key=lambda slot: (slot["sortOrder"], slot["path"])):
        path = item["path"]
        category = categories[item["categoryId"]]
        parent = categories.get(category["parentId"])
        group = (parent or category)["label"]
        builtin = BUILTIN_SCHEMA.get(path)
        definition = ProfileSchemaItem(
            path=path, label=item["label"], group=group, multi_value=item["multiValue"],
            sensitive=bool(builtin and builtin.sensitive), control=bool(builtin and builtin.control),
            enabled=item["enabled"], description=item["description"], examples=tuple(item["examples"]),
            index_label=item["indexLabel"],
        )
        schema[path] = definition
        slots.append({
            **{key: value for key, value in item.items() if key != "indexLabel"},
            "group": group, "categoryLabel": f"{group} / {category['label']}" if parent else group,
            "sensitive": definition.sensitive, "control": definition.control,
        })
    return {"revision": revision, "categories": sorted(categories.values(), key=lambda item: (
        item["sortOrder"], item["id"],
    )), "slots": slots}, schema


_builtin_snapshot = _build_snapshot(1, seed_document())


def _published_snapshot():
    global _snapshot, _refresh_at
    if not settings.postgres_enabled:
        return _builtin_snapshot
    with _lock:
        if monotonic() < _refresh_at:
            return _snapshot or _builtin_snapshot
    try:
        with postgres_connection() as conn:
            row = conn.execute("SELECT revision, document FROM memory_slot_catalog WHERE singleton").fetchone()
    except (PostgresError, PoolTimeout):
        logger.warning("Could not refresh the memory slot catalog; retaining the last available definitions.", exc_info=True)
        with _lock:
            _refresh_at = monotonic() + 15
            return _snapshot or _builtin_snapshot
    if row is None:
        raise RuntimeError("Published memory slot catalog is missing")
    return _update_cache(*row)


def _update_cache(revision, document):
    global _snapshot, _refresh_at
    with _lock:
        if _snapshot is None or revision > _snapshot[0]["revision"]:
            _snapshot = _build_snapshot(revision, document)
        _refresh_at = monotonic() + 3
        return _snapshot


def published_catalog():
    return _published_snapshot()[0]


def published_schema():
    return _published_snapshot()[1]


def publish_catalog(request: PublishCatalog):
    categories = {category.id: category for category in request.categories}
    slots = {slot.path: slot for slot in request.slots}
    if len(categories) != len(request.categories) or len(slots) != len(request.slots):
        raise ValueError("分类和槽位标识必须唯一。")
    for category in categories.values():
        if category.parentId is not None:
            parent = categories.get(category.parentId)
            if parent is None or parent.parentId is not None:
                raise ValueError("子分类必须归属一个一级分类。")
    if any(slot.categoryId not in categories for slot in slots.values()):
        raise ValueError("每个槽位必须归属一个有效分类。")
    if any(path.startswith("memory_control.") and path not in BUILTIN_SCHEMA for path in slots):
        raise ValueError("memory_control 前缀保留给内置治理槽位。")
    with postgres_connection() as conn:
        revision, existing = conn.execute("""
            SELECT revision, document FROM memory_slot_catalog WHERE singleton FOR UPDATE
        """).fetchone()
        if revision != request.expectedRevision:
            raise CatalogConflict("槽位目录已被其他管理员更新，请刷新后重试。")
        old_slots = {item["path"]: item for item in existing["slots"]}
        if old_slots.keys() - slots.keys():
            raise ValueError("已有槽位可以停用，必须保留原标识。")
        for path, old in old_slots.items():
            if slots[path].multiValue != old["multiValue"]:
                raise ValueError("已有槽位的单值或多值属性必须保留。")
            builtin = BUILTIN_SCHEMA.get(path)
            if builtin and (builtin.control or builtin.sensitive) and not slots[path].enabled:
                raise ValueError("治理槽位必须保持启用。")
        document = {
            "categories": [category.model_dump() for category in categories.values()],
            "slots": [{
                **slot.model_dump(),
                "indexLabel": old_slots[path]["indexLabel"] if path in old_slots else slot.label,
            } for path, slot in slots.items()],
        }
        revision += 1
        conn.execute("""
            UPDATE memory_slot_catalog SET revision = %s, document = %s WHERE singleton
        """, (revision, Jsonb(document)))
    _update_cache(revision, document)
    return _build_snapshot(revision, document)[0]
