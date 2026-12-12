from contextlib import contextmanager

import pytest

from app.memory import slot_catalog, store
from app.memory.fact_index import indexable
from app.memory.profile_schema import PROFILE_SCHEMA, schema_path_for_memory


def test_published_slots_keep_existing_memory_paths_and_add_new_choices(monkeypatch):
    revision = 1
    document = slot_catalog.seed_document()

    class Connection:
        def execute(self, sql, params=None):
            nonlocal revision, document
            if sql.strip().startswith("SELECT"):
                return self
            assert sql.strip().startswith("UPDATE memory_slot_catalog")
            revision, updated = params
            document = updated.obj

        def fetchone(self):
            return revision, document

    @contextmanager
    def connect():
        yield Connection()

    monkeypatch.setattr(slot_catalog.settings, "postgres_enabled", True)
    monkeypatch.setattr(slot_catalog, "postgres_connection", connect)
    monkeypatch.setattr(slot_catalog, "_snapshot", None)
    monkeypatch.setattr(slot_catalog, "_refresh_at", 0)

    payload = slot_catalog.published_catalog()
    editable = [{
        key: value for key, value in slot.items()
        if key in slot_catalog.Slot.model_fields
    } for slot in payload["slots"]]
    assert len(editable) == 44
    old = next(item for item in editable if item["path"] == "work.current_role")
    old.update(label="当前岗位", enabled=False)
    editable.append(slot_catalog.Slot(
        path="work.tech_stack", categoryId="work", label="技术栈", multiValue=True,
    ).model_dump())
    request = slot_catalog.PublishCatalog(
        expectedRevision=1, categories=payload["categories"], slots=editable,
    )
    assert slot_catalog.publish_catalog(request)["revision"] == 2
    assert PROFILE_SCHEMA["work.current_role"].label == "当前岗位"
    assert PROFILE_SCHEMA["work.current_role"].index_label == "当前角色"
    assert schema_path_for_memory("career") == "work.current_role"
    assert indexable({"schemaPath": "work.current_role", "status": "active", "confidence": 0.9})
    assert store._normalise_structured_candidate("career", "软件项目经理") is None
    assert store._normalise_structured_candidate("work.tech_stack", "Java") == ("work.tech_stack", "Java")
    with pytest.raises(slot_catalog.CatalogConflict):
        slot_catalog.publish_catalog(request)
    with pytest.raises(ValueError, match="保留原标识"):
        slot_catalog.publish_catalog(request.model_copy(update={
            "expectedRevision": 2, "slots": request.slots[1:],
        }))
