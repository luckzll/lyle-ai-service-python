import asyncio
import logging
from time import monotonic

from app.core.config import settings
from app.memory.admin_memory import expire_history
from app.memory.fact_index import sync_fact_index
from app.memory.schema_builder import process_schema_builds

logger = logging.getLogger(__name__)


async def run_memory_schema_worker(stop_event: asyncio.Event):
    cleanup_at = 0.0
    while not stop_event.is_set():
        try:
            await asyncio.to_thread(process_schema_builds)
        except Exception:
            logger.warning("Memory schema queue unavailable", exc_info=False)
        if settings.postgres_enabled and settings.memory_facts_enabled and monotonic() >= cleanup_at:
            cleanup_at = monotonic() + 3600
            try:
                await asyncio.to_thread(expire_history)
            except Exception as error:
                logger.warning("Memory history cleanup unavailable (%s)", type(error).__name__)
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=settings.memory_schema_worker_interval)
        except asyncio.TimeoutError:
            pass


async def run_memory_fact_index_worker(stop_event: asyncio.Event):
    while not stop_event.is_set():
        try:
            await asyncio.to_thread(sync_fact_index)
        except Exception as error:
            logger.warning("Memory fact index sync will retry (%s)", type(error.__cause__ or error).__name__)
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=settings.memory_schema_worker_interval)
        except asyncio.TimeoutError:
            pass
