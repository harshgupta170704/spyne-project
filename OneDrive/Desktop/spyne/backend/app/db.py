"""Async SQLite persistence for repair jobs, simulator chats, deduplication, and webhook logs."""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite

from app.schemas import (
    ChatMessageResponse,
    DamageReport,
    JobStatus,
    QuickReplyButton,
    RepairJobResponse,
    RepairMode,
    WebhookEventResponse,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Lightweight SQLite store using aiosqlite."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    async def init(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.db_path) as conn:
            await conn.executescript(
                """
                PRAGMA journal_mode=WAL;

                CREATE TABLE IF NOT EXISTS repair_jobs (
                    id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    sender_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    provider_requested TEXT NOT NULL,
                    provider_used TEXT,
                    status TEXT NOT NULL,
                    caption TEXT NOT NULL DEFAULT '',
                    before_path TEXT NOT NULL,
                    after_path TEXT,
                    before_url TEXT NOT NULL,
                    after_url TEXT,
                    damage_json TEXT,
                    error_message TEXT,
                    latency_ms INTEGER,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id TEXT PRIMARY KEY,
                    sender_id TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    msg_type TEXT NOT NULL,
                    text TEXT NOT NULL DEFAULT '',
                    image_url TEXT,
                    job_id TEXT,
                    buttons_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS processed_webhooks (
                    message_id TEXT PRIMARY KEY,
                    received_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS webhook_events (
                    id TEXT PRIMARY KEY,
                    direction TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    status_code INTEGER NOT NULL,
                    signature_valid INTEGER,
                    headers_json TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS user_sessions (
                    sender_id TEXT PRIMARY KEY,
                    preferred_mode TEXT NOT NULL DEFAULT 'dent_only',
                    updated_at TEXT NOT NULL
                );
                """
            )
            await conn.commit()

    async def try_claim_webhook_message(self, message_id: str) -> bool:
        """Atomically claim a WhatsApp message ID; returns False on duplicate retry."""
        async with aiosqlite.connect(self.db_path) as conn:
            cursor = await conn.execute(
                "INSERT OR IGNORE INTO processed_webhooks (message_id, received_at) VALUES (?, ?)",
                (message_id, utc_now_iso()),
            )
            await conn.commit()
            return cursor.rowcount == 1

    async def get_user_mode(self, sender_id: str) -> RepairMode:
        async with aiosqlite.connect(self.db_path) as conn:
            cursor = await conn.execute(
                "SELECT preferred_mode FROM user_sessions WHERE sender_id = ?",
                (sender_id,),
            )
            row = await cursor.fetchone()
            if not row:
                return RepairMode.DENT_ONLY
            try:
                return RepairMode(row[0])
            except ValueError:
                return RepairMode.DENT_ONLY

    async def set_user_mode(self, sender_id: str, mode: RepairMode) -> None:
        async with aiosqlite.connect(self.db_path) as conn:
            await conn.execute(
                """
                INSERT INTO user_sessions (sender_id, preferred_mode, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(sender_id) DO UPDATE SET preferred_mode=excluded.preferred_mode, updated_at=excluded.updated_at
                """,
                (sender_id, mode.value, utc_now_iso()),
            )
            await conn.commit()

    async def create_job(
        self,
        *,
        job_id: str,
        source: str,
        sender_id: str,
        mode: RepairMode,
        provider_requested: str,
        caption: str,
        before_path: str,
        before_url: str,
    ) -> RepairJobResponse:
        now = utc_now_iso()
        async with aiosqlite.connect(self.db_path) as conn:
            await conn.execute(
                """
                INSERT INTO repair_jobs (
                    id, source, sender_id, mode, provider_requested, status,
                    caption, before_path, before_url, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    source,
                    sender_id,
                    mode.value,
                    provider_requested,
                    JobStatus.PENDING.value,
                    caption,
                    before_path,
                    before_url,
                    now,
                    now,
                ),
            )
            await conn.commit()
        job = await self.get_job(job_id)
        assert job is not None
        return job

    async def update_job(
        self,
        job_id: str,
        *,
        status: JobStatus,
        provider_used: str | None = None,
        after_path: str | None = None,
        after_url: str | None = None,
        damage_report: DamageReport | None = None,
        error_message: str | None = None,
        latency_ms: int | None = None,
    ) -> None:
        fields = ["status = ?", "updated_at = ?"]
        values: list[Any] = [status.value, utc_now_iso()]

        if provider_used is not None:
            fields.append("provider_used = ?")
            values.append(provider_used)
        if after_path is not None:
            fields.append("after_path = ?")
            values.append(after_path)
        if after_url is not None:
            fields.append("after_url = ?")
            values.append(after_url)
        if damage_report is not None:
            fields.append("damage_json = ?")
            values.append(damage_report.model_dump_json())
        if error_message is not None:
            fields.append("error_message = ?")
            values.append(error_message)
        if latency_ms is not None:
            fields.append("latency_ms = ?")
            values.append(latency_ms)

        values.append(job_id)
        async with aiosqlite.connect(self.db_path) as conn:
            await conn.execute(
                f"UPDATE repair_jobs SET {', '.join(fields)} WHERE id = ?",
                values,
            )
            await conn.commit()

    def _row_to_job(self, row: aiosqlite.Row) -> RepairJobResponse:
        damage_report = DamageReport.model_validate_json(row["damage_json"]) if row["damage_json"] else None
        return RepairJobResponse(
            id=row["id"],
            source=row["source"],
            sender_id=row["sender_id"],
            mode=RepairMode(row["mode"]),
            provider_requested=row["provider_requested"],
            provider_used=row["provider_used"],
            status=JobStatus(row["status"]),
            caption=row["caption"] or "",
            before_url=row["before_url"],
            after_url=row["after_url"],
            damage_report=damage_report,
            error_message=row["error_message"],
            latency_ms=row["latency_ms"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    async def get_job(self, job_id: str) -> RepairJobResponse | None:
        async with aiosqlite.connect(self.db_path) as conn:
            conn.row_factory = aiosqlite.Row
            cursor = await conn.execute("SELECT * FROM repair_jobs WHERE id = ?", (job_id,))
            row = await cursor.fetchone()
            return self._row_to_job(row) if row else None

    async def get_job_before_path(self, job_id: str) -> str | None:
        async with aiosqlite.connect(self.db_path) as conn:
            cursor = await conn.execute("SELECT before_path FROM repair_jobs WHERE id = ?", (job_id,))
            row = await cursor.fetchone()
            return row[0] if row else None

    async def list_jobs(self, limit: int = 50) -> list[RepairJobResponse]:
        async with aiosqlite.connect(self.db_path) as conn:
            conn.row_factory = aiosqlite.Row
            cursor = await conn.execute(
                "SELECT * FROM repair_jobs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            )
            rows = await cursor.fetchall()
            return [self._row_to_job(row) for row in rows]

    async def add_chat_message(
        self,
        *,
        sender_id: str,
        direction: str,
        msg_type: str,
        text: str = "",
        image_url: str | None = None,
        job_id: str | None = None,
        buttons: list[QuickReplyButton] | None = None,
    ) -> ChatMessageResponse:
        msg_id = uuid.uuid4().hex
        now = utc_now_iso()
        serialized_buttons = json.dumps([btn.model_dump() for btn in (buttons or [])])
        async with aiosqlite.connect(self.db_path) as conn:
            await conn.execute(
                """
                INSERT INTO chat_messages (
                    id, sender_id, direction, msg_type, text, image_url, job_id, buttons_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (msg_id, sender_id, direction, msg_type, text, image_url, job_id, serialized_buttons, now),
            )
            await conn.commit()

        return ChatMessageResponse(
            id=msg_id,
            sender_id=sender_id,
            direction=direction,
            msg_type=msg_type,
            text=text,
            image_url=image_url,
            job_id=job_id,
            buttons=buttons or [],
            created_at=now,
        )

    async def list_chat_messages(self, sender_id: str, limit: int = 100) -> list[ChatMessageResponse]:
        async with aiosqlite.connect(self.db_path) as conn:
            conn.row_factory = aiosqlite.Row
            cursor = await conn.execute(
                "SELECT * FROM chat_messages WHERE sender_id = ? ORDER BY created_at ASC LIMIT ?",
                (sender_id, limit),
            )
            rows = await cursor.fetchall()
            return [
                ChatMessageResponse(
                    id=row["id"],
                    sender_id=row["sender_id"],
                    direction=row["direction"],
                    msg_type=row["msg_type"],
                    text=row["text"],
                    image_url=row["image_url"],
                    job_id=row["job_id"],
                    buttons=[QuickReplyButton(**b) for b in json.loads(row["buttons_json"] or "[]")],
                    created_at=row["created_at"],
                )
                for row in rows
            ]

    async def clear_chat_messages(self, sender_id: str) -> None:
        async with aiosqlite.connect(self.db_path) as conn:
            await conn.execute("DELETE FROM chat_messages WHERE sender_id = ?", (sender_id,))
            await conn.commit()

    async def log_webhook_event(
        self,
        *,
        direction: str,
        endpoint: str,
        status_code: int,
        signature_valid: bool | None,
        headers: dict[str, Any],
        payload: dict[str, Any],
    ) -> WebhookEventResponse:
        event_id = uuid.uuid4().hex
        now = utc_now_iso()
        sig_int = None if signature_valid is None else (1 if signature_valid else 0)
        async with aiosqlite.connect(self.db_path) as conn:
            await conn.execute(
                """
                INSERT INTO webhook_events (
                    id, direction, endpoint, status_code, signature_valid, headers_json, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    direction,
                    endpoint,
                    status_code,
                    sig_int,
                    json.dumps(headers),
                    json.dumps(payload),
                    now,
                ),
            )
            await conn.commit()

        return WebhookEventResponse(
            id=event_id,
            direction=direction,
            endpoint=endpoint,
            status_code=status_code,
            signature_valid=signature_valid,
            headers=headers,
            payload=payload,
            created_at=now,
        )

    async def list_webhook_events(self, limit: int = 50) -> list[WebhookEventResponse]:
        async with aiosqlite.connect(self.db_path) as conn:
            conn.row_factory = aiosqlite.Row
            cursor = await conn.execute(
                "SELECT * FROM webhook_events ORDER BY created_at DESC LIMIT ?",
                (limit,),
            )
            rows = await cursor.fetchall()
            return [
                WebhookEventResponse(
                    id=row["id"],
                    direction=row["direction"],
                    endpoint=row["endpoint"],
                    status_code=row["status_code"],
                    signature_valid=None if row["signature_valid"] is None else bool(row["signature_valid"]),
                    headers=json.loads(row["headers_json"] or "{}"),
                    payload=json.loads(row["payload_json"] or "{}"),
                    created_at=row["created_at"],
                )
                for row in rows
            ]
