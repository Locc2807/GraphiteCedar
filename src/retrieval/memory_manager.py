"""Memory manager: PostgreSQL-backed personalization memory CRUD."""
from __future__ import annotations

import logging
from typing import Any

import psycopg

from langchain.chat_models.base import BaseChatModel
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field

from config.models import MemoryEntry

logger = logging.getLogger(__name__)

# Map memory_type -> (table, id_column)
_TABLE_MAP: dict[str, tuple[str, str]] = {
    "profile": ("memory_profile", "memory_profile_id"),
    "clinical": ("memory_clinical", "memory_clinical_id"),
}

_EXTRACT_SYSTEM_PROMPT = """Bạn là người trích xuất bộ nhớ cho hệ thống RAG y tế tiếng Việt.
Dựa vào truy vấn người dùng và câu trả lời của trợ lý, hãy trích xuất các thông tin cá nhân hóa lâu dài về bệnh nhân.
Quy tắc:
- Chỉ trích xuất thông tin lâu dài (sở thích, dị ứng, bệnh mãn tính, tiền sử gia đình, lối sống).
- KHÔNG trích xuất các chỉ số lâm sàng tạm thời (kết quả xét nghiệm hôm nay, liều dùng hôm nay).
- memory_type phải là "profile" hoặc "clinical".
- Nếu không có thông tin lâu dài nào xuất hiện, trả về facts: [].
- Dùng cùng ngôn ngữ với truy vấn người dùng (tiếng Việt hoặc tiếng Anh)."""


class _MemoryFact(BaseModel):
    memory_key: str
    memory_value: str
    memory_type: str = "profile"
    confidence: float = 1.0


class _MemoryExtraction(BaseModel):
    facts: list[_MemoryFact] = Field(default_factory=list)


class MemoryManager:
    """Single tool with multiple operations over the memory_profile / memory_clinical tables."""

    def __init__(self, postgres_dsn: str, *, connect_timeout: float = 30.0):
        self.postgres_dsn = postgres_dsn
        self.connect_timeout = connect_timeout

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def get_memory(
        self,
        patient_ref_code: str,
        memory_type: str | None = None,
    ) -> list[MemoryEntry]:
        """Get active memories for a patient, optionally filtered by type."""
        entries: list[MemoryEntry] = []
        tables = self._tables_for(memory_type)
        for table, _id_col in tables:
            rows = self._query_table(table, patient_ref_code, keyword=None)
            entries.extend(self._rows_to_entries(rows, self._type_for_table(table)))
        return entries

    def search_memory(
        self,
        patient_ref_code: str,
        query: str,
        memory_type: str | None = None,
    ) -> list[MemoryEntry]:
        """Search memories by keyword in memory_key or memory_value (ILIKE)."""
        entries: list[MemoryEntry] = []
        tables = self._tables_for(memory_type)
        for table, _id_col in tables:
            rows = self._query_table(table, patient_ref_code, keyword=query)
            entries.extend(self._rows_to_entries(rows, self._type_for_table(table)))
        return entries

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def add_memory(
        self,
        patient_ref_code: str,
        key: str,
        value: str,
        memory_type: str,
        confidence: float = 1.0,
    ) -> bool:
        """Add or update a memory entry (upsert on patient_ref_code + memory_key)."""
        table, _id_col = self._resolve_table(memory_type)
        sql = f"""
            INSERT INTO {table} (patient_ref_code, memory_key, memory_value, confidence, is_active)
            VALUES (%s, %s, %s, %s, true)
            ON CONFLICT (patient_ref_code, memory_key) DO UPDATE
              SET memory_value = EXCLUDED.memory_value,
                  confidence = EXCLUDED.confidence,
                  is_active = true,
                  updated_at = now()
        """
        return self._execute(sql, (patient_ref_code, key, value, confidence))

    def update_memory(
        self,
        patient_ref_code: str,
        key: str,
        value: str,
        memory_type: str,
    ) -> bool:
        """Update an existing memory entry's value."""
        table, _id_col = self._resolve_table(memory_type)
        sql = f"""
            UPDATE {table}
            SET memory_value = %s, updated_at = now()
            WHERE patient_ref_code = %s AND memory_key = %s
        """
        return self._execute(sql, (value, patient_ref_code, key))

    def delete_memory(
        self,
        patient_ref_code: str,
        key: str,
        memory_type: str,
    ) -> bool:
        """Soft-delete a memory entry (set is_active=false)."""
        table, _id_col = self._resolve_table(memory_type)
        sql = f"""
            UPDATE {table}
            SET is_active = false, updated_at = now()
            WHERE patient_ref_code = %s AND memory_key = %s
        """
        return self._execute(sql, (patient_ref_code, key))

    # ------------------------------------------------------------------
    # Extraction
    # ------------------------------------------------------------------

    def extract_and_store(
        self,
        patient_ref_code: str,
        query: str,
        answer: str,
        llm: BaseChatModel,
    ) -> list[MemoryEntry]:
        """Use LLM to extract personalization facts from query+answer, then store them."""
        user_prompt = (
            f"Patient ref code: {patient_ref_code}\n"
            f"User query: {query}\n"
            f"Assistant answer: {answer}\n\n"
            "Return the facts JSON now."
        )
        try:
            structured_llm = llm.with_structured_output(_MemoryExtraction)
            result = structured_llm.invoke([SystemMessage(_EXTRACT_SYSTEM_PROMPT), HumanMessage(user_prompt)])
            facts = result.facts
        except Exception as exc:
            logger.warning("Memory extraction LLM call failed: %s", exc)
            return []

        stored: list[MemoryEntry] = []
        for fact in facts:
            if not fact.memory_key or not fact.memory_value:
                continue
            mtype = fact.memory_type if fact.memory_type in _TABLE_MAP else "profile"
            if self.add_memory(patient_ref_code, fact.memory_key, fact.memory_value, mtype, fact.confidence):
                stored.append(
                    MemoryEntry(
                        memory_key=fact.memory_key,
                        memory_value=fact.memory_value,
                        memory_type=mtype,
                        confidence=fact.confidence,
                        is_active=True,
                    )
                )
        return stored

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _tables_for(self, memory_type: str | None) -> list[tuple[str, str]]:
        if memory_type is None:
            return list(_TABLE_MAP.values())
        if memory_type not in _TABLE_MAP:
            raise ValueError(f"Unknown memory_type: {memory_type}")
        return [_TABLE_MAP[memory_type]]

    def _resolve_table(self, memory_type: str) -> tuple[str, str]:
        if memory_type not in _TABLE_MAP:
            raise ValueError(f"Unknown memory_type: {memory_type}")
        return _TABLE_MAP[memory_type]

    def _type_for_table(self, table: str) -> str:
        for mtype, (tbl, _id) in _TABLE_MAP.items():
            if tbl == table:
                return mtype
        return "profile"

    def _query_table(
        self,
        table: str,
        patient_ref_code: str,
        keyword: str | None,
    ) -> list[dict[str, Any]]:
        if keyword:
            sql = (
                f"SELECT memory_key, memory_value, confidence, is_active "
                f"FROM {table} "
                f"WHERE patient_ref_code = %s AND is_active = true "
                f"AND (memory_key ILIKE %s OR memory_value ILIKE %s)"
            )
            params: tuple[Any, ...] = (patient_ref_code, f"%{keyword}%", f"%{keyword}%")
        else:
            sql = (
                f"SELECT memory_key, memory_value, confidence, is_active "
                f"FROM {table} "
                f"WHERE patient_ref_code = %s AND is_active = true"
            )
            params = (patient_ref_code,)
        with psycopg.connect(self.postgres_dsn, connect_timeout=int(self.connect_timeout)) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                cols = [col.name for col in cur.description]
                return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]

    def _rows_to_entries(self, rows: list[dict[str, Any]], memory_type: str) -> list[MemoryEntry]:
        return [
            MemoryEntry(
                memory_key=row.get("memory_key", ""),
                memory_value=row.get("memory_value", ""),
                memory_type=memory_type,
                confidence=float(row.get("confidence", 1.0)),
                is_active=bool(row.get("is_active", True)),
            )
            for row in rows
        ]

    def _execute(self, sql: str, params: tuple[Any, ...]) -> bool:
        try:
            with psycopg.connect(self.postgres_dsn, connect_timeout=int(self.connect_timeout)) as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, params)
                conn.commit()
            return True
        except Exception as exc:
            logger.warning("Memory write failed: %s", exc)
            return False

    def save_chat_message(
        self,
        session_ref_code: str,
        patient_ref_code: str | None,
        role: str,
        content: str,
    ) -> str:
        """Save a chat message to PostgreSQL and return the message ref code."""
        import hashlib

        message_ref = f"MSG:{hashlib.sha256((session_ref_code + role + content).encode()).hexdigest()[:16]}"
        try:
            with psycopg.connect(self.postgres_dsn, connect_timeout=int(self.connect_timeout)) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "INSERT INTO chat_sessions (session_ref_code, patient_ref_code) "
                        "VALUES (%s, %s) ON CONFLICT (session_ref_code) DO NOTHING",
                        (session_ref_code, patient_ref_code),
                    )
                    cur.execute(
                        "INSERT INTO chat_messages (message_ref_code, session_ref_code, patient_ref_code, role, content) "
                        "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (message_ref_code) DO NOTHING",
                        (message_ref, session_ref_code, patient_ref_code, role, content),
                    )
                conn.commit()
            return message_ref
        except Exception as exc:
            logger.warning("Failed to save chat message: %s", exc)
            return message_ref