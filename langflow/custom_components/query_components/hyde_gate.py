"""HyDE Gate component - conditional hypothetical document generation.

When the QueryAnalyzer sets need_hyde=true but the hyde_document field is
empty (or insufficient), this component generates a hypothetical clinical
document via LLM.  Otherwise it passes the analysis through unchanged.
"""
from __future__ import annotations

import logging

from lfx.custom import Component
from lfx.io import HandleInput, Output
from lfx.schema import Data

from langchain_core.messages import HumanMessage, SystemMessage

logger = logging.getLogger(__name__)

_HYDE_SYSTEM_PROMPT = """\
Bạn là trình tạo văn bản lâm sàng cho hệ thống RAG y tế tiếng Việt.
Với một truy vấn lâm sàng, hãy viết một đoạn văn bản giả lập NGẮN (3-5 câu) — giống như đoạn mà bệnh án thực có thể chứa để trả lời truy vấn đó.

Quy tắc:
- Dùng cùng ngôn ngữ với truy vấn người dùng (tiếng Việt hoặc tiếng Anh).
- Bao gồm chi tiết lâm sàng thực tế: kết quả xét nghiệm, tên thuốc, chẩn đoán.
- Chỉ xuất đoạn văn, không JSON, không markdown, không giải thích."""


class HyDEGateComponent(Component):
    display_name = "HyDE Gate"
    description = (
        "Conditional HyDE: generates a hypothetical document when "
        "need_hyde is true and hyde_document is empty."
    )
    icon = "filter"
    name = "HyDEGateComponent"

    inputs = [
        HandleInput(
            name="analysis",
            display_name="Query Analysis",
            info="Analysis Data from Clinical Query Analyzer.",
            input_types=["Data"],
            required=True,
        ),
        HandleInput(
            name="llm",
            display_name="Language Model",
            info="LLM handle for HyDE generation. Falls back to ChatOpenAI from settings if not connected.",
            input_types=["LanguageModel"],
            required=False,
        ),
    ]

    outputs = [
        Output(
            display_name="Enriched Analysis",
            name="enriched_analysis",
            method="gate",
        ),
    ]

    def gate(self) -> Data:
        raw = {}
        val = self.analysis
        if val is not None:
            if isinstance(val, list) and val:
                val = val[0]
            if hasattr(val, "data") and isinstance(val.data, dict):
                raw = val.data
            elif isinstance(val, dict):
                raw = val

        if not raw:
            return Data(data={})

        need_hyde = bool(raw.get("need_hyde", False))
        hyde_document = raw.get("hyde_document", "") or ""

        if need_hyde and not hyde_document.strip():
            user_intent = raw.get("user_intent", "")
            rewritten = raw.get("rewritten_query", "") or user_intent
            logger.info("HyDE Gate: generating hypothetical document for '%s'", rewritten)

            if hasattr(self, "llm") and self.llm is not None:
                model = self.llm
            else:
                from langchain_openai import ChatOpenAI
                from config.config import get_settings

                settings = get_settings()
                model = ChatOpenAI(
                    base_url=settings.openai_base_url,
                    api_key=settings.openai_api_key,
                    model=settings.openai_model,
                )
            try:
                result = model.invoke(
                    [SystemMessage(_HYDE_SYSTEM_PROMPT), HumanMessage(rewritten)]
                )
                hyde_document = result.content
            except Exception as exc:
                logger.warning("HyDE generation failed, passing through: %s", exc)
                hyde_document = ""

            raw["hyde_document"] = hyde_document
            logger.info("HyDE Gate: generated %d-char document", len(hyde_document))
        else:
            logger.info(
                "HyDE Gate: pass-through (need_hyde=%s, has_doc=%s)",
                need_hyde,
                bool(hyde_document.strip()),
            )

        return Data(data=raw)
