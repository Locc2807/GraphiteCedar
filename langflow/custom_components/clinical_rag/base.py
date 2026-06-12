from __future__ import annotations


class ThinComponent:
    display_name = "ThinComponent"
    category = "Clinical RAG"

    def __repr__(self) -> str:
        return f"<{self.display_name}>"
