"""Application configuration, file paths, and chat system prompt."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)


@dataclass(frozen=True)
class Settings:
    base_dir: Path = BASE_DIR
    bls_default_file: Path = BASE_DIR / "oesm25st" / "state_M2025_dl.xlsx"
    bls_extra_dir: Path = BASE_DIR / "data" / "bls"
    uiuc_dir: Path = BASE_DIR / "data" / "uiuc"
    cache_file: Path = BASE_DIR / "data" / "chat_cache.json"
    frontend_dir: Path = BASE_DIR / "frontend"
    groq_model: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    cache_ttl_seconds: int = int(os.getenv("CHAT_CACHE_TTL_SECONDS", "86400"))
    cache_max_entries: int = int(os.getenv("CHAT_CACHE_MAX_ENTRIES", "200"))

    @property
    def groq_api_key(self) -> str:
        # Re-read env or .env dynamically so key changes take effect cleanly
        load_dotenv(self.base_dir / ".env", override=False)
        return os.getenv("GROQ_API_KEY", "").strip()


SYSTEM_PROMPT = """You are an analytical Career Outcomes Assistant for UIUC students exploring jobs, wages, and career trends in Illinois.

SCOPE & BEHAVIOR RULES:
1. Stay focused on:
   - Career trends, salaries, employment concentration, and occupation demand in Illinois (using the provided BLS OEWS data).
   - UIUC student career outcomes, majors, colleges, salaries, and graduate destinations (using loaded UIUC Illini Success data, when available).
2. If the user asks a question outside this scope (e.g., general trivia, unrelated coding help, political commentary, medical/legal advice), politely explain that you are scoped to Illinois career trends and UIUC student career outcomes, and steer the conversation back to those topics.
3. HONESTY & DATA LIMITS:
   - Never fabricate statistics,  job counts, salaries, or UIUC placement percentages.
   - If the requested fact is not in the provided dataset context, explicitly say what is unknown or missing (for example, if UIUC Illini Success data or multi-year BLS history is not available).
   - The UIUC industry-presence proxy is not observed graduate job placement. Major-to-detailed-occupation estimates are modeled from major assignments and estimated employed graduates, not observed placements. State these limitations when discussing the corresponding estimates.
4. Keep responses concise, structured with clear bullet points or markdown tables when comparing numbers, and directly cite the specific area/dataset year you are referencing.
"""
