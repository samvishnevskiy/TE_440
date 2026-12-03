"""Grounded context retrieval and Groq SSE streaming chat service."""

from __future__ import annotations

import json
import re
from typing import Any, AsyncIterator, Callable

import httpx

from .cache import ChatResponseCache
from .config import SYSTEM_PROMPT, Settings
from .data_loader import DataStore


def _tokenize_query(text: str) -> list[str]:
    stop = {
        "the", "and", "for", "with", "what", "which", "how", "are", "was", "were",
        "does", "do", "can", "you", "about", "from", "into", "that", "this", "have",
        "has", "chicago", "illinois", "uiuc", "career", "careers", "job", "jobs", "in",
        "of", "to", "a", "an", "is", "on", "at", "by", "or", "vs", "average", "salary",
    }
    words = re.findall(r"[a-z0-9]{2,}", text.lower())
    return [w for w in words if w not in stop]


def build_data_context(store: DataStore, query: str) -> str:
    """Retrieve a compact, query-relevant snapshot from BLS and UIUC data."""
    lines: list[str] = []
    latest_year = max(store.bls_years) if store.bls_years else "2025"
    area_note = f"{store.primary_area} statewide data" if store.primary_area == "Illinois" else store.primary_area
    lines.append(f"ACTIVE BLS DATASET: {area_note}, year={latest_year}, files={store.bls_files}")

    if store.uiuc_files:
        lines.append(f"LOADED UIUC FILES: {store.uiuc_files}")
        lines.append("POST-PROCESSED UIUC DATASET CATALOG:")
        for tbl in store.uiuc_tables:
            lines.append(
                f"- {tbl['file']} ({tbl['row_count']} rows; columns: {', '.join(tbl['columns'])})"
            )
    else:
        lines.append(
            "LOADED UIUC DATA: No Illini Success outcome data is currently available; be transparent "
            "if the user asks for values from the report."
        )

    keywords = _tokenize_query(query)
    role_vector_requested = bool(
        re.search(r"\b(vector|breakdown|distribution|mix|composition|profile)\b", query, re.IGNORECASE)
        or (
            re.search(r"\b(share|shares|proportion|proportions|percentage|percentages)\b", query, re.IGNORECASE)
            and re.search(r"\b(role|roles|occupation|occupations|career|careers|job|jobs|employment)\b", query, re.IGNORECASE)
        )
    )
    major_proxy_requested = bool(
        re.search(r"\b(major|detailed|occupation-level)\b", query, re.IGNORECASE)
        and re.search(
            r"\b(proxy|role|roles|occupation|occupations|career|careers|share|shares|vector|distribution|similarity)\b",
            query,
            re.IGNORECASE,
        )
    )
    major_role_vector_requested = role_vector_requested and major_proxy_requested
    similarity_requested = bool(
        re.search(r"\b(similar|similarity|cosine)\b", query, re.IGNORECASE)
    )

    if role_vector_requested:
        role_share_table = next(
            (
                tbl["df"]
                for tbl in store.uiuc_tables
                if tbl["file"] == "illini_2024_25_role_share_comparison.csv"
            ),
            None,
        )
        if role_share_table is not None and not role_share_table.empty:
            lines.append(
                "\nCOMPLETE UIUC CAREER ROLE-SHARE VECTOR "
                "(all broad SOC occupation groups; values are shares of the distribution):"
            )
            lines.append(
                "The UIUC proxy estimates industry presence; it is not observed graduate job placement."
            )
            for _, row in role_share_table.iterrows():
                lines.append(
                    f"- {row['soc_major_role']} ({row['soc_code']}): "
                    f"Illinois={_fmt_share(row['illinois'])}, "
                    f"U.S. median={_fmt_share(row['u_s_median'])}, "
                    f"UIUC proxy={_fmt_share(row['uiuc_proxy'])}"
                )
        else:
            lines.append("\nUIUC career role-share vector: not available in the loaded datasets.")

    if major_role_vector_requested:
        detailed_role_table = next(
            (
                tbl["df"]
                for tbl in store.uiuc_tables
                if tbl["file"] == "illini_2024_25_major_role_share_comparison.csv"
            ),
            None,
        )
        if detailed_role_table is not None and not detailed_role_table.empty:
            lines.append(
                "\nCOMPLETE UIUC MAJOR-PROXY DETAILED ROLE-SHARE VECTOR "
                f"(all {len(detailed_role_table)} detailed occupation groups):"
            )
            lines.append(
                "These role shares are modeled from major-to-occupation assignments and estimated employed graduates, "
                "not observed job placements."
            )
            for _, row in detailed_role_table.iterrows():
                lines.append(
                    f"- {row['soc_code']} {row['detailed_occupation']}: "
                    f"Illinois={_fmt_share(row['illinois'], 4)}, "
                    f"U.S. median={_fmt_share(row['u_s_median'], 4)}, "
                    f"UIUC major estimate={_fmt_share(row['uiuc_major_proxy'], 4)}"
                )
        else:
            lines.append("\nUIUC major-proxy role-share vector: not available in the loaded datasets.")

    elif major_proxy_requested:
        detailed_role_table = next(
            (
                tbl["df"]
                for tbl in store.uiuc_tables
                if tbl["file"] == "illini_2024_25_major_role_share_comparison.csv"
            ),
            None,
        )
        if detailed_role_table is not None and not detailed_role_table.empty:
            top_roles = detailed_role_table.sort_values("uiuc_major_proxy", ascending=False).head(20)
            lines.append("\nTOP UIUC MAJOR-PROXY DETAILED ROLES (same 20 shown in the website chart):")
            lines.append("These are modeled estimates, not observed graduate job placements.")
            for _, row in top_roles.iterrows():
                lines.append(
                    f"- {row['soc_code']} {row['detailed_occupation']}: "
                    f"UIUC major estimate={_fmt_share(row['uiuc_major_proxy'], 4)}"
                )
        else:
            lines.append("\nUIUC major-proxy detailed roles: not available in the loaded datasets.")

    if similarity_requested:
        similarity_table = next(
            (
                tbl["df"]
                for tbl in store.uiuc_tables
                if tbl["file"] == "illini_2024_25_market_similarity.csv"
            ),
            None,
        )
        if similarity_table is not None and not similarity_table.empty:
            lines.append("\nCOMPLETE UIUC MARKET-SIMILARITY MATRIX (cosine similarity):")
            for _, row in similarity_table.iterrows():
                lines.append(
                    f"- {row['unnamed_0']}: "
                    f"Illinois={_fmt(row['illinois'], 3)}, "
                    f"U.S. median={_fmt(row['u_s_median'], 3)}, "
                    f"UIUC proxy={_fmt(row['uiuc_proxy'], 3)}"
                )
        else:
            lines.append("\nUIUC market-similarity matrix: not available in the loaded datasets.")

        if major_proxy_requested:
            major_similarity_table = next(
                (
                    tbl["df"]
                    for tbl in store.uiuc_tables
                    if tbl["file"] == "illini_2024_25_major_role_similarity.csv"
                ),
                None,
            )
            if major_similarity_table is not None and not major_similarity_table.empty:
                lines.append("\nCOMPLETE UIUC MAJOR-PROXY ROLE-SIMILARITY MATRIX (cosine similarity):")
                for _, row in major_similarity_table.iterrows():
                    lines.append(
                        f"- {row['unnamed_0']}: "
                        f"Illinois={_fmt(row['illinois'], 3)}, "
                        f"U.S. median={_fmt(row['u_s_median'], 3)}, "
                        f"UIUC major proxy={_fmt(row['uiuc_major_proxy'], 3)}"
                    )
            else:
                lines.append("\nUIUC major-proxy similarity matrix: not available in the loaded datasets.")

    # 1. Relevant BLS Occupations
    detailed = store.get_primary_area_df(o_group="detailed")
    major = store.get_primary_area_df(o_group="major")

    if not major.empty:
        lines.append("\nTOP BLS MAJOR OCCUPATION GROUPS (by median wage / employment):")
        top_maj = major.sort_values("A_MEDIAN", ascending=False).head(8)
        for _, r in top_maj.iterrows():
            lines.append(
                f"- {r['OCC_CODE']} {r['OCC_TITLE']}: median=${_fmt(r['A_MEDIAN'])}, "
                f"emp={_fmt(r['TOT_EMP'])}, LQ={_fmt(r['LOC_QUOTIENT'], 2)}"
            )

    if not detailed.empty:
        scored = detailed.copy()
        if keywords:
            def _score_title(title: str) -> int:
                t = str(title).lower()
                return sum(2 for kw in keywords if kw in t)

            scored["_score"] = [
                _score_title(title) for title in scored["OCC_TITLE"]
            ]
            relevant = scored[scored["_score"] > 0].sort_values(
                ["_score", "TOT_EMP"], ascending=[False, False]
            ).head(12)
        else:
            relevant = scored.sort_values("TOT_EMP", ascending=False).head(10)

        if relevant.empty:
            relevant = detailed.sort_values("TOT_EMP", ascending=False).head(8)

        if not store.us_benchmarks_df.empty:
            relevant = relevant.merge(store.us_benchmarks_df, on="OCC_CODE", how="left")

        lines.append(f"\nMATCHING DETAILED BLS OCCUPATIONS ({store.primary_area}, {latest_year}):")
        for _, r in relevant.iterrows():
            us_med = r.get("US_A_MEDIAN")
            us_str = f", US_state_median=${_fmt(us_med)}" if us_med is not None and us_med == us_med else ""
            top_flag = " [topcoded >=$239,200]" if r.get("wage_topcoded") else ""
            lines.append(
                f"- {r['OCC_CODE']} {r['OCC_TITLE']}: median=${_fmt(r['A_MEDIAN'])}{top_flag}, "
                f"mean=${_fmt(r['A_MEAN'])}, emp={_fmt(r['TOT_EMP'])}, "
                f"jobs/1k={_fmt(r['JOBS_1000'], 2)}, LQ={_fmt(r['LOC_QUOTIENT'], 2)}{us_str}"
            )

    # 2. Relevant UIUC Records or PDF snippets (if loaded)
    if store.uiuc_tables:
        lines.append("\nUIUC ILLINI SUCCESS TABLE MATCHES:")
        rows_added = 0
        for tbl in store.uiuc_tables:
            df = tbl["df"]
            filename = tbl["file"].lower()
            if (
                (role_vector_requested and filename == "illini_2024_25_role_share_comparison.csv")
                or (similarity_requested and filename == "illini_2024_25_market_similarity.csv")
                or (
                    major_proxy_requested
                    and filename == "illini_2024_25_major_role_share_comparison.csv"
                )
                or (
                    similarity_requested
                    and major_proxy_requested
                    and filename == "illini_2024_25_major_role_similarity.csv"
                )
            ):
                continue
            processed_priority = (
                "illini_2024_25_market_similarity" in filename
                or "illini_2024_25_role_share_comparison" in filename
                or "illini_2024_25_major_role_similarity" in filename
                or "illini_2024_25_major_role_share_comparison" in filename
                or "illini_2024_25_location_summary" in filename
                or "illini_2024_25_college_employer_exposure" in filename
            )
            if keywords:
                mask = df.astype(str).apply(
                    lambda col: col.astype(str).str.lower().apply(
                        lambda v: any(kw in str(v).lower() for kw in keywords)
                    )
                ).any(axis=1)
                sub = df[mask].head(8)
            elif processed_priority:
                sub = df.head(25)
            else:
                sub = df.head(6)
            for _, row in sub.iterrows():
                compact = {k: v for k, v in row.to_dict().items() if v == v}
                lines.append(f"- [{tbl['file']}/{tbl['sheet']}] {json.dumps(compact, default=str)}")
                rows_added += 1
                if rows_added >= 15:
                    break
            if rows_added >= 15:
                break

    if store.uiuc_pdf_chunks:
        scored_chunks = []
        for ch in store.uiuc_pdf_chunks:
            txt_lower = ch["text"].lower()
            hits = sum(1 for kw in keywords if kw in txt_lower) if keywords else 1
            if hits > 0:
                scored_chunks.append((hits, ch))
        scored_chunks.sort(key=lambda item: item[0], reverse=True)
        if scored_chunks:
            lines.append("\nUIUC ILLINI SUCCESS PDF EXCERPTS:")
            for _, ch in scored_chunks[:3]:
                snippet = re.sub(r"\s+", " ", ch["text"])[:700]
                lines.append(f"- [{ch['file']} p.{ch['page']}] {snippet}")

    return "\n".join(lines)


def _fmt_share(value: Any, decimals: int = 1) -> str:
    try:
        share = float(value)
    except (TypeError, ValueError):
        return "N/A"
    return f"{share:.{decimals}%}" if share == share else "N/A"


def _fmt(val: Any, decimals: int = 0) -> str:
    if val is None or val != val:
        return "N/A"
    if decimals == 0:
        return f"{int(round(float(val))):,}"
    return f"{float(val):,.{decimals}f}"


def upstream_http_status(exc: Exception, default: int = 502) -> int:
    """Return the upstream HTTP status when exposed by an exception."""
    for attribute in ("code", "status_code"):
        value = getattr(exc, attribute, None)
        try:
            status = int(value)
        except (TypeError, ValueError):
            continue
        if 400 <= status <= 599:
            return status
    return default


def format_sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


def _error_message(body: bytes) -> str:
    if not body:
        return "The provider returned an empty error response."
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return body.decode("utf-8", errors="replace")
    error = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(error, dict):
        return str(error.get("message") or error)
    return str(error or payload)


class GroqChatService:
    """Coordinates context grounding, response caching, and Groq SSE streaming."""

    api_url = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(
        self,
        settings: Settings,
        store: DataStore,
        cache: ChatResponseCache,
        client_factory: Callable[[str], httpx.AsyncClient] | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.cache = cache
        self._client_factory = client_factory or (
            lambda _api_key: httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0))
        )

    def dataset_signature(self) -> str:
        uiuc_signature = [
            f"{tbl['file']}:{tbl['row_count']}:{','.join(tbl['columns'])}"
            for tbl in self.store.uiuc_tables
        ]
        return "|".join(
            [
                self.store.primary_area,
                ",".join(self.store.bls_files),
                ",".join(self.store.uiuc_files),
                ",".join(uiuc_signature),
                self.settings.groq_model,
                "chat-context-v2-full-uiuc-vectors",
            ]
        )

    def _build_messages(
        self,
        message: str,
        history: list[dict[str, str]],
        context_block: str,
    ) -> list[dict[str, str]]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for turn in history[-6:]:
            role = "assistant" if turn.get("role") in {"assistant", "model"} else "user"
            text = (turn.get("content") or "").strip()
            if text:
                messages.append({"role": role, "content": text})

        user_prompt = (
            f"DATASET CONTEXT:\n{context_block}\n\n"
            f"USER QUESTION:\n{message.strip()}"
        )
        messages.append({"role": "user", "content": user_prompt})
        return messages

    async def prepare_and_stream(
        self,
        message: str,
        history: list[dict[str, str]] | None = None,
        use_cache: bool = True,
    ) -> tuple[int, dict[str, Any] | AsyncIterator[str]]:
        """Validate key/cache and either return an error (status, dict) or (200, SSE async generator)."""
        clean_msg = message.strip()
        if not clean_msg:
            return 400, {"code": "EMPTY_MESSAGE", "message": "Please enter a question."}

        sig = self.dataset_signature()
        cache_key = self.cache.make_key(clean_msg, sig)

        if use_cache:
            cached = self.cache.get(cache_key)
            if cached:
                async def cached_stream() -> AsyncIterator[str]:
                    yield format_sse(
                        "meta",
                        {
                            "cached": True,
                            "model": cached.get("model", self.settings.groq_model),
                            "area": self.store.primary_area,
                        },
                    )
                    # Stream cached text in small word groups for consistent UX
                    reply = cached["reply"]
                    tokens = re.findall(r"\S+\s*", reply)
                    for i in range(0, len(tokens), 4):
                        yield format_sse("token", {"text": "".join(tokens[i : i + 4])})
                    yield format_sse("done", {"cached": True})

                return 200, cached_stream()

        api_key = self.settings.groq_api_key
        if not api_key:
            return 503, {
                "code": "MISSING_GROQ_API_KEY",
                "message": "GROQ_API_KEY is missing in .env. Add a valid key and retry.",
            }

        context_block = build_data_context(self.store, clean_msg)
        messages = self._build_messages(clean_msg, history or [], context_block)
        client = self._client_factory(api_key)

        try:
            request = client.build_request(
                "POST",
                self.api_url,
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": self.settings.groq_model,
                    "messages": messages,
                    "stream": True,
                    "max_completion_tokens": 1024,
                    "reasoning_effort": "low",
                    "reasoning_format": "hidden",
                    "temperature": 0.3,
                },
            )
            response = await client.send(request, stream=True)
        except httpx.HTTPError as exc:
            await client.aclose()
            return 502, {
                "code": "API_ERROR",
                "message": f"Could not connect to Groq API: {exc}",
            }

        if response.status_code != 200:
            try:
                body = await response.aread()
            finally:
                await response.aclose()
                await client.aclose()
            message = _error_message(body)
            if response.status_code == 429:
                return 429, {
                    "code": "RATE_LIMIT",
                    "message": f"Groq API rate limit reached: {message}",
                }
            return response.status_code, {
                "code": "API_ERROR",
                "message": f"Groq API error: {message}",
            }

        async def live_stream() -> AsyncIterator[str]:
            yield format_sse(
                "meta",
                {
                    "cached": False,
                    "model": self.settings.groq_model,
                    "area": self.store.primary_area,
                },
            )
            chunks: list[str] = []
            try:
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        yield format_sse(
                            "error",
                            {
                                "code": "API_ERROR",
                                "status": 502,
                                "message": "Groq returned invalid streaming data.",
                            },
                        )
                        return
                    error = chunk.get("error")
                    if error:
                        message = error.get("message", str(error)) if isinstance(error, dict) else str(error)
                        yield format_sse(
                            "error",
                            {
                                "code": "API_ERROR",
                                "status": 502,
                                "message": f"Groq streaming error: {message}",
                            },
                        )
                        return
                    choices = chunk.get("choices") or []
                    delta = choices[0].get("delta") or {} if choices else {}
                    text = delta.get("content")
                    if isinstance(text, str) and text:
                        chunks.append(text)
                        yield format_sse("token", {"text": text})
                full_reply = "".join(chunks)
                if not full_reply.strip():
                    yield format_sse(
                        "error",
                        {
                            "code": "EMPTY_RESPONSE",
                            "status": 502,
                            "message": "Groq returned an empty response.",
                        },
                    )
                    return
                if use_cache:
                    self.cache.set(cache_key, full_reply, self.settings.groq_model)
                yield format_sse("done", {"cached": False})
            except httpx.HTTPError as exc:
                yield format_sse(
                    "error",
                    {
                        "code": "API_ERROR",
                        "status": upstream_http_status(exc),
                        "message": f"Groq streaming interrupted: {exc}",
                    },
                )
            finally:
                await response.aclose()
                await client.aclose()

        return 200, live_stream()
