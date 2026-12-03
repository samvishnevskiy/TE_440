"""FastAPI backend for the UIUC & Chicago Career Outcomes Explorer."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .analytics import build_bls_summary, build_milestone2_analytics
from .cache import ChatResponseCache
from .chat_service import GroqChatService
from .config import Settings
from .data_loader import DataStore


class ChatMessageTurn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[ChatMessageTurn] = Field(default_factory=list)
    use_cache: bool = True


def create_app(
    settings: Settings | None = None,
    store: DataStore | None = None,
    chat_service: GroqChatService | None = None,
    load_on_startup: bool = True,
) -> FastAPI:
    cfg = settings or Settings()
    data_store = store or DataStore()
    response_cache = ChatResponseCache(
        cache_file=cfg.cache_file,
        ttl_seconds=cfg.cache_ttl_seconds,
        max_entries=cfg.cache_max_entries,
    )
    service = chat_service or GroqChatService(settings=cfg, store=data_store, cache=response_cache)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if load_on_startup and data_store.bls_df.empty and not data_store.bls_files:
            data_store.load_all(cfg)
        yield

    app = FastAPI(
        title="UIUC & Chicago Career Outcomes Explorer",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.state.settings = cfg
    app.state.store = data_store
    app.state.cache = response_cache
    app.state.chat_service = service

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "api_key_configured": bool(cfg.groq_api_key),
            "chat_provider": "Groq",
            "chat_model": cfg.groq_model,
            "bls": {
                "loaded": not data_store.bls_df.empty,
                "row_count": int(len(data_store.bls_df)),
                "files": data_store.bls_files,
                "primary_area": data_store.primary_area,
                "has_chicago_msa": data_store.has_chicago_msa,
                "has_national_file": data_store.has_national_file,
                "years": data_store.bls_years,
            },
            "uiuc": {
                "loaded": len(data_store.uiuc_files) > 0,
                "files": data_store.uiuc_files,
                "table_count": len(data_store.uiuc_tables),
                "pdf_page_count": len(data_store.uiuc_pdf_chunks),
            },
            "cache_entries": response_cache.size(),
        }

    @app.post("/api/datasets/reload")
    def reload_datasets() -> dict[str, Any]:
        data_store.load_all(cfg)
        return health()

    @app.get("/api/bls/summary")
    def bls_summary(area: str | None = None) -> dict[str, Any]:
        return build_bls_summary(data_store, area=area)

    @app.get("/api/bls/analytics")
    def bls_analytics(
        area: str | None = None,
        bin_size: int = Query(default=15000, ge=5000, le=50000),
    ) -> dict[str, Any]:
        return build_milestone2_analytics(data_store, area=area, bin_size=bin_size)

    @app.get("/api/bls/data")
    def bls_data(
        area: str | None = None,
        o_group: str = "detailed",
        major_code: str | None = None,
        search: str | None = None,
        sort_by: str = "A_MEDIAN",
        sort_dir: str = "desc",
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=25, ge=5, le=200),
    ) -> dict[str, Any]:
        if data_store.bls_df.empty:
            return {"total": 0, "page": page, "page_size": page_size, "rows": []}

        target_area = area or data_store.primary_area
        latest_year = max(data_store.bls_years) if data_store.bls_years else "2025"
        df = data_store.bls_df[
            (data_store.bls_df["AREA_TITLE"] == target_area) & (data_store.bls_df["year"] == latest_year)
        ].copy()

        if o_group and o_group != "all":
            df = df[df["O_GROUP"] == o_group.lower()]
        if major_code and major_code != "all":
            df = df[df["MAJOR_CODE"] == major_code]
        if search and search.strip():
            q = search.strip().lower()
            df = df[
                df["OCC_TITLE"].astype(str).str.lower().str.contains(q, regex=False)
                | df["OCC_CODE"].astype(str).str.lower().str.contains(q, regex=False)
            ]

        if not data_store.us_benchmarks_df.empty:
            df = df.merge(data_store.us_benchmarks_df, on="OCC_CODE", how="left")
        else:
            df["US_A_MEDIAN"] = np.nan

        allowed_sorts = {
            "OCC_CODE",
            "OCC_TITLE",
            "TOT_EMP",
            "JOBS_1000",
            "LOC_QUOTIENT",
            "A_MEAN",
            "A_MEDIAN",
            "A_PCT10",
            "A_PCT90",
            "US_A_MEDIAN",
        }
        col = sort_by if sort_by in allowed_sorts else "A_MEDIAN"
        ascending = sort_dir.lower() == "asc"
        df = df.sort_values(col, ascending=ascending, na_position="last")

        total = int(len(df))
        start = (page - 1) * page_size
        page_df = df.iloc[start : start + page_size].copy()

        # Replace NaN with None for valid JSON
        page_df = page_df.replace({np.nan: None})
        keep = [
            "AREA_TITLE",
            "OCC_CODE",
            "OCC_TITLE",
            "MAJOR_CODE",
            "O_GROUP",
            "TOT_EMP",
            "JOBS_1000",
            "LOC_QUOTIENT",
            "A_MEAN",
            "A_MEDIAN",
            "A_PCT10",
            "A_PCT25",
            "A_PCT75",
            "A_PCT90",
            "US_A_MEDIAN",
            "wage_topcoded",
        ]
        records = page_df[[c for c in keep if c in page_df.columns]].to_dict(orient="records")
        return {
            "area": target_area,
            "year": latest_year,
            "total": total,
            "page": page,
            "page_size": page_size,
            "rows": records,
        }

    @app.get("/api/uiuc/data")
    def uiuc_data(search: str | None = None) -> dict[str, Any]:
        q = (search or "").strip().lower()
        tables_out = []
        for tbl in data_store.uiuc_tables:
            df = tbl["df"]
            if q:
                mask = df.astype(str).apply(
                    lambda col: col.str.lower().str.contains(q, regex=False)
                ).any(axis=1)
                sub = df[mask]
            else:
                sub = df
            clean_sub = sub.head(200).replace({np.nan: None})
            tables_out.append(
                {
                    "file": tbl["file"],
                    "sheet": tbl["sheet"],
                    "columns": tbl["columns"],
                    "total_rows": int(len(sub)),
                    "rows": clean_sub.to_dict(orient="records"),
                }
            )

        pdfs_out = []
        for ch in data_store.uiuc_pdf_chunks:
            if not q or q in ch["text"].lower():
                pdfs_out.append(ch)

        return {
            "loaded": len(data_store.uiuc_files) > 0,
            "files": data_store.uiuc_files,
            "drop_in_path": "data/uiuc/",
            "tables": tables_out,
            "pdf_chunks": pdfs_out[:50],
        }

    @app.get("/api/uiuc/processed")
    def uiuc_processed() -> dict[str, Any]:
        """Return named post-processed UIUC datasets and values for charts."""
        def find_table(filename: str) -> pd.DataFrame:
            for tbl in data_store.uiuc_tables:
                if tbl["file"] == filename:
                    return tbl["df"]
            return pd.DataFrame()

        market = find_table("illini_2024_25_market_similarity.csv")
        major_roles = find_table("illini_2024_25_role_share_comparison.csv")
        major_similarity = find_table("illini_2024_25_major_role_similarity.csv")
        detailed_major_roles = find_table("illini_2024_25_major_role_share_comparison.csv")
        location = find_table("illini_2024_25_location_summary.csv")
        campus = find_table("illini_2024_25_campus_employers.csv")
        if not market.empty:
            market = market.rename(columns={
                "unnamed_0": "Unnamed: 0",
                "u_s_median": "U.S. median",
                "uiuc_proxy": "UIUC estimate",
            })
            market["Unnamed: 0"] = market["Unnamed: 0"].replace({"UIUC proxy": "UIUC estimate"})
        market_out = market.replace({np.nan: None}).to_dict(orient="records") if not market.empty else []
        location_out = location.replace({np.nan: None}).to_dict(orient="records") if not location.empty else []
        campus_out = campus.replace({np.nan: None}).to_dict(orient="records") if not campus.empty else []

        major_role_out = []
        if not major_roles.empty:
            major_roles = major_roles.rename(columns={
                "soc_major_role": "SOC major role",
                "soc_code": "SOC code",
                "u_s_median": "U.S. median",
                "uiuc_proxy": "UIUC estimate",
                "combined_share": "Combined share",
            })
            major_role_out = (
                major_roles.replace({np.nan: None})
                .sort_values("Combined share", ascending=False)
                .head(22)
                .to_dict(orient="records")
            )

        detailed_major_similarity_out = []
        if not major_similarity.empty:
            major_similarity = major_similarity.rename(columns={
                "unnamed_0": "Unnamed: 0",
                "u_s_median": "U.S. median",
                "uiuc_major_proxy": "UIUC major estimate",
            })
            major_similarity["Unnamed: 0"] = major_similarity["Unnamed: 0"].replace(
                {"UIUC major proxy": "UIUC major estimate"}
            )
            detailed_major_similarity_out = (
                major_similarity.replace({np.nan: None}).to_dict(orient="records")
            )

        detailed_major_role_out = []
        if not detailed_major_roles.empty:
            detailed_major_roles = detailed_major_roles.rename(columns={
                "soc_code": "SOC code",
                "detailed_occupation": "Detailed occupation",
                "u_s_median": "U.S. median",
                "uiuc_major_proxy": "UIUC major estimate",
            })
            detailed_major_role_out = (
                detailed_major_roles.replace({np.nan: None})
                .sort_values("UIUC major estimate", ascending=False)
                .head(20)
                .to_dict(orient="records")
            )

        return {
            "loaded": bool(
                not market.empty
                or not major_roles.empty
                or not major_similarity.empty
                or not detailed_major_roles.empty
                or not location.empty
                or not campus.empty
            ),
            "market_similarity": market_out,
            "major_role_shares": major_role_out,
            "major_role_similarity": detailed_major_similarity_out,
            "detailed_major_role_shares": detailed_major_role_out,
            "location_summary": location_out,
            "campus_employers": campus_out,
            "dataset_files": [
                tbl["file"] for tbl in data_store.uiuc_tables
                if tbl["file"].startswith("illini_2024_25_")
            ],
        }

    @app.post("/api/cache/clear")
    def clear_cache() -> dict[str, Any]:
        cleared = response_cache.clear()
        return {"cleared": cleared}

    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatRequest):
        history_dicts = [t.model_dump() for t in req.history]
        status, result = await service.prepare_and_stream(
            message=req.message,
            history=history_dicts,
            use_cache=req.use_cache,
        )
        if status != 200:
            return JSONResponse(status_code=status, content=result)
        return StreamingResponse(
            result,  # type: ignore[arg-type]
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    if cfg.frontend_dir.exists():
        app.mount("/", StaticFiles(directory=str(cfg.frontend_dir), html=True), name="frontend")

    return app


app = create_app()
