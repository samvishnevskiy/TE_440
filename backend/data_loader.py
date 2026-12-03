"""Data ingestion and cleaning for BLS OEWS and UIUC Illini Success."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from pypdf import PdfReader

from .config import Settings

LOGGER = logging.getLogger(__name__)
ILLINI_SUCCESS_REPORT_URL = "https://illinisuccess.illinois.edu/24-25-annual-report"
ILLINI_SUCCESS_REPORT_PDF = "illini_success_report_24-25.pdf"

BLS_SENTINELS = {"*", "**", "#"}
HOURLY_TO_ANNUAL = {
    "H_MEAN": "A_MEAN",
    "H_PCT10": "A_PCT10",
    "H_PCT25": "A_PCT25",
    "H_MEDIAN": "A_MEDIAN",
    "H_PCT75": "A_PCT75",
    "H_PCT90": "A_PCT90",
}
NUMERIC_BLS_COLS = [
    "TOT_EMP",
    "EMP_PRSE",
    "JOBS_1000",
    "LOC_QUOTIENT",
    "H_MEAN",
    "A_MEAN",
    "H_PCT10",
    "H_PCT25",
    "H_MEDIAN",
    "H_PCT75",
    "H_PCT90",
    "A_PCT10",
    "A_PCT25",
    "A_MEDIAN",
    "A_PCT75",
    "A_PCT90",
]
CORE_KEEP_COLS = [
    "AREA",
    "AREA_TITLE",
    "AREA_TYPE",
    "PRIM_STATE",
    "OCC_CODE",
    "OCC_TITLE",
    "O_GROUP",
    "TOT_EMP",
    "EMP_PRSE",
    "JOBS_1000",
    "LOC_QUOTIENT",
    "H_MEAN",
    "A_MEAN",
    "H_MEDIAN",
    "A_MEDIAN",
    "A_PCT10",
    "A_PCT25",
    "A_PCT75",
    "A_PCT90",
]


def _extract_year_from_filename(name: str, default: str = "2025") -> str:
    match = re.search(r"(20\d{2})", name)
    return match.group(1) if match else default


def clean_bls_dataframe(df: pd.DataFrame, source_name: str = "state_M2025_dl.xlsx") -> pd.DataFrame:
    """Clean a BLS OEWS dataframe following Milestone 2 rules."""
    if df.empty:
        return df.copy()

    cols = [c for c in CORE_KEEP_COLS if c in df.columns]
    cleaned = df[cols].copy()

    # Track top-coded wage estimates ('#' >= $239,200/yr) before coercing to NaN
    wage_check_cols = [c for c in ["A_MEAN", "A_MEDIAN", "A_PCT75", "A_PCT90"] if c in cleaned.columns]
    if wage_check_cols:
        topcoded = pd.Series(False, index=cleaned.index)
        for col in wage_check_cols:
            topcoded = topcoded | (cleaned[col].astype(str).str.strip() == "#")
        cleaned["wage_topcoded"] = topcoded
    else:
        cleaned["wage_topcoded"] = False

    # Coerce numeric columns cleanly, turning '*', '**', '#' into NaN
    for col in NUMERIC_BLS_COLS:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(
                cleaned[col].replace(list(BLS_SENTINELS), np.nan),
                errors="coerce",
            )

    # Backfill annual wages from hourly * 2080 where annual is NaN and hourly exists
    for hourly_col, annual_col in HOURLY_TO_ANNUAL.items():
        if hourly_col in cleaned.columns and annual_col in cleaned.columns:
            missing_annual = cleaned[annual_col].isna() & cleaned[hourly_col].notna()
            cleaned.loc[missing_annual, annual_col] = (cleaned.loc[missing_annual, hourly_col] * 2080).round(0)

    # Drop rows where both employment and all annual wage columns are unavailable
    essential_cols = [c for c in ["TOT_EMP", "A_MEAN", "A_MEDIAN"] if c in cleaned.columns]
    if essential_cols:
        cleaned = cleaned.dropna(subset=essential_cols, how="all")

    if "OCC_CODE" in cleaned.columns:
        cleaned["OCC_CODE"] = cleaned["OCC_CODE"].astype(str).str.strip()
        cleaned["MAJOR_CODE"] = cleaned["OCC_CODE"].str.slice(0, 2) + "-0000"
    else:
        cleaned["MAJOR_CODE"] = ""

    if "AREA_TITLE" in cleaned.columns:
        cleaned["AREA_TITLE"] = cleaned["AREA_TITLE"].astype(str).str.strip()
    if "O_GROUP" in cleaned.columns:
        cleaned["O_GROUP"] = cleaned["O_GROUP"].astype(str).str.strip().str.lower()

    cleaned["dataset_source"] = source_name
    cleaned["year"] = _extract_year_from_filename(source_name)
    return cleaned.reset_index(drop=True)


def _read_tabular_file(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_excel(path)


def _normalize_uiuc_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize common column name variations in exported Illini Success files."""
    rename_map: dict[str, str] = {}
    for col in df.columns:
        norm = re.sub(r"[^a-z0-9]+", "_", str(col).strip().lower()).strip("_")
        if norm in {"year", "academic_year", "report_year", "grad_year"}:
            rename_map[col] = "year"
        elif norm in {"college", "college_name", "school"}:
            rename_map[col] = "college"
        elif norm in {"major", "major_name", "program", "academic_program"}:
            rename_map[col] = "major"
        elif norm in {"degree", "degree_level", "level"}:
            rename_map[col] = "degree_level"
        elif norm in {"median_salary", "salary_median", "median_annual_salary"}:
            rename_map[col] = "median_salary"
        elif norm in {"mean_salary", "average_salary", "avg_salary", "salary_mean"}:
            rename_map[col] = "mean_salary"
        elif norm in {"chicago", "chicago_pct", "chicago_percent", "pct_chicago", "illinois_chicago_pct"}:
            rename_map[col] = "chicago_pct"
        elif norm in {"employed", "employed_pct", "employment_rate", "full_time_employed_pct"}:
            rename_map[col] = "employed_pct"
        elif norm in {"top_employers", "employers", "employer"}:
            rename_map[col] = "top_employers"
        elif norm in {"location", "destination", "top_locations", "city"}:
            rename_map[col] = "location"
        else:
            rename_map[col] = norm or str(col)
    out = df.rename(columns=rename_map).copy()
    for num_col in ("median_salary", "mean_salary", "chicago_pct", "employed_pct"):
        if num_col in out.columns:
            cleaned_vals = (
                out[num_col]
                .astype(str)
                .str.replace(r"[$,%\s,]", "", regex=True)
                .replace({"nan": np.nan, "None": np.nan, "": np.nan, "-": np.nan})
            )
            out[num_col] = pd.to_numeric(cleaned_vals, errors="coerce")
    return out


class _IlliniReportHTMLParser(HTMLParser):
    """Extract visible text from each report page in the source site's HTML."""

    _BLOCK_TAGS = {
        "br",
        "div",
        "h1",
        "h2",
        "h3",
        "h4",
        "li",
        "p",
        "table",
        "td",
        "th",
        "tr",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.pages: list[dict[str, Any]] = []
        self._page_depth = 0
        self._page_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if self._page_depth == 0:
            if tag == "div" and "pdf-wrapper" in (attributes.get("class") or "").split():
                self._page_depth = 1
                self._page_parts = []
            return

        if tag == "div":
            self._page_depth += 1
        if tag in self._BLOCK_TAGS:
            self._page_parts.append(" ")
        if tag == "img" and attributes.get("alt"):
            self._page_parts.append(attributes["alt"] or "")

    def handle_endtag(self, tag: str) -> None:
        if self._page_depth == 0:
            return

        if tag in self._BLOCK_TAGS:
            self._page_parts.append(" ")
        if tag == "div":
            self._page_depth -= 1
            if self._page_depth == 0:
                self._finish_page()

    def handle_data(self, data: str) -> None:
        if self._page_depth:
            self._page_parts.append(data)

    def _finish_page(self) -> None:
        text = " ".join("".join(self._page_parts).split())
        match = re.search(r"\bPage\s+(\d+)\b", text)
        if text:
            self.pages.append(
                {
                    "page": int(match.group(1)) if match else len(self.pages) + 1,
                    "text": text,
                }
            )
        self._page_parts = []


def _scrape_illini_success_report() -> list[dict[str, Any]]:
    request = Request(
        ILLINI_SUCCESS_REPORT_URL,
        headers={"User-Agent": "UIUC Career Outcomes Explorer/1.0"},
    )
    try:
        with urlopen(request, timeout=15) as response:
            charset = response.headers.get_content_charset() or "utf-8"
            html = response.read().decode(charset, errors="replace")
    except OSError as exc:
        LOGGER.warning("Could not load Illini Success report from %s: %s", ILLINI_SUCCESS_REPORT_URL, exc)
        return []

    parser = _IlliniReportHTMLParser()
    parser.feed(html)
    if not parser.pages:
        LOGGER.warning("No report pages were found at %s", ILLINI_SUCCESS_REPORT_URL)
    return parser.pages


@dataclass
class DataStore:
    """In-memory store holding cleaned BLS and UIUC datasets."""

    bls_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    bls_files: list[str] = field(default_factory=list)
    primary_area: str = "Illinois"
    has_chicago_msa: bool = False
    has_national_file: bool = False
    bls_years: list[str] = field(default_factory=list)
    us_benchmarks_df: pd.DataFrame = field(default_factory=pd.DataFrame)

    uiuc_tables: list[dict[str, Any]] = field(default_factory=list)
    uiuc_pdf_chunks: list[dict[str, Any]] = field(default_factory=list)
    uiuc_files: list[str] = field(default_factory=list)
    def load_all(self, settings: Settings) -> None:
        self._load_bls(settings)
        self._load_uiuc(settings)

    def _load_bls(self, settings: Settings) -> None:
        frames: list[pd.DataFrame] = []
        loaded_files: list[str] = []

        candidate_files: list[Path] = []
        if settings.bls_default_file.exists():
            candidate_files.append(settings.bls_default_file)

        if settings.bls_extra_dir.exists():
            for ext in ("*.xlsx", "*.xls", "*.csv"):
                for path in sorted(settings.bls_extra_dir.glob(ext)):
                    if path not in candidate_files:
                        candidate_files.append(path)

        for path in candidate_files:
            raw = _read_tabular_file(path)
            cleaned = clean_bls_dataframe(raw, source_name=path.name)
            if not cleaned.empty:
                frames.append(cleaned)
                loaded_files.append(path.name)

        self.bls_files = loaded_files
        if not frames:
            self.bls_df = pd.DataFrame()
            self.us_benchmarks_df = pd.DataFrame()
            self.primary_area = "Illinois"
            self.has_chicago_msa = False
            self.has_national_file = False
            self.bls_years = []
            return

        combined = pd.concat(frames, ignore_index=True)
        self.bls_df = combined
        self.bls_years = sorted(combined["year"].dropna().unique().tolist())

        # Prefer Chicago MSA if user dropped in oesm25ma data, otherwise Illinois statewide
        areas = combined["AREA_TITLE"].dropna().unique().tolist()
        chicago_matches = [a for a in areas if "chicago" in a.lower()]
        self.has_chicago_msa = len(chicago_matches) > 0
        self.has_national_file = any("national" in f.lower() or "nat" in f.lower() for f in loaded_files)

        if chicago_matches:
            self.primary_area = chicago_matches[0]
        elif "Illinois" in areas:
            self.primary_area = "Illinois"
        else:
            self.primary_area = areas[0] if areas else "Illinois"

        self.us_benchmarks_df = self._compute_benchmarks(combined)

    def _compute_benchmarks(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute cross-state/national median wage & employment benchmarks per OCC_CODE."""
        latest_year = max(self.bls_years) if self.bls_years else "2025"
        latest = df[df["year"] == latest_year]
        if latest.empty:
            return pd.DataFrame()

        # If an explicit national row exists, use it; otherwise aggregate across states
        nat_rows = latest[latest["AREA_TITLE"].str.contains("U.S.|United States|National", case=False, na=False)]
        if not nat_rows.empty:
            bench = nat_rows[["OCC_CODE", "A_MEDIAN", "A_MEAN", "TOT_EMP"]].drop_duplicates("OCC_CODE")
            return bench.rename(
                columns={
                    "A_MEDIAN": "US_A_MEDIAN",
                    "A_MEAN": "US_A_MEAN",
                    "TOT_EMP": "US_TOT_EMP",
                }
            )

        grouped = (
            latest.groupby("OCC_CODE", as_index=False)
            .agg(
                US_A_MEDIAN=("A_MEDIAN", "median"),
                US_A_MEAN=("A_MEAN", "mean"),
                US_TOT_EMP=("TOT_EMP", "sum"),
                STATE_COUNT=("AREA_TITLE", "nunique"),
            )
        )
        return grouped

    def _load_uiuc(self, settings: Settings) -> None:
        self.uiuc_tables = []
        self.uiuc_pdf_chunks = []
        self.uiuc_files = []

        if not settings.uiuc_dir.exists():
            return

        for path in sorted(settings.uiuc_dir.iterdir()):
            path_stem = path.stem.lower()
            if (
                not path.is_file()
                or path.name.lower() == "readme.md"
                or "crosswalk" in path_stem
            ):
                continue
            suffix = path.suffix.lower()
            if suffix == ".csv":
                df = _normalize_uiuc_columns(pd.read_csv(path))
                self.uiuc_tables.append(
                    {
                        "file": path.name,
                        "sheet": "csv",
                        "columns": list(df.columns),
                        "row_count": len(df),
                        "df": df,
                    }
                )
                self.uiuc_files.append(path.name)
            elif suffix in {".xlsx", ".xls"}:
                xl = pd.ExcelFile(path)
                for sheet in xl.sheet_names:
                    df = _normalize_uiuc_columns(xl.parse(sheet))
                    if not df.empty:
                        self.uiuc_tables.append(
                            {
                                "file": path.name,
                                "sheet": sheet,
                                "columns": list(df.columns),
                                "row_count": len(df),
                                "df": df,
                            }
                        )
                self.uiuc_files.append(path.name)
            elif suffix == ".pdf":
                reader = PdfReader(str(path))
                extracted_chunks = []
                for idx, page in enumerate(reader.pages, start=1):
                    text = (page.extract_text() or "").strip()
                    if text:
                        extracted_chunks.append(
                            {
                                "file": path.name,
                                "page": idx,
                                "text": text,
                            }
                        )
                if not extracted_chunks:
                    # Image-based PDF — look for a companion .txt OCR file
                    txt_companion = path.with_suffix(".txt")
                    if txt_companion.exists():
                        raw_text = txt_companion.read_text(encoding="utf-8", errors="replace")
                        # Split into ~1500-char chunks for retrieval
                        chunk_size = 1500
                        for idx, start in enumerate(range(0, len(raw_text), chunk_size), start=1):
                            chunk = raw_text[start : start + chunk_size].strip()
                            if chunk:
                                extracted_chunks.append(
                                    {
                                        "file": path.name,
                                        "page": idx,
                                        "text": chunk,
                                    }
                                )
                if not extracted_chunks and path.name == ILLINI_SUCCESS_REPORT_PDF:
                    extracted_chunks.extend(
                        {
                            "file": path.name,
                            "page": page["page"],
                            "text": page["text"],
                        }
                        for page in _scrape_illini_success_report()
                    )
                self.uiuc_pdf_chunks.extend(extracted_chunks)
                self.uiuc_files.append(path.name)
            elif suffix == ".txt":
                # Plain-text OCR companion or standalone UIUC text file
                txt_path = path
                # Skip if already loaded as a PDF companion
                pdf_companion = path.with_suffix(".pdf")
                if pdf_companion.exists():
                    continue  # handled above when processing the PDF
                raw_text = txt_path.read_text(encoding="utf-8", errors="replace")
                chunk_size = 1500
                for idx, start in enumerate(range(0, len(raw_text), chunk_size), start=1):
                    chunk = raw_text[start : start + chunk_size].strip()
                    if chunk:
                        self.uiuc_pdf_chunks.append(
                            {
                                "file": path.name,
                                "page": idx,
                                "text": chunk,
                            }
                        )
                self.uiuc_files.append(path.name)

    def get_primary_area_df(self, o_group: str | None = "detailed", year: str | None = None) -> pd.DataFrame:
        if self.bls_df.empty:
            return pd.DataFrame()
        df = self.bls_df[self.bls_df["AREA_TITLE"] == self.primary_area]
        if year:
            df = df[df["year"] == year]
        elif self.bls_years:
            df = df[df["year"] == max(self.bls_years)]
        if o_group and o_group != "all":
            df = df[df["O_GROUP"] == o_group]
        return df.copy()
