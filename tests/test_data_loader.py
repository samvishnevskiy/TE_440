"""Tests for BLS cleaning and UIUC drop-in data ingestion."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from backend.config import Settings
from backend.data_loader import DataStore, clean_bls_dataframe


def test_clean_bls_dataframe_sentinels_and_hourly_backfill():
    raw = pd.DataFrame(
        [
            {
                "AREA": 17,
                "AREA_TITLE": "Illinois",
                "AREA_TYPE": 2,
                "PRIM_STATE": "IL",
                "OCC_CODE": "15-1252",
                "OCC_TITLE": "Software Developers",
                "O_GROUP": "Detailed",
                "TOT_EMP": 65000,
                "EMP_PRSE": 2.1,
                "JOBS_1000": 10.6,
                "LOC_QUOTIENT": 1.1,
                "H_MEAN": 60.0,
                "A_MEAN": "*",
                "H_MEDIAN": 55.0,
                "A_MEDIAN": "*",
                "A_PCT10": 80000,
                "A_PCT25": 95000,
                "A_PCT75": 145000,
                "A_PCT90": 175000,
            },
            {
                "AREA": 17,
                "AREA_TITLE": "Illinois",
                "AREA_TYPE": 2,
                "PRIM_STATE": "IL",
                "OCC_CODE": "29-1229",
                "OCC_TITLE": "Physicians, All Other",
                "O_GROUP": "detailed",
                "TOT_EMP": "**",
                "EMP_PRSE": "**",
                "JOBS_1000": "**",
                "LOC_QUOTIENT": "**",
                "H_MEAN": 120.0,
                "A_MEAN": 249600,
                "H_MEDIAN": "#",
                "A_MEDIAN": "#",
                "A_PCT10": 100000,
                "A_PCT25": 160000,
                "A_PCT75": "#",
                "A_PCT90": "#",
            },
        ]
    )

    cleaned = clean_bls_dataframe(raw, source_name="state_M2025_dl.xlsx")
    assert len(cleaned) == 2

    row0 = cleaned.iloc[0]
    assert row0["A_MEAN"] == 60.0 * 2080
    assert row0["A_MEDIAN"] == 55.0 * 2080
    assert row0["MAJOR_CODE"] == "15-0000"
    assert row0["O_GROUP"] == "detailed"
    assert not bool(row0["wage_topcoded"])

    row1 = cleaned.iloc[1]
    assert pd.isna(row1["TOT_EMP"])
    assert pd.isna(row1["A_MEDIAN"])
    assert bool(row1["wage_topcoded"])


def test_uiuc_csv_dropin_loading():
    fixtures_dir = Path(__file__).resolve().parent / "fixtures"
    uiuc_dir = fixtures_dir / "uiuc"
    settings = Settings(
        base_dir=fixtures_dir,
        bls_default_file=fixtures_dir / "missing.xlsx",
        bls_extra_dir=fixtures_dir / "missing_bls",
        uiuc_dir=uiuc_dir,
        cache_file=fixtures_dir / "test_dl_cache.json",
    )
    store = DataStore()
    store.load_all(settings)

    assert store.uiuc_files == ["illini_2025.csv"]
    assert len(store.uiuc_tables) == 1
    df = store.uiuc_tables[0]["df"]
    assert df.loc[0, "median_salary"] == 115000
    assert df.loc[0, "chicago_pct"] == 42


def test_image_pdf_uses_illini_success_html_fallback(monkeypatch):
    import backend.data_loader as data_loader

    with TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        uiuc_dir = tmp_path / "uiuc"
        uiuc_dir.mkdir()
        (uiuc_dir / "illini_success_report_24-25.pdf").write_bytes(b"placeholder")
        settings = Settings(
            base_dir=tmp_path,
            bls_default_file=tmp_path / "missing.xlsx",
            bls_extra_dir=tmp_path / "missing_bls",
            uiuc_dir=uiuc_dir,
            cache_file=tmp_path / "cache.json",
        )
        report_html = b"""
        <div class="pdf-wrapper">
          <p class="page-number-top">Page 4</p>
          <h1>Graduate Outcomes</h1>
          <table><tr><th>Median Salary</th><td>$79,000</td></tr></table>
        </div>
        <div class="pdf-wrapper">
          <p class="page-number-top">Page 5</p>
          <h1>Outcomes by College</h1>
        </div>
    """

        class EmptyPage:
            def extract_text(self):
                return ""

        class EmptyPdf:
            pages = [EmptyPage()]

        class Response:
            headers = type("Headers", (), {"get_content_charset": lambda _self: "utf-8"})()

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return None

            def read(self):
                return report_html

        monkeypatch.setattr(data_loader, "PdfReader", lambda _path: EmptyPdf())
        monkeypatch.setattr(data_loader, "urlopen", lambda *_args, **_kwargs: Response())

        store = DataStore()
        store._load_uiuc(settings)

        assert store.uiuc_files == ["illini_success_report_24-25.pdf"]
        assert [chunk["page"] for chunk in store.uiuc_pdf_chunks] == [4, 5]
        assert "$79,000" in store.uiuc_pdf_chunks[0]["text"]
        assert "Outcomes by College" in store.uiuc_pdf_chunks[1]["text"]


def test_native_pdf_text_skips_illini_success_html_fallback(monkeypatch):
    import backend.data_loader as data_loader

    with TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        uiuc_dir = tmp_path / "uiuc"
        uiuc_dir.mkdir()
        (uiuc_dir / "illini_success_report_24-25.pdf").write_bytes(b"placeholder")
        settings = Settings(
            base_dir=tmp_path,
            bls_default_file=tmp_path / "missing.xlsx",
            bls_extra_dir=tmp_path / "missing_bls",
            uiuc_dir=uiuc_dir,
            cache_file=tmp_path / "cache.json",
        )

        class TextPage:
            def extract_text(self):
                return "Native report text"

        class TextPdf:
            pages = [TextPage()]

        def unexpected_request(*_args, **_kwargs):
            raise AssertionError("fallback should not run")

        monkeypatch.setattr(data_loader, "PdfReader", lambda _path: TextPdf())
        monkeypatch.setattr(data_loader, "urlopen", unexpected_request)

        store = DataStore()
        store._load_uiuc(settings)

        assert store.uiuc_pdf_chunks == [
            {"file": "illini_success_report_24-25.pdf", "page": 1, "text": "Native report text"}
        ]
