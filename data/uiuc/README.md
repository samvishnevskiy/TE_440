# UIUC Illini Success Drop-In Folder

Place exported UIUC Illini Success Annual Report files (`.csv`, `.xlsx`, `.xls`, or `.pdf`) in this directory.
The backend automatically detects files here on startup or when clicking **Reload Datasets** in the web UI.
If `illini_success_report_24-25.pdf` has no extractable text and no matching `.txt` companion, the backend fetches the report's published HTML pages as a fallback.

Recommended columns (flexible matching is used for CSV/Excel files):
- `Year` (e.g., `2024-25`)
- `College` (e.g., `Grainger College of Engineering`, `Gies College of Business`)
- `Major` (e.g., `Computer Science`, `Finance`)
- `Degree` / `Degree Level` (e.g., `Bachelor's`, `Master's`)
- `Median Salary` / `Mean Salary`
- `Employed %` / `Continuing Education %` / `Knowledge Rate`
- `Chicago %` / `Top Destinations` / `Top Employers`
