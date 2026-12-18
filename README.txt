# SOC Platform V2 — Frontend Update

This package contains presentation-layer updates only.

## Files
- `frontend/index.html`
- `frontend/app.js`
- `frontend/style.css`

## Installation
1. Stop the running local server with `Ctrl + C`.
2. Extract this ZIP into the root of your existing `CyberShield-AI-V2` project folder.
3. When Windows asks, choose **Replace the files in the destination** for the three files in `frontend`.
4. Start the project again using your existing command:
   `.\.venv\Scripts\python.exe run.py`
5. Open or refresh `http://127.0.0.1:8000/dashboard/`. Use `Ctrl + F5` for a hard refresh.

## What changed
- Added a live threat-surface topology based on current telemetry sources and incident targets.
- Added a detection-posture panel calculated from the existing `/stats`, `/events`, and `/incidents` responses.
- Added a recent live-detection feed using the existing event API data.
- Added responsive styling for desktop, tablet, and mobile layouts.
- Updated visible pipeline/export wording to the SOC Platform brand.

## Compatibility
No backend files, API routes, database schema, authentication rules, detector code, thresholds, or AI model files were changed. Existing API calls and DOM IDs used by the current application were retained.
