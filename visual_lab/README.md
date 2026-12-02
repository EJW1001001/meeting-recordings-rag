# Visual lab

A local web page that shows the pipeline step by step on a file you provide (audio/video -> Whisper transcript -> chunks -> summary ->
vectors (MiniLM by default) -> SQLite -> question -> nearest passages -> short answer with a grounding check). It is a demo / test UI, separate from the
real pilot: its own database, 127.0.0.1 only, nothing leaves the machine.

## Run
From the project root (`meeting-recordings-rag/`):
```powershell
$env:PYTHONPATH = "src"
python -m visual_lab          # http://127.0.0.1:8030
```
Data lives in `DEMO_LAB_DIR` (default `.private_data/demo_lab` in the project root; keep it outside synced folders). Optional: Ollama on 127.0.0.1:11434 for the short answer.

## Library, Compare and hybrid question
- **Library**: every file you add stays stored (folder + SQL chunk rows + vectors) until you press its Remove button; Clear all wipes everything.
  The list is read from the server, so it is still there after a page reload. "Add another file" never clears the others; their dots stay
  on the memory map (dimmed) while you process a new one. Click a file to open it again.
- **3-D memory map** (Memory map tab and the Compare map): PCA of the stored vectors keeps 3 components (`/api/map` points carry `x`,`y`,`z`; `x`,`y` are the same first two axes as the old flat picture; `variance` = share of the variation each axis keeps; `/api/ask` returns `query_xy` and `query_xyz`; `/api/compare` points also carry `z`). With fewer than 3 stored vectors the missing axes are zero. The page draws it with plain canvas maths (no library): drag to rotate (mouse or touch), wheel or pinch to zoom, auto-rotate (toggle, OFF by default), nearer dots bigger and brighter, a thin box with 3 axes, click a dot to select it. The "View: 3D / 2D" button switches back to the flat picture. A note under the map says how much of the variation the axes keep; distances are approximate because the vectors' dimensions (384 for MiniLM) are squeezed into 3.
- **Compare** (second tab): tick two or more remembered files. You get one map coloured by file, a card per file (with its saved summary, if any),
  the closest ideas across files side by side with their similarity, the words they share, and an overlap score per pair of files (share of ideas
  that have a close match in the other file). If nothing passes the threshold the page says "No clear overlap" and draws no links.
  `LINK_THRESHOLD` (cosine 0.55) is provisional, not calibrated.
- **Hybrid question**: the Ask box can search by meaning, by keywords (BM25) or both fused with RRF, over all files or only the open one.
  A three-column view shows the dense list, the keyword list and the fused list, with lines joining the same passage. The BM25 here is a small
  in-memory one over the lab's own chunks (`meeting_rag.rag.hybrid` needs the pilot's database schema); the RRF constant (60) is the pilot's.

New endpoints: `GET /api/library`, `GET /api/file/{id}`, `GET /api/media/{id}`, `POST /api/compare {file_ids}`, `POST /api/remove {file_id}`;
`POST /api/ask` accepts `mode` (`dense` default, `keyword`, `hybrid`) and `file_ids`, and returns per hit the dense/BM25/RRF ranks and scores
plus the three lists in `columns`. Every POST still needs `X-Lab: 1` and (when sent) a matching Origin.

## Embedding model picker and Flow tab
- **Embedding model** (header, next to Summary model): `GET /api/options` lists `embedders` (`key`, `model_id`, `dims`, `language`, `cached`, `active`);
  `POST /api/embedder {key}` switches (X-Lab + Origin, `_busy()`). The choice is stored in `DEMO_DIR/lab_state.json` (default `minilm`), so it survives a restart.
  Registry in `server.LAB_EMBEDDERS`: `minilm` (384-d, English) and `bge-m3` (1024-d, multilingual).
- **Never downloads.** Models load with `local_files_only=True`. A model is "cached" when `<HF hub cache>/models--<org>--<name>/snapshots/*/` holds `modules.json` and a
  weights file (hub cache = `HF_HUB_CACHE`, else `HF_HOME/hub`, else `~/.cache/huggingface/hub`; the folder is only listed, nothing is loaded). Not cached =
  the option is disabled in the page and the API answers 409 ("BGE-M3 is not downloaded (~2.3 GB); download needs approval").
- **One store per model**: vectors in `index/<key>.sqlite`, chunk rows in `demo.sqlite` (MiniLM, as before) or `demo_<key>.sqlite`. Chunks are cut per model
  (token-aware), so a file embedded with A and not with B shows "not embedded with B" in the Library; its "Embed with B" button re-cuts it and fills only B's store.
  Map (PCA), ask (dense, BM25, hybrid), compare, db_peek, file detail and the Library counts all use the active model. Remove, Clear all and a new transcript
  delete the file's rows from every model. `/api/library` files carry `models` and `embedded_with`.
- **Flow** (third tab): a vertical timeline, strictly sequential: Video platform (A) -> gateway "wall" with one authorised gate (B) -> Gateway Pilot box with steps 1..9, each with a
  numbered badge and a connector only to the next step (`data-from`/`data-to`; tests assert they are consecutive). Inline-SVG pictures per step (video grid, wall + token gate,
  checked list, 4 MiB segmented bar, typing text, hybrid search lanes + RRF + status chips, summary card with grounding tick). Step 3 draws the IF: "Native transcript exists?" ->
  yes: the platform's text; no: "Audio has speech?" -> yes: local Whisper; no: dashed amber "skipped", labelled "Whisper finds no speech" (status `ASR_NOT_ELIGIBLE`; silence is detected by Whisper's voice detection, and a cheap level check before Whisper is optional and not built).
  Local private storage hangs off the program box with a dotted "stored here" link. Colour key: green = the Lab runs it on uploaded files, blue = partly, amber = real pipeline only.
  The only live value is the active embedding model (box 5 and walkthrough stop 5, from `/api/options`). The Lab does not call the gateway.
- Step 9 is **CLI output** only (doctor / inventory / ingest / transcribe / index / search / report); a search API is a possible later iteration and is not drawn.
- **In-place animation** (no separate player): every box (A, B, 1..9) shows its static picture by default and animates its own scene when clicked (or Enter/Space when focused);
  clicking again replays. A caption (what happens + why) appears inside the box in an `aria-live` region; the hover/focus note stays. Each box has a small "where this runs" tag
  (Video platform, Meeting Gateway, Gateway Pilot, Local LLM, Local storage). Box 3 has a selector for the three IF outcomes (Native transcript / Whisper / silent audio skipped, ASR_NOT_ELIGIBLE).
  **Play all** (top of the tab) plays A, B, 1..9 in order, in place: it highlights the current box, dims the others, scrolls it into view and never skips a box; Pause/Resume and Stop.
  Clicking a box during Play all stops it and plays just that box. With `prefers-reduced-motion: reduce` scenes do not animate (final state shown, scroll is instant).
- Tests: `tests/test_embedder_switch.py` (fake 4-d / 8-d embedders, faked cache check, spied loader).

## Ask area (answer first)
- After a question the page shows the **local LLM's answer first** (`POST /api/answer`, Summary model picker): 2-3 sentences from the retrieved passages (`answer`),
  one grounded sentence on what the recording seems to be about (`about`), and one small grounding line. Fields: `answer`, `about`, `used` (`chunk_id`, `short` = first 8 chars,
  `file_id`, `chunk_no`, `text`), `evidence` (`found` / `weak` / `insufficient`), `by` (`llm` / `extract` / `none`), `message` (set when no LLM), `grounding`, `seconds`.
  The request may carry `verdict` (the search verdict): `PARTIAL_EVIDENCE` adds a "say the evidence is weak" instruction; `INSUFFICIENT_EVIDENCE` never calls the model and answers
  "There is not enough evidence...". No LLM: a clear message plus the compact sources. Passages stay escaped (`</` -> `< /`).
- Directly under it, "Based on:" chips (`idea 4 · 0.51 · 1a2b3c4d`; full id in the tooltip); click a chip to expand that passage inline.
- The three-column view and the "Where it comes from" cards sit in a collapsed `Show how it was found` section.
- **Duplicates**: hits with identical text (case/space-insensitive hash) collapse into one, with `copies` ("same passage found in N copies"). `/api/library` files carry
  `duplicate_of` ({file_id, name} of the first file with identical text) and the Library shows "duplicate of NAME; remove one". Cause of the screenshot case: the same video added
  twice (chunk ids include the file id). Re-embedding the same file already replaces its rows and vectors (tested), so it was not a duplicate-vector bug.
- **Overview questions** ("what is the video about", "summarize", "overview", "main points", "what was discussed", "tl;dr", Spanish "de que trata" / "resumen"; case, accents,
  punctuation and typos like `whats\ the video about ??` tolerated; `server.is_overview_question`) have no close passage, so `/api/answer` does not abstain: it answers
  from each file's stored summary (the one `/api/summary` writes; if missing it is generated once with the picked Summary model and cached in the file state). Files with identical
  text are summarised once (`copies` on the `used` entry). One line per file when several. Response: `source: "summary"`, `evidence: "overview"`, `used` = `[{file_id, short, name, kind: "summary", copies, text}]`.
  The request may carry `file_ids` (scope) and an empty `chunk_ids`. Grounding is checked against the transcripts. LLM down: the stored summary is shown with a notice; no summary at all: a clear notice.
  The page shows the neutral badge "Answered from the recording summary", the answer and a chip `summary · <file name>`, with no similarity numbers.
- **Real abstentions** keep the red badge: weak passages say "No passage is similar enough (best 0.13)", zero hits say "No matching passage was found" (`detail` field). The model is not called.
- Long ids in the page are shown as 8 characters + "..." with the full value in the tooltip. Tests: `tests/test_answer_first.py`.

## Pilot recording view (opened by the query engine's lab link)
`meeting_rag query` puts `links.lab` on every match: `<MEETING_LAB_URL, default http://127.0.0.1:8030>/?recording=<full id>&chunks=30,31&q=<question, URL-encoded>`.
Opening it selects the fourth tab, **4 · Pilot recording**: metadata (meeting key, start date UTC, duration, transcript origin, language), a video player when the video is on
this computer (otherwise "Video not downloaded on this computer; the gateway route needs a token."), and the transcript as its chunks in order, with the cited ones
(`chunks=`) highlighted and scrolled into view; the question (`q=`) is shown as text. Clicking a chunk's time seeks the video. A "Pilot recordings" list (newest first, short id,
date, chunk count) makes the view reachable without a query: `http://127.0.0.1:8030/` then tab 4.
- **Read-only.** The pilot database is `<MEETING_LOCAL_DATA_DIR>/state/meeting_rag.sqlite`, opened with SQLite `mode=ro` + `query_only`; nothing is ever written to it. Env var unset or file
  missing -> the list answers `configured: false` with a message and the other endpoints 503 with the same message (restart the lab after setting it; the value is read on each request).
- `GET /api/pilot/recordings` (newest first, max 50, short ids), `GET /api/pilot/recording/{id}?chunks=30,31` (metadata + ordered chunks of the current transcript, `highlight` echoed,
  `cited` per chunk; the local file path is never returned; malformed `chunks` -> 422), `GET /api/pilot/media/{id}` (video/mp4, `Range` -> 206 + `Content-Range`, unsatisfiable or multiple ranges -> 416,
  streamed in 256 KiB blocks, never loaded whole).
- **Media guards.** The id must be a plain token (`[A-Za-z0-9._-]{1,128}`) AND exist in the pilot DB (else 404); the file is the `video_path` recorded for that id, resolved (symlinks and `..`
  followed) and accepted only if it is a file inside `<MEETING_LOCAL_DATA_DIR>/bronze/videos`; anything else is 404. The id check is a token shape, not fixed-length hex, because the format of real
  platform recording ids is not documented here; the database lookup is the actual gate.
- Tests: `tests/test_pilot_view.py` (synthetic pilot DB in a tmp dir; the real one is never touched).

## Experiments tab (fifth tab)
Open the Lab as usual (`python -m visual_lab`, http://127.0.0.1:8030) and click **5 · Experiments**. Six separate stage blocks (Chunking, Embedding, Search, Evidence gate, Reranker (optional), Video routing (optional));
click, hover or focus one to open it. Each panel has a small illustration made of invented text, the option cards and a metrics table (tuning set / new set). Badges: WINNER (green border), OFF (amber), NO GAIN and REPLACED (grey), IN PRODUCTION (blue).
- Chunking and Embedding use two columns on wide screens (illustration left, option cards / table right) and one column on narrow ones.
- Chunking: one invented paragraph cut four ways (Words, Tokens, Turns, Semantic) with a colour per chunk; simple deterministic rules, an illustration, not real tokenisation.
- Embedding: per model, chunk text, then the model box, then the vector as a row of bars (the bars grow when the panel opens).
- Search: a question with a "Keywords only" list and a "Keywords + meaning" list. Evidence gate: 4 passage blocks ranked by RRF (rank badge, RRF bar), each with its cosine bar, the strong/weak threshold lines (new solid, old dashed) and a STRONG / WEAK / TOO WEAK tag.
- Reranker: six passages re-order by score (CSS transitions, "Replay" button). Video routing: a static schematic (videos, one summary vector each, ask the summaries, keep the closest, search only inside them).
- `prefers-reduced-motion: reduce`: no motion, the final state is shown at once.
- Data: `web/data/experiments.json` (numbers only, no recording data), served at `GET /data/experiments.json` (that one file only) and loaded with `fetch` the first time the tab opens.
  To change a number or add an option, edit that file; each decision needs exactly one `winner` (`type: "pick"`) or exactly one `kept` and no winner (`type: "optional"`).
- Tests: `tests/test_experiments.py`. No retrieval code is touched; everything is local (no CDN, no build step).

## Files
- `server.py` - FastAPI app (`create_app`, `main`, `render_page`); `__main__.py` - `python -m visual_lab`.
- `web/lab.html` - page structure (the four tabs); `web/css/lab.css` - look (colours are the variables in `:root`); `web/js/lab.js` - behaviour (tabs, API calls, Flow animation, Pilot recording view). `render_page()` joins the three into one document at request time (stylesheet and script inlined), so there is no static-file route and the browser makes one request. Edit the three files, not the served text.
- `tests/test_server.py`, `tests/test_library.py`, `tests/test_pilot_view.py` - offline tests with a fake embedder (collected by `python -m pytest -q` from the project root).

## What it uses (one-way dependency)
`meeting_rag.core.config`, `meeting_rag.rag.chunking`, `meeting_rag.rag.vector_index`, `meeting_rag.rag.embedding`, `meeting_rag.llm.summarize`,
`meeting_rag.asr_lab` (Whisper + audio decoding), `meeting_rag.rag.corpus` / `query_engine` (short id, start time helpers) for the Pilot recording view. Nothing in `src/`, `tests/`, `apps/`, `scripts/` or the CLI/API imports this folder
(`tests/test_architecture.py` enforces it).

## Remove it
Delete the `visual_lab/` folder. Everything else (CLI, API, other tests) keeps working. The data folder is not touched by that; delete
the `DEMO_LAB_DIR` folder yourself if you want the demo data gone (or use the page's "Clear all" button first). Optionally drop the two
mentions in `README.md`.
