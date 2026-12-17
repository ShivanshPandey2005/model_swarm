# Dataset & DVC Tracking

Raw bench frames, Label Studio exports, session splits (`train`, `val`, `test`), and human-reviewed feedback samples live under `data/`.

Rules:
- Never mix synthetic/web images into `data/splits/test.json`.
- Split 70 / 15 / 15 by **recording session**, never by individual frame.
- Once `test.json` is frozen at the end of week 3, do not modify it without sign-off.
- Human-resolved escalations from the Streamlit UI are written to `data/feedback/`.
