# Phase 19 decisions

## D-027: The app shows committed results through a small, checked data bundle

**Decision.** The replay app reads only `app/data/`, a bundle built by `app/build_app_data.py` from the committed prediction files (hash-checked) and, for the evaluated stops only, their features and lap times from `data/processed/` for 2024, 2025 and 2026. The what-if tab also loads the frozen `model-v2` Huber ridge weights. Nothing is retrained, re-scored or fit. The bundle script stops if any prediction differs from the committed file or any summary number differs from `reports/final_results.md`.

**Why.** A public app must not become a second, slightly different source of results. Building it from the committed, hashed files, and checking every number against the final report, keeps the app and the record identical. A small bundle also means the deployed app needs no raw data, no holdout folder and no pipeline.

**Why reading 2026 processed files is allowed here.** The 2026 test is finished (`final-2026`). Showing a stop's lap times and tyre details next to its committed prediction is display, not evaluation or fitting, the same as the 2025 context reads approved in Phase 17.

**Alternatives not chosen.**
- *Run the pipeline and models live in the app:* slow, needs the full data, and could drift from the recorded results.
- *Commit all processed data:* tens of MB, most of it unused, and not needed to tell the story.

## D-028: Streamlit, Plotly and Streamlit Community Cloud

**Decision.** The app is built with Streamlit, with Plotly charts, and deployed on Streamlit Community Cloud from the project's GitHub repo.

**Why.**
- Streamlit was the replay-app choice in the original plan, the owner already uses it, and it turns Python straight into a web page without a separate front end.
- Plotly gives hover, zoom and full styling control, which the F1 timing-screen look needs.
- Community Cloud deploys straight from GitHub for free and gives one public link for a resume.

**Alternatives not chosen.**
- *Next.js or React front end:* nicer control, but days more work and a second codebase. It can come later for a portfolio site.
- *Altair (built into Streamlit):* no extra dependency, but harder to style to the timing-screen look.
- *Hugging Face Spaces:* also free. Community Cloud is simpler for a Streamlit app living in a GitHub repo.
- *Matplotlib images:* static. A replay app is about exploring stops interactively.

## D-029: F1-inspired design, not F1-branded

**Decision.** The look borrows the language of an F1 pit wall and TV graphics: a dark carbon background, a racing-red accent, tyre compound colours, a timing-tower leaderboard, purple/green/yellow accuracy colours, kerb-stripe dividers and a checkered-flag motif. It uses no Formula 1 logo, wordmark or official font, no team logos, and no driver or car photos. Team colours appear only as plain colour stripes. A footer says the project is unofficial and credits TracingInsights for the data.

**Why.** The theme makes the app instantly readable to anyone who has watched a race, which is the point: tyre colours and a timing tower need no explanation. Avoiding official marks and photos keeps a public fan project clear of trademark and image-rights problems, and keeps it from looking like an official product.

**Alternatives not chosen.**
- *Default Streamlit styling:* works, but looks like every other student dashboard.
- *Using official logos, fonts or photos:* more authentic, but not ours to use.
