# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0] - 2026-08-24

Covers development on `main` from 2026-07-27 through 2026-08-24 (since `6495cbb` / `0.3.0`).

### Security

- Removed a hard-coded GitHub OAuth token from `scripts/queue_70b.sh` and `scripts/queue_vllm.sh`; the scripts now push through a Git credential helper on the machine (for example `gh auth setup-git`) and say how to finish by hand if the push fails. The token must also be revoked, and it remains in older history until that is rewritten.
- Raised minimum versions past published advisories: `requests>=2.33.0`, `python-dotenv>=1.2.2`, `scikit-learn>=1.5.0`, `pytest>=9.0.3`, build `setuptools>=84.1.0`; in the `vllm` extra, `vllm>=0.32.0`, `transformers>=5.16.1`, `huggingface_hub>=1.31.0`, `tqdm>=4.66.3`. The old minimums allowed 160 known vulnerabilities; the new ones allow none known (pip-audit, 2026-12-10).
- `scripts/publish_posit_jackjburleson.py` keeps Posit OAuth tokens and its result file in a per-user cache (`~/.cache/psych755-jjb`, mode 0700, files 0600; override with `POSIT_TOKEN_CACHE_DIR`) instead of world-readable `/tmp`. It refuses a cache directory that is a symlink or not owned by the user, and a token file that is a symlink; the final write uses `O_NOFOLLOW` where the platform has it. Delete any old `/tmp/posit-tokens.json`.
- Added `.github/dependabot.yml` (weekly pip and Actions updates) and `.github/workflows/ci.yml` (pytest and pip-audit on pushes to `main`, every PR, and weekly), with read-only permissions.

### Fixed

- Guided JSON decoding works on current vLLM: `predict_vllm` uses `StructuredOutputsParams` (`structured_outputs`) and falls back to `GuidedDecodingParams` on older releases. Before, recent vLLM silently dropped to the prompt-only JSON contract.
- Guided JSON now matches the prompt: transit-focus runs get a transit schema (`regular_transit`, `q26_days`, `confidence`) instead of the CA schema, and a prompt that names neither gets no schema. `--json_schema {auto,ca,transit,none}` overrides the choice, and the run metadata records it.

### Added

- Real full-cohort vLLM v2/v3 exports committed under `exports/v2/` and `exports/v3/` (signal-first v2 packaging + 8-tier greedy v3 ablations), with pooled evaluation memo `memos/vllm_v2_v3_evaluation.qmd`
- Live-LLM stereotyping slices memo (`memos/live_llm_stereotyping_slices.qmd`) from the committed DeepSeek v2 export
- Live-export TreeSHAP / surrogate-SHAP feature-power memo (`memos/feature_predictive_power_ml_llm.qmd`)
- Ground-truth group-CA descriptive table by demographic slice in the manuscript stereotyping section
- Cross-memo scaffolding links: README index now covers all 27 memos, orphan memos link siblings, wave-1 parents link forward to wave-2 follow-ups, `.md`/`.qmd` link mismatches fixed
- LLM metric-cleaning runbook (`docs/metric_cleaning_runbook.md`) documenting the parse → validate → score → band → metric → aggregate pipeline (`d4e866a`)
- v1 run specifications and v2/v3 enhanced generation presets in `config/vllm_presets.yaml`, wired via `--preset` / `VLLM_PRESET` (#54)
- Stereotyping / discriminatory-error evaluation: `ca-personas stereotype-eval` plus `docs/stereotyping_evaluation.md` (#54)
- Braintrust tracing and prompt-registry hooks for vLLM runs (opt-in via `BRAINTRUST_API_KEY`) (#56)
- Weights & Biases integration for vLLM batch scoring and run logging (opt-in via `WANDB_API_KEY`; `2af6de1`)
- Multiply-imputed Q28 head-to-head experiment and research memo (`mi_head_to_head`; #55)
- Secondary transit-focus TF1/TF2 suite: RF baselines and transit-focus LLM prompts with mobility answers held out (#57)
- PR progress graph: GitHub Issues overlay, multi-theme styling, and auto-sync on every `quarto render` (`ffa760f`, `f9af8eb`, `31c115d`)
- Manuscript PDF export with running footer, linked TOC, visible code cells, and committed `index.pdf` (`61bb7dd`, `18348d3`)
- Root `publish.sh` wrapper for Posit Connect deploy (`db25cff`)
- Posit Connect Cloud env vars documented in `.env.example` (#52)

### Changed

- Retitle manuscript to "Tiered Persona Prompting for Communication Apprehension: A Digital-Twin Evaluation Against Classical Machine-Learning Baselines"; align site title (`_quarto.yml`), Contributions record, and publish-script expected-title check
- Replace mock-LLM diagnostics in the manuscript with real ML-vs-vLLM results and committed vLLM export tables
- Discussion section: link every RQ/S/TF answer to its memo scaffold and add a Conclusion
- Bibliography: add verified references (Daly 1978; Binz & Schulz 2024; Grossmann et al. 2023; Horton et al. 2023; Salewski et al. 2023; Sclar et al. 2024), fix park2024 title/authors, polish DOI/URL fields
- Sync `pyproject.toml` package version to the changelog's current release (`0.3.0`) so the two stop disagreeing (`d4e866a`)
- Format research questions as APA numbered primary (RQ1–RQ3) and secondary (S1–S5) groups (#49)
- Manuscript submission polish: live v1 figures, expanded Discussion, and v2/v3 future-work framing (#53)
- Align primary RQs in the manuscript with the synthesized tier mapping (`e7963d2`)
- APA figure styling and layout refinements across site pages and memos (`a91221e`, `b6ba560`, `e426b1e`)
- Add figure alt text across site pages and refresh memo figure assets (`37ce617`, `7cf0a4d`)
- Standardize docs formatting and clarify memo navigation (`3c6b426`)
- Pin page chrome and style active TOC links site-wide (`7009dda`)

### Fixed

- Restore full Quarto `project.render` list after PR graph resources accidentally truncated it (#50)
- Broken `memos/README.md` links (`.md` → `.qmd`), README memo-link targets, and `docs/persona_prompt_versions.md` export paths (`0e19856`)
- Stale "mock at render" and "GPU deferred" claims across README, AGENTS.md, docs, and memos
- Regenerate stale committed figures and Posit artifact visuals after full-cohort audit (`7f07414`, `aea279d`, `7cf0a4d`)
- Render the mermaid diagram in `docs/persona_prompt_versions.md` (load mermaid JS and wrap the diagram in a `.mermaid` div; `8d940e6`)
- Remove committed Quarto-render library dirs from git and ignore `memos/*_files/` plus `_site/site_libs/` (`2cec78b`)

### Removed

- Redundant CLI-wrapper scripts (`scripts/run_pipeline.py`, `prepare_full_cohort.py`, `score_ground_truth.py`, `build_personas.py`, `run_ca_transit_rf.py`, `run_geo_transit_rf.py`, `run_transit_ca.py`, `posit_publish.py`); `_publish.yml` now points to `publish_posit_jackjburleson.py`
- Dead `cleaning.join_how` key from `config/default.yaml`
- GitHub Pages workflow (Posit Connect remains the canonical publish target; `db25cff`)

## [0.3.0] - 2026-07-27

Covers development on `main` from 2026-07-26 through 2026-07-27 (since `ac56b60` / #44).

### Added

- Persona prompt efficiency guide and v3 public-transit tier examples with updated sample prompts (`docs/persona_prompt_efficiency.md`, `526f9db`, `bd4f123`)
- Per-model vLLM baseline docs and cross-model comparison memos (DeepSeek R1, Llama 3.1/3.2/3.3) with site navigation (`310cab7`, `af270df`)
- Immersive PR Progress Graph page on the Quarto site with offline bake via `scripts/sync_pr_graph_data.py` (#47)
- APA citation style file (`apa.csl`) for manuscript references (`c76d8ad`)

### Changed

- Promote prompt-v1 multi-model vLLM digital-twin findings into core manuscript Abstract, Methods, Results, and Discussion (#46)
- Refine persona transit/geo sentence generation and align tier examples with approximate coordinates (`bd4f123`)
- Expand Posit publish configuration and script for LLM baseline artifact paths (`1956be7`)

### Fixed

- Remove duplicate `[tool.pyright]` block in `pyproject.toml` that blocked `pytest` (#47)

## [0.2.0] - 2026-07-26

First changelog entry covering development on `main` from 2026-07-19 through 2026-07-26.

### Added

- Tiered CA persona extraction and LLM prediction framework with the `ca-personas` CLI (#4)
- Quarto manuscript website for Posit Connect Cloud deployment (#6)
- Stage-one Random Forest and k-NN CA prediction baselines (#7)
- Band accuracy metrics, ground-truth scoring script, and full persona prompt bundles (#10)
- Distance-from-correct evaluation metrics for CA subscale prediction (#11)
- Factor analysis and feature-importance notebook (#12)
- ML vs LLM shared-metric comparison notebook (#13)
- vLLM digital-twin inference launcher for batch persona generation (#14)
- Secondary RQ: regular public transit vs cohort CA scores (`ca-personas transit-ca`) (#16)
- Secondary RQ: Random Forest of lat/long predicting regular transit (`ca-personas geo-transit-rf`) (#17)
- Secondary RQ5: Random Forest of CA scores predicting regular transit (`ca-personas ca-transit-rf`) (#18)
- Research memo and CLI for CA scores predicting regular transit use (#20)
- Comprehensive feature-importance RF suite and research memo for regular transit (#23)
- SHAP/F1 feature predictive-power suite for ML and LLM agents (`ca-personas shap-eval`) (#26)
- Geo-memo follow-up RFs: car access, employment, and ride-share predicting regular transit (#27)
- Manuscript and memo for Q27/Q28 traditional ML predictors of regular transit (#28)
- Full-cohort Posit stats rerun and APA-style site figures (#29)
- Wave-2 follow-up experiments, research memos, and Quarto site pages (`ca-personas followup-experiments`) (#30)
- Student status incorporated into the base demos persona tier end-to-end (#31)
- JackJBurleson Posit Connect publish skill (full-data gated) (#32)
- Two sample persona prompts per cumulative context tier (#33)
- Expanded landing abstract, secondary RQ presentation, and GitHub access guidance (#34)
- AI Terrarium natural-language digital-twin persona prompt rework (#35)
- Seven-model CA ML baseline suite: Ridge, Elastic Net, k-NN, RF, HistGradientBoosting, XGBoost, and MLP (#36)
- AI Terrarium persona examples surfaced on the landing page (#38)
- `AGENTS.md` agent runbook with Cursor Cloud dev environment setup notes (#42)
- GitHub PR and issue templates; expanded `AGENTS.md` contributor guidance (#43)

### Changed

- Align data pipeline to File A/B/C sibling exports with RQ-focused EDA (#15)
- Refresh ML suite baseline figures after full-cohort republish (#37)
- Clean Quarto site navigation: separate Memos from Secondary RQs (#39)
- Harden cohort loading and sync secondary Posit full-cohort artifacts (#44)
- Audit Posit site copy: update stale ML claims, tighten prose, and fix path references (#41)

### Fixed

- File C flat-header detection; enforce 252/21/10 merge coverage audit (#19)
- Silent failures, path fallbacks, placeholders, and doc/requirements drift (#24)
- `comprehensive-transit-rf` CLI regression and full-cohort republish (#40)

### Notes

- Posit Connect publishing requires private File A/B/C exports and credentials; see `.cursor/skills/posit-connect-publish/`
- Manuscript and artifact numbers are tied to `--seed 42` and `--join inner` on the full matched cohort
