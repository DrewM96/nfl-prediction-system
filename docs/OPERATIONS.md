# Operations Runbook

## Weekly refresh

1. Run `python weekly_nfl_update.py` after the prior week's final game is official.
2. Confirm the command exits successfully and produces the expected next-week game count.
3. Review `update_log.json` for prediction season, training seasons, data cutoff, bundle hash, and every model's metrics.
4. Confirm `data/nfl_release.json` points to an immutable manifest whose checksum equals `model_hash`, and that its `state.prediction_batch.run_id` exists under `data/predictions/`.
5. Run `ruff check .`, `ruff format --check .`, and `pytest -q`.
6. Start Streamlit and verify This Week, Custom Game, all four prop paths, Results, and Model Card. On Results, confirm one version per game, explicit pending/final counts, and the smaller matched-market sample where applicable.
7. Merge/deploy only after the automated artifact pull request is reviewed.

The `Weekly model update` workflow runs Tuesday at 12:00 UTC and again Saturday at 08:30 UTC. The
Saturday run follows the daily nflverse injury refresh, so final designations for Sunday games let
the research-only QB shadow be graded. It appends a new immutable batch for games not yet kicked
off, and Results then selects that batch and its market line over Tuesday's for those games.
Thursday games keep the Tuesday forecast. Late Saturday runs can miss Saturday games, and Monday
designations may still be incomplete. The run warns when any game lacks usable QB injury context;
the published forecast still does not use injuries.

## Automatic final-game results

The `Football game results` workflow runs hourly at minute 17, with independent NFL and CFB
jobs. It can also be run manually with `sport=both`, `nfl`, or `cfb`. Each job uses its sport's
existing model-update concurrency group so settlement writers do not overlap. GitHub scheduled
runs can be delayed; this is an hourly polling cadence, not an instant final-score feed.

`python football_results_update.py --sport nfl` fetches nflverse schedules and retains the
existing eight-hour-after-kickoff safeguard before accepting scored NFL games. The CFB command
fetches only the current regular-season FBS `/games` endpoint (one CFBD request per run), requires
an explicit completed flag and both scores, and uses the repository's `CFBD_API_KEY` secret.
No model training, feature downloads, market requests, player-stat refresh, or forecast creation
runs in this workflow. The daily NFL observation workflow still handles weather and player results.

Changed outcomes append settlement revisions and update result/performance summaries. The jobs
run lint, formatting, and the full tests before opening and automatically squash-merging a
results-only PR. Only settlement directories and summaries are staged: frozen prediction batches,
release pointers, models, and rankings remain unchanged. Heroku's main-branch integration deploys
the merged results. An unchanged poll writes no tracked files and creates no commit or deployment.
A provider failure fails only that sport's job and preserves the deployed results; inspect the
Actions run and rerun that sport after recovery. Corrections append new revisions on the next poll.

## College Football foundation refresh

1. Keep `CFBD_API_KEY` only in GitHub Actions secrets or the ignored local `.env`.
2. Run `python weekly_cfb_update.py --season 2026`; add `--refresh` only when a fresh upstream pull is required.
3. Confirm `data/cfb/foundation.json` reports the expected FBS team, schedule, FBS-vs-FBS, and regular-season week counts.
4. Confirm `raw_data_published` remains `false` and neither `.env` nor `data/cfb/cache/` appears in staged changes.
5. Use the manual `CFB foundation validation` workflow to verify the repository secret without publishing raw responses.
6. Generate the next immutable forecast with `python cfb_production_update.py --season 2026`.
   Completed-season inputs use the local long-lived cache; only current-season feeds expire on
   the normal six-hour schedule. Use `--refresh-current` only when every current-season endpoint
   must be fetched again.
7. Review the immutable manifest named by `data/cfb/latest_prediction.json`: both checksums,
   selected schemas, prequential evaluation marker, and latest-season holdout metrics must be present.
8. Review `data/cfb/latest_prediction.json` and its batch under `data/cfb/predictions/`. Every
   kickoff must be later than `data_cutoff`, `market_data_used` must be false, and the game count
   must match the intended week.
9. Run the full test suite and inspect the College Football Results page before merging. Never overwrite
   an old batch or settlement; new and corrected outcomes belong in append-only settlement revisions.

The scheduled Wednesday production workflow caches `data/cfb/cache/` between runs, refreshes only current-season endpoints, and opens a draft pull request. Its first uncached run may consume the full historical request set; review CFBD quota before enabling it.

The manual `CFB historical benchmark` workflow makes 56 season-level requests when its ephemeral
runner has no cache: seven endpoints for each season from 2018 through 2025. Run it intentionally,
verify the remaining monthly CFBD allowance separately, and never schedule it as a frequent job.
Its uploaded artifact is aggregate-only and expires after seven days.

## Market collection

The `NFL market snapshot` workflow runs at six intentional weekly checkpoints: Tuesday and Thursday afternoon, shortly before Thursday night, before the Sunday early window, between the Sunday early and late windows, and before Monday night. It uses current `us` spreads and totals, budgeted at two credits per run.

Before first merge, applying the `live-market-test` label to a same-repository pull request performs one two-credit API smoke test. That labeled-PR path never publishes a snapshot or pushes an automation branch.

1. See [Owls market deployment](OWLS_MARKET_DATA.md) for the new current-market worker, persistent storage, environment setup and parity gate. Keep `OWLS_INSIGHT_API_KEY` and `ODDS_API_KEY` in backend environment variables or GitHub Actions secrets; never paste them into an issue, log, or artifact. Use `--provider legacy` for the legacy commands below.
2. Review the workflow's returned remaining/used/last-request quota fields after each run.
3. Review the draft PR and confirm `snapshot_at`, game count, team mappings, spread direction, book count, and dispersion.
4. Merge the consensus PR before running the weekly model update if that immutable prediction batch should include the snapshot.
5. Never add `data/market_private/` to Git. It contains the provider's book-level response and private historical research inputs.

Paid history is opt-in only. Estimate first with `python market_update.py --historical-at <UTC> --dry-run`. The workflow's manual form accepts the same optional UTC timestamp and hard credit budget, but it is a smoke test: historical output stays private, is never published, and disappears with the ephemeral runner. Run the command locally to retain ignored research snapshots. The default guard refuses a request above 20 credits. Use targeted weekly checkpoints, deduplicate stored snapshots, and monitor the quota rather than crawling five-minute history.

For model benchmarking, use `historical_market_benchmark.py` or the `Historical market benchmark` workflow. The pilot label is capped at 300 credits and evaluates 2025 Weeks 1–2. The full label is capped at 9,000 credits and evaluates the exact 723-game OOF period from 2023–2025; the current plan estimates 6,680 credits. Always run the pilot and audit match coverage, timestamps, spread direction, book counts, and quota headers before authorizing the full label. The workflow uploads only `market_benchmark.json`; private game-level and book-level records disappear with the runner.

## Freshness and fail-closed behavior

The application stops when the schema-v3 manifest is missing, malformed, or fails a model checksum. It never substitutes a generic score. The header displays model creation date and training cutoff. Official injuries are labeled stale and are not applied when their available season differs from the prediction season.

Market data fails open: an unavailable, future, older-than-eight-days, or post-kickoff snapshot is omitted while the independent forecast remains available. Fresh look-ahead lines can be attached before the final eight days; freshness is measured from capture time, not distance to kickoff. The app displays the provider timestamp and dispersion whenever consensus is used.

## Incident response

- **Required nflverse feed fails:** do not publish a new run. Keep the last reviewed deployment and inspect upstream availability.
- **Optional roster/injury/snap feed fails:** the updater logs the feed name. Review whether player forecasts remain safe; suppress props if membership cannot be established.
- **Metric regression:** compare latest-season holdout and baseline fields. Player models may select their transparent baseline; investigate any game model or selected player model that underperforms without a documented reason.
- **Checksum/schema failure:** rebuild from the pinned environment. Never bypass verification or copy an unknown model file into `models/`.
- **Partial write/process interruption:** atomic replacements preserve the prior file. Rerun; do not hand-edit the manifest hash.
- **Odds API/quota failure:** do not retry in a loop. Check the redacted HTTP status and quota dashboard. The core forecast remains valid without market data.
- **Team mapping failure:** the event is skipped. Add and test an explicit provider-name mapping; never fuzzy-match two NFL teams in production.

## Rollback

Artifacts and code are released in the same reviewed commit. Revert the artifact-update commit or redeploy the previous known-good commit. Prediction-ledger records are evidence and must not be deleted or rewritten during rollback.

## 2026 launch gate

Before Week 1 publication, rerun the updater after final roster cuts and verify all 32 team snapshots contain `roster_qb_returning`, `roster_ol_continuity`, and `roster_skill_continuity` without missing values. Review major quarterback-change flags and extreme offensive-line continuity values against the public roster, then verify official injury reports, quarterback starters, kickoff times, neutral venues, data cutoff, market timestamps, and quota health. Keep market comparison in paper mode until multiple held-out seasons and calibration monitoring establish a credible advantage over strong baselines and timestamped market prices.
