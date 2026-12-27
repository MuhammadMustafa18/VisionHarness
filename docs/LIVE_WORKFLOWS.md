# Live workflows

Pi authors live workflows through the VisionOps tools. The Pi bridge and ACP MCP server send tool calls to the Python backend. Once armed, a camera worker evaluates triggers and runs the workflow without a chat turn. A workflow is a persisted live rule with an ordered pipeline attached.

## Authoring and verification

1. Resolve the camera, object, timing, and desired outputs. A request to read visible plates or labels can use scene presence. Use a line for a crossing or a polygon for an area the user specifies.
2. Check the existing detector and rules before changing them. For crop detection, resolve a task-specific model with the hub or local model tools and cache it with `activate=false`.
3. Call `set_alert_rule(action="validate")` with the proposed rule. Validation checks geometry, model classes, dependencies, and every branch. If setup is waiting for geometry, use `save_draft` and reuse the returned `draft_id` for validation, preview, and arming.
4. Use `action="preview"` for a sample of model and crop processing. It uses one recent inferred frame. A preview does not exercise the live trigger, track history, or delivery.
5. Use `action="add"` to arm the rule alongside existing rules. Use `action="runs"` with the returned rule ID to inspect recent decisions and successful reads. Use `action="export_logs"` to generate a CSV with the recorded `log_event` rows.

| Workflow | Trigger and processing |
|---|---|
| Read vehicle plates and alert on one value | Vehicle presence with `per_track=true` and `unique_tracks_only=true`. Run the plate detector on each vehicle crop, run OCR on the plate crop, log the read, then use exact text comparison to decide whether to emit an alert. |
| Inspect conveyor packages | Trigger per package at a drawn line. Use a secondary model trained on the visible defect or part. Set `require_match=false` for a meaningful no-match result, then branch on `crop_detected` to record the inspection and alert if appropriate. |
| Monitor a restricted zone | Use a named polygon and a dwell duration with `per_track=true`. Check a secondary model or VLM on the qualifying track's crop before emitting a result. |
| Monitor an unmanned station | Use scene or zone absence and a duration. Run scene verification if needed, then emit an alert with evidence. |
| Confirm a repeated observation | On repeated events from the same track, remember the first observation and use `if_recent` to check its age in a later run. Keep `unique_tracks_only` off. |

Example pipeline for reading every plate and alerting on one. The model path and actual class name come from the model tools.

```json
[
  {"type": "crop_detect", "model": "plate-detector.pt", "target_class": "license_plate", "require_match": true},
  {"type": "ocr_read", "min_conf": 0.65},
  {"type": "log_event", "label": "Plate read"},
  {
    "type": "if",
    "field": "ocr_text",
    "op": "alnum_eq",
    "value": "ABC123",
    "then": [{"type": "emit_alert"}]
  }
]
```

Each queued track event gets its own frozen frame, crop, results, and trace. Track memory belongs to the current rule and tracker lifetime. Workflows containing `log_event` or `emit_alert` only emit alerts on branches that request them and complete successfully. Older pipelines retain implicit alert behavior. Exact OCR comparison ignores case and surrounding whitespace. Plate formatting and OCR errors can still affect matches.

## Screenshots and reports

Use `{"type": "save_snapshot", "source": "frame"}` after the condition that identifies the desired object to save the full camera frame. Use `"source": "crop"` for the current object or detected plate crop. This action saves an image independently of any alert. Put it before a watchlist branch if you want evidence for both matching and nonmatching plates. Preview shows which snapshots would be saved without creating files.

Ask Pi for a report such as “Export every plate read on Camera 1 today to plates.xlsx” or “Make a Word report with screenshots of the plates that triggered alerts.” The `export_report` tool accepts a filename ending in `.xlsx`, `.docx`, `.csv`, `.md`, or `.txt`. Word reports embed available evidence. The report includes only events the camera already recorded.

## Engineering priorities

| Work | Measure of completion |
|---|---|
| Improve draft recovery | Show missing prerequisites and saved drafts in the workspace. Generate both Pi tool surfaces from a shared machine-readable contract. |
| Verify results on representative footage | Replay a labeled clip through the same triggers and steps as live execution. Report precision and missed events, plus expected crop resolution and compute cost for candidate models. |
| Add richer temporal and spatial rules | Support named trigger inputs, ordered zone transitions, state expiry, and timestamped joins across events. Define stable correlation keys before supporting cross-camera or restart-spanning identity. |
| Scale execution under load | Share compatible detector results across rules, separately budget analysis and preview, and expose per-rule queue depth, drop rate, and latency. Add persisted jobs and idempotency keys before enabling retries across restarts. |
| Finish the operator workflow | Show the draft, armed configuration, and run trace together. Display waiting, filtered, failed, and completed states. Add delivery receipts and additional export formats as their handlers become available. |
| Measure agent quality | Replay prompts for package inspection, occupancy, absence, restricted zones, vehicle logging, and mixed existing rules. Grade tool selection, compile success, trigger behavior, output accuracy, and preservation of active monitoring. |
