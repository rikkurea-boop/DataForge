# Project memory

Use the local Python CLI with an existing workspace and the project ID from the authorized project selection.

```sh
dataforge studio project-memory --workspace "$ABSOLUTE_WORKSPACE" --project-id "$PROJECT_ID" --json
```

Use `--query` to find an ID, status or review decision. Use `--limit 1` through `--limit 100` to bound each list (default 20). The command reads the current records again each time. It never starts training or changes the serving model.

* `reviews` contains approved training case IDs. A user correction takes precedence over an inferred rule. Recheck the current review before using a case. Revoked reviews and holdouts are excluded.
* `runs` contains Studio-generated run IDs, status and saved evaluation IDs. Use the project history to inspect a run. A completed run alone does not establish an improvement.
* Check `truncated`, `more_evaluations` and `skipped_runs` before drawing conclusions. Unsupported run IDs and malformed runs may be skipped. Evaluation lookup uses Studio's bounded scan.

The handoff contains references only. Separate access is needed to open underlying data. Project ID matching prevents accidental cross-project use. It does not replace operating system permissions. Conversation memory is documented separately in [Local Long-Memory](LOCAL_LONG_MEMORY_V1.md).
