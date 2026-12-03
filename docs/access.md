# Access to the gated task set

Only the sample task in `samples/` is public. The scored task set is kept out of
public view so that it stays useful as a held-out measurement.

## Requesting access

Write to **frontiercad-access@example.org** (placeholder address) with:

- who you are and the organisation you work for;
- what you plan to evaluate;
- confirmation that you accept the terms below.

You will receive one or more task bundles. Check each one before use:

```bash
uv run frontiercad verify-bundle path/to/bundle.tar.gz
```

The bundle name and checksum must match an entry in the release file you are
reporting against (`releases/<version>.json`).

## Terms

- Do not publish, share or upload task content: prompts, input files, grader
  configurations or reference solutions.
- Do not use the tasks, or anything derived from them, as training data.
- Keep the canary string ([task card](task-card.md#canary-string)) attached to any
  copy of the data.
- Keep the `hidden/` directories away from the agent under test. The tooling in this
  repository does that for you; if you use your own harness, score with
  `frontiercad score` and never mount the bundle into the agent's environment.
- Report results as described in the [usage notes](usage.md#reporting-results).

If you believe task content has leaked, please tell us at the same address.
