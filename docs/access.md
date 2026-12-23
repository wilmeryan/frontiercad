# Held-out task bundles

There is currently no held-out task set. Every task that exists is in this repository:

- the sample task in [`samples/`](../samples);
- the five hard tasks in [`hard/`](../hard/README.md), published whole with their hidden
  files, as a worked example and not as a held-out measurement.

The environment also supports private task sets, handed out as bundles. This page
describes how that works for anyone who builds one. For questions about the tasks or
about held-out sets, write to **wilmeryan@gmail.com**.

## How a bundle is checked

A bundle is a tarball of task folders with a checksum. Check one before use:

```bash
uv run frontiercad verify-bundle path/to/bundle.tar.gz
```

The bundle name and checksum must match an entry in the release file you are
reporting against (`releases/<version>.json`).

## Terms for a held-out bundle

- Do not publish, share or upload task content: prompts, input files, grader
  configurations or reference solutions.
- Do not use the tasks, or anything derived from them, as training data.
- Keep the canary string ([task card](task-card.md#canary-string)) attached to any
  copy of the data.
- Keep the `hidden/` directories away from the agent under test. The tooling in this
  repository does that for you; if you use your own harness, score with
  `frontiercad score` and never mount the bundle into the agent's environment.
- Report results as described in the [usage notes](usage.md#reporting-results).

If you believe held-out task content has leaked, write to the address above.
