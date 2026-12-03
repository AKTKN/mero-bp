# Parent/child agent workflow

The user requested parent-managed incremental implementation. The root AGENTS file and English phase prompts are the operative instructions; custom role definitions in `.codex/agents/` are conveniences for clients that support them. They do not select a model or override approvals. Children inherit the parent model by default.

Use a short task record before spawning: phase, child role, owned files/worktree, dependencies, required output and gate. Keep at most three active children by default. Research and read-only review may share a checkout; concurrent writes need disjoint files or separate Git worktrees. Shared configuration and STATUS are parent-owned. Do not run multiple resource-heavy smoke simulations concurrently without a deliberate resource budget.

The parent integrates only completed child work, checks the diff and runs the full phase gate. A child may report focused tests but cannot declare the whole phase accepted. Then the parent records evidence, commits and pushes as already authorized and moves to the next phase. A missing remote is a concrete setup blocker, not a reason to discard local progress or repeat permission requests.

Context handoff is file based: STATUS identifies the current phase/next step; docs/decisions records material choices; docs/modules describes actual module contracts; docs/phase_results holds commands and outcomes. A resumed agent verifies those against the worktree and artifacts. Do not require access to this chat to reconstruct the selected model.

The `.codex/config.toml` uses the current documented `agents.max_concurrent_threads_per_session` setting with value 3; it limits spawned threads, excluding the parent. Role files contain `name`, `description`, and `developer_instructions`. Verify the installed local client's support in Phase 0. If unavailable, the plain Markdown role prompts still express the same roles; record sequential execution rather than claiming nonexistent subagents.

Primary configuration references, checked 2026-12-03:

- https://developers.openai.com/codex/multi-agent
- https://developers.openai.com/codex/guides/agents-md

No remote repository is created or modified by unpacking this setup kit. Phase commits/pushes happen in the user's configured local repository during implementation. Final implementation acceptance is reserved for the user after the real figures and evidence are presented.
