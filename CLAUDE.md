# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Purpose

This repository contains Claude Code session tracking hooks for an A/B testing framework. It captures session lifecycle events, processes transcripts, and routes analytics to model-specific log directories.

## Architecture

The system uses three Claude Code hooks triggered by session events:

- **SessionStart** → `capture_session_event.py start` — captures git metadata (commit, branch, timestamp)
- **Stop** (periodic) → `process_transcript.py incremental` — deduplicates and persists new transcript messages
- **SessionEnd** → `process_transcript.py final` then `capture_session_event.py end` — full analytics + summary generation

All hooks live in `.claude/hooks/` and share utilities via `claude_code_capture_utils.py`.

### A/B Testing Routing

`claude_code_capture_utils.py` detects whether the working directory is `model_a` or `model_b` by walking up the directory tree, reads `manifest.json` at the experiment root for task/model metadata, and routes log files accordingly.

### Transcript Processing

`process_transcript.py` reads the raw JSONL transcript and:
1. Deduplicates assistant messages by `message.id` (handles streaming)
2. Deduplicates user messages by `uuid`
3. Extracts thinking blocks separately
4. Calculates token usage, tool call metrics, thinking metrics, and git diff metrics
5. Rebuilds the log in chronological order with a final `session_summary` event

## Key Configuration

`.claude/settings.local.json` defines:
- Hook bindings for the three lifecycle events
- Model name (`leopard`)
- Environment variables for auth token, base URL (Mercor RL LiteLLM proxy), and session metadata (task_id, expert name)
