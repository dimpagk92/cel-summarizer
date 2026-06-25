# Changelog

All notable changes to `cel-summarizer` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] — 2026-06-25

### Added
- Initial public release on crates.io and GitHub.
- [`AnthropicSummarizer`] — Claude Messages API via `reqwest`.
- [`OllamaSummarizer`] — local Ollama chat API.
- [`build_default`] — env-driven factory with Anthropic-first, Ollama fallback.
- Optional [`OffdeviceCallHook`] integration on the Anthropic path.

[`AnthropicSummarizer`]: https://docs.rs/cel-summarizer/latest/cel_summarizer/struct.AnthropicSummarizer.html
[`OllamaSummarizer`]: https://docs.rs/cel-summarizer/latest/cel_summarizer/struct.OllamaSummarizer.html
[`build_default`]: https://docs.rs/cel-summarizer/latest/cel_summarizer/fn.build_default.html
[`OffdeviceCallHook`]: https://docs.rs/cel-memory/latest/cel_memory/trait.OffdeviceCallHook.html
