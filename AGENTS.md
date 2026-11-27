# Repository working rules

- Format with `make fix`; verify with `make format-check`. Run `make lint`, `make typecheck`, and `make test-fast`; the complete blocking local gate is `make check`.
- Every feature needs tests and must pass `make check` before it is considered done. Tests must make no network calls and must never call Groq. Use `slow` only for cached real-MiniLM tests and `integration` for multi-component tests.
- Never commit `data/`, databases, FAISS indexes, credentials, tokens, `.env` files, or real user memories. Use synthetic fixtures and temporary paths.
- Extend the existing app without unrequested behavior changes. Follow the Project Edith phase gates and report implementation, changed files, actual test results, and remaining risks for each phase.
