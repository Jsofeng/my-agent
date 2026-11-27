# CI decisions

- Support Python 3.11 in CI first, because the app requires Python 3.10+ and 3.11 is the validated local runtime.
- Pin Ruff rules to E4, E7, E9, F, I, UP, B, S, SIM and annotations for `edith/`, because these cover correctness, import hygiene, modernization, security, and typing at manageable review cost.
- Exempt UP031 during adoption, because existing percent interpolation is behaviorally broader than simple f-string conversion; new code should use modern formatting.
- Ignore S608 only on dynamic SQL whose variable fragments are generated exclusively from counts of bound `?` placeholders; user values remain bound parameters.
- Allow ANN401 at third-party/UI boundaries with no stable typed protocol; strict mypy still checks the package and every other annotation rule is enforced.
- Keep the measured Edith coverage floor at 77.3 percent from the complete local suite; raise it when adding tests, never lower it without a reviewed decision.
- Use major-tag references for GitHub Actions, because repository policy allows major pins and Dependabot will keep them current; pinning to a full SHA can be adopted after actionlint and GitHub runner validation.
- Keep the CI-required PR job in one stable job to give branch protection one durable required status and reduce setup overhead.
- Run slow MiniLM and retrieval/performance evaluation outside the blocking fast PR path; model download occurs only before offline slow tests.
- Limit CD to a version-tagged GitHub Release with notes; the app has no checked-in deployment target or package build configuration.
- Do not enable the optional live Groq workflow until a maintainer requests it; default CI has no API secret and makes no LLM network calls.
- Defer `pytest-randomly`; current tests pass without order-sensitive plugins and adding it would churn deterministic fixtures without demonstrated need.
- Keep calendar OAuth tests independent of environment secrets by mocking `os.getenv` in the test scope; do not read token values or credentials in CI.
- Defer a real Gradio import smoke test until Jarvis has a side-effect-free app factory, because module import currently initializes external integrations and starts the UI, which can access private local configuration.
