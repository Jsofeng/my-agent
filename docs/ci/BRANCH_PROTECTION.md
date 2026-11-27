# Branch protection

Apply these settings to `main` and `master` in GitHub repository settings:

- Require a pull request before merging and at least one approving review.
- Require the exact status check `ci-required` (the stable aggregate job in `.github/workflows/ci.yml`).
- Require branches to be up to date before merging.
- Block force pushes and branch deletion.
- Include administrators in these requirements.
- Do not require `slow-validation`; it runs only for labeled or relevant PRs, main-branch pushes, and the nightly schedule.
