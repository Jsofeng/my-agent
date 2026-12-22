# Optional live Groq check

The live LLM workflow is manual only and is not a required check. To enable it, add a GitHub Actions repository secret named `GROQ_API_KEY` under **Settings → Secrets and variables → Actions**. Do not put the key in the repository, workflow inputs, or logs.

Run **Live Groq validation → Run workflow** from the Actions tab. The job makes one request using a synthetic test statement, validates the JSON shape, and reports only the candidate count or a generic error type. It does not save any memory. Without the secret, it exits successfully with a skipped message.
