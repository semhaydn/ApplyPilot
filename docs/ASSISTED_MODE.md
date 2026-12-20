# ApplyPilot assisted mode

## Product contract

ApplyPilot is a personal job-search assistant. It discovers and enriches vacancies, evaluates fit, prepares tailored application documents, and keeps an application pipeline. The candidate reviews all generated content and personally submits each application.

## Current implementation

- OpenAI Responses API is the primary provider.
- Gemini and local OpenAI-compatible endpoints remain supported.
- The legacy autonomous `apply` command is disabled.
- The setup wizard no longer asks for job-site passwords or CAPTCHA solver keys.
- Tailored CV and cover-letter generation remain available through the existing pipeline.

## Not yet implemented

- A browser-assisted form preparation workflow.
- A mechanical browser tool restriction that prevents final submission.
- An application review dashboard with explicit approval state.
- End-to-end PII minimization across all LLM prompts.

Until those items are complete, do not enable or invoke the legacy Claude/Playwright worker directly. The old implementation contains autonomous submit instructions and CAPTCHA-solving logic; the CLI guard is a user-facing fail-closed measure, not a security boundary against direct module invocation.

## Local setup

1. Install the project and dependencies using the repository's contributing instructions.
2. Copy `.env.example` to `~/.applypilot/.env`.
3. Add `OPENAI_API_KEY`; optionally set `LLM_MODEL`.
4. Run `applypilot init` and provide only accurate, verified candidate information.
5. Run `applypilot run discover enrich score tailor cover pdf`.
6. Inspect every generated CV and cover letter before using it.
7. Submit applications personally and record outcomes manually.

## Privacy and accuracy

- Never store job-site passwords, MFA codes, or CAPTCHA solver credentials.
- Do not infer work authorization, sponsorship, salary, relocation, screening answers, or legal declarations.
- Keep unknown profile fields blank until verified.
- Never commit `.env`, `profile.json`, `resume.txt`, or generated documents.
- OpenAI requests set `store: false`; confirm current API data controls and applicable employer confidentiality requirements before uploading a CV.
