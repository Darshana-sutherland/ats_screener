# ATS Screener

This project is a lightweight ATS (Applicant Tracking System) screener that compares a resume PDF against a job description and produces:

- A job summary and resume summary
- An ATS match score (0-100)
- A fit verdict (Strong Fit, Partial Fit, Not a Good Fit)
- Matched and missing skills lists
- Actionable feedback

The core script is `llama_ats_scanner.py`. It reads a resume (`.pdf`) and a job description (text file or inline string), builds an embedding-based similarity score and then asks a language model (Hugging Face transformers or OpenAI) to produce a structured JSON evaluation.

## Features
- Reads resume text from a PDF using `PyPDF2`
- Embedding similarity using `sentence-transformers` (`all-MiniLM-L6-v2`)
- Uses either a local/hosted HF Transformers model or an OpenAI model as a fallback
- Writes a structured JSON report to `ats_result.json`

## Requirements
Install Python 3.9+ and then install dependencies:

```bash
pip install -r requirements.txt
```

## Usage
Run with a resume PDF and a job description file:

```bash
python llama_ats_scanner.py --pdf resume.pdf --jobfile job.txt
```

Alternatively, provide the job description inline:

```bash
python llama_ats_scanner.py --pdf resume.pdf --job "Senior Python engineer with FastAPI and AWS experience..."
```

The result will be saved to `ats_result.json` and also printed to the console.

## Model Selection
The script tries to use a Hugging Face Transformers chat model by default. Loading large models may require a GPU and a properly configured environment. If HF fails or you prefer OpenAI:

- Set `USE_OPENAI=1`
- Set `OPENAI_API_KEY` with your key

Example (PowerShell):

```powershell
$env:USE_OPENAI = "1"
$env:OPENAI_API_KEY = "sk-..."
python llama_ats_scanner.py --pdf resume.pdf --jobfile job.txt
```

You can also change the default HF model via environment variable:

```powershell
$env:HF_CHAT_MODEL = "meta-llama/Llama-2-7b-chat-hf"
```

Note: Large HF models require significant resources. Consider using a smaller or already-hosted model, or rely on the OpenAI fallback.

## Security Notes
- Never commit API keys. The sample `ats_test.py` has been updated to read `OPENAI_API_KEY` from your environment.
- `.gitignore` excludes typical artifacts (virtual env, caches, `ats_result.json`, etc.).

## Files
- `llama_ats_scanner.py` — main CLI for scoring and report generation
- `ats_test.py` — small example showing how to call OpenAI directly with a prompt (test utility)
- `job.txt` — sample job description input
- `resume.pdf` — sample resume input (for local testing)
- `ats_result.json` — generated output file (ignored by Git)

## Troubleshooting
- If PDF text is empty, the file may be image-only. Run OCR externally before using this tool.
- If HF model loading fails, set `USE_OPENAI=1` with a valid OpenAI key.
- If `sentence-transformers` downloads are slow, ensure your network allows access to Hugging Face model hubs.
