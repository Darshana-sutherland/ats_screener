"""
llama_ats_scanner.py

Usage:
  python llama_ats_scanner.py --pdf resume.pdf --jobfile job.txt
  or set environment:
    USE_OPENAI=1  (to force OpenAI usage)
    OPENAI_API_KEY=sk-...
"""

import os
import json
import argparse
import re
from pathlib import Path

# PDF reading
import PyPDF2

# For embedding-based keyword similarity
from sentence_transformers import SentenceTransformer, util

# For optional model generation: transformers or OpenAI fallback
USE_OPENAI = os.getenv("USE_OPENAI", "") == "1"
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
# Model names / settings
HF_CHAT_MODEL = os.getenv("HF_CHAT_MODEL", "meta-llama/Llama-2-7b-chat-hf")  # change if you have another
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"  # sentence-transformers small embedding model

# Try to import transformers only if not forcing OpenAI
try:
    if not USE_OPENAI:
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
        HF_AVAILABLE = True
    else:
        HF_AVAILABLE = False
except Exception:
    HF_AVAILABLE = False

# OpenAI client late import (only when needed)
def call_openai_chat(prompt, max_tokens=512, temperature=0.1):
    import openai
    openai.api_key = OPENAI_KEY
    if not openai.api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable not set.")
    resp = openai.ChatCompletion.create(
        model="gpt-4o-mini" if "gpt-4o-mini" in openai.Model.list().data else "gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp["choices"][0]["message"]["content"]

# If HF available, prepare a simple wrapper to call the HF chat model
class HFChatWrapper:
    def __init__(self, model_name=HF_CHAT_MODEL):
        # NOTE: loading large Llama models requires a lot of RAM/GPU. This will fail on CPU-only small machines.
        self.model_name = model_name
        print(f"[INFO] Attempting to load HF model: {model_name} (this may take a while)...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",  # requires accelerate + proper environment, may fallback to cpu
            torch_dtype="auto",
            offload_folder="offload"  # optional
        )
        self.pipe = pipeline("text-generation", model=self.model, tokenizer=self.tokenizer, device_map="auto")

    def chat(self, prompt, max_new_tokens=512, temperature=0.1):
        # The transforms pipeline returns a list of dicts with 'generated_text'
        out = self.pipe(prompt, max_new_tokens=max_new_tokens, do_sample=False, temperature=temperature)
        return out[0]["generated_text"]

def read_pdf_text(path):
    text = []
    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for p in reader.pages:
            page_text = p.extract_text()
            if page_text:
                text.append(page_text)
    return "\n".join(text)

# simple skill extraction: pull words/phrases that match common patterns (capitalized tokens / known separators)
def extract_candidate_skills(text):
    # naive approach: look for words that look like skills (alphanumeric + symbols)
    # also capture common multi-word skill patterns using a small regex for tech terms
    # this is fuzzy and intentionally simple so LLM can refine later
    pattern = r"(?:[A-Za-z#+\-]{2,}(?:\s+[A-Za-z0-9#+\-\./]{1,}){0,3})"
    tokens = re.findall(pattern, text)
    # filter tokens by length and remove common stopwords
    stopwords = {"Experience", "years", "year", "worked", "Worked", "skill", "skills", "with", "and", "on", "in", "the"}
    cleaned = []
    for t in tokens:
        t = t.strip()
        if len(t) < 2 or len(t) > 60: continue
        if t in stopwords: continue
        # remove numeric-only tokens
        if re.fullmatch(r"\d+", t): continue
        cleaned.append(t)
    # dedupe and pick high-frequency
    uniq = []
    for t in cleaned:
        tt = re.sub(r"\s+", " ", t)
        if tt.lower() not in (u.lower() for u in uniq):
            uniq.append(tt)
    # return top N plausible candidates
    return uniq[:120]

def build_prompt_for_summarize_and_compare(job_text, resume_text):
    return f"""
You are an ATS expert and hiring advisor. 

1) Briefly summarize the JOB DESCRIPTION (3-6 bullet points): required skills, responsibilities, experience level.
2) Briefly summarize the RESUME (3-6 bullet points): top skills, years of experience, notable projects.
3) Compare the two and output:
   - ATS Score (0-100): compute a numeric match based on required skills present, experience, and role fit.
   - Fit Verdict: one of "Strong Fit", "Partial Fit", "Not a Good Fit". Use thresholds: >=80 Strong; 60-79 Partial; <60 Not a Good Fit.
   - Matched Skills: list of skills that appear in both (normalize names).
   - Missing Skills: required skills from JD that are not present in resume.
   - Feedback: concise, actionable (2-4 sentences).

JOB DESCRIPTION:
{job_text}

RESUME:
{resume_text}

Output strictly as JSON with keys:
{{"Job Summary": "...", "Resume Summary": "...", "ATS Score": number, "Fit Verdict": "...",
 "Matched Skills": [...], "Missing Skills": [...], "Feedback": "..." }}
"""
def safe_parse_json_like(text):
    # The LLM may return JSON-like text with stray backticks or leading text.
    # Try to find first '{' and last '}' and parse substring.
    try:
        start = text.index("{")
        end = text.rindex("}") + 1
        substring = text[start:end]
        return json.loads(substring)
    except Exception:
        # fallback: try to extract simple key-values via regex (best-effort)
        return {"raw": text}

def main(args):
    # 1) Read resume PDF
    resume_path = Path(args.pdf)
    if not resume_path.exists():
        print("Resume PDF not found:", resume_path)
        return
    resume_text = read_pdf_text(resume_path)
    if not resume_text.strip():
        print("Could not extract text from PDF. Try a different PDF or enable OCR externally.")
        return

    # 2) Read job text (from file or inline)
    job_text = ""
    if args.jobfile:
        job_path = Path(args.jobfile)
        if not job_path.exists():
            print("Job file not found:", job_path)
            return
        job_text = job_path.read_text(encoding="utf-8")
    elif args.job:
        job_text = args.job
    else:
        print("No job description provided.")
        return

    # 3) Create embeddings and quick similarity-based heuristic (optional)
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    emb_job = embed_model.encode(job_text, convert_to_tensor=True)
    emb_resume = embed_model.encode(resume_text, convert_to_tensor=True)
    cosine = float(util.cos_sim(emb_job, emb_resume).item())
    # simple embedding-based base score (0-100)
    base_score = max(0, min(100, int((cosine * 100) * 1.05)))  # scale slightly

    # 4) Build prompt
    prompt = build_prompt_for_summarize_and_compare(job_text, resume_text)
    print("[INFO] Prompt built. Using model to produce final structured output...")

    model_output = None
    if HF_AVAILABLE:
        try:
            hf = HFChatWrapper(HF_CHAT_MODEL)
            model_output = hf.chat(prompt, max_new_tokens=512, temperature=0.1)
        except Exception as e:
            print("[WARN] HF model call failed:", e)
            model_output = None

    if (model_output is None) and (OPENAI_KEY or USE_OPENAI):
        # fallback to OpenAI
        if not OPENAI_KEY:
            raise RuntimeError("OpenAI key not set in env var OPENAI_API_KEY for fallback.")
        print("[INFO] Calling OpenAI fallback...")
        model_output = call_openai_chat(prompt, max_tokens=600, temperature=0.1)

    if model_output is None:
        print("No model available (neither HF Llama loaded nor OPENAI_API_KEY).")
        return

    # 5) Parse JSON-like output
    parsed = safe_parse_json_like(model_output)
    # If JSON didn't include numeric ATS Score, combine with embedding base_score
    if isinstance(parsed, dict) and "ATS Score" in parsed:
        try:
            parsed_score = int(parsed["ATS Score"])
        except Exception:
            parsed_score = None
    else:
        parsed_score = None

    final_score = parsed_score if parsed_score is not None else base_score

    # Ensure Fit Verdict consistency
    if final_score >= 80:
        verdict = "Strong Fit"
    elif final_score >= 60:
        verdict = "Partial Fit"
    else:
        verdict = "Not a Good Fit"

    result = {
        "Job Summary": parsed.get("Job Summary") if isinstance(parsed, dict) else "",
        "Resume Summary": parsed.get("Resume Summary") if isinstance(parsed, dict) else "",
        "ATS Score": final_score,
        "Fit Verdict": parsed.get("Fit Verdict", verdict) if isinstance(parsed, dict) else verdict,
        "Matched Skills": parsed.get("Matched Skills", [] ) if isinstance(parsed, dict) else [],
        "Missing Skills": parsed.get("Missing Skills", [] ) if isinstance(parsed, dict) else [],
        "Feedback": parsed.get("Feedback", "") if isinstance(parsed, dict) else model_output,
        "raw_model_output": model_output
    }

    # Save as JSON
    out_path = Path("ats_result.json")
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print("[OK] Result written to", out_path)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, help="Path to resume PDF")
    parser.add_argument("--jobfile", required=False, help="Path to job description text file")
    parser.add_argument("--job", required=False, help="Job description text inline (alternative to --jobfile)")
    args = parser.parse_args()
    main(args)
