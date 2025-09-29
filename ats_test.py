import os
from openai import OpenAI

# ⚠️ Important: Don't paste your real API key inside os.getenv() like that.
# Either pass it directly (for testing) or set it as an environment variable.
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("Set the OPENAI_API_KEY environment variable before running this script.")
client = OpenAI(api_key=api_key)

resume_text = """Jane Smith, Software Engineer with 5 years of experience in Java, Spring Boot, REST APIs, MySQL, and Docker. 
Worked on microservices architecture, built scalable backend systems, and deployed apps on AWS."""

job_text = """We are hiring a Backend Engineer with 4+ years of experience. 
Must have strong skills in Java, Spring Boot, REST APIs, Kubernetes, and CI/CD pipelines. 
Experience with AWS and microservices architecture is preferred."""


prompt = f"""
You are an ATS (Applicant Tracking System) expert.

1. Summarize the JOB DESCRIPTION.
2. Summarize the RESUME.
3. Compare them.
4. Give an ATS match score (0-100).
5. Decide if this resume is a good fit for the role.
   - If ATS Score >= 80 → "Strong Fit"
   - If 60 <= ATS Score < 80 → "Partial Fit"
   - If ATS Score < 60 → "Not a Good Fit"
6. List matched skills, missing skills, and feedback.

JOB DESCRIPTION:
{job_text}

RESUME:
{resume_text}

Format output as JSON:
{{
  "Job Summary": "...",
  "Resume Summary": "...",
  "ATS Score": "...",
  "Fit Verdict": "...",
  "Matched Skills": [...],
  "Missing Skills": [...],
  "Feedback": "..."
}}
"""

response = client.chat.completions.create(
    model="gpt-4o-mini",   # You can also try "gpt-4o" if your account has access
    messages=[{"role": "user", "content": prompt}],
    temperature=0.3
)

print(response.choices[0].message.content)
