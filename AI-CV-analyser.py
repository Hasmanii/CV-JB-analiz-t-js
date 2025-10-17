from google import genai
from google.genai import types
from config import API_KEY
import os
import json
from datetime import datetime

# === CONFIG ===
MODEL = "models/gemini-2.5-flash"  # or "models/gemini-flash-2.5" depending on your endpoint
TEMPERATURE = 0.3
INPUT_DIR = "sample_inputs"
OUTPUT_DIR = "outputs"

client = genai.Client(api_key=API_KEY)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# === CORE FUNCTION ===
def evaluate_cv(jd_path: str, cv_path: str, output_prefix: str):
    """Compares a CV to a Job Description and generates JSON + Markdown reports."""

    with open(jd_path, "r", encoding="utf-8") as f:
        jd_text = f.read()

    with open(cv_path, "r", encoding="utf-8") as f:
        cv_text = f.read()

    # --- Prompt composition ---
    prompt = f"""
You are an HR AI assistant. Compare the following job description (JD) and candidate CV.
Return only a valid JSON response in this structure:

{{
  "match_score": 0-100,
  "summary": "Īss apraksts, cik labi CV atbilst JD.",
  "strengths": ["Galvenās prasmes/pieredze no CV, kas atbilst JD"],
  "missing_requirements": ["Svarīgas JD prasības, kas CV nav redzamas"],
  "verdict": "strong match | possible match | not a match"
}}

---

### Job Description
{jd_text}

### Candidate CV
{cv_text}
"""

    # --- Gemini Flash 2.5 call ---
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=TEMPERATURE,
            response_mime_type="application/json"
        )
    )

    # --- Parse JSON result ---
    result = json.loads(response.text)

    # Save JSON output
    json_path = os.path.join(OUTPUT_DIR, f"{output_prefix}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    # Create Markdown report
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    report_md = f"""# CV Evaluation Report – {output_prefix}
**Generated:** {timestamp}  
**Match Score:** {result['match_score']}  
**Verdict:** {result['verdict']}

## Summary
{result['summary']}

## Strengths
- """ + "\n- ".join(result["strengths"]) + """

## Missing Requirements
- """ + "\n- ".join(result["missing_requirements"]) + "\n"

    md_path = os.path.join(OUTPUT_DIR, f"{output_prefix}_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    print(f"✅ {cv_path} → {result['verdict']} ({result['match_score']}%)")


# === MAIN RUNNER ===
def main():
    jd_file = os.path.join(INPUT_DIR, "jd.txt")

    for i in range(1, 4):
        cv_file = os.path.join(INPUT_DIR, f"cv{i}.txt")
        if os.path.exists(cv_file):
            evaluate_cv(jd_file, cv_file, f"cv{i}")
        else:
            print(f"⚠️ {cv_file} not found, skipping.")

if __name__ == "__main__":
    main()




