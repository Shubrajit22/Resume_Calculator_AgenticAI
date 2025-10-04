import pdfplumber
import os
import google.generativeai as genai
import json
from dotenv import load_dotenv

def configure_api():
    """Loads environment variables and configures the Generative AI API."""
    load_dotenv()
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not found in .env file.")
    genai.configure(api_key=api_key)
    print("✅ API configured successfully.")

def find_best_model():
    """Finds the best available model from a preferred list."""
    # ADDED: A prioritized list of models to choose from.
    preferred_models = [
        'gemini-2.5-pro',
      'gemini-2.5-flash',
    'gemini-pro-latest',
    'gemini-flash-latest',
    ]
    
    print("\n🔎 Searching for the best available model...")
    
    available_models = [
        m.name.split('/')[-1] for m in genai.list_models() 
        if 'generateContent' in m.supported_generation_methods
    ]
    
    for model_name in preferred_models:
        if model_name in available_models:
            print(f"✅ Found and selected model: {model_name}")
            return model_name
            
    raise ValueError(
        "Could not find any of the preferred models. Please check your API key and project permissions."
        f"\nAvailable models: {available_models}"
    )

def extract_text_from_pdf(file_path):
    """Extracts text from a given PDF file."""
    text = ""
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text.strip()

# MODIFIED: The function now accepts the model name as a parameter.
def score_resume_with_ai(resume_text, job_description, model_name):
    """Scores a resume against a job description using a specified AI model."""
    prompt = f"""
You are an expert AI Resume Scoring Agent. Your task is to analyze a resume against a job description and provide a score.

**Instructions:**
1.  Compare the resume with the job description.
2.  Score the resume on a scale from 0 to 100 based on the alignment of skills, experience, and projects.
3.  Provide a weighted breakdown of the score: Skills Match (50%), Experience (30%), and Projects (20%).
4.  Return ONLY a valid JSON object in the specified format. Do not include any other text or explanations outside the JSON structure.

**Job Description:**
---
{job_description}
---

**Resume:**
---
{resume_text}
---

**Required JSON Format:**
{{
  "score": <number>,
  "skills_score": <number>,
  "experience_score": <number>,
  "projects_score": <number>,
  "explanation": "<short summary of the resume's fit>"
}}
    """

    model = genai.GenerativeModel(model_name)
    response = model.generate_content(prompt)
    
    cleaned_json = response.text.strip().replace("```json", "").replace("```", "")
    
    return json.loads(cleaned_json)

if __name__ == "__main__":
    try:
        # --- Main Execution Logic ---
        # 1. Setup API
        configure_api()
        
        # 2. Find the best model automatically
        selected_model = find_best_model()

        # 3. Extract text from resume
        print("\n📄 Extracting text from resume.pdf...")
        resume_text = extract_text_from_pdf("Binit.pdf")
        print("✅ Resume text extracted.")

        jd = """We are hiring a Python Backend Engineer with 3+ years of experience. 
        Must have Flask, REST API development, and strong project experience."""

        # 4. Score the resume with the selected model
        print("\n🤖 Scoring resume against job description...")
        result = score_resume_with_ai(resume_text, jd, selected_model)
        print("✅ Scoring complete.")
        
        # 5. Print the report
        print("\n\n--- Resume Analysis Report ---")
        print(f"Overall Score: {result.get('score', 'N/A')}/100")
        print("------------------------------")
        print("Breakdown:")
        print(f"  - Skills Match:     {result.get('skills_score', 'N/A')}/50")
        print(f"  - Experience Match: {result.get('experience_score', 'N/A')}/30")
        print(f"  - Projects Match:   {result.get('projects_score', 'N/A')}/20")
        print("------------------------------")
        print(f"Summary: {result.get('explanation', 'No explanation provided.')}")
        print("------------------------------")

    except FileNotFoundError:
        print("\n❌ Error: The file 'resume.pdf' was not found. Please make sure it's in the same directory.")
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")