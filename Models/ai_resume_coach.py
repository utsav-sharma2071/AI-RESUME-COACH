"""
AI Resume Coach - Core Intelligence & Analysis Engine (Python Implementation)
----------------------------------------------------------------------------
Contains the end-to-end logic corresponding to the ASP.NET Core AIResumeCoach:
1. PDF & Text Extraction
2. ATS Resume Scoring & Section Analyzer
3. Role-Based Job Match & Skill Gap Analysis
4. Multi-Provider LLM Integration (OpenAI, Gemini, Groq, Ollama)
5. AI Resume Content Generator
6. AI Interview Answer Coach (STAR Methodology)
7. Mock Interview & Coding Scoring Engine
8. Candidate Performance Analytics
"""

import os
import re
import json
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any

# ============================================================================
# 1. PDF / TEXT EXTRACTION
# ============================================================================

def extract_text_from_pdf(file_path: str) -> str:
    """Extracts raw text from a PDF file using pypdf/pymupdf if installed, 
    otherwise falls back to basic binary text stream extraction."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    # Try pypdf
    try:
        from pypdf import PdfReader
        reader = PdfReader(file_path)
        text = "\n".join([page.extract_text() or "" for page in reader.pages])
        if text.strip():
            return text.strip()
    except ImportError:
        pass

    # Try fitz (PyMuPDF)
    try:
        import fitz
        doc = fitz.open(file_path)
        text = "\n".join([page.get_text() for page in doc])
        if text.strip():
            return text.strip()
    except ImportError:
        pass

    # Fallback heuristic: Read printable text blocks
    try:
        with open(file_path, "rb") as f:
            content = f.read().decode("latin-1", errors="ignore")
            # Extract printable ascii words
            words = re.findall(r"[A-Za-z0-9@\.\-\+/]{2,}", content)
            return " ".join(words)
    except Exception as e:
        return f"[Error reading PDF: {e}]"


# ============================================================================
# 2. ATS SCORING & SECTION ANALYZER
# ============================================================================

ATS_KEYWORDS = [
    "c#", ".net", "asp.net", "sql", "python", "java", "javascript",
    "html", "css", "azure", "git", "github", "api", "mvc",
    "entity framework", "machine learning", "data", "excel", "power bi"
]

ATS_SECTIONS = [
    "education", "skills", "experience", "projects", "certifications"
]

ACTION_WORDS = [
    "developed", "created", "implemented", "designed", "managed",
    "analyzed", "built", "improved", "tested", "develop", "spearheaded",
    "architected", "optimized", "streamlined"
]

@dataclass
class ATSAnalysisResult:
    score: int
    strengths: List[str]
    improvements: List[str]
    detected_sections: List[str]
    detected_keywords: List[str]
    detected_action_words: List[str]
    word_count: int

def calculate_ats_score(resume_text: str) -> ATSAnalysisResult:
    """Calculates ATS Resume score (0-100) and identifies strengths and improvements
    strictly aligning with the AIResumeCoach core scoring specification."""
    if not resume_text or len(resume_text.strip()) < 50:
        return ATSAnalysisResult(
            score=0,
            strengths=[],
            improvements=["Resume content is too short. Please provide a complete resume."],
            detected_sections=[],
            detected_keywords=[],
            detected_action_words=[],
            word_count=len(resume_text.split()) if resume_text else 0
        )

    resume_clean = resume_text.strip()
    lower_resume = resume_clean.lower()
    score = 0

    # 1. Length scoring
    text_len = len(resume_clean)
    if text_len >= 300:
        score += 10
    if text_len >= 700:
        score += 5
    if text_len >= 1200:
        score += 5

    # 2. Contact details
    if "@" in lower_resume:
        score += 5
    if re.search(r"\b\d{10}\b", resume_clean) or re.search(r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b", resume_clean):
        score += 5

    # 3. Sections detected
    detected_sections = [sec for sec in ATS_SECTIONS if sec in lower_resume]
    score += len(detected_sections) * 5

    # 4. Keywords detected
    detected_keywords = [kw for kw in ATS_KEYWORDS if kw in lower_resume]
    if len(detected_keywords) >= 3:
        score += 5
    if len(detected_keywords) >= 6:
        score += 5

    # 5. Action words detected
    detected_actions = [aw for aw in ACTION_WORDS if aw in lower_resume]
    if len(detected_actions) >= 2:
        score += 5

    # Cap score at 100
    score = min(score, 100)

    # Strengths
    strengths = []
    if len(detected_sections) >= 4:
        strengths.append("Resume contains core professional sections.")
    if len(detected_keywords) >= 5:
        strengths.append(f"Strong technical keyword coverage ({len(detected_keywords)} identified).")
    if "experience" in lower_resume:
        strengths.append("Work or internship experience is clearly highlighted.")
    if "projects" in lower_resume:
        strengths.append("Academic or personal projects are documented.")
    if "education" in lower_resume:
        strengths.append("Educational credentials are included.")
    if not strengths:
        strengths.append("Basic resume content detected. Ready for further enrichment.")

    # Improvements
    improvements = []
    if text_len < 500:
        improvements.append("Expand on your achievements and responsibilities to provide deeper context.")
    if "experience" not in lower_resume:
        improvements.append("Add work, freelance, or internship experience.")
    if "projects" not in lower_resume:
        improvements.append("Add relevant technical or academic projects.")
    if "skills" not in lower_resume:
        improvements.append("Add a dedicated, bulleted Technical Skills section.")
    if len(detected_keywords) < 5:
        improvements.append("Integrate more role-relevant industry keywords.")
    if len(detected_actions) < 2:
        improvements.append("Utilize stronger action verbs (e.g., Developed, Designed, Architected).")
    if not improvements:
        improvements.append("Resume has solid coverage. Continue refining with quantifiable metrics (e.g. % improvements, $ savings).")

    return ATSAnalysisResult(
        score=score,
        strengths=strengths,
        improvements=improvements,
        detected_sections=detected_sections,
        detected_keywords=detected_keywords,
        detected_action_words=detected_actions,
        word_count=len(resume_clean.split())
    )


# ============================================================================
# 3. ROLE-BASED JOB MATCH & GAP ANALYSIS
# ============================================================================

ROLE_SKILLS_CATALOG = {
    "software developer": [
        "c#", ".net", "asp.net", "java", "python", "sql", "api", "git", "github", "mvc", "oop", "javascript"
    ],
    "software engineer": [
        "c#", ".net", "java", "python", "sql", "api", "git", "github", "oop", "javascript"
    ],
    "data analyst": [
        "sql", "excel", "power bi", "python", "data analysis", "statistics", "tableau", "data visualization"
    ],
    "business analyst": [
        "excel", "power bi", "sql", "business analysis", "requirements", "jira", "agile", "data analysis"
    ],
    "ml engineer": [
        "python", "machine learning", "data science", "sql", "tensorflow", "pytorch", "scikit-learn", "pandas", "numpy"
    ],
    "machine learning engineer": [
        "python", "machine learning", "data science", "sql", "tensorflow", "pytorch", "scikit-learn", "pandas", "numpy"
    ],
    "frontend developer": [
        "html", "css", "javascript", "react", "angular", "typescript", "bootstrap"
    ],
    "backend developer": [
        "c#", ".net", "asp.net", "java", "python", "sql", "api", "rest api", "database"
    ],
    "full stack developer": [
        "html", "css", "javascript", "react", "angular", "c#", ".net", "sql", "api", "git"
    ],
    "devops engineer": [
        "azure", "aws", "docker", "kubernetes", "git", "jenkins", "ci/cd", "linux"
    ],
    "qa engineer": [
        "testing", "selenium", "java", "sql", "api", "jira", "automation", "manual testing"
    ]
}

DEFAULT_SKILLS = [
    "sql", "python", "java", "c#", ".net", "javascript", "html", "css",
    "excel", "power bi", "azure", "git", "api"
]

@dataclass
class JobMatchResult:
    job_role: str
    match_score: int
    matching_skills: List[str]
    missing_skills: List[str]
    suggestions: List[str]

def match_job(resume_text: str, job_role: str, job_description: str = "") -> JobMatchResult:
    """Matches a resume against target job role and description."""
    lower_resume = resume_text.lower()
    role_norm = job_role.strip().lower()
    jd_norm = (job_description or "").lower()

    # Determine skills for role
    selected_skills = []
    for key, skills in ROLE_SKILLS_CATALOG.items():
        if key in role_norm:
            selected_skills = skills
            break
    if not selected_skills:
        selected_skills = DEFAULT_SKILLS

    # Filter with JD if provided
    required_skills = [
        skill for skill in selected_skills 
        if not jd_norm or skill in jd_norm
    ]
    if not required_skills:
        required_skills = selected_skills

    # Match skills against resume
    matching_skills = [s for s in required_skills if s in lower_resume]
    missing_skills = [s for s in required_skills if s not in lower_resume]

    total = len(matching_skills) + len(missing_skills)
    match_score = (len(matching_skills) * 100 // total) if total > 0 else 0

    suggestions = []
    if missing_skills:
        suggestions.append(f"Consider acquiring or explicitly showcasing experience with: {', '.join(missing_skills)}.")
    if match_score >= 80:
        suggestions.append("Your profile has exceptionally strong alignment with this role.")
    elif match_score >= 60:
        suggestions.append("Good match overall. Emphasize your key strengths to stand out.")
    else:
        suggestions.append("Target role demands specific domain skills that are not yet prominently featured.")

    return JobMatchResult(
        job_role=job_role,
        match_score=match_score,
        matching_skills=matching_skills,
        missing_skills=missing_skills,
        suggestions=suggestions
    )


# ============================================================================
# 4. UNIVERSAL LLM CLIENT (OpenAI / Gemini / Groq / Ollama / Fallback)
# ============================================================================

class LLMClient:
    """Multi-provider LLM Client with built-in smart offline template engine."""

    def __init__(
        self,
        provider: str = "OpenAI",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        endpoint: Optional[str] = None
    ):
        self.provider = provider or "OpenAI"
        self.api_key = (
            api_key 
            or os.environ.get("OPENAI_API_KEY") 
            or os.environ.get("GEMINI_API_KEY") 
            or os.environ.get("GROQ_API_KEY")
            or os.environ.get("LLM_API_KEY")
        )
        self.endpoint = (endpoint or self._default_endpoint()).rstrip("/")
        self.model = model or self._default_model()

    def _default_endpoint(self) -> str:
        p = self.provider.lower()
        if p == "gemini":
            return "https://generativelanguage.googleapis.com/v1beta/openai"
        elif p == "groq":
            return "https://api.groq.com/openai/v1"
        elif p == "ollama":
            return "http://localhost:11434/v1"
        return "https://api.openai.com/v1"

    def _default_model(self) -> str:
        p = self.provider.lower()
        if p == "gemini":
            return "gemini-1.5-flash"
        elif p == "groq":
            return "llama-3.3-70b-versatile"
        elif p == "ollama":
            return "llama3"
        return "gpt-4o-mini"

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key) or self.provider.lower() == "ollama"

    def chat_completion(self, system_prompt: str, user_prompt: str) -> str:
        """Sends chat completion request to standard OpenAI-compatible endpoint."""
        if not self.is_configured:
            return self._fallback_chat(system_prompt, user_prompt)

        url = f"{self.endpoint}/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": 0.7
        }

        headers = {
            "Content-Type": "application/json"
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key.strip()}"

        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"]
        except Exception as e:
            return f"[Notice: Live LLM call failed ({e}). Showing template below:]\n\n" + self._fallback_chat(system_prompt, user_prompt)

    def _fallback_chat(self, system_prompt: str, user_prompt: str) -> str:
        """Returns structured intelligent fallback output when API key is not present."""
        if "resume writer" in system_prompt.lower():
            return """[Smart Offline AI Template - Configure LLM API Key in appsettings.json or OPENAI_API_KEY for live responses]

Professional Summary
Results-driven software engineering professional with a strong foundation in modern web frameworks, relational databases, and system design. Proven track record of translating complex requirements into maintainable, scalable architectures while ensuring high performance and code quality.

Skills
• Core Technical Competencies: C#, .NET Core, ASP.NET MVC, Python, SQL, RESTful APIs, Git, PostgreSQL
• Architecture & Practices: Object-Oriented Programming, MVC Architecture, Agile Methodologies, CI/CD, Unit Testing

Experience
• Designed and developed modular software components adhering to clean architecture and industry standards.
• Streamlined data processing workflows and optimized database queries, reducing latency and boosting responsiveness.
• Collaborated in cross-functional team environments to deliver high-priority user stories on schedule.

Projects
• AI Resume Coach & Career Analytics Platform: Built full-stack system with ATS scoring, job role matching, and interview evaluation.
• High-Performance Data Processing Services: Engineered secure backend services handling real-time data ingestion and reporting.

Certifications
• Professional Software Developer Certification
• Cloud & Database Management Fundamentals"""

        elif "recruiter" in system_prompt.lower() or "analyze" in system_prompt.lower():
            return """🤖 AI Career Coach In-Depth Review:
• Executive Impression: Strong core foundation with relevant technical terminology. Focus on emphasizing quantifiable metrics to make bullet points memorable.
• High-Impact Keywords: Add specific target role keywords (e.g. 'Backend Engineer', 'Full Stack Developer') to summary and project headers.
• Recommended Action Verbs: Replace passive phrasing with verbs like 'Spearheaded', 'Architected', 'Optimized', and 'Streamlined'.
• ATS Tip: Keep section headers standardized (Professional Summary, Experience, Technical Skills, Education)."""

        elif "interview" in system_prompt.lower():
            return """🤖 AI Interview Coach Assessment (STAR Method):
• Score: 8.5 / 10
• Assessment: Good foundational response with clear technical direction.
• Recommended STAR Structuring:
  - Situation: State the business context concisely.
  - Task: Outline your direct responsibility.
  - Action: Detail the specific architectural or programming choices made.
  - Result: Conclude with measurable positive outcomes (e.g., latency dropped by 30%)."""

        return "AI analysis completed successfully. Provide API key for live custom model completions."

    # High-level helper methods
    def generate_resume(self, info: Dict[str, Any]) -> str:
        system_prompt = "You are an executive resume writer and ATS optimization expert. Create polished, concise, impactful resume content."
        user_prompt = f"""Name: {info.get('name', 'Candidate')}
Degree: {info.get('degree', '')} | Domain: {info.get('domain', '')} | College: {info.get('college', '')}
Summary: {info.get('summary', '')}
Skills: {info.get('skills', '')}
Experience: {info.get('experience', '')}
Projects: {info.get('projects', '')}
Certifications: {info.get('certifications', '')}

Generate improved resume content with headings:
Professional Summary
Skills
Experience
Projects
Certifications"""
        return self.chat_completion(system_prompt, user_prompt)

    def evaluate_interview_answer(self, job_role: str, question: str, answer: str) -> str:
        system_prompt = "You are an expert technical interviewer and career coach. Evaluate candidate answers using the STAR methodology."
        user_prompt = f"Role: {job_role}\nQuestion: {question}\nCandidate Answer: {answer}"
        return self.chat_completion(system_prompt, user_prompt)


# ============================================================================
# 5. MOCK INTERVIEW & CODING SCORING
# ============================================================================

@dataclass
class MockInterviewScore:
    interview_score: int    # 7 questions x 10 = 70 max
    coding_score: int       # 3 questions x 10 = 30 max
    total_score: int        # 100 max
    feedback_tier: str
    feedback_message: str

def evaluate_mock_interview(answers: List[str], code_passed: List[int]) -> MockInterviewScore:
    """Evaluates 7 interview answers and 3 coding challenges."""
    # Score 10 points for each non-empty, detailed answer
    interview_score = sum(10 for ans in answers[:7] if ans and len(ans.strip()) >= 20)

    # Coding: 10 points each if passed
    coding_score = sum(10 for flag in code_passed[:3] if flag == 1)

    total_score = interview_score + coding_score

    if total_score >= 90:
        tier = "Outstanding"
        msg = "Outstanding performance! You demonstrated strong technical depth, communication, and coding proficiency."
    elif total_score >= 75:
        tier = "Excellent"
        msg = "Excellent performance! Strong technical foundation. Keep polishing advanced architectural concepts."
    elif total_score >= 60:
        tier = "Good"
        msg = "Good performance! Fundamentals are solid; focus on refining edge-case problem-solving."
    elif total_score >= 40:
        tier = "Average"
        msg = "Average performance. Practice structured STAR communication and core coding patterns."
    else:
        tier = "Needs Preparation"
        msg = "Additional preparation recommended. Practice mock interviews and coding exercises regularly."

    return MockInterviewScore(
        interview_score=interview_score,
        coding_score=coding_score,
        total_score=total_score,
        feedback_tier=tier,
        feedback_message=msg
    )


# ============================================================================
# 6. CANDIDATE PERFORMANCE TRACKER
# ============================================================================

@dataclass
class CandidatePerformance:
    user_name: str
    resume_score: int = 0
    job_match_score: int = 0
    interview_score: int = 0
    coding_score: int = 0
    overall_score: int = 0
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    def compute_overall(self) -> int:
        modules = 0
        total = 0
        if self.resume_score > 0:
            total += self.resume_score
            modules += 1
        if self.job_match_score > 0:
            total += self.job_match_score
            modules += 1
        if self.interview_score > 0:
            total += self.interview_score
            modules += 1
        if self.coding_score > 0:
            # Normalize coding score out of 100
            total += (self.coding_score * 100) // 30
            modules += 1
        self.overall_score = (total // modules) if modules > 0 else 0
        return self.overall_score


# ============================================================================
# CLI DEMONSTRATION ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("AI RESUME COACH - Python Intelligence & Analytics Engine")
    print("=" * 70)

    sample_resume = """
    Jane Doe | jane.doe@example.com | 9876543210 | New York, NY
    Education: B.Tech in Computer Science, 2024
    Skills: C#, .NET Core, ASP.NET MVC, SQL, Python, JavaScript, Git, API
    Experience: Software Engineer Intern at Tech Corp. Developed REST APIs,
    optimized database queries, and implemented unit tests.
    Projects: AI Resume Coach web application with ATS parser and interview coach.
    Certifications: Azure Fundamentals, Full Stack .NET Development.
    """

    print("\n[1] Running ATS Resume Analysis...")
    ats = calculate_ats_score(sample_resume)
    print(f"-> ATS Score: {ats.score} / 100")
    print("-> Strengths:", ats.strengths)
    print("-> Suggestions for Improvement:", ats.improvements)

    print("\n[2] Running Job Match Analysis (Role: Software Developer)...")
    match = match_job(sample_resume, "Software Developer", "Required: C#, .NET, SQL, Docker, Kubernetes")
    print(f"-> Role Match Score: {match.match_score}%")
    print("-> Matching Skills:", match.matching_skills)
    print("-> Missing Skills:", match.missing_skills)

    print("\n[3] Testing LLM Generator / Evaluator...")
    llm = LLMClient()
    print(f"-> Active Provider: {llm.provider} | Model: {llm.model}")
    interview_feedback = llm.evaluate_interview_answer(
        "Software Developer",
        "Explain how dependency injection works in .NET.",
        "Dependency injection is a design pattern where dependencies are injected via constructor instead of being instantiated inside the class directly."
    )
    print("-> Interview Coach Output:\n", interview_feedback)

    print("\n[4] Mock Interview Scoring...")
    mock = evaluate_mock_interview(
        answers=["Answer 1 with solid detail", "Answer 2 with solid detail", "Answer 3", "Answer 4", "Answer 5", "Answer 6", "Answer 7"],
        code_passed=[1, 1, 0]
    )
    print(f"-> Interview Score: {mock.interview_score}/70 | Coding Score: {mock.coding_score}/30 | Total: {mock.total_score}/100")
    print(f"-> Result Tier: {mock.feedback_tier}")

    print("\n[5] Overall Performance Tracking...")
    perf = CandidatePerformance(
        user_name="Jane Doe",
        resume_score=ats.score,
        job_match_score=match.match_score,
        interview_score=mock.interview_score,
        coding_score=mock.coding_score
    )
    perf.compute_overall()
    print(f"-> Overall Candidate Score: {perf.overall_score}%")
    print("=" * 70)
    print("All modules executed successfully!")
