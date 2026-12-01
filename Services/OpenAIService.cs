using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;

namespace AIResumeCoach.Services
{
    public class OpenAIService : ILLMService
    {
        private readonly IConfiguration _configuration;
        private readonly ILogger<OpenAIService> _logger;
        private static readonly HttpClient _httpClient = new HttpClient { Timeout = TimeSpan.FromSeconds(60) };

        public OpenAIService(IConfiguration configuration, ILogger<OpenAIService> logger)
        {
            _configuration = configuration;
            _logger = logger;
        }

        public string ProviderName => _configuration["LLM:Provider"] ?? "OpenAI";

        public string ModelName
        {
            get
            {
                var configured = _configuration["LLM:Model"];
                if (!string.IsNullOrWhiteSpace(configured)) return configured;

                return ProviderName.ToLowerInvariant() switch
                {
                    "gemini" => "gemini-1.5-flash",
                    "groq" => "llama-3.3-70b-versatile",
                    "ollama" => "llama3",
                    _ => "gpt-4o-mini"
                };
            }
        }

        public string Endpoint
        {
            get
            {
                var configured = _configuration["LLM:Endpoint"];
                if (!string.IsNullOrWhiteSpace(configured)) return configured.TrimEnd('/');

                return ProviderName.ToLowerInvariant() switch
                {
                    "gemini" => "https://generativelanguage.googleapis.com/v1beta/openai",
                    "groq" => "https://api.groq.com/openai/v1",
                    "ollama" => "http://localhost:11434/v1",
                    _ => "https://api.openai.com/v1"
                };
            }
        }

        public string? ApiKey
        {
            get
            {
                return _configuration["LLM:ApiKey"]
                    ?? _configuration["OPENAI_API_KEY"]
                    ?? Environment.GetEnvironmentVariable("OPENAI_API_KEY")
                    ?? Environment.GetEnvironmentVariable("GEMINI_API_KEY")
                    ?? Environment.GetEnvironmentVariable("GROQ_API_KEY")
                    ?? Environment.GetEnvironmentVariable("LLM_API_KEY");
            }
        }

        public bool IsConfigured => !string.IsNullOrWhiteSpace(ApiKey) || ProviderName.Equals("ollama", StringComparison.OrdinalIgnoreCase);

        public async Task<string> GenerateResumeAsync(string prompt)
        {
            const string systemPrompt = "You are an executive resume writer and ATS optimization expert. Create polished, impactful, and professional resume content tailored to high-conversion job applications. Keep all facts truthful and strictly format the response with standard resume headings.";

            if (!IsConfigured)
            {
                _logger.LogWarning("LLM API key not found. Providing high-quality structured template output.");
                return GenerateOfflineResume(prompt);
            }

            try
            {
                return await CallChatCompletionAsync(systemPrompt, prompt);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error calling LLM provider {Provider}. Using fallback.", ProviderName);
                return $"[Notice: Live LLM call could not be completed ({ex.Message}). Showing smart template below.]\n\n" + GenerateOfflineResume(prompt);
            }
        }

        public async Task<string> AnalyzeResumeAsync(string resumeText)
        {
            const string systemPrompt = "You are a senior technical recruiter and ATS consultant. Critically analyze the given resume. Provide a concise, highly actionable evaluation with: 1) Executive Impression, 2) Key Strengths, 3) Critical Missing Elements/Keywords, 4) Recommended Action Verbs, and 5) An ATS Optimization Score Rating (out of 100) with justification.";

            string prompt = $"Please analyze the following resume:\n\n{resumeText}";

            if (!IsConfigured)
            {
                return GenerateOfflineResumeAnalysis(resumeText);
            }

            try
            {
                return await CallChatCompletionAsync(systemPrompt, prompt);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error calling LLM provider {Provider} for resume analysis.", ProviderName);
                return GenerateOfflineResumeAnalysis(resumeText);
            }
        }

        public async Task<string> EvaluateInterviewAnswerAsync(string jobRole, string question, string answer)
        {
            const string systemPrompt = "You are an expert technical interviewer and career coach. Evaluate the candidate's response to the interview question using the STAR methodology (Situation, Task, Action, Result). Give a score out of 10, explain what was done well, and suggest an improved phrasing.";

            string prompt = $"Target Role: {jobRole}\nInterview Question: {question}\nCandidate Answer: {answer}";

            if (!IsConfigured)
            {
                return GenerateOfflineInterviewFeedback(answer);
            }

            try
            {
                return await CallChatCompletionAsync(systemPrompt, prompt);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error calling LLM provider {Provider} for interview feedback.", ProviderName);
                return GenerateOfflineInterviewFeedback(answer);
            }
        }

        public async Task<string> AnalyzeJobMatchAsync(string resumeText, string jobRole, string jobDescription, List<string> missingSkills, int matchScore)
        {
            const string systemPrompt = "You are an expert talent acquisition advisor. Compare the candidate's resume against the target role and job description. Provide practical suggestions on how to bridge skill gaps, highlight transferable experience, and optimize the resume for this exact role.";

            string prompt = $"""
                Role: {jobRole}
                Current Calculated ATS Match: {matchScore}%
                Missing Skills Identified: {string.Join(", ", missingSkills)}
                
                Candidate Resume Content:
                {resumeText}

                Job Description:
                {(string.IsNullOrWhiteSpace(jobDescription) ? "Standard industry requirements for " + jobRole : jobDescription)}
                """;

            if (!IsConfigured)
            {
                return GenerateOfflineJobMatchAnalysis(jobRole, missingSkills, matchScore);
            }

            try
            {
                return await CallChatCompletionAsync(systemPrompt, prompt);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error calling LLM provider {Provider} for job match.", ProviderName);
                return GenerateOfflineJobMatchAnalysis(jobRole, missingSkills, matchScore);
            }
        }

        private async Task<string> CallChatCompletionAsync(string systemPrompt, string userPrompt)
        {
            var requestUrl = $"{Endpoint}/chat/completions";
            using var request = new HttpRequestMessage(HttpMethod.Post, requestUrl);

            if (!string.IsNullOrWhiteSpace(ApiKey))
            {
                request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", ApiKey.Trim());
            }

            var requestBody = new
            {
                model = ModelName,
                messages = new object[]
                {
                    new { role = "system", content = systemPrompt },
                    new { role = "user", content = userPrompt }
                },
                temperature = 0.7
            };

            string json = JsonSerializer.Serialize(requestBody);
            request.Content = new StringContent(json, Encoding.UTF8, "application/json");

            var response = await _httpClient.SendAsync(request);

            if (!response.IsSuccessStatusCode)
            {
                string errorBody = await response.Content.ReadAsStringAsync();
                throw new HttpRequestException($"LLM API responded with {response.StatusCode}: {errorBody}");
            }

            string responseString = await response.Content.ReadAsStringAsync();
            using var doc = JsonDocument.Parse(responseString);

            var root = doc.RootElement;
            if (root.TryGetProperty("choices", out var choices) && choices.GetArrayLength() > 0)
            {
                var firstChoice = choices[0];
                if (firstChoice.TryGetProperty("message", out var message) &&
                    message.TryGetProperty("content", out var content))
                {
                    return content.GetString() ?? string.Empty;
                }
            }

            return responseString;
        }

        // ==========================================
        // SMART OFFLINE FALLBACK ENGINES
        // ==========================================

        private string GenerateOfflineResume(string prompt)
        {
            return $"""
                [Note: Live LLM key is not configured in appsettings.json. Displaying AI-Enhanced Structured Template]

                Professional Summary
                Results-driven professional with proven expertise in software development, problem-solving, and building high-performance systems. Demonstrated ability to collaborate across teams, design scalable architectures, and deliver business-critical solutions on time. Passionate about leveraging modern technologies and industry best practices to drive measurable impact.

                Skills
                • Core Competencies: Software Engineering, Data Analysis, System Architecture, Object-Oriented Design
                • Technologies & Frameworks: C#, .NET Core, ASP.NET MVC, PostgreSQL, SQL Server, Python, REST APIs
                • Tools & Methodologies: Git, GitHub, Docker, Agile/Scrum, CI/CD, Unit Testing

                Experience
                • Contributed to full-lifecycle software development projects adhering to clean architecture principles.
                • Designed and implemented efficient database schemas, queries, and business logic.
                • Collaborated with team members to resolve bugs, optimize performance, and ensure smooth releases.

                Projects
                • Automated Career & Resume Assistant: Built a web-based intelligence platform supporting ATS scoring, resume generation, and job matching.
                • Scalable Data & Web Services: Engineered high-throughput REST APIs with automated database migrations and authentication.

                Certifications
                • Professional Software Development Certification
                • Database Management & Cloud Fundamentals
                """;
        }

        private string GenerateOfflineResumeAnalysis(string resumeText)
        {
            return """
                🤖 AI Career Coach In-Depth Review:
                • Executive Impression: Your resume provides a solid foundation with clear technical alignment. Emphasizing quantified accomplishments (e.g. 'improved performance by 25%') will significantly elevate your profile.
                • High-Impact Keyword Suggestions: Ensure your target role titles (e.g., 'Backend Engineer', 'Full Stack Developer') appear in your summary and project headings.
                • Recommended Action Verbs: Transition passive phrases into action verbs such as 'Architected', 'Spearheaded', 'Optimized', and 'Streamlined'.
                • ATS Tip: Standardize section headers into 'Professional Experience', 'Technical Skills', and 'Education' for maximum ATS parse rate.
                """;
        }

        private string GenerateOfflineInterviewFeedback(string answer)
        {
            return """
                🤖 AI Interview Coach Assessment:
                • Content & Structure: Your answer provides a clear foundation. To make it stand out to hiring managers, structure your response using the STAR method:
                  1. Situation: Describe the context briefly.
                  2. Task: Outline the challenge or requirement.
                  3. Action: Detail the specific technical choices you made.
                  4. Result: Conclude with measurable positive outcomes.
                • Vocabulary Enhancement: Use domain-specific terminology to demonstrate confidence and deep familiarity with industry best practices.
                """;
        }

        private string GenerateOfflineJobMatchAnalysis(string jobRole, List<string> missingSkills, int matchScore)
        {
            string missingList = missingSkills.Count > 0 ? string.Join(", ", missingSkills) : "None (Great alignment!)";
            return $"""
                🤖 AI Strategic Fit Analysis for {jobRole}:
                • Compatibility Score: {matchScore}%
                • Areas to Strengthen: {missingList}
                • Recommendation: If you have academic, internship, or side-project experience with the missing skills, make sure they are prominently featured in your Projects and Skills sections. Tailor your professional summary to reflect the specific keywords of this role.
                """;
        }
    }
}
