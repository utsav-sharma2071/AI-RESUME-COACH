namespace AIResumeCoach.Services
{
    public interface ILLMService
    {
        bool IsConfigured { get; }
        string ProviderName { get; }
        string ModelName { get; }
        Task<string> GenerateResumeAsync(string prompt);
        Task<string> AnalyzeResumeAsync(string resumeText);
        Task<string> EvaluateInterviewAnswerAsync(string jobRole, string question, string answer);
        Task<string> AnalyzeJobMatchAsync(string resumeText, string jobRole, string jobDescription, List<string> missingSkills, int matchScore);
    }
}
