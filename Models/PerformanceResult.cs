using System.ComponentModel.DataAnnotations;

namespace AIResumeCoach.Models
{
    public class PerformanceResult
    {
        [Key]
        public int Id { get; set; }

        // Logged-in user's Identity ID
        [Required]
        public string UserId { get; set; } = string.Empty;

        // User's name
        public string UserName { get; set; } = string.Empty;

        // Scores
        public int ResumeScore { get; set; }

        public int JobMatchScore { get; set; }

        public int InterviewScore { get; set; }

        public int CodingScore { get; set; }

        // Overall calculated score
        public int OverallScore { get; set; }

        // Date of performance
        public DateTime CreatedAt { get; set; } = DateTime.Now;
    }
}