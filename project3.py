import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("===================================")
print("     AI CAREER RECOMMENDATION")
print("===================================")

# Career dataset
careers = {
    "Career": [
        "AI Engineer",
        "Data Scientist",
        "Web Developer",
        "Java Developer",
        "Data Analyst",
        "Cyber Security Analyst"
    ],

    "Skills": [
        "python machine learning deep learning",
        "python sql statistics data analysis",
        "html css javascript react",
        "java sql spring programming",
        "python sql excel statistics",
        "linux networking security python"
    ]
}

df = pd.DataFrame(careers)

# User input
print("\nEnter your 3 skills:")

user_skills = []

for i in range(3):
    skill = input(f"Skill {i+1}: ")
    user_skills.append(skill)

user_input = " ".join(user_skills)

# TF-IDF
vectorizer = TfidfVectorizer()

vectors = vectorizer.fit_transform(
    [user_input] + df["Skills"].tolist()
)

# Similarity calculation
similarity = cosine_similarity(
    vectors[0:1],
    vectors[1:]
)[0]

df["Score"] = similarity

# Sorting recommendations
df = df.sort_values(
    by="Score",
    ascending=False
)

# Display results
print("\nYOUR TOP 3 RECOMMENDATIONS")

for i, row in enumerate(df.head(3).itertuples(), 1):

    print("\n", i, row.Career)
    print("Match Score:", round(row.Score * 100, 2), "%")

print("\nThank You!")