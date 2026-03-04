from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

CSV_PATH = Path("survey_results.csv")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)

# --- 1) Dataset load / create demo ---
if not CSV_PATH.exists():
    df = pd.DataFrame([
        {
            "respondent_id": 1,
            "favorite_game": "Brawl Stars",
            "How often do you play mobile games?": "Daily",
            "What motivates you to keep playing Brawl Stars?": "Competition",
            "What usually makes you stop playing a mobile game?": "Pay-to-win",
            "fun_score": 8,
            "frustration_score": 3,
            "session_minutes": 24,
            "spend_level": "Low",
            "region": "EU",
        },
        {
            "respondent_id": 2,
            "favorite_game": "Clash Royale",
            "How often do you play mobile games?": "A few times a week",
            "What motivates you to keep playing Brawl Stars?": "Progression",
            "What usually makes you stop playing a mobile game?": "Too grindy",
            "fun_score": 6,
            "frustration_score": 6,
            "session_minutes": 18,
            "spend_level": "Mid",
            "region": "NA",
        },
        {
            "respondent_id": 3,
            "favorite_game": "Clash of Clans",
            "How often do you play mobile games?": "Daily",
            "What motivates you to keep playing Brawl Stars?": "Social / Friends",
            "What usually makes you stop playing a mobile game?": "Boring / repetitive",
            "fun_score": 9,
            "frustration_score": 2,
            "session_minutes": 35,
            "spend_level": "Low",
            "region": "EU",
        },
        {
            "respondent_id": 4,
            "favorite_game": "Brawl Stars",
            "How often do you play mobile games?": "Rarely",
            "What motivates you to keep playing Brawl Stars?": "Casual fun",
            "What usually makes you stop playing a mobile game?": "Toxic community",
            "fun_score": 5,
            "frustration_score": 7,
            "session_minutes": 10,
            "spend_level": "None",
            "region": "TR",
        },
        {
            "respondent_id": 5,
            "favorite_game": "Brawl Stars",
            "How often do you play mobile games?": "Daily",
            "What motivates you to keep playing Brawl Stars?": "New content / updates",
            "What usually makes you stop playing a mobile game?": "Too grindy",
            "fun_score": 7,
            "frustration_score": 4,
            "session_minutes": 28,
            "spend_level": "Mid",
            "region": "EU",
        },
    ])
    df.to_csv(CSV_PATH, index=False)
    print("survey_results.csv not found -> created a demo dataset.")
else:
    df = pd.read_csv(CSV_PATH)

print("\n--- HEAD ---")
print(df.head())

# --- 2) Quick EDA plots (save as PNG) ---
def bar_plot(series: pd.Series, title: str, filename: str):
    ax = series.value_counts().plot(kind="bar")
    plt.title(title)
    plt.xlabel("")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(OUT_DIR / filename, dpi=150)
    plt.close()

bar_plot(df["How often do you play mobile games?"], "Mobile Game Play Frequency", "play_frequency.png")
bar_plot(df["What motivates you to keep playing Brawl Stars?"], "Player Motivation Drivers", "motivation_drivers.png")
bar_plot(df["What usually makes you stop playing a mobile game?"], "Churn Drivers", "churn_drivers.png")

# --- 3) Feature engineering for segmentation ---
# Convert categorical frequency to numeric
freq_map = {
    "Daily": 4,
    "A few times a week": 3,
    "Weekly": 2,
    "Rarely": 1
}
df["play_freq_score"] = df["How often do you play mobile games?"].map(freq_map).fillna(2)

# Simple numeric features for clustering
num_cols = ["fun_score", "frustration_score", "session_minutes", "play_freq_score"]
X = df[num_cols].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- 4) K-Means segmentation ---
k = 3 if len(df) >= 6 else 2  # tiny demo safety
kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
df["segment"] = kmeans.fit_predict(X_scaled)

# Human-readable segment labels (rough heuristic)
segment_profiles = df.groupby("segment")[num_cols].mean().sort_values("session_minutes", ascending=False)
segment_name_map = {}
for seg, row in segment_profiles.iterrows():
    if row["frustration_score"] >= 6:
        segment_name_map[seg] = "Frustrated / At-risk"
    elif row["session_minutes"] >= 25 and row["fun_score"] >= 7:
        segment_name_map[seg] = "Engaged / Core"
    else:
        segment_name_map[seg] = "Casual"

df["segment_name"] = df["segment"].map(segment_name_map)

# Plot segment distribution
bar_plot(df["segment_name"], "Player Segments (K-Means)", "segments.png")

# --- 5) Churn risk model (toy) ---
# Define churn proxy label: high frustration OR "Pay-to-win" OR "Too grindy"
df["churn_label"] = (
    (df["frustration_score"] >= 6)
    | (df["What usually makes you stop playing a mobile game?"].isin(["Pay-to-win", "Too grindy"]))
).astype(int)

X_model = df[num_cols]
y = df["churn_label"]

# If dataset too small, skip training to avoid misleading metrics
model_report = "Dataset too small for reliable churn model training. Add more survey rows for robust results."
conf_mat = None

if len(df) >= 20 and y.nunique() == 2:
    X_train, X_test, y_train, y_test = train_test_split(X_model, y, test_size=0.3, random_state=42, stratify=y)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    model_report = classification_report(y_test, preds)
    conf_mat = confusion_matrix(y_test, preds)

# --- 6) Produce a short report.md ---
top_motivation = df["What motivates you to keep playing Brawl Stars?"].value_counts().head(1).index[0]
top_churn = df["What usually makes you stop playing a mobile game?"].value_counts().head(1).index[0]
avg_session = float(df["session_minutes"].mean())
risk_rate = float(df["churn_label"].mean()) * 100.0

segment_counts = df["segment_name"].value_counts()

report_lines = []
report_lines.append("# Game Player Research Summary\n")
report_lines.append("## Key Findings\n")
report_lines.append(f"- **Top motivation driver:** {top_motivation}\n")
report_lines.append(f"- **Top churn driver:** {top_churn}\n")
report_lines.append(f"- **Average session length:** {avg_session:.1f} minutes\n")
report_lines.append(f"- **Estimated at-risk (churn proxy) rate:** {risk_rate:.1f}%\n")

report_lines.append("\n## Player Segments (K-Means)\n")
for name, cnt in segment_counts.items():
    report_lines.append(f"- **{name}:** {int(cnt)} players\n")

report_lines.append("\n## Outputs\n")
report_lines.append("- `outputs/play_frequency.png`\n")
report_lines.append("- `outputs/motivation_drivers.png`\n")
report_lines.append("- `outputs/churn_drivers.png`\n")
report_lines.append("- `outputs/segments.png`\n")

report_lines.append("\n## Churn Model (Toy)\n")
report_lines.append("**Note:** This is a simple proxy model for demonstration.\n\n")
report_lines.append("```\n")
report_lines.append(model_report.strip() + "\n")
report_lines.append("```\n")

(Path("report.md")).write_text("".join(report_lines), encoding="utf-8")

print("\n--- DONE ---")
print("Saved plots to /outputs and wrote report.md")
