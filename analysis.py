from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

CSV_NAME = "survey_results.csv"
OUTPUT_DIR = Path("outputs")


def ensure_dataset(csv_path: Path) -> pd.DataFrame:
    """
    If survey_results.csv doesn't exist, create a small demo dataset.
    This makes the project reproducible for recruiters.
    """
    if not csv_path.exists():
        df = pd.DataFrame([
            {
                "respondent_id": 1,
                "favorite_game": "Brawl Stars",
                "How often do you play mobile games?": "Daily",
                "What motivates you to keep playing Brawl Stars?": "Progression/Rewards",
                "What usually makes you stop playing a mobile game?": "Too grindy",
                "fun_score": 8,
                "frustration_score": 3,
                "session_minutes": 24
            },
            {
                "respondent_id": 2,
                "favorite_game": "Clash Royale",
                "How often do you play mobile games?": "A few times a week",
                "What motivates you to keep playing Brawl Stars?": "Friends/Team",
                "What usually makes you stop playing a mobile game?": "Pay-to-win",
                "fun_score": 6,
                "frustration_score": 6,
                "session_minutes": 18
            },
            {
                "respondent_id": 3,
                "favorite_game": "Clash of Clans",
                "How often do you play mobile games?": "Daily",
                "What motivates you to keep playing Brawl Stars?": "Competition/Ranking",
                "What usually makes you stop playing a mobile game?": "Repetitive",
                "fun_score": 9,
                "frustration_score": 2,
                "session_minutes": 35
            },
            {
                "respondent_id": 4,
                "favorite_game": "Brawl Stars",
                "How often do you play mobile games?": "Rarely",
                "What motivates you to keep playing Brawl Stars?": "New Content/Updates",
                "What usually makes you stop playing a mobile game?": "Boring/poor fit",
                "fun_score": 5,
                "frustration_score": 7,
                "session_minutes": 10
            },
            {
                "respondent_id": 5,
                "favorite_game": "Brawl Stars",
                "How often do you play mobile games?": "Daily",
                "What motivates you to keep playing Brawl Stars?": "Progression/Rewards",
                "What usually makes you stop playing a mobile game?": "Toxic community",
                "fun_score": 7,
                "frustration_score": 4,
                "session_minutes": 28
            },
        ])

        df.to_csv(csv_path, index=False)
        print("survey_results.csv not found -> created demo dataset")
        return df

    return pd.read_csv(csv_path)


def barplot_counts(df: pd.DataFrame, column: str, title: str, filename: str):
    counts = df[column].value_counts()

    plt.figure()
    counts.plot(kind="bar")
    plt.title(title)
    plt.xlabel(column)
    plt.ylabel("Count")
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / filename, dpi=200)
    plt.close()


def player_segmentation(df: pd.DataFrame):

    features = df[["fun_score", "frustration_score", "session_minutes"]]

    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    kmeans = KMeans(n_clusters=3, random_state=42)
    df["segment"] = kmeans.fit_predict(scaled)

    plt.figure()

    plt.scatter(
        df["fun_score"],
        df["session_minutes"],
        c=df["segment"]
    )

    plt.xlabel("Fun Score")
    plt.ylabel("Session Length")
    plt.title("Player Segmentation (KMeans)")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "player_segments.png", dpi=200)
    plt.close()


def engagement_map(df: pd.DataFrame):

    plt.figure()

    plt.scatter(
        df["fun_score"],
        df["session_minutes"]
    )

    plt.xlabel("Fun Score")
    plt.ylabel("Session Length")
    plt.title("Player Engagement Map")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "engagement_map.png", dpi=200)
    plt.close()


def main():

    OUTPUT_DIR.mkdir(exist_ok=True)

    csv_path = Path(CSV_NAME)
    df = ensure_dataset(csv_path)

    print("\nLoaded rows:", len(df))
    print(df.head())

    barplot_counts(
        df,
        "How often do you play mobile games?",
        "Mobile Game Play Frequency",
        "play_frequency.png"
    )

    barplot_counts(
        df,
        "What motivates you to keep playing Brawl Stars?",
        "Player Motivation Drivers",
        "motivation_drivers.png"
    )

    barplot_counts(
        df,
        "What usually makes you stop playing a mobile game?",
        "Churn Drivers",
        "churn_drivers.png"
    )

    player_segmentation(df)

    engagement_map(df)

    print("\n--- Research Insights ---")

    print("\nTop Play Frequency:")
    print(df["How often do you play mobile games?"].value_counts().head(3))

    print("\nTop Motivation Drivers:")
    print(df["What motivates you to keep playing Brawl Stars?"].value_counts().head(3))

    print("\nTop Churn Drivers:")
    print(df["What usually makes you stop playing a mobile game?"].value_counts().head(3))

    avg_session = df["session_minutes"].mean()

    print(f"\nAverage Session Length: {avg_session:.1f} minutes")

    at_risk = df[df["frustration_score"] >= 6]

    print(f"Players at risk of churn: {len(at_risk)}")

    print("\nCharts saved in outputs/ folder")


if __name__ == "__main__":
    main()
