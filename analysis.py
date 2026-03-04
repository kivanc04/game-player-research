from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

CSV_NAME = "survey_results.csv"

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
                "What usually makes you stop playing a mobile game?": "Too grindy"
            },
            {
                "respondent_id": 2,
                "favorite_game": "Clash Royale",
                "How often do you play mobile games?": "A few times a week",
                "What motivates you to keep playing Brawl Stars?": "Friends/Team",
                "What usually makes you stop playing a mobile game?": "Pay-to-win"
            },
            {
                "respondent_id": 3,
                "favorite_game": "Clash of Clans",
                "How often do you play mobile games?": "Daily",
                "What motivates you to keep playing Brawl Stars?": "Competition/Ranking",
                "What usually makes you stop playing a mobile game?": "Repetitive"
            },
            {
                "respondent_id": 4,
                "favorite_game": "Brawl Stars",
                "How often do you play mobile games?": "Rarely",
                "What motivates you to keep playing Brawl Stars?": "New Content/Updates",
                "What usually makes you stop playing a mobile game?": "Boring/poor fit"
            },
            {
                "respondent_id": 5,
                "favorite_game": "Brawl Stars",
                "How often do you play mobile games?": "Daily",
                "What motivates you to keep playing Brawl Stars?": "Progression/Rewards",
                "What usually makes you stop playing a mobile game?": "Toxic community"
            },
        ])
        df.to_csv(csv_path, index=False)
        print("survey_results.csv not found -> created a demo dataset.")
        return df

    return pd.read_csv(csv_path)

def barplot_counts(df: pd.DataFrame, column: str, title: str, out_file: str) -> None:
    counts = df[column].value_counts(dropna=False)

    plt.figure()
    counts.plot(kind="bar")
    plt.title(title)
    plt.xlabel(column)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_file, dpi=200)
    plt.close()

def main():
    csv_path = Path(CSV_NAME)
    df = ensure_dataset(csv_path)

    print("\nLoaded rows:", len(df))
    print(df.head(), "\n")

    # Charts saved to PNG for GitHub/README
    barplot_counts(
        df,
        "How often do you play mobile games?",
        "Mobile Game Play Frequency",
        "play_frequency.png"
    )

    barplot_counts(
        df,
        "What motivates you to keep playing Brawl Stars?",
        "Player Motivation Drivers (Brawl Stars)",
        "motivation_drivers.png"
    )

    barplot_counts(
        df,
        "What usually makes you stop playing a mobile game?",
        "Churn Drivers",
        "churn_drivers.png"
    )

    # Simple text summary for recruiters
    print("Summary:")
    print("- Top play frequency:\n", df["How often do you play mobile games?"].value_counts().head(3), "\n")
    print("- Top motivation drivers:\n", df["What motivates you to keep playing Brawl Stars?"].value_counts().head(3), "\n")
    print("- Top churn drivers:\n", df["What usually makes you stop playing a mobile game?"].value_counts().head(3), "\n")

    print("Saved charts:")
    print("- play_frequency.png")
    print("- motivation_drivers.png")
    print("- churn_drivers.png")

if __name__ == "__main__":
    main()
