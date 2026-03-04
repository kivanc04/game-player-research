from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Optional: only used if available (segmentation)
try:
    from sklearn.cluster import KMeans
except Exception:
    KMeans = None  # type: ignore

CSV_NAME = "survey_results.csv"
OUTPUT_DIR = Path("outputs")

# Columns (keep these exact to avoid KeyError)
COL_FREQ = "How often do you play mobile games?"
COL_MOTIV = "What motivates you to keep playing Clash of Clans?"
COL_CHURN = "What usually makes you stop playing a mobile game?"

# Numeric columns for a tiny "toy" segmentation / churn-proxy
COL_FUN = "fun_score"
COL_FRUST = "frustration_score"
COL_SESSION = "session_minutes"
COL_SPEND = "spend_level"  # categorical but useful for summary


def ensure_dataset(csv_path: Path) -> pd.DataFrame:
    """
    If survey_results.csv doesn't exist, create a small demo dataset.
    This makes the project reproducible for recruiters.
    """
    if not csv_path.exists():
        df = pd.DataFrame(
            [
                {
                    "respondent_id": 1,
                    "favorite_game": "Clash of Clans",
                    COL_FREQ: "Daily",
                    COL_MOTIV: "Competition (Clan Wars / Leagues)",
                    COL_CHURN: "Too grindy",
                    COL_FUN: 8,
                    COL_FRUST: 3,
                    COL_SESSION: 24,
                    COL_SPEND: "Low",
                    "region": "EU",
                },
                {
                    "respondent_id": 2,
                    "favorite_game": "Clash Royale",
                    COL_FREQ: "A few times a week",
                    COL_MOTIV: "Progression (Upgrades / Goals)",
                    COL_CHURN: "Pay-to-win",
                    COL_FUN: 6,
                    COL_FRUST: 6,
                    COL_SESSION: 18,
                    COL_SPEND: "Mid",
                    "region": "NA",
                },
                {
                    "respondent_id": 3,
                    "favorite_game": "Clash of Clans",
                    COL_FREQ: "Daily",
                    COL_MOTIV: "Social (Clan / Friends)",
                    COL_CHURN: "Repetitive",
                    COL_FUN: 9,
                    COL_FRUST: 2,
                    COL_SESSION: 35,
                    COL_SPEND: "Low",
                    "region": "EU",
                },
                {
                    "respondent_id": 4,
                    "favorite_game": "Brawl Stars",
                    COL_FREQ: "Rarely",
                    COL_MOTIV: "New Content / Updates",
                    COL_CHURN: "Boring/poor fit",
                    COL_FUN: 5,
                    COL_FRUST: 7,
                    COL_SESSION: 12,
                    COL_SPEND: "None",
                    "region": "TR",
                },
                {
                    "respondent_id": 5,
                    "favorite_game": "Clash of Clans",
                    COL_FREQ: "Daily",
                    COL_MOTIV: "Progression (Upgrades / Goals)",
                    COL_CHURN: "Toxic community",
                    COL_FUN: 7,
                    COL_FRUST: 5,
                    COL_SESSION: 26,
                    COL_SPEND: "Mid",
                    "region": "EU",
                },
            ]
        )
        df.to_csv(csv_path, index=False)
        print("survey_results.csv not found -> created a demo dataset.")
        return df

    return pd.read_csv(csv_path)


def barplot_counts(df: pd.DataFrame, column: str, title: str, out_file: Path) -> None:
    counts = df[column].value_counts(dropna=False)

    plt.figure()
    counts.plot(kind="bar")
    plt.title(title)
    plt.xlabel(column)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_file, dpi=200)
    plt.close()


def churn_proxy(frustration: float, fun: float) -> float:
    """
    A tiny "proxy" churn risk score (0..1). Demo only.
    Higher frustration + lower fun => higher risk.
    """
    # clamp inputs roughly
    frustration = max(0.0, min(10.0, float(frustration)))
    fun = max(0.0, min(10.0, float(fun)))

    raw = 0.6 * (frustration / 10.0) + 0.4 * (1.0 - fun / 10.0)
    return max(0.0, min(1.0, raw))


def write_report(df: pd.DataFrame, out_path: Path, segments_note: str, risk_rate: float) -> None:
    top_freq = df[COL_FREQ].value_counts().head(1)
    top_motiv = df[COL_MOTIV].value_counts().head(1)
    top_churn = df[COL_CHURN].value_counts().head(1)
    avg_session = float(df[COL_SESSION].mean())

    lines = []
    lines.append("# Game Player Research Summary")
    lines.append("")
    lines.append("## Key Findings")
    lines.append(f"- **Top play frequency:** {top_freq.index[0]} ({int(top_freq.iloc[0])} respondents)")
    lines.append(f"- **Top motivation driver:** {top_motiv.index[0]} ({int(top_motiv.iloc[0])} respondents)")
    lines.append(f"- **Top churn driver:** {top_churn.index[0]} ({int(top_churn.iloc[0])} respondents)")
    lines.append(f"- **Average session length:** {avg_session:.1f} minutes")
    lines.append(f"- **Estimated at-risk (churn proxy) rate:** {risk_rate:.1%}")
    lines.append("")
    lines.append("## Player Segments (K-Means)")
    lines.append(segments_note)
    lines.append("")
    lines.append("## Outputs")
    lines.append("- `outputs/play_frequency.png`")
    lines.append("- `outputs/motivation_drivers.png`")
    lines.append("- `outputs/churn_drivers.png`")
    lines.append("- `outputs/segments.png`")
    lines.append("")
    lines.append("## Churn Model (Toy)")
    lines.append("**Note:** This is a simple proxy model for demonstration.")
    lines.append("")
    lines.append("> Dataset too small for reliable churn model training. Add more survey rows for robust results.")
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = Path(CSV_NAME)
    df = ensure_dataset(csv_path)

    print("\n--- HEAD ---")
    print(df.head())
    print(f"\n[{len(df)} rows x {len(df.columns)} columns]\n")

    # Charts (saved for GitHub)
    barplot_counts(df, COL_FREQ, "Mobile Game Play Frequency", OUTPUT_DIR / "play_frequency.png")
    barplot_counts(df, COL_MOTIV, "Player Motivation Drivers (Clash of Clans)", OUTPUT_DIR / "motivation_drivers.png")
    barplot_counts(df, COL_CHURN, "Churn Drivers", OUTPUT_DIR / "churn_drivers.png")

    # Churn proxy (demo)
    df["churn_risk_proxy"] = df.apply(lambda r: churn_proxy(r[COL_FRUST], r[COL_FUN]), axis=1)
    risk_rate = float((df["churn_risk_proxy"] >= 0.5).mean())

    # Segmentation (KMeans) if scikit-learn available
    segments_note = "- **KMeans not available** (install scikit-learn to enable clustering)."
    if KMeans is not None:
        X = df[[COL_FUN, COL_FRUST, COL_SESSION]].copy()
        # very tiny dataset -> keep k small
        k = 2 if len(df) >= 4 else 1

        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        df["segment"] = km.fit_predict(X)

        # Simple plot: fun vs frustration, annotate by segment
        plt.figure()
        for seg in sorted(df["segment"].unique()):
            sub = df[df["segment"] == seg]
            plt.scatter(sub[COL_FUN], sub[COL_FRUST], label=f"Segment {seg}")
        plt.title("Player Segments (fun_score vs frustration_score)")
        plt.xlabel(COL_FUN)
        plt.ylabel(COL_FRUST)
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "segments.png", dpi=200)
        plt.close()

        seg_counts = df["segment"].value_counts().sort_index()
        segments_note = "\n".join([f"- **Segment {i}:** {int(c)} players" for i, c in seg_counts.items()])

    # Write report
    write_report(df, Path("report.md"), segments_note, risk_rate)

    print("--- DONE ---")
    print("Saved plots to /outputs and wrote report.md")


if __name__ == "__main__":
    main()
