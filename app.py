
from pathlib import Path
import io
import re
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error


# PAGE CONFIGURATION
st.set_page_config(
    page_title="StorySpark | AI Storyboard Studio",
    page_icon="🎬",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "data.csv"

COLUMNS = [
    "scene_description",
    "mood_cue",
    "action_cue",
    "shot_type",
    "camera_angle",
    "estimated_duration_seconds"
]


# CUSTOM UI DESIGN
st.markdown("""
<style>
.stApp {
    background: #0B1020;
    color: #F8FAFC;
}

[data-testid="stSidebar"] {
    background: #121A2C;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
}

h1, h2, h3 {
    color: #F8FAFC !important;
}

p, label {
    color: #CBD5E1;
}

.hero {
    background: linear-gradient(120deg, #29205C, #172C4B);
    border: 1px solid #50418A;
    border-radius: 20px;
    padding: 35px;
    margin-bottom: 25px;
}

.hero-title {
    font-size: 38px;
    font-weight: 800;
    color: white;
}

.hero-subtitle {
    color: #C4B5FD;
    font-size: 16px;
}

.panel {
    background: #151F33;
    border: 1px solid #293A55;
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 15px;
}

.shot-card {
    background: #18243A;
    border: 1px solid #354664;
    border-radius: 15px;
    padding: 22px;
    margin-bottom: 15px;
}

.shot-number {
    color: #A78BFA;
    font-size: 12px;
    font-weight: bold;
    letter-spacing: 2px;
}

.shot-name {
    color: #FFFFFF;
    font-size: 23px;
    font-weight: bold;
    margin: 10px 0;
}

.shot-detail {
    color: #C4B5FD;
    font-size: 14px;
}

.stTextArea textarea {
    background: #172238 !important;
    color: white !important;
    border: 1px solid #475569 !important;
    border-radius: 12px !important;
}

.stButton button {
    background: linear-gradient(90deg, #7544DB, #5269DD);
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 45px;
    font-weight: bold;
}

.stButton button:hover {
    background: #8B5CF6;
    color: white;
}

div[data-testid="stMetric"] {
    background: #172238;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #334155;
}

div[data-testid="stMetricValue"] {
    color: #A78BFA;
}

hr {
    border-color: #293A55;
}
</style>
""", unsafe_allow_html=True)


# DATASET VALIDATION
def load_data(csv_bytes):
    try:
        df = pd.read_csv(io.BytesIO(csv_bytes))
    except Exception as error:
        raise ValueError(f"Could not read CSV: {error}")

    missing = [c for c in COLUMNS if c not in df.columns]

    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(missing)
        )

    df = df[COLUMNS].copy()

    if len(df) < 12:
        raise ValueError("At least 12 records are required.")

    if df.isnull().any().any():
        raise ValueError("Your dataset contains missing values.")

    text_columns = [
        "scene_description",
        "mood_cue",
        "action_cue",
        "shot_type",
        "camera_angle"
    ]

    for col in text_columns:
        if not df[col].map(lambda x: isinstance(x, str)).all():
            raise ValueError(f"{col} must contain text.")

        if df[col].str.strip().eq("").any():
            raise ValueError(f"{col} contains empty values.")

    try:
        df["estimated_duration_seconds"] = pd.to_numeric(
            df["estimated_duration_seconds"],
            errors="raise"
        )
    except (ValueError, TypeError):
        raise ValueError("Durations must be numerical.")

    if not df["estimated_duration_seconds"].map(
        lambda x: pd.notna(x) and x > 0
    ).all():
        raise ValueError("Durations must be positive.")

    if df["shot_type"].nunique() < 2:
        raise ValueError("At least two shot types are required.")

    if df["camera_angle"].nunique() < 2:
        raise ValueError("At least two camera angles are required.")

    if df["shot_type"].value_counts().min() < 2:
        raise ValueError("Each shot type needs at least two records.")

    return df


# TRAINING AND EVALUATION
@st.cache_data(show_spinner="Training StorySpark AI...")
def train_models(csv_bytes):
    df = load_data(csv_bytes)

    train_df, test_df = train_test_split(
        df,
        test_size=0.25,
        random_state=42,
        stratify=df["shot_type"]
    )

    X_train = train_df["scene_description"]
    X_test = test_df["scene_description"]

    shot_model = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ])

    angle_model = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ])

    duration_model = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )),
        ("model", Ridge(alpha=1.0))
    ])

    shot_model.fit(X_train, train_df["shot_type"])
    angle_model.fit(X_train, train_df["camera_angle"])

    duration_model.fit(
        X_train,
        train_df["estimated_duration_seconds"]
    )

    results = {
        "shot_accuracy": accuracy_score(
            test_df["shot_type"],
            shot_model.predict(X_test)
        ),
        "angle_accuracy": accuracy_score(
            test_df["camera_angle"],
            angle_model.predict(X_test)
        ),
        "duration_mae": mean_absolute_error(
            test_df["estimated_duration_seconds"],
            duration_model.predict(X_test)
        ),
        "training": len(train_df),
        "testing": len(test_df),
        "total": len(df)
    }

    return shot_model, angle_model, duration_model, results


# STORY PROCESSING
def split_beats(story):
    return [
        x.strip()
        for x in re.split(
            r"(?<=[.!?])\s+|[\n;]+",
            story.strip()
        )
        if x.strip()
    ]


def extract_subjects(text):
    stop_words = {
        "the", "a", "an", "and", "or", "but", "is",
        "are", "was", "were", "to", "of", "in", "on",
        "at", "by", "with", "from", "into", "beneath",
        "under", "over", "as", "while", "after", "before",
        "his", "her", "their", "she", "he", "they", "it",
        "young", "old", "small", "tiny", "large", "little",
        "glowing", "wooden", "slowly", "carefully"
    }

    verbs = {
        "discovers", "finds", "walks", "runs", "looks",
        "holds", "opens", "spreads", "watches", "approaches",
        "examines", "notices", "begins", "reaches", "places",
        "stands", "sits", "moves", "emerges", "floats",
        "turns", "jumps", "lands", "points", "passes",
        "peeks", "rises", "enters", "slides", "tosses"
    }

    words = re.findall(r"[A-Za-z]+", text.lower())
    keywords = []

    for word in words:
        if (
            len(word) >= 3
            and word not in stop_words
            and word not in verbs
            and word not in keywords
        ):
            keywords.append(word)

    return ", ".join(keywords[:5]) if keywords else "No clear subjects found"


def create_storyboard(
    story,
    shot_model,
    angle_model,
    duration_model
):
    beats = split_beats(story)
    rows = []

    for number, beat in enumerate(beats, 1):
        shot = shot_model.predict([beat])[0]
        angle = angle_model.predict([beat])[0]

        duration = duration_model.predict([beat])[0]
        duration = round(max(1, min(15, duration)))

        rows.append({
            "Beat": number,
            "Description": beat,
            "Subjects": extract_subjects(beat),
            "Shot Type": shot,
            "Camera Angle": angle,
            "Duration": duration
        })

    return pd.DataFrame(rows)


# SIDEBAR
with st.sidebar:
    st.markdown("## 🎬 StorySpark")
    st.caption("AI STORYBOARD STUDIO")
    st.divider()

    page = st.radio(
        "Navigation",
        ["Storyboard Studio", "Model Evaluation", "About StorySpark"]
    )

    st.divider()
    st.success("Local AI enabled")
    st.caption("Dataset: data.csv")
    st.caption("No external APIs required.")


# LOAD DATA
if not CSV_PATH.exists():
    st.error(
        f"Cannot find data.csv. Save it beside app.py: {CSV_PATH}"
    )
    st.stop()

try:
    csv_bytes = CSV_PATH.read_bytes()

    shot_model, angle_model, duration_model, metrics = train_models(
        csv_bytes
    )

except Exception as error:
    st.error(f"Unable to prepare StorySpark: {error}")
    st.stop()


# HERO
st.markdown("""
<div class="hero">
    <div class="hero-title">
        Bring your story to life.
    </div>
    <div class="hero-subtitle">
        Your AI-powered creative partner for animation
        pre-production and storyboard planning.
    </div>
</div>
""", unsafe_allow_html=True)


# STORYBOARD STUDIO
if page == "Storyboard Studio":

    st.markdown("## ✨ Storyboard Studio")

    st.write(
        "Describe your scene. StorySpark will organize it "
        "into cinematic storyboard shots."
    )

    example = (
        "A young explorer discovers a glowing key beneath an old wooden floorboard. "
        "She picks it up and notices a mysterious symbol engraved on its surface. "
        "Suddenly, a hidden door begins to open behind her."
    )

    if "story_input" not in st.session_state:
        st.session_state["story_input"] = ""

    with st.expander("💡 Load an example story"):
        st.write(example)

        if st.button("Use example"):
            st.session_state["story_input"] = example

    story = st.text_area(
        "YOUR STORY DESCRIPTION",
        height=190,
        key="story_input",
        placeholder="Enter your story here..."
    )

    st.caption(f"{len(story)} / 5000 characters")

    if st.button(
        "✨ Generate Storyboard",
        type="primary",
        use_container_width=True
    ):

        if not story.strip():
            st.warning("Please enter a story first.")

        elif len(story.strip()) < 10:
            st.warning("Please provide more scene details.")

        elif len(story) > 5000:
            st.warning("Please keep your story under 5,000 characters.")

        else:
            try:
                result = create_storyboard(
                    story,
                    shot_model,
                    angle_model,
                    duration_model
                )

                st.session_state["result"] = result

            except Exception as error:
                st.error(f"Generation failed: {error}")

    # STORYBOARD RESULTS
    if "result" in st.session_state:

        result = st.session_state["result"]

        st.divider()
        st.markdown("## 🎞 Your Storyboard")

        st.success(
            f"{len(result)} storyboard shots generated successfully."
        )

        total = result["Duration"].sum()

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Shots", len(result))
        c2.metric("Estimated Runtime", f"{total} sec")
        c3.metric(
            "Average Shot",
            f"{total / len(result):.1f} sec"
        )

        st.markdown("### Shot Breakdown")

        for _, row in result.iterrows():

            st.markdown(
                f"""
                <div class="shot-card">
                    <div class="shot-number">
                        STORYBOARD PANEL {int(row['Beat']):02d}
                    </div>
                    <div class="shot-name">
                        {row['Shot Type']}
                    </div>
                    <div class="shot-detail">
                        Camera Angle: {row['Camera Angle']}
                        &nbsp; | &nbsp;
                        Duration: {int(row['Duration'])} seconds
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            with st.expander(
                f"View details for Shot {int(row['Beat'])}"
            ):
                st.write("**Scene action**")
                st.write(row["Description"])

                st.write("**Detected subjects**")
                st.write(row["Subjects"])

        st.markdown("### Export your storyboard")

        csv_output = result.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Storyboard CSV",
            data=csv_output,
            file_name="storyspark_storyboard.csv",
            mime="text/csv",
            use_container_width=True
        )


# MODEL EVALUATION
elif page == "Model Evaluation":

    st.markdown("## 📊 Model Performance")

    st.write("Evaluation on held-out synthetic classroom records.")

    a, b, c = st.columns(3)

    a.metric("Shot Type Accuracy", f"{metrics['shot_accuracy']:.1%}")
    b.metric("Camera Angle Accuracy", f"{metrics['angle_accuracy']:.1%}")
    c.metric("Duration MAE", f"{metrics['duration_mae']:.2f} sec")

    st.markdown("### Dataset Split")

    st.write(f"Total records: {metrics['total']}")
    st.write(f"Training records: {metrics['training']}")
    st.write(f"Testing records: {metrics['testing']}")

    st.info(
        "These are held-out results on synthetic classroom data. "
        "They are not guarantees of real-world performance."
    )


# ABOUT
elif page == "About StorySpark":

    st.markdown("## About StorySpark")

    st.markdown("""
    StorySpark is an AI-assisted pre-production tool
    for beginner animators and student storyboard artists.

    ### The problem
    Beginners struggle to turn story descriptions
    into organized storyboard shots.

    ### The solution
    StorySpark recommends camera shots, angles,
    and estimated shot lengths.

    ### Technology
    - Python
    - Streamlit
    - Pandas
    - Scikit-learn
    - TF-IDF
    - Logistic Regression
    - Ridge Regression

    ### How it works
    1. Enter a story description.
    2. Split it into individual story beats.
    3. Extract subject keywords.
    4. Predict shot types and camera angles.
    5. Estimate shot duration.
    6. Download your storyboard as CSV.

    ### Limitations
    This prototype uses a small synthetic classroom dataset.
    Recommendations are experimental and should be reviewed
    by a human storyboard artist.

    User descriptions are processed locally and are not
    sent to external AI services.
    """)

    st.info("StorySpark | Educational AI Prototype")
