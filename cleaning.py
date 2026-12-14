# Clean the raw Spotify history. steady_state.py and exploration.ipynb import clean_data and run it first.
# clean_data does 5 steps:
#   1. types: dates, numbers, True/False, trimmed text
#   2. drop broken rows and duplicates, and merge releases of the same song (same title + artist) into one song_id
#   3. filter years: keep only 2020-2021
#   4. drop short plays (under 30 s)
#   5. keep only songs with at least 10 plays (keep_frequent_songs)
#   6. split sessions (new session after a gap of more than 15 minutes)
#
# Download the raw data with:
#   curl -L -o ./shopify-streaming-history-dataset.zip \
#     https://www.kaggle.com/api/v1/datasets/download/arshmankhalid/shopify-streaming-history-dataset
# and unzip it into original_data/.

import pandas as pd

RAW = "original_data/spotify_history.csv"
YEARS = (2017, 2018)

COLUMNS = ["spotify_track_uri", "ts", "platform", "ms_played", "track_name", "artist_name",
           "album_name", "reason_start", "reason_end", "shuffle", "skipped"]


def to_bool(col):
    # "TRUE"/"FALSE" (any case), True/False, 1/0 -> True/False; anything else -> missing
    text = col.astype(str).str.strip().str.lower()
    return text.map({"true": True, "false": False, "1": True, "0": False})


def keep_frequent_songs(df, min_plays=10, key="song_id"):
    """
    Keep only the plays of songs (song_id, releases merged) that have at least min_plays plays in df.
    """
    counts = df[key].value_counts()
    return df[df[key].isin(counts.index[counts >= min_plays])]


def split_sessions(df, gap_minutes=15):
    """
    Number the listening sessions: a new session starts when (this play's start) - (previous play's end)
    is more than gap_minutes. Sorts by time first. Returns a copy with start and session columns.
    """
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    df["start"] = df["ts"] - pd.to_timedelta(df["ms_played"], unit="ms")   # ts = when the song STOPPED
    gap = (df["start"] - df["ts"].shift()).dt.total_seconds() / 60
    df["session"] = (gap.isna() | (gap > gap_minutes)).cumsum()
    return df


def clean_data(data, years=None, min_ms=30_000, min_plays=10, gap_minutes=15):
    """
    data: path to the raw csv, or a DataFrame that is already loaded
    years: keep only plays that ended in these years, e.g. (2020, 2021). None keeps every year.
    min_ms: plays shorter than this are dropped (default 30 s)
    min_plays: songs with fewer plays than this (after steps 3-4) are dropped (default 10)
    gap_minutes: a gap longer than this starts a new session
    Returns one row per play, sorted by time, with columns start, session, label, song_id added.
    """
    df = pd.read_csv(data, encoding="utf-8-sig") if isinstance(data, str) else data.copy()   # utf-8-sig: skip the hidden BOM at the start of the file

    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")

    # 1. types (ts = when the song STOPPED, in UTC)
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    df["ms_played"] = pd.to_numeric(df["ms_played"], errors="coerce")
    df["shuffle"] = to_bool(df["shuffle"])
    df["skipped"] = to_bool(df["skipped"])
    for c in ["spotify_track_uri", "track_name", "artist_name"]:
        df[c] = df[c].astype("string").str.strip()

    # 2. drop broken rows and exact duplicates
    df = df.dropna(subset=["spotify_track_uri", "ts", "ms_played"])
    df = df[df["spotify_track_uri"] != ""]
    df = df[df["ms_played"] >= 0]
    df = df.drop_duplicates(subset=["spotify_track_uri", "ts", "ms_played"])
    #    merge releases: same title + artist = same song, ignoring capitals and extra spaces
    #    ("Caution" and "Caution - Radio Edit" stay separate)
    norm = lambda s: s.fillna("?").str.lower().str.split().str.join(" ")
    df["song_id"] = norm(df["track_name"]) + " | " + norm(df["artist_name"])
    df["label"] = df["track_name"].fillna("?") + " - " + df["artist_name"].fillna("?")

    # 3. filter years (before splitting sessions, so none is cut at the edges of the window)
    if years is not None:
        df = df[df["ts"].dt.year.isin(years)]

    # 4. drop short plays (before splitting sessions, so A -> (2 s of B) -> C counts as A -> C)
    df = df[df["ms_played"] >= min_ms]

    # 5. keep only songs with at least min_plays plays (after steps 3-4, so the count is of the plays that
    #    are analysed; before splitting sessions, so A -> (rare song) -> C counts as A -> C, like short plays)
    df = keep_frequent_songs(df, min_plays)

    # 6. split sessions
    return split_sessions(df, gap_minutes)
