# Steps 1-3: clean the raw Spotify history, split it into sessions, and turn songs into node numbers
# Output is ready for make_P(sessions, n) in pagerank.py, and plays / songs for compare(pi, plays, songs)
#
# Usage:
#   python3 clean_data.py spotify_history.csv     -> cleans the file and prints a short summary
# The cleaned data is saved into a dataframe for use in other parts of the codebase

import sys
import numpy as np
import pandas as pd


COLUMNS = ["spotify_track_uri", "ts", "platform", "ms_played", "track_name", "artist_name",
           "album_name", "reason_start", "reason_end", "shuffle", "skipped"]


def to_bool(col):
    # "TRUE"/"FALSE" (any case), True/False, 1/0 -> True/False; anything else -> missing
    text = col.astype(str).str.strip().str.lower()
    return text.map({"true": True, "false": False, "1": True, "0": False})


def clean_data(data, min_ms=30_000, gap_minutes=15):
    """
    data: path to the raw csv, or a DataFrame that is already loaded
    min_ms: plays shorter than this are dropped (default 30 s)
    gap_minutes: a gap longer than this starts a new session
    Returns one row per play, sorted by time, with columns start, session, label added.
    """
    df = pd.read_csv(data, encoding="utf-8-sig") if isinstance(data, str) else data.copy()   # utf-8-sig: skip the hidden BOM at the start of the file

    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")

    # types
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")       # ts = when the song STOPPED (UTC)
    df["ms_played"] = pd.to_numeric(df["ms_played"], errors="coerce")
    df["shuffle"] = to_bool(df["shuffle"])
    df["skipped"] = to_bool(df["skipped"])
    for c in ["spotify_track_uri", "track_name", "artist_name"]:
        df[c] = df[c].astype("string").str.strip()

    # drop broken rows and exact duplicates
    df = df.dropna(subset=["spotify_track_uri", "ts", "ms_played"])
    df = df[df["spotify_track_uri"] != ""]
    df = df[df["ms_played"] >= 0]
    df = df.drop_duplicates(subset=["spotify_track_uri", "ts", "ms_played"])

    # drop very short plays (the listener flicked past the song)
    # done BEFORE splitting sessions, so A -> (2 s of B) -> C counts as A -> C
    df = df[df["ms_played"] >= min_ms]

    # sort by time and work out when each play started
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    df["start"] = df["ts"] - pd.to_timedelta(df["ms_played"], unit="ms")

    # sessions: new session when (this start) - (previous end) > gap_minutes
    gap = (df["start"] - df["ts"].shift()).dt.total_seconds() / 60
    df["session"] = (gap.isna() | (gap > gap_minutes)).cumsum()

    df["label"] = df["track_name"].fillna("?") + " - " + df["artist_name"].fillna("?")
    return df


def make_nodes(df, N=200, add_other=True):
    """
    Top N songs (by plays) get nodes 0..N-1, in order of plays. Every other song -> node N ("other").
    add_other=False: every song gets its own node (use for small tests).
    Returns df (with a node column), sessions, plays, songs, n.
    """
    df = df.copy()
    counts = df["spotify_track_uri"].value_counts(sort=False)
    # sort by plays (high to low), ties broken by URI so the order is always the same
    counts = counts.sort_index().sort_values(ascending=False, kind="stable")
    top = counts.index.tolist() if not add_other else counts.index[:N].tolist()
    node_of = {uri: i for i, uri in enumerate(top)}
    df["node"] = df["spotify_track_uri"].map(lambda u: node_of.get(u, len(top))).astype(int)

    first_label = df.drop_duplicates("spotify_track_uri").set_index("spotify_track_uri")["label"]
    songs = [first_label[u] for u in top] + (["other"] if add_other else [])
    n = len(songs)
    sessions = df.groupby("session")["node"].apply(list).tolist()
    plays = np.bincount(df["node"], minlength=n)
    return df, sessions, plays, songs, n


def other_is_dead_end(df, N=200):
    """True if most songs merged into 'other' are never followed by anything in any session."""
    other = df[df["node"] == N]
    if len(other) == 0:
        return False
    last_in_session = df.groupby("session").tail(1).index
    followed = set(df.drop(last_in_session)["spotify_track_uri"])
    uris = other["spotify_track_uri"].unique()
    dead = [u for u in uris if u not in followed]
    return len(dead) > len(uris) / 2


def pick_two_sessions(df, first_session=1, min_len=3, max_len=8):
    """
    From cleaned data, take the first 2 sessions (starting at session number first_session)
    that have at least min_len plays. Keep at most max_len plays from each so the matrix stays small.
    """
    sizes = df.groupby("session").size()
    chosen = sizes[(sizes.index >= first_session) & (sizes >= min_len)].index[:2].tolist()
    if len(chosen) < 2:
        raise ValueError("could not find 2 sessions with enough plays; try a smaller min_len")
    small = df[df["session"].isin(chosen)]
    small = small.groupby("session").head(max_len)
    return small



if __name__ == "__main__":
    df = clean_data(sys.argv[1] if len(sys.argv) > 1 else "spotify_history.csv")
    print(len(df), "plays,", df["session"].nunique(), "sessions,", df["spotify_track_uri"].nunique(), "songs")