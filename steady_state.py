"""
Download the csv of the data using:

curl -L -o ./shopify-streaming-history-dataset.zip\
  https://www.kaggle.com/api/v1/datasets/download/arshmankhalid/shopify-streaming-history-dataset

"""



# Steps 1-5 (cleaning) are done by clean_data in cleaning.py, for the YEARS set there. Then:
#   6. number the songs (make_nodes)
#   7. build the transition matrix P from the sessions (make_P)
#   8. build G for each alpha (build_G)
#   9. find pi and check it (power_method, find_pi, check)
#  10. compare pi with play share (compare, using get_ranks and session_position)
# rows of G add to 1, so pi is a row vector and pi G = pi
#
# Usage:
#   python3 steady_state.py   -> runs the analysis (alpha = 0.85 and 0.95), saves results/pi_vs_plays.csv

import os
import numpy as np
import pandas as pd

from cleaning import RAW, YEARS, clean_data


# step 6: every song gets its own node: 0 = most played, 1 = next, ... (ties broken by key so the order is fixed).
# key: the column that identifies a song: "song_id" (releases merged) or "spotify_track_uri".
# Returns df (with a node column), sessions (lists of node numbers), plays per node, song labels, n.
def make_nodes(df, key="song_id"):
    df = df.copy()
    counts = df[key].value_counts(sort=False)
    # sort by plays (high to low), ties broken by key so the order is always the same
    counts = counts.sort_index().sort_values(ascending=False, kind="stable")
    node_of = {s: i for i, s in enumerate(counts.index)}
    df["node"] = df[key].map(node_of).astype(int)

    first_label = df.drop_duplicates(key).set_index(key)["label"]
    songs = [first_label[s] for s in counts.index]
    n = len(songs)
    sessions = df.groupby("session")["node"].apply(list).tolist()
    plays = np.bincount(df["node"], minlength=n)
    return df, sessions, plays, songs, n


# step 8: using P (transition matrix), build G which fills in the gaps of songs that
# don't following songs, and applies the Page Rank formula so we get our final
# matrix of probabilities
def build_G(P, alpha):
    P = np.array(P, dtype=float)
    n = len(P)
    # dead ends (songs nothing follows) -> restart at a random song
    for i in range(n):
        if P[i].sum() == 0:
            P[i] = 1 / n
    J = np.ones((n, n))
    # returns the page rank
    # alpha * P multiplies every entry in the matrix by alpha
    # then calculate (1 - alpha) * J / n
    # add this value to every entry in the matrix to get our final probabilities
    return alpha * P + (1 - alpha) * J / n


# step 9: pi is the eigenvector of G^T with eigenvalue 1
def find_pi(G):
    vals, vecs = np.linalg.eig(G.T)
    k = np.argmin(abs(vals - 1))   # eigenvalue closest to 1
    pi = vecs[:, k].real
    return pi / pi.sum()           # make it add to 1

# step 9: find pi a second way: keep doing pi = pi G until it stops changing (used on the real data)
# Returns pi and the number of steps it took
def power_method(G, tol=1e-12, max_steps=10_000):
    n = len(G)
    pi = np.ones(n) / n
    for step in range(1, max_steps + 1):
        new = pi @ G
        if np.abs(new - pi).sum() < tol:
            return new, step
        pi = new
    return pi, max_steps


# step 9: check that G is a valid transition matrix and pi is its steady state
def check(G, pi):
    print("rows of G add to 1:", np.allclose(G.sum(axis=1), 1))
    print("pi adds to 1:", np.isclose(pi.sum(), 1))
    print("pi G = pi:", np.allclose(pi @ G, pi))


# step 10 (used by compare): for each song, the fraction of its plays that START a session, and the fraction that END one.
def session_position(df, n):
    plays = np.bincount(df["node"], minlength=n)
    opens = np.bincount(df.groupby("session").head(1)["node"], minlength=n)
    ends = np.bincount(df.groupby("session").tail(1)["node"], minlength=n)
    return opens / plays, ends / plays


# step 10 (used by compare): rank of each song: rank 1 = biggest. Tied values share the average of their ranks
def get_ranks(values):
    return pd.Series(values).rank(ascending=False, method="average").values


# step 10: compare pi with play share for songs with more than `cutoff` plays.
# pi is computed on ALL songs; here pi and play share are both rescaled to add up to 1
# over the reported songs, so they can be compared directly.
# Returns a table (one row per song, most played first) and a summary; prints nothing.
# opens / ends (from session_position): add those columns and their correlation with log(pi / play share).
def compare(pi, plays, songs, cutoff=20, opens=None, ends=None):
    keep = plays > cutoff
    share = plays[keep] / plays[keep].sum()
    p = pi[keep] / pi[keep].sum()
    table = pd.DataFrame({"song": np.array(songs)[keep], "plays": plays[keep],
                          "share": share, "pi": p, "pi_over_share": p / share,
                          "rank_plays": get_ranks(share), "rank_pi": get_ranks(p)})
    # the rank correlation is undefined (nan) when every song has the same play count, e.g. in the quick test
    same = table["rank_plays"].nunique() < 2 or table["rank_pi"].nunique() < 2
    summary = {"songs": int(keep.sum()),
               "rank_corr": np.nan if same else np.corrcoef(table["rank_plays"], table["rank_pi"])[0, 1],
               "pi_on_reported": pi[keep].sum(),          # before rescaling
               "plays_on_reported": plays[keep].sum() / plays.sum()}
    # log so that 0.5 and 2 are equally far from 1
    for name, frac in [("opens", opens), ("ends", ends)]:
        if frac is not None:
            table[name] = frac[keep]
            summary[f"{name}_corr"] = np.corrcoef(table[name], np.log(table["pi_over_share"]))[0, 1]

    return table, summary


# step 7: make the transition matrix from listening sessions
def make_P(sessions, n):
    C = np.zeros((n, n))
    for s in sessions:
        for i in range(len(s) - 1):
            C[s[i], s[i + 1]] += 1
    P = np.zeros((n, n))
    for i in range(n):
        if C[i].sum() > 0:
            P[i] = C[i] / C[i].sum()
    return P

# Full analysis, steps 1-10: clean the raw data (1-5) -> number songs (6) -> P (7) -> for each alpha:
# G (8) -> pi and checks (9) -> compare with play share (10). Saves one table with every alpha side by side.
def run_analysis(raw=RAW, years=YEARS, alphas=(0.85, 0.95), cutoff=20, out="results/pi_vs_plays.csv"):
    df = clean_data(raw, years)
    df, sessions, plays, songs, n = make_nodes(df)
    print(f"cleaned {years[0]}-{years[-1]}: {len(df)} plays, {len(sessions)} sessions, {n} songs")
    opens, ends = session_position(df, n)
    P = make_P(sessions, n)
    dead = int((P.sum(axis=1) == 0).sum())          # dead ends = rows of P with nothing in them
    print(f"{dead} of {n} songs are dead ends ({dead / n:.1%})")

    combined, summaries = None, {}
    for a in alphas:
        G = build_G(P, a)
        pi, steps = power_method(G)
        print(f"\n========== alpha = {a}: pi found in {steps} steps ==========")
        check(G, pi)
        table, summaries[a] = compare(pi, plays, songs, cutoff, opens=opens, ends=ends)
        if combined is None:
            combined = table[["song", "plays", "share", "rank_plays", "opens", "ends"]].copy()
        combined[f"pi_{a}"] = table["pi"]
        combined[f"pi_over_share_{a}"] = table["pi_over_share"]
        combined[f"rank_pi_{a}"] = table["rank_pi"]

    os.makedirs(os.path.dirname(out), exist_ok=True)
    combined.to_csv(out, index=False)
    print(f"\nsaved {out}")
    return combined, summaries


# testing example below:

# # for the quick test: take the first 2 sessions (starting at session number first_session)
# # that have at least min_len plays. Keep at most max_len plays from each so the matrix stays small.
# def pick_two_sessions(df, first_session=1, min_len=3, max_len=8):
#     sizes = df.groupby("session").size()
#     chosen = sizes[(sizes.index >= first_session) & (sizes >= min_len)].index[:2].tolist()
#     if len(chosen) < 2:
#         raise ValueError("could not find 2 sessions with enough plays; try a smaller min_len")
#     small = df[df["session"].isin(chosen)]
#     return small.groupby("session").head(max_len)


# # for the quick test: pi for several alphas
# def try_alphas(P, alphas=(0.70, 0.85, 0.95)):
#     for a in alphas:
#         print(f"alpha = {a}:", np.round(find_pi(build_G(P, a)), 3))


# # for testing the cleaned data
# def quick_test(path=RAW, years=YEARS, first_session=1, min_len=3, max_len=8, alpha=0.85):
#     df = clean_data(path, years)
#     print(f"cleaned: {len(df)} plays, {df['session'].nunique()} sessions, "
#           f"{df['song_id'].nunique()} different songs\n")

#     small = pick_two_sessions(df, first_session, min_len, max_len)
#     small, sessions, plays, songs, n = make_nodes(small)

#     print("songs in the test (node number: name):")
#     for i, s in enumerate(songs):
#         print(f"  {i}: {s}")
#     for k, (sid, g) in enumerate(small.groupby("session")):
#         when = g["ts"].iloc[0].strftime("%Y-%m-%d %H:%M")
#         print(f"\nsession {k + 1} (session #{sid} in the data, {when} UTC):")
#         print("  " + " -> ".join(str(x) for x in g["node"]))

#     np.set_printoptions(linewidth=150, suppress=True)
#     P = make_P(sessions, n)
#     print("\nP (rounded):")
#     print(np.round(P, 3))
#     dead = [i for i in range(n) if P[i].sum() == 0]
#     print("dead ends (nothing follows them):", dead)

#     G = build_G(P, alpha)
#     pi = find_pi(G)
#     print(f"\npi (alpha = {alpha}):", np.round(pi, 3))
#     pi_pm, steps = power_method(G)
#     print(f"pi from power method ({steps} steps):", np.round(pi_pm, 3))
#     check(G, pi)
#     compare(pi, plays, songs, cutoff=0)   # cutoff=0: every song in the test
#     print()
#     try_alphas(P)
#     return small, P, pi


# if __name__ == "__main__":
#     songs = ["song 1", "song 2", "song 3", "song 4"]

#     # # Example 1: 1->2, 1->3, 2->3, 2->4 (songs 3 and 4 are dead ends)
#     # # don't call make_P since we are giving the transition matrix
#     # P1 = np.array([[0, 0.5, 0.5, 0],
#     #                [0, 0, 0.5, 0.5],
#     #                [0, 0, 0, 0],
#     #                [0, 0, 0, 0]])
#     # G1 = build_G(P1, 0.85)
#     # pi1 = find_pi(G1)
#     # print("Example 1 (alpha = 0.85)")
#     # print("pi from eigenvector:", np.round(pi1, 3))
#     # print("pi from power method:", np.round(power_method(G1), 3))
#     # print("expected: [0.165 0.235 0.335 0.265]")
#     # check(G1, pi1)

#     # # Example 2: sessions (1,2,3,1,2,4) and (3,1,2,3), songs numbered from 0
#     # sessions = [[0, 1, 2, 0, 1, 3], [2, 0, 1, 2]]
#     # plays = np.array([3, 3, 3, 1])
#     # P2 = make_P(sessions, 4)
#     # pi2 = find_pi(build_G(P2, 0.85))
#     # print("\nExample 2: pi vs play share (alpha = 0.85)")
#     # compare(pi2, plays, songs)
#     # print("\nExample 2: different alphas")
#     # try_alphas(P2, songs)

#     print("-----------------------------------------------------------")

#     print("Test for cleaned raw data")
#     quick_test("spotify_history.csv") 



if __name__ == "__main__":
    songs = ["song 1", "song 2", "song 3", "song 4"]

    # # Example 1: 1->2, 1->3, 2->3, 2->4 (songs 3 and 4 are dead ends)
    # # don't call make_P since we are giving the transition matrix
    # P1 = np.array([[0, 0.5, 0.5, 0],
    #                [0, 0, 0.5, 0.5],
    #                [0, 0, 0, 0],
    #                [0, 0, 0, 0]])
    # G1 = build_G(P1, 0.85)
    # pi1 = find_pi(G1)
    # print("Example 1 (alpha = 0.85)")
    # print("pi from eigenvector:", np.round(pi1, 3))
    # print("pi from power method:", np.round(power_method(G1)[0], 3))
    # print("expected: [0.165 0.235 0.335 0.265]")
    # check(G1, pi1)

    # # Example 2: sessions (1,2,3,1,2,4) and (3,1,2,3), songs numbered from 0
    # sessions = [[0, 1, 2, 0, 1, 3], [2, 0, 1, 2]]
    # plays = np.array([3, 3, 3, 1])
    # P2 = make_P(sessions, 4)
    # pi2 = find_pi(build_G(P2, 0.85))
    # print("\nExample 2: pi vs play share (alpha = 0.85)")
    # compare(pi2, plays, songs)
    # print("\nExample 2: different alphas")
    # try_alphas(P2, songs)

    combined, summaries = run_analysis()

    

    

