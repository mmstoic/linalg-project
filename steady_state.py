"""
Download the csv of the data using:

curl -L -o ./shopify-streaming-history-dataset.zip\
  https://www.kaggle.com/api/v1/datasets/download/arshmankhalid/shopify-streaming-history-dataset

"""



# Steps 5-7: find pi for G, compare with play share, try different alphas
# rows of G add to 1, so pi is a row vector and pi G = pi

import numpy as np

# imported stuff for the cleaned up data
from clean_data import clean_data, make_nodes, pick_two_sessions


# using P (transition matrix), build G which fills in the gaps of songs that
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


# step 5: pi is the eigenvector of G^T with eigenvalue 1
def find_pi(G):
    vals, vecs = np.linalg.eig(G.T)
    k = np.argmin(abs(vals - 1))   # eigenvalue closest to 1
    pi = vecs[:, k].real
    return pi / pi.sum()           # make it add to 1


# check pi a second way: keep doing pi = pi G until it stops changing
def power_method(G, steps=1000):
    n = len(G)
    pi = np.ones(n) / n
    for _ in range(steps):
        pi = pi @ G
    return pi


def check(G, pi):
    print("rows of G add to 1:", np.allclose(G.sum(axis=1), 1))
    print("pi adds to 1:", np.isclose(pi.sum(), 1))
    print("pi G = pi:", np.allclose(pi @ G, pi))


# rank of each song: 1 + how many songs have a bigger value (rank 1 = biggest)
def get_ranks(values):
    ranks = []
    for v in values:
        bigger = 0
        for w in values:
            if w > v + 1e-9:
                bigger += 1
        ranks.append(bigger + 1)
    return ranks


# step 6: compare pi with play share
def compare(pi, plays, songs):
    share = plays / plays.sum()
    pi_rank = get_ranks(pi)
    play_rank = get_ranks(share)
    print("song, pi, share, rank in pi, rank in plays")
    for i in range(len(songs)):
        print(songs[i], round(pi[i], 3), round(share[i], 3), pi_rank[i], play_rank[i])


# step 7: see if alpha changes the results
def try_alphas(P, songs, alphas=[0.70, 0.85, 0.95]):
    for a in alphas:
        pi = find_pi(build_G(P, a))
        print(f"alpha = {a}:", np.round(pi, 3))


# make the transition matrix from listening sessions
# helper for the toy example: count transitions in each session, then divide each row by its total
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

# for testing the cleaned data
def quick_test(path, first_session=1, min_len=3, max_len=8, alpha=0.85):
        df = clean_data(path)
        print(f"cleaned: {len(df)} plays, {df['session'].nunique()} sessions, "
            f"{df['spotify_track_uri'].nunique()} different songs\n")

        small = pick_two_sessions(df, first_session, min_len, max_len)
        small, sessions, plays, songs, n = make_nodes(small, add_other=False)

        print("songs in the test (node number: name):")
        for i, s in enumerate(songs):
            print(f"  {i}: {s}")
        for k, (sid, g) in enumerate(small.groupby("session")):
            when = g["ts"].iloc[0].strftime("%Y-%m-%d %H:%M")
            print(f"\nsession {k + 1} (session #{sid} in the data, {when} UTC):")
            print("  " + " -> ".join(str(x) for x in g["node"]))

        np.set_printoptions(linewidth=150, suppress=True)
        P = make_P(sessions, n)
        print("\nP (rounded):")
        print(np.round(P, 3))
        dead = [i for i in range(n) if P[i].sum() == 0]
        print("dead ends (nothing follows them):", dead)

        G = build_G(P, alpha)
        pi = find_pi(G)
        print(f"\npi (alpha = {alpha}):", np.round(pi, 3))
        print("pi from power method:", np.round(power_method(G), 3))
        check(G, pi)
        print()
        compare(pi, plays, songs)
        print()
        try_alphas(P, songs)
        return small, P, pi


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
    # print("pi from power method:", np.round(power_method(G1), 3))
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

    print("-----------------------------------------------------------")

    print("Test for cleaned raw data")
    quick_test("spotify_history.csv") 

    

    

