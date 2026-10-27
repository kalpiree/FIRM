import os
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
import random

USER_COL = 'user_id'
ITEM_COL = 'item_id'


INTENSITY_RANGES = {
    'low': (0.8, 0.9),
    'medium': (0.4, 0.6),
    'high': (0.0, 0.2)
}

def create_preference_prototypes(df):
    users = df[USER_COL].unique()
    items = df[ITEM_COL].unique()

    user_to_idx = {u: i for i, u in enumerate(users)}
    item_to_idx = {i: j for j, i in enumerate(items)}

    row_ind = [user_to_idx[u] for u in df[USER_COL]]
    col_ind = [item_to_idx[i] for i in df[ITEM_COL]]
    data = np.ones(len(df))
    prototypes = csr_matrix((data, (row_ind, col_ind)), shape=(len(users), len(items)))

    return prototypes, users, user_to_idx

def find_surrogate(user_idx, similarity_matrix, intensity):
    sim_scores = similarity_matrix[user_idx]
    min_sim, max_sim = INTENSITY_RANGES[intensity]
    valid_surrogates = np.where((sim_scores >= min_sim) & (sim_scores <= max_sim))[0]

    if len(valid_surrogates) == 0:
        target_mid = (min_sim + max_sim) / 2.0
        return np.argmin(np.abs(sim_scores - target_mid))

    return np.random.choice(valid_surrogates)

def inject_shift(original_seq, surrogate_seq, W=15, speed='abrupt'):
    tau = len(original_seq) // 2


    orig_items = list(original_seq)
    surr_items = list(surrogate_seq)

    new_sequence = orig_items[:tau]

    if speed == 'abrupt':
        remaining_len = len(orig_items) - tau
        new_sequence.extend(surr_items[:remaining_len] if len(surr_items) >= remaining_len else surr_items)

    elif speed == 'gradual':
        orig_ptr = tau
        surr_ptr = 0

        for step in range(W):
            if orig_ptr >= len(orig_items) or surr_ptr >= len(surr_items):
                break

            prob_surrogate = step / (W - 1) if W > 1 else 1.0

            if random.random() < prob_surrogate:
                new_sequence.append(surr_items[surr_ptr])
                surr_ptr += 1
            else:
                new_sequence.append(orig_items[orig_ptr])
                orig_ptr += 1

        remaining_len = len(orig_items) - len(new_sequence)
        if remaining_len > 0:
            new_sequence.extend(surr_items[surr_ptr : surr_ptr + remaining_len])

    return new_sequence

def generate_synthetic_dataset(dataset_name, intensity='high', speed='abrupt', W=15):

    input_path = f"../datasets/{dataset_name}.csv"
    output_path = f"../datasets/{dataset_name}_synthetic_{intensity}_{speed}.csv"

    print(f"Loading {input_path}...")
    df = pd.read_csv(input_path)
    df = df.sort_values([USER_COL])

    print("Computing similarity matrix...")
    prototypes, users, user_to_idx = create_preference_prototypes(df)

    similarity_matrix = cosine_similarity(prototypes)

    np.fill_diagonal(similarity_matrix, -1)
    user_sequences = df.groupby(USER_COL)[ITEM_COL].apply(list).to_dict()

    synthetic_records = []

    print(f"Injecting {intensity} intensity, {speed} speed shifts...")
    for user in users:
        u_idx = user_to_idx[user]
        orig_seq = user_sequences[user]
        if len(orig_seq) < W + 5:
            surr_seq = orig_seq
            new_seq = orig_seq
        else:
            surrogate_idx = find_surrogate(u_idx, similarity_matrix, intensity)
            surrogate_user = users[surrogate_idx]
            surrogate_seq = user_sequences[surrogate_user]

            new_seq = inject_shift(orig_seq, surrogate_seq, W=W, speed=speed)
        for t, item in enumerate(new_seq):
            synthetic_records.append({
                USER_COL: user,
                ITEM_COL: item,

            })

    synthetic_df = pd.DataFrame(synthetic_records)
    synthetic_df.to_csv(output_path, index=False)
    print(f"Saved synthetic dataset to: {output_path}\n")

if __name__ == "__main__":
    dataset_target = "bookcrossing"
    for speed in ['abrupt', 'gradual']:
        for intensity in ['low', 'medium', 'high']:
            generate_synthetic_dataset(dataset_target, intensity=intensity, speed=speed, W=15)
