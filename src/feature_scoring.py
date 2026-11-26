# Identify candidate features and calculate activation statistics.

import torch
import pandas as pd


def rank_features(
    activation_records,
    labels,
    target_category
):

    category_features = {}

    for item, category in zip(
        activation_records,
        labels
    ):

        acts = item["activations"].squeeze(0)

        mean_activation = acts.mean(dim=0)

        category_features.setdefault(
            category, []
        ).append(mean_activation)

    category_means = {
        category: torch.stack(values).mean(dim=0)
        for category, values in category_features.items()
    }

    target_mean = category_means[target_category]

    other_means = torch.stack([
        value
        for category, value in category_means.items()
        if category != target_category
    ])

    other_mean = other_means.mean(dim=0)

    selectivity = target_mean / (
        target_mean + other_mean + 1e-8
    )

    difference = target_mean - other_mean

    ranked = pd.DataFrame({
        "feature_id": range(len(target_mean)),
        "target_mean": target_mean.numpy(),
        "other_mean": other_mean.numpy(),
        "selectivity": selectivity.numpy(),
        "activation_difference": difference.numpy()
    })

    return ranked.sort_values(
        "activation_difference",
        ascending=False
    )


def inspect_feature(
    activation_records,
    feature_id
):

    results = []

    for index, item in enumerate(activation_records):

        acts = item["activations"].squeeze(0)

        feature_values = acts[:, feature_id]

        active_positions = torch.where(
            feature_values > 0
        )[0]

        results.append({
            "example_id": index,
            "mean_activation": feature_values.mean().item(),
            "maximum_activation": feature_values.max().item(),
            "active_positions": len(active_positions)
        })

    return pd.DataFrame(results)
