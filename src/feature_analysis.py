# Extract and analyse SAE activations.

import torch
import numpy as np
import pandas as pd


def extract_activations(model, sae, texts, hook_name):

    activation_records = []

    for text in texts:

        tokens = model.to_tokens(
            text,
            prepend_bos=True
        )

        with torch.no_grad():

            _, cache = model.run_with_cache(
                tokens,
                names_filter=lambda name: name == hook_name
            )

            residual = cache[hook_name].float()

            feature_acts = sae.encode(residual)

        activation_records.append({
            "text": text,
            "tokens": tokens.cpu(),
            "activations": feature_acts.cpu()
        })

    return activation_records


def calculate_feature_statistics(
    activation_records,
    labels
):

    records = []

    for index, item in enumerate(activation_records):

        acts = item["activations"].squeeze(0)

        records.append({
            "example_id": index,
            "category": labels[index],
            "mean_activation": acts.mean().item(),
            "active_features": (acts > 0).sum().item()
        })

    return pd.DataFrame(records)


def calculate_category_feature_means(
    activation_records,
    labels
):

    category_activations = {}

    for item, category in zip(
        activation_records,
        labels
    ):

        acts = item["activations"].squeeze(0)

        example_mean = acts.mean(dim=0)

        category_activations.setdefault(
            category, []
        ).append(example_mean)

    return {
        category: torch.stack(values).mean(dim=0)
        for category, values in category_activations.items()
    }


def calculate_selectivity(category_means):

    categories = list(category_means.keys())

    matrix = torch.stack([
        category_means[c]
        for c in categories
    ])

    total = matrix.sum(dim=0) + 1e-8

    selectivity = matrix / total

    return pd.DataFrame(
        selectivity.T.numpy(),
        columns=categories
    )
