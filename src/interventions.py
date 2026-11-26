# Implement SAE feature ablation and steering.

import torch


def make_feature_intervention(
    sae,
    feature_id,
    scale,
    prompt_length
):

    def intervention_hook(resid, hook):

        resid_fp32 = resid.float()

        with torch.no_grad():

            feature_acts = sae.encode(resid_fp32)

            modified_acts = feature_acts.clone()

            prompt_acts = feature_acts[
                :, :prompt_length, feature_id
            ]

            active_mask = prompt_acts > 0

            original_values = modified_acts[
                :, :prompt_length, feature_id
            ].clone()

            new_values = original_values * scale

            modified_acts[
                :, :prompt_length, feature_id
            ] = torch.where(
                active_mask,
                new_values,
                original_values
            )

            delta_features = (
                modified_acts - feature_acts
            )

            residual_delta = torch.matmul(
                delta_features,
                sae.W_dec
            )

            intervened_resid = (
                resid_fp32 + residual_delta
            )

        return intervened_resid.to(resid.dtype)

    return intervention_hook


def score_continuation(
    model,
    sae,
    prompt,
    continuation,
    hook_name,
    feature_id=None,
    scale=1.0
):

    prompt_tokens = model.to_tokens(
        prompt,
        prepend_bos=True
    )

    full_tokens = model.to_tokens(
        prompt + continuation,
        prepend_bos=True
    )

    prompt_length = prompt_tokens.shape[1]

    with torch.no_grad():

        if feature_id is None:

            logits = model(full_tokens)

        else:

            hook = make_feature_intervention(
                sae,
                feature_id,
                scale,
                prompt_length
            )

            logits = model.run_with_hooks(
                full_tokens,
                fwd_hooks=[(hook_name, hook)]
            )

        log_probs = torch.log_softmax(
            logits[:, :-1, :].float(),
            dim=-1
        )

        target_tokens = full_tokens[:, 1:]

        token_log_probs = log_probs.gather(
            dim=-1,
            index=target_tokens.unsqueeze(-1)
        ).squeeze(-1)

        continuation_scores = token_log_probs[
            :, prompt_length - 1:
        ]

        return continuation_scores.sum().item()
