# SAE Feature Reliability: Interpretability and Causal Importance

## Research Question

Do SAE features represent stable, interpretable concepts, or are they merely mathematical decompositions of neural activations?

## Hypothesis

Semantically coherent SAE features will not necessarily have consistent causal effects on model behaviour. Interpretability, activation frequency, and causal importance may be weakly correlated.

## Model and Experimental Setup

The investigation used Gemma 2 2B and a JumpReLU SAE trained on the residual stream at layer 12. The SAE contains 32,768 features, each associated with a 2,304-dimensional residual representation.

A controlled dataset of 60 examples across six linguistic categories was used for feature discovery.

## Feature Identification

Feature 6897 emerged as a strong preliminary candidate associated with negation. It activated in all 10 original negation examples and none of the 50 examples from the other categories.

## Causal Intervention

Feature 6897 was subjected to ablation and activation steering. A separate control feature, 44, was also ablated.

The behavioural evaluation used 30 matched affirmative and negated sentence pairs, with continuation log-probabilities used to measure answer preference.

## Results

Feature 6897 activated in 83.33% of negated prompts and 46.67% of affirmative prompts in the behavioural evaluation.

Target ablation produced a mean expected-answer margin change of 0.000521 on negated prompts (Wilcoxon p = 0.763).

Target steering produced a mean change of 0.001562 (Wilcoxon p = 0.366).

Neither intervention demonstrated a statistically significant behavioural effect.

## Conclusion

The findings demonstrate a preliminary distinction between semantic association and causal influence. Feature 6897 was strongly associated with negation in the discovery dataset, but manipulating it did not produce a statistically significant change in negation-related answer preferences.

Further experiments across more features and intervention methods are required to establish whether this pattern generalises.

## Limitations

- The discovery corpus contained only 10 examples per category.
- The behavioural evaluation used 30 matched pairs.
- Only one principal target feature was investigated.
- Feature 44 was not a magnitude-matched control.
- The intervention design may not capture distributed or context-dependent causal effects.
- Model-centering compatibility should be documented and independently verified in future replications.
