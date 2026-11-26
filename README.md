# SAE Feature Reliability

## Research Question

Do Sparse Autoencoder (SAE) features represent stable, interpretable concepts, or are they merely convenient mathematical decompositions of neural activations?

## Hypothesis

SAE features that appear semantically coherent will not necessarily have consistent causal effects on model behaviour.

In particular, feature interpretability, activation frequency, and causal importance may be weakly correlated.

## Experimental Setup

| Component | Configuration |
|---|---|
| Base model | Gemma 2 2B |
| Model framework | TransformerLens |
| SAE framework | SAELens |
| SAE release | `gemma-2-2b-res-matryoshka-dc` |
| SAE hook | `blocks.12.hook_resid_post` |
| SAE architecture | JumpReLU |
| Model residual dimension | 2304 |
| SAE feature dimension | 32768 |
| Main candidate feature | 6897 |
| Exploratory control feature | 44 |
| Random seed | 77 |

## Research Stages

1. **Feature Extraction and Analysis:** Extract residual-stream activations, encode them using the SAE, and identify candidate features.
2. **Causal Interventions:** Ablate or steer selected SAE features and evaluate changes in model behaviour.
3. **Statistical Evaluation:** Estimate intervention effects, confidence intervals, and statistical significance.

## Outcome
We investigated whether Sparse Autoencoder (SAE) features represent stable, interpretable concepts or primarily serve as mathematical decompositions of neural activations. We also examined the relationship between feature interpretability, activation frequency, and causal importance using Gemma 2 2B and an SAE trained on the residual stream at layer 12.

A controlled corpus of 60 examples across six linguistic categories was constructed. SAE feature analysis identified feature 6897 as a strong preliminary candidate associated with negation. It activated in all 10 original negation examples and none of the 50 examples from other categories. In a subsequent behavioural dataset, it activated in 83.33% of negated prompts and 46.67% of affirmative prompts.

Causal interventions tested feature 6897 through ablation and activation steering. Neither produced statistically significant changes in negation-related answer preferences. Ablation produced a mean expected-answer margin change of 0.000521 (p = 0.763), while steering produced a change of 0.001562 (p = 0.366). Neither intervention produced a significant negation-selective effect after statistical testing.

These findings provide preliminary support for the hypothesis that semantic coherence and activation frequency do not necessarily imply causal importance. Feature 6897 displayed a strong association with negation but showed limited measurable behavioural influence under the tested intervention conditions.

However, the results do not establish that SAE features are generally unstable or merely mathematical decompositions. The experiment examined one principal candidate feature, a relatively small controlled dataset, and a specific intervention design. Broader testing across multiple features, concepts, and behavioural tasks is necessary.

**Conclusion** There is a preliminary distinction between semantic interpretability and causal influence, but further evidence is required to establish how consistently this relationship holds across SAE features.
