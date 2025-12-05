We sincerely thank all reviewers for their thorough evaluation and constructive feedback. Below we provide a concise yet comprehensive summary of the core strengths of our work and how the revised manuscript fully addresses every major concern.

The reviewers reached a consensus on the significant value PhaseFormer brings to the field, highlighting three key dimensions:

- **Conceptual Novelty & Structural Stability:** Reviewers consistently praised the shift from patches to phases. Reviewer **X2Dk** highlighted the "conceptual novelty" of the phase-based view, while Reviewer **Nubb** emphasized that our method "directly targets the instability of patch-based representations". Reviewer **bPyT** further noted that the architecture is "substantially novel", confirming that our paradigm offers a distinct and valuable complement to existing approaches.
- **Extreme Efficiency with SOTA Performance:** The trade-off between efficiency and accuracy was a major point of praise. Reviewers **Nubb** and **ZUVB** were impressed that PhaseFormer reduces FLOPs/parameters by "orders of magnitude" (up to 99.9% reduction) while maintaining or improving accuracy. Reviewer **bPyT** explicitly stated that PhaseFormer "establishes a new best performance among these parameter-efficient models".
- **Theoretical & Principled Design:** The rigorous foundation of our work was well-received. Reviewers **Nubb** and **ZUVB** commended the "principled basis" provided by our theoretical stability theorems and empirical analyses (PCA/MMD/t-SNE), confirming that the performance gains are grounded in a robust theoretical framework.

Regarding the concerns raised by the reviewers, we have provided detailed, point-by-point responses and incorporated substantive revisions into the manuscript:

- **Period sensitivity & robustness.**
  We added comprehensive sensitivity studies showing that using non-optimal periods leads only to gradual, controlled degradation rather than failure. We also highlighted that PhaseFormer already performs competitively on weakly periodic datasets in the original benchmarks, demonstrating that **the model does not collapse when periodicity becomes unstable**. Additionally, the revised manuscript explicitly clarifies and strengthens the description of our adaptive, data-driven period estimation mechanism.
- **Expanded comparison coverage.**
  Following reviewer suggestions, we have included additional baselines (PatchMLP, CycleNet, and several recent time-series foundation models). The results consistently show that **PhaseFormer remains broadly competitive** despite its extremely small parameter scale, further reinforcing the effectiveness and generality of the proposed paradigm.
- **Additional clarifications & new analyses.**
  We incorporated new reconstruction experiments to evaluate the preservation of fine-grained temporal details, expanded the theoretical explanations to better connect the stability theorem with practical forecasting settings, and clarified hyperparameter tuning, architectural assumptions, and behavior under multi-periodic or irregular conditions.

Although an OpenReview system issue prevented further discussion, the reviewers had already indicated in their final visible comments that **their concerns were fully addressed**, and most expressed **a clearly positive stance** following the rebuttal.

- Reviewer **bPyT** noted that the responses “significantly contribute toward resolving my concerns.”
- Reviewer **Nubb** stated that the clarifications were consistent with their “overall positive review.”
- Reviewer **ZUVB** explicitly decided to maintain a positive score.
- Reviewer **X2Dk**, while unable to provide a follow-up comment due to the platform issue, had all their raised questions addressed through the additional analyses and clarifications.

We hope that these substantive improvements, together with the reviewers' post-rebuttal positions, will be informative for the AC’s final decision.
