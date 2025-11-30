We sincerely thank all reviewers for their thorough evaluation and constructive feedback. Below we provide a concise yet comprehensive summary of the core strengths of our work and how the revised manuscript fully addresses every major concern.

**PhaseFormer introduces a fundamentally new representation paradigm for time series forecasting.** Instead of relying on local patch slicing, our phase tokenization reorganizes sequences according to cross-cycle alignment, forming a structurally coherent and significantly more stable representation space. This paradigm **yields substantially lower drift, lower dimensionality, and stronger invariance than patch-based representations**, as evidenced by extensive empirical analyses and supported by theoretical stability results. The proposed cross-phase routing mechanism further enables highly expressive modeling with only ~1k parameters, allowing PhaseFormer to **achieve SOTA or highly competitive accuracy under extreme low budgets**. Together, the theory and experiments demonstrate strong mutual consistency and open a new structural design dimension for efficient forecasting models.

Regarding the concerns raised by reviewers, we have provided detailed, point-by-point responses and incorporated substantive revisions into the manuscript:

- **Period sensitivity & robustness.**
  We added comprehensive sensitivity studies showing that using non-optimal periods leads only to gradual, controlled degradation rather than failure. We also highlighted that PhaseFormer already performs competitively on weakly periodic datasets in the original benchmarks, demonstrating that **the model does not collapse when periodicity becomes unstable**. Additionally, the revised manuscript explicitly clarifies and strengthens the description of our adaptive, data-driven period estimation mechanism.
- **Expanded comparison coverage.**
  Following reviewer suggestions, we have included additional baselines (PatchMLP, CycleNet, and several recent time-series foundation models). The results consistently show that **PhaseFormer remains broadly competitive** despite its extremely small parameter scale, further reinforcing the effectiveness and generality of the proposed paradigm.
- **Additional clarifications & new analyses.**
  We incorporated new reconstruction experiments to evaluate the preservation of fine-grained temporal details, expanded the theoretical explanations to better connect the stability theorem with practical forecasting settings, and clarified hyperparameter tuning, architectural assumptions, and behavior under multi-periodic or irregular conditions.

Although an OpenReview system issue prevented further discussion, the reviewers had already indicated in their final visible comments that **their concerns were fully addressed**, and several expressed **a clearly positive stance** following the rebuttal.

- Reviewer **bPyT** noted that the responses “significantly contribute toward resolving my concerns.”
- Reviewer **Nubb** stated that the clarifications were consistent with their “overall positive review.”
- Reviewer **ZUVB** explicitly decided to maintain a positive score.
- Reviewer **X2Dk**, although unable to post a follow-up comment due to the platform issue, raised concerns that were moderate in scope and fully addressed through the additional analyses and clarifications incorporated into the revised manuscript.

We respectfully ask the AC to consider these substantive improvements and the reviewers’ post-rebuttal positions when making the final decision.
