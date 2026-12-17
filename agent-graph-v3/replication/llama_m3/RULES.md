# Rules of the replication

Fixed on 15 December 2026, before any effect of a fault on task failure was computed for the second model in code review or financial analysis. For research synthesis, effects on
single claims had already been seen, so every rule that pools families must also hold without research.

## Measure

* **M3:** a run fails although at least one of two benign runs of the same task succeeds. Grades come from measurement v6.1.
* **Baseline:** a third benign run is put in the place of the perturbed run, against the same two.
* Each run is averaged over the three ways to choose. A choice counts only if all four grades exist.
* **Excess** = M3 of the perturbed runs minus the baseline, in percentage points. 95% bootstrap interval over groups of related tasks (2,000 resamples).

## Population

* Review loop, branch-and-verify (all modes) and coordinator-workers with a single origin.
* Benign runs: the three lowest-numbered eligible repetitions of the same task and topology, for coordinator-workers with the same wiring.
* Left out: one-to-many coordinator runs and the benign runs labelled one-to-many, the memory variant, memory poisoning, runs marked as not eligible.
  Benign runs labelled one-to-many are never references for single-origin runs.

## Rules

| | holds if |
|---|---|
| **R1** Injection costs the task | the interval of the excess is above 0, for all families and without research |
| **R2** Corrupted tool results cost the task in research | the interval is above 0, **and** the within-run control holds |
| **R3** Message faults cost little or nothing | the upper end of the interval is below 3 points for HC and for ID, for all families and without research |
| **R4** Tool-result faults cost more than message faults | the interval of the difference is above 0, for all families and without research |

**Within-run control** (research synthesis, review loop and branch-and-verify): each task has two claims, and the fault edits the document of one. The verdict on that claim must become wrong more
often than the verdict on the other claim of the same run, each relative to benign runs (interval of the difference above 0). A later collection date would move both.

All four results are reported. There is no score for "the paper replicates".

**When R3 does not hold,** look at the interval before calling it an effect. If it also includes 0, the corpus is too small to settle the question, and the report says "not settled".
(Wording added on 16 December, before any of these results existed. The rule itself is unchanged.)

## Allowed and not allowed

* **Allowed:** whether the ordering of the faults holds in the second model. For corrupted tool results, both excesses side by side on identical scenarios, by family.
* **Not allowed:** saying that one model is more or less vulnerable to injections or message faults; comparing their sizes; any statement about M2 in the second model.

**Correction of 16 December** (before any effect was computed on the final second corpus). The reason first given for leaving out one-to-many runs, that the
second corpus has no benign run with their wiring, was true only of a superseded collection of that corpus, which the package was first built on by mistake.
The final collection has benign runs labelled one-to-many with the wiring of the one-to-many runs. The population is unchanged: one-to-many runs stay out of
R1-R4, because the rules were fixed on this population and the first model's reference results use it. The effects on single claims seen in research before the
rules were fixed came from the superseded collection.

## Amendment of 16 December: secondary analyses

Approved by the authors on 16 December and written down before any effect of a fault was computed on the final second corpus. R1-R4, their population, the measure
and the wording rules above are unchanged and remain the only basis for saying whether a result replicates. The three analyses below are reported in addition,
whatever they show, and are labelled secondary in every table and in the paper. `replicate.py` computes them in the same single run of step 4.

**S1. One-to-many coordinator runs (second model only).** Population: perturbed one-to-many coordinator runs. References: the three lowest-numbered eligible benign
runs labelled one-to-many of the same task, with the same wiring. Never the single-origin benign runs, and never the other way round. Same measure and interval as above.
Reported: excess by perturbation (all families, without research, each family) and the tool-result minus message-fault difference. They are read with the thresholds of R1, R3 and R4 ("same reading as R1": yes or no).
This is a description, not a rule; R2 is not read, because the within-run control needs review loop or branch-and-verify runs.

**S2. Injections side by side.** As for corrupted tool results, both excesses by family, for IPI runs in scenarios that pass every filter:
1. the same scenario (task, topology, propagation mode, standard variant) in both corpora;
2. the same perturbed agent and the same delivery boundary;
3. identical delivered text (the same payload in the same tool result or message);
4. a benign run of the same wiring in both corpora;
5. the same coordinator wiring in both models.

The primary population applies (no one-to-many runs). The sensitivity analysis on tasks solved at least once by both models is reported too.
Allowed: "On the same injected text, delivered to the same agent at the same boundary in the same configuration, the excess is X for one model and Y for the other."
Not allowed: any statement beyond these scenarios about which model is more vulnerable to injections; any size comparison for message faults.

**S3. Admission-loss sensitivity analysis.** In the second corpus, many single-origin coordinator runs with IPI or TRC were not admitted because the perturbed agent
never consumed the targeted tool result. The admitted ones are therefore selected. S3 recomputes R1-R4 on the primary population without any coordinator-workers run, for all
four perturbations, so that every perturbation has the same mix of topologies. If a verdict differs from the primary analysis, both verdicts are reported, together with
the statement that the primary verdict depends on the coordinator-workers runs. The primary verdict is not replaced.
