# Amendments after the plan freeze

The plan freeze is `PLAN_FREEZE.json`. Every file changed after it is listed here, with its reason. Only bug fixes
that change no analysis rule are admissible. A change to `ANALYSIS_PLAN.md` or `mav/plan.py` needs a new plan version
instead; `mav/protocol.py freeze` refuses otherwise.

- 2026-12-14, `mav/score.py`: implementation fix, no rule change. ANALYSIS_PLAN.md §3 step 6 requires M2's
  known-answer results over all controls (k1_dev and k1_qual) and over k1_qual alone, but `score known` accepted one
  subset only. It now also accepts `--subset all`. Reader qualification still requires `k1_qual`
  (`protocol.py qualify` refuses any other subset).
