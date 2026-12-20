> **Note:** This is an earlier version of our project. Our final project is **[hurricane-unmet-need](https://github.com/yunbozli/hurricane-unmet-need)** ([live site](https://yunbozli.github.io/hurricane-unmet-need/)).

# [Project title]

**Live demo:** open `index.html`, or the GitHub Pages link for this repository.

2027 Presidential SI Challenge, Trailblazer Track. Team MBHS T, Montgomery Blair High School.

## What it does

After a hurricane, did federal medical missions (ESF-8 mission assignments, led by HHS) match the number of medically fragile people exposed? Only ESF-8 missions are counted; other federal medical help (FEMA mass-care medical supplies for shelters under ESF-6, HHS public health emergencies, Medicare waivers, FEMA Public Assistance repaying states) is not, so total federal help is higher.

For each storm-state (one hurricane in one state; 63 of them, from 27 storms, 2016–2022), the tool does five things:

1. **Estimates medical exposure:** power-dependent Medicare residents in the state (HHS emPOWER) × the share of the state's homes that FEMA's Hazus model rates as damaged.
2. **Trains a two-part model** on every *other* storm. Part 1 is logistic regression for the chance of any federal medical (ESF-8) mission. Part 2 is ridge regression for the dollars when a mission is sent.
3. **Predicts expected ESF-8 mission help** for the held-out storm: chance × dollars.
4. **Compares** that with the actual help in FEMA Mission Assignments.
5. **Flags** the storm-state if it was expected to get at least $100,000 but got under 10% of that. A flag is a question for the state and FEMA, not proof that no one helped.

The demo page has four parts: a table of all 63 storm-states (inputs, expected dollars with the storm held out, actual dollars), a plot, a form to run the model on your own numbers, a training/test accuracy table with false positives, and which inputs matter (model weights and a PCA of the inputs). It runs the same model as the Python code.

## Results

- 16 of 63 storm-states were flagged, all with $0 of ESF-8 mission help.
- Exposure has the largest weight in whether any mission is sent.
- Property damage alone predicts help slightly better (Spearman 0.60 vs. 0.49; the uncertainty ranges overlap).

## Reproduce

```
cd analysis
python3 run_medical_exposure.py
python3 run_expected_help.py
```

This needs Python 3 with pandas, numpy, scipy, scikit-learn and matplotlib. Results are written to `results_medical/` and `results_expected_help/`. `master_storm_state.csv` is the audited input table.

`FLAG_CHECKS.md` holds the news and FEMA-release checks of the top flags, with sources.

## Data (all public)

- FEMA Mission Assignments
- HHS emPOWER
- FEMA Hazus Loss Library
- NOAA IBTrACS
- FEMA Disaster Declarations
- U.S. Census (ACS)

## SI tools

Claude (Anthropic) helped write code and gather sources. All results were checked by independent audits and by re-running the code against the public data.
