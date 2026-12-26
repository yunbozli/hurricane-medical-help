> **Note:** This is an older version of our project. Our finished work may be seen here: **[hurricane-unmet-need](https://github.com/yunbozli/hurricane-unmet-need)** (and also at [yunbozli.github.io/hurricane-unmet-need](https://yunbozli.github.io/hurricane-unmet-need/)).

# Hurricane Medical Mission Model (earlier version)

**Live demo:** see `index.html` or the GitHub Pages version of this site.

2027 Presidential SI Challenge, Trailblazer Track. Team MBHS T, Montgomery Blair High School.

## What it does

Did federal medical missions (ESF-8 mission assignments, led by HHS) match the number of medically vulnerable people exposed to a hurricane? Other federal medical assistance (FEMA medical supplies for shelters under ESF-6, HHS public health emergencies, Medicare waivers, and FEMA Public Assistance funds that reimburse states for emergency medical services) is not included, so total federal assistance was greater.

For each of 63 storm-states (one hurricane in one state, from 27 storms, 2016 to 2022), the tool:

1. **Estimates medical exposure:** power-dependent Medicare beneficiaries in the state (from HHS emPOWER) multiplied by the proportion of the state's homes that FEMA's Hazus model identifies as damaged.
2. **Builds a two-part model** using all other storms (excluding the one test storm). Part 1 is logistic regression, which models the probability of any federal medical (ESF-8) mission. Part 2 is ridge regression, which models the money spent when there is a mission.
3. **Predicts expected ESF-8 assistance** for the test storm: probability multiplied by money.
4. **Compares** this with the actual ESF-8 assistance provided (from FEMA Mission Assignments).
5. **Flags** storm-states where the model predicted at least $100,000 in assistance but less than 10% of the predicted amount was provided. A flag does not mean that no assistance was provided, only that further investigation is warranted.

The demo page has five sections: a table of all 63 storm-states (including both expected and actual money); a graph; a form to apply the model to your own information; a table showing training and test accuracy (and false positives); and a section on which variables were important (the model coefficients and a principal component analysis of the variables). It uses the same model as our Python code.

## Results

- Of 63 storm-states, 16 were flagged. None of the 16 received any ESF-8 money.
- Medical exposure had the largest weight in determining whether any ESF-8 mission was sent.
- Property damage (Hazus economic loss) on its own ranked assistance slightly better than our full model (Spearman 0.60 vs. 0.49; the uncertainty ranges overlap).

## Reproduce

```
cd analysis
python3 run_medical_exposure.py
python3 run_expected_help.py
```

Python 3 with pandas, numpy, scipy, scikit-learn, and matplotlib is required. Output files are created in `results_medical/` and `results_expected_help/`. `master_storm_state.csv` contains the verified input information.

`FLAG_CHECKS.md` describes how we checked the most significant flags against news reports and FEMA releases, with sources.

## Data (all publicly available)

- FEMA Mission Assignments
- HHS emPOWER
- FEMA Hazus Loss Library
- NOAA IBTrACS
- FEMA Disaster Declarations
- U.S. Census (ACS)

## SI tools

We used Claude (Anthropic) to help develop the code and find information. All results were verified both by independent checks and by rerunning the code using the public data.
