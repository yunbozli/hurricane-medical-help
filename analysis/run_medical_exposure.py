"""
Medical exposure and help per unit of exposure (options 1 + 2, Dec 19, 2026). Rules fixed before looking at results.

1. MEDICAL EXPOSURE (estimate of risk, not measured need):
     exposed = power-dependent Medicare residents in the state (HHS emPOWER, 12-month average for the storm year)
               x share of the state's households in homes Hazus says were damaged (Affected + Minor + Major + Destroyed,
                 divided by Census households, capped at 1)
   Secondary version: heavy damage only (Major + Destroyed).
   Assumption: power-dependent residents are spread like households across the state (emPOWER is state-level here).
   Rows: storm-states with both emPOWER (2016 on) and a Hazus run.

2. CHECK that exposure tracks real harm: Spearman correlation of exposure with NOAA INDIRECT deaths + injuries (often medical:
   power loss, missed dialysis, generator carbon monoxide), compared with Hazus economic loss alone.

3. HELP PER UNIT OF EXPOSURE: federal medical (ESF-8) dollars per exposed person.
   Does federal medical help scale with medical exposure? Spearman (exposure vs ESF-8 dollars), compared with economic loss.
   UNDER-SERVED: exposure in the top half of these rows AND (no federal medical mission OR dollars per exposed person in the
   bottom quarter of rows that had a mission). Ranked by exposure. Candidates for review, not findings.
Output: results_medical/
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_medical")
os.makedirs(OUT, exist_ok=True)

m = pd.read_csv(os.path.join(HERE, "master_storm_state.csv"))
d = m[m.power_dependent_dme_avg.notna() & m.hazus_EconLoss.notna()].copy()
hh = d.census_households
d["damaged_share"] = ((d.hazus_Affected + d.hazus_Minor + d.hazus_Major + d.hazus_Destroyed) / hh).clip(upper=1)
d["heavy_share"] = ((d.hazus_Major + d.hazus_Destroyed) / hh).clip(upper=1)
d["exposed"] = d.power_dependent_dme_avg * d.damaged_share
d["exposed_heavy"] = d.power_dependent_dme_avg * d.heavy_share
d["indirect_harm"] = d.deaths_indirect + d.injuries_indirect
d["dollars_per_exposed"] = np.where(d.exposed > 0, d.esf8_dollars / d.exposed, np.nan)

def rho(a, b):
    r, p = spearmanr(d[a], d[b]); return round(r, 3), round(p, 4)

check = pd.DataFrame([
    {"question": "Does exposure track NOAA indirect deaths + injuries?", "measure": "exposure (any damage)", "spearman_p": rho("exposed", "indirect_harm")},
    {"question": "", "measure": "exposure (heavy damage)", "spearman_p": rho("exposed_heavy", "indirect_harm")},
    {"question": "", "measure": "Hazus economic loss alone", "spearman_p": rho("hazus_EconLoss", "indirect_harm")},
    {"question": "Does federal medical help scale with exposure?", "measure": "exposure (any damage) vs ESF-8 dollars", "spearman_p": rho("exposed", "esf8_dollars")},
    {"question": "", "measure": "exposure (heavy damage) vs ESF-8 dollars", "spearman_p": rho("exposed_heavy", "esf8_dollars")},
    {"question": "", "measure": "Hazus economic loss vs ESF-8 dollars", "spearman_p": rho("hazus_EconLoss", "esf8_dollars")},
])
check[["spearman", "p_value"]] = pd.DataFrame(check.spearman_p.tolist(), index=check.index)
check = check.drop(columns="spearman_p")
check.to_csv(os.path.join(OUT, "exposure_checks.csv"), index=False)

d["exposure_rank"] = d.exposed.rank(pct=True)
pos = d[d.esf8_dollars > 0]
q25 = pos.dollars_per_exposed.quantile(0.25)
d["under_served"] = ((d.exposure_rank >= 0.5) & ((d.esf8_dollars == 0) | (d.dollars_per_exposed <= q25))).astype(int)
cols = ["storm", "year", "state", "exposed", "exposed_heavy", "exposure_rank", "esf8_dollars", "esf8_records", "dollars_per_exposed",
        "power_dependent_dme_avg", "damaged_share", "indirect_harm", "survivor_applications", "under_served"]
d.sort_values("exposed", ascending=False)[cols].round(3).to_csv(os.path.join(OUT, "medical_exposure_by_storm_state.csv"), index=False)
us = d[d.under_served == 1].sort_values("exposed", ascending=False)[cols]
us.round(1).to_csv(os.path.join(OUT, "under_served.csv"), index=False)

# figure
# Shows: Federal medical help vs medical exposure: scatter, power-dependent residents in damaged homes across, ESF-8 dollars up (log),
#        63 storm-states 2016-2022; help rises with exposure (Spearman 0.538) but 20 rows are under-served (orange), e.g. Zeta-LA, Sally-AL.
# Methods:
# 1. Rows: storm-states in master_storm_state.csv with HHS emPOWER (2016 on) and a Hazus run.
# 2. Exposure = emPOWER power-dependent Medicare residents (state, storm year) x share of Census households in homes Hazus rates damaged.
# 3. Help = net federal medical (ESF-8) mission dollars from FEMA Mission Assignments.
# 4. Rows with $0 are drawn on a band at the bottom. Labels: missions over $5M, all under-served rows with a mission, the 6 highest-exposure under-served rows with $0.
# 5. Under-served = exposure in the top half and either no mission or dollars per exposed person in the bottom quarter of rows with a mission.
fig, ax = plt.subplots(figsize=(7, 5))
floor = 3e2
y = d.esf8_dollars.where(d.esf8_dollars > 0, floor)
col = np.where(d.under_served == 1, "#d9822b", np.where(d.esf8_dollars > 0, "#2f6db5", "#9aa5b1"))
ax.scatter(d.exposed, y, c=col, s=40, edgecolors="white", zorder=3)
lab = pd.concat([d[d.esf8_dollars > 5e6], d[(d.under_served == 1) & (d.esf8_dollars > 0)],
                 d[(d.under_served == 1) & (d.esf8_dollars == 0)].nlargest(6, "exposed")])
k = 0
for _, r in lab.iterrows():
    zero = r.esf8_dollars == 0
    dy = (12 + 9 * (k % 3)) * (1 if k % 2 == 0 else -1) if zero else 3
    k += int(zero)
    ax.annotate(f"{r.storm.title()}-{r.state} {r.year}", (r.exposed, max(r.esf8_dollars, floor)), fontsize=6.5, xytext=(2, dy),
                textcoords="offset points", arrowprops=dict(arrowstyle="-", lw=0.4, color="grey") if zero else None)
ax.set_xscale("log"); ax.set_yscale("log")
ax.axhline(floor * 2.5, c="lightgrey", lw=0.8); ax.set_ylim(floor * 0.45, d.esf8_dollars.max() * 3)
ax.text(d.exposed.min(), floor * 0.62, "no federal medical mission ($0)", fontsize=7, color="grey")
ax.set_xlabel("Power-dependent residents in damaged homes (estimated)")
ax.set_ylabel("Federal medical (ESF-8) mission dollars")
ax.set_title("Federal medical help vs. medical exposure, hurricanes 2016-2022")
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker="o", ls="", c=c, label=l) for c, l in
                   [("#2f6db5", "got a mission"), ("#9aa5b1", "no mission, lower exposure"), ("#d9822b", "under-served (review)")]],
          fontsize=7, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "help_vs_medical_exposure.png"), dpi=170); plt.close(fig)

pd.set_option("display.width", 220)
print(f"rows {len(d)}, storms {d.storm_id.nunique() if 'storm_id' in d else d[['storm','year']].drop_duplicates().shape[0]}, with mission {int((d.esf8_dollars>0).sum())}")
print(check.to_string(index=False)); print()
print(f"bottom-quarter cutoff (dollars per exposed person, rows with a mission): {q25:.1f}")
print(f"Under-served: {len(us)}"); print(us.round(2).to_string(index=False)); print()
print("Top 15 by exposure:"); print(d.sort_values("exposed", ascending=False)[cols].head(15).round(2).to_string(index=False))
