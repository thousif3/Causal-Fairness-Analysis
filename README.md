# Causal fairness analysis: German Credit

A Python analysis that asks whether credit approval differs by sex, and if so, whether the gap is direct or runs through other factors such as loan amount and duration. It is a course project (Trustworthy Causal AI, Fall 2025). This page describes the method and the output; it is not a solution guide.

## Question
Men in the data are approved more often than women. Is the gap a direct effect of sex on the decision, an indirect effect through other variables, or noise?

## What the script does (`causal_analysis_2.py`)
1. Downloads the UCI Statlog German Credit data and keeps the 1,000 rows where sex can be read from the personal-status field (690 male, 310 female).
2. Builds a causal graph (10 nodes, 22 edges) and saves a picture of it.
3. Estimates the **total effect** of sex on approval with DoWhy and runs two refutation tests (random common cause, placebo treatment).
4. Estimates **natural direct and indirect effects** by modelling four mediators (credit amount, duration, job, housing) and comparing counterfactual predictions.
5. Saves an approval-rate table, a decomposition chart and prints a short interpretation.

## Results from the saved run (`Output.txt`)
| | Male | Female |
|---|---|---|
| Approval rate | 72.3% | 64.8% |

| Estimate | Value |
|---|---|
| Total effect (regression, DoWhy) | +3.98 points, p = 0.198, not significant |
| Natural direct effect | +5.11 points |
| Natural indirect effect | −1.23 points |

Both refutation tests passed. The script's own printout calls the direct effect "direct discrimination". With a total effect that is not significant, I would treat the direct-effect estimate as something to investigate with more data, not as a finding.

## Files
| File | What it is |
|---|---|
| `causal_analysis_2.py` | The analysis |
| `Output.txt` | Captured console output of one run |
| `Causal-Fairness-Analysis-...Loan-Approvals.pptx` | Slides for the course presentation |

## Run it
Status: **not tested** (the data is downloaded from the UCI archive at run time, and I did not run it in a clean environment).
```bash
pip install dowhy networkx matplotlib scikit-learn pandas numpy
python causal_analysis_2.py
```
It writes `table1_approval_rates.csv`, `causal_graph.png` and `decomposition_chart.png` to the current folder. The console output should look like `Output.txt`; small differences are possible, since I could not rerun it. It needs internet to fetch the data from the UCI archive.

## Limitations
- Sex is derived from a combined marital-status field, which is an imperfect proxy.
- The causal graph is assumed, not discovered; the answer depends on it.
- Natural effects come from fitted regression models, and the interval on them is computed from per-row predictions, not from resampling, so it understates the uncertainty.
- Small sample (1,000 rows) from one dataset.
- No dependency list or tests in the repo.

Built by Thousifuddin Shaik.
