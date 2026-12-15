# Internet voting in India: cost and workforce model

Code and data for the article *Does Digitalisation Reduce Public Expenditure? A Cost and Administrative
Analysis of Internet Voting in India*, submitted to *Public Money & Management*.

The model asks when adding an internet voting channel to India's electronic voting machine (EVM) network
would lower total public expenditure on a Lok Sabha general election. It is a prospective, deterministic
model: every input is stated in `model_inputs.csv` with its evidence class and source, and every result in
the paper can be regenerated from it.

## Run it

Tested with Python 3.13, numpy 2.5 and matplotlib 3.11.

```bash
pip install -r requirements.txt
python3 pmm_cost_model.py      # writes outputs/ (under a second)
python3 make_figures.py        # writes figures/ (needs outputs/PMM_Tornado.csv)
```

`pmm_cost_model.py` uses only the Python standard library and accepts `--inputs` and `--out`.
`make_figures.py` needs numpy and matplotlib and reads `model_inputs.csv` and `outputs/` from its own
folder. To test another assumption, edit a value in `model_inputs.csv` and rerun both scripts.

## Files

| File | Contents | In the paper |
|---|---|---|
| `model_inputs.csv` | 139 inputs with unit, evidence class, source and notes | All tables and figures |
| `pmm_cost_model.py` | The model | |
| `make_figures.py` | Draws Figures 1 and 2 | Figures 1–2 |
| `outputs/PMM_Historical.csv` | Budget head 17.01 series and comparators | Table 1 |
| `outputs/PMM_Scenario_Results.csv` | Channel combinations, net fiscal change | Tables 2–3 |
| `outputs/PMM_Alternative_Conventions.csv` | Channel cost without the four booth conventions | Table 2, last row |
| `outputs/PMM_Cash_View.csv` | Five-year cash view | Table 4 |
| `outputs/PMM_Sensitivity_Grid.csv` | Grid over s and m, both cost bases | Figure 1 |
| `outputs/PMM_Breakeven.csv` | Break-even closure share m* by uptake | Results text |
| `outputs/PMM_Tornado.csv` | One-at-a-time sensitivity | Figure 2 |
| `outputs/PMM_Combined_Scenarios.csv` | Favourable and adverse combined cases | Results text |
| `outputs/PMM_Capacity_Check.csv` | Computing capacity and face-index memory | Digital model section |
| `outputs/PMM_Checks.txt` | Internal consistency checks | |
| `figures/` | Figures 1–2 (PNG 300 dpi, PDF, SVG) and their plot data | Figures 1–2 |
| `SOURCES.md` | Full references for the short source keys in `model_inputs.csv` | |

## Notation

- `s`: share of final votes cast through internet channels
- `q`: share of internet votes cast at supervised booths
- `m`: share of freed polling-station equivalents that are closed
- `c`: avoidable conduct cost of a closed station (₹12,160 low, ₹21,204 high)
- `e`: allocated EVM capital per station per Lok Sabha election (₹7,288)

Net fiscal change for one general election, in ₹ crore, positive = saving:

```
N = [m × s × PS × (c + e)] / 10^7 − C(s, q)
```

`PS` is the 1,052,664 polling stations of 2024, `10^7` converts rupees to crore, and `C(s, q)` is the
cost of the internet channel. Setting `e` to zero gives the operating basis used in the paper.

## Modes and checks

`mode="revised"` (the default) produces every result in the paper. `mode="alternative"` drops four booth
conventions and is reported only as a sensitivity check in Table 2.

`PMM_Checks.txt` compares 139 computed quantities with fixed reference values: 134 agree within the stated
tolerance and 5 differ. All 5 are in the alternative mode. Four are full-replacement totals, where the
reference values assumed a face-search cost that does not grow with the size of the index, whereas the
model scales search with index size. The fifth is one tornado bar in the alternative mode (16.1 against
17.3 crore). None affects a result reported in the paper.

## Evidence classes

The `evidence_class` column labels each input: `OBS`, `OBS_REPORTED` and `REPORTED` (recorded or officially reported
figures), `EST_RE` and `EST_BE` (revised and budget estimates, not spending), `RULE` and `RULE_2025`
(legal or administrative rules), `PRICE_2023` and `PRICE_2026` (dated prices), `PRODUCT` (product
specification), `DERIVED` and `DERIVED_AVG` (computed from other recorded figures), `PROTO` (prototype
benchmark), `DESIGN` and `DESIGN_EXAMPLE` (properties of the proposed design), `ASSUMPTION`,
`ILLUSTRATIVE` and `SCENARIO` (model assumptions). Prototype benchmarks are controlled single-component tests
on one server. They size computing only and say nothing about security, fairness or readiness for
national deployment. Model assumptions are illustrative and are tested in the sensitivity analysis.

## Citation and licence

Citation details will be added on publication. No licence has been chosen yet.
