#!/usr/bin/env python3
"""
pmm_cost_model.py

Deterministic cost and workforce model for adding an internet voting channel
to an Indian Lok Sabha general election.

Usage:
    python3 pmm_cost_model.py [--inputs model_inputs.csv] [--out outputs]

Outputs (written to the --out folder, default ./outputs):
    PMM_Scenario_Results.csv       channel-combination scenarios (Table 3)
    PMM_Alternative_Conventions.csv  channel cost without the four booth conventions (Table 2, last row)
    PMM_Sensitivity_Grid.csv       (s, m) grid, both cost bases, low/mid/high c (Figure 1)
    PMM_Breakeven.csv              break-even m* by s and cost basis
    PMM_Tornado.csv                one-at-a-time sensitivity around the central case (Figure 2)
    PMM_Combined_Scenarios.csv     joint favourable / adverse cases
    PMM_Cash_View.csv              five-year cash budget view (Table 4)
    PMM_Capacity_Check.csv         compute sizing, index memory, shards
    PMM_Historical.csv             head 17.01 series and comparators (Table 1)
    PMM_Checks.txt                 internal consistency checks against fixed reference values

Conventions
    s  share of final votes cast through internet channels
    q  share of internet final votes cast at supervised booths
    m  share of freed EVM station equivalents that are closed
    Money in INR crore (1 crore = 1e7 rupees) unless stated. Positive net = saving.

Two modes
    mode="revised"      (default) used for every result in the paper. Applies four booth
                        conventions: reserve staff paid allowances but not refreshments,
                        a booth-day floor matching the booth-equipment floor, certificate
                        servers rounded up, and supervised-service load from audits,
                        kiosk visits and identity referrals.
    mode="alternative"  the same model without those four conventions, reported as a
                        sensitivity check (Table 2, last row).
"""
import argparse
import copy
import csv
import math
import os

CR = 1e7  # rupees per crore


# --------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------
def load_inputs(path):
    P = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            P[row["name"]] = float(row["value"])
    return P


def derived(P):
    """Derived constants that do not depend on s, q or m."""
    D = {}
    D["turnout"] = P["V"] / P["E"]
    D["evm_stock_cr"] = P["PS"] * (P["bu_ratio"] * P["bu_price"] + P["cu_ratio"] * P["cu_price"]
                                   + P["vvpat_ratio"] * P["vvpat_price"]) / CR
    D["evm_per_LS_cr"] = D["evm_stock_cr"] / P["evm_life"] * P["cycle_years"] * P["ls_share"]
    D["e"] = D["evm_per_LS_cr"] * CR / P["PS"]          # rupees per station per LS election
    D["kit"] = (P["tablets_per_kit"] * P["tablet_price"] + P["printer_price"] * (1 + P["gst"])
                + P["ups_per_kit"] * P["ups_price"] + P["router_price"] + P["access_aids"])
    D["booth_cap"] = P["terminals"] * P["window_s"] / P["sec_per_voter"] * P["booth_util"]  # voters/booth-day
    D["kiosk_cap"] = P["window_s"] / (P["kiosk_minutes"] * 60) * P["booth_util"]           # visits/kiosk-day
    D["live_rate"] = 1.0 / ((1 - P["prompted_share"]) / P["live_passive"] + P["prompted_share"] / P["live_prompted"])
    D["cert_core_s"] = P["cert_ms_per_option"] * P["ballot_options"]
    D["station_party_pd"] = (1 + P["n_pollo_station"]) * P["reserve"] * P["duty_days"]  # person-days per station
    D["booth_floor_bd"] = math.ceil(P["booth_floor"] / P["PC_phase4"] * P["PC"])         # booth-days floor
    D["estab_per_LS_cr"] = P["estab_staff"] * P["estab_cost"] * P["cycle_years"] * P["ls_share"] / CR
    D["software_per_LS_cr"] = P["software_build"] / P["software_cycles"] * P["ls_share"]
    D["kit_LS_factor"] = P["cycle_years"] / P["kit_life"] * P["ls_share"]
    return D


# --------------------------------------------------------------------------
# digital channel cost C(s, q)
# --------------------------------------------------------------------------
def digital_cost(s, q, P, mode="revised", facilities=True, options=None):
    """Return dict of quantities and cost components for one general election.

    facilities=False removes every physical supervised facility (strict remote-only
    counterfactual). options: dict of overrides such as
        approx_search: True  -> search rate independent of index size
        gpu_price_key: 'gpu_price' or 'gpu_price_commercial'
        booth_mode: 'capacity' (default) or 'access_all_locations'
    """
    o = options or {}
    D = derived(P)
    r = {"s": s, "q": q}
    if s <= 0:
        r.update({k: 0.0 for k in ["R", "G", "cert_servers", "hosted", "sms", "helpdesk", "booth_staff",
                                   "booth_kit", "certification", "software", "establishment", "total",
                                   "B", "BD", "agent_days", "booth_pd", "online_votes"]})
        return r
    T = D["turnout"] if mode == "revised" else D["turnout"]  # exact turnout in both modes
    Vs = P["V"] * s
    r["online_votes"] = Vs
    # ---- peak identity load (shared by all internet votes) ----
    R = P["E_phase4"] * T * s * P["attempts"] / P["window_s"] * P["peak_factor"]
    r["R"] = R
    n_live = math.ceil(R / D["live_rate"] / P["util"])
    n_emb = math.ceil(R / P["embed_rate"] / P["util"])
    N_index = Vs * P["attempts"]
    if o.get("approx_search"):
        rate = P["search_rate_1M"]
    else:
        rate = P["search_rate_1M"] * P["search_index_ref"] / N_index
    n_search = math.ceil(R / rate / P["util"])
    sites = o.get("sites", P["sites"])
    per_site = n_live + n_emb + n_search + 3 * P["spare_per_tier"]
    G = per_site * sites
    r.update({"n_live": n_live, "n_emb": n_emb, "n_search": n_search, "G": G, "N_index": N_index})
    # memory check
    idx_gb = N_index * P["emb_dim"] * P["emb_bytes"] / 1e9
    r["index_gb"] = idx_gb
    r["min_shards"] = math.ceil(idx_gb / (P["gpu_mem_gb"] * P["gpu_mem_usable"]))
    r["search_gpus_ge_shards"] = n_search >= r["min_shards"]
    gst = 1 + P["gst"]
    full_d, tail_d, tail_f = P["full_days"], o.get("tail_days", P["tail_days"]), P["tail_fraction"]
    sched = lambda n: n * 24 * full_d + tail_f * n * 24 * tail_d
    gpu_price = P[o.get("gpu_price_key", "gpu_price")]
    gpu_cost = sched(G) * gpu_price * gst / CR
    # certificate checking servers
    cert_raw = R * D["cert_core_s"] / P["cores_per_server"] / P["util"]
    if mode == "alternative":
        cert_site = round(cert_raw)  # alternative convention rounds to the nearest server
    else:
        cert_site = math.ceil(cert_raw)
    Cs = sites * cert_site
    cert_cost = sched(Cs) * P["server8_price"] * gst / CR
    gw = math.ceil(R / P["gw_per_R"]) + P["gw_extra"]
    s8_site = gw + P["ledger_peers_site"] + P["view_audit_site"] + P["dashboard_site"] + P["monitoring_site"]
    other_cost = ((sites * s8_site * P["server8_price"] + sites * P["ordering_site"] * P["server4_price"]
                   + sites * P["hsm_per_site"] * P["hsm_price"]) * 24 * tail_d * gst / CR)
    store_gb = Vs * (P["attempts"] * P["store_attempt_kb"] + P["store_vote_kb"]) / 1e6
    cool_m = o.get("cool_months", P["cool_months"])
    store_cost = store_gb * P["copies"] * (P["hot_months"] * P["hot_price"] + cool_m * P["cool_price"]) * gst / CR
    egress_gb = Vs * P["egress_mb_vote"] / 1e3 + P["egress_fixed_gb"]
    egress_cost = egress_gb * P["egress_price"] * gst / CR
    r.update({"cert_servers": Cs, "s8_site": s8_site, "gpu_cost": gpu_cost, "cert_cost": cert_cost,
              "other_server_cost": other_cost, "storage_cost": store_cost, "egress_cost": egress_cost})
    r["hosted"] = gpu_cost + cert_cost + other_cost + store_cost + egress_cost
    # messages
    r["sms"] = Vs * ((1 - q) * P["sms_remote_per_attempt"] * P["attempts"] + q * P["sms_booth"]) * P["sms_price"] * gst / CR
    # helpdesk (remote voters)
    agent_days = Vs * (1 - q) * P["helpdesk_call_rate"] * P["helpdesk_call_h"] / P["helpdesk_day_h"]
    r["agent_days"] = agent_days
    r["helpdesk"] = agent_days * P["helpdesk_rate"] / CR
    # ---- supervised booths ----
    peak_share = P["E_phase4"] * T / P["V"]  # busiest-day share of all votes
    if not facilities:
        B = BD = 0
        kiosk_days = 0
    else:
        if mode == "alternative":
            sessions = Vs * q
            kiosk_days = 0
        else:
            sessions = (Vs * q * (1 + P["audit_rate"])
                        + Vs * (1 - q) * P["referral_rate"] * P["referral_minutes"] / (P["sec_per_voter"] / 60))
            kiosk_days = Vs * (1 - q) * P["kiosk_visit_rate"] / D["kiosk_cap"]
        bd_vote = sessions / D["booth_cap"]
        if o.get("booth_mode") == "access_all_locations":
            BD = max(math.ceil(bd_vote), int(P["PS"]))
            B = max(int(P["PS_phase4_max"]), math.ceil(BD * peak_share))
        else:
            if mode == "alternative":
                B = max(math.ceil(P["E_phase4"] * T * s * q / D["booth_cap"]), int(P["booth_floor"]))
                BD = math.ceil(Vs * q / D["booth_cap"])
            else:
                BD = max(math.ceil(max(bd_vote, kiosk_days)), D["booth_floor_bd"])
                B = max(math.ceil(max(bd_vote, kiosk_days) * peak_share), int(P["booth_floor"]))
    r["B"], r["BD"], r["kiosk_days"] = B, BD, kiosk_days
    staff = o.get("booth_staff", P["booth_staff"])
    pollo = staff - 1
    if mode == "alternative":
        per_bd = P["reserve"] * (P["po_lump"] + pollo * P["pollo_lump"] + staff * P["refresh_day"] * P["refresh_days"])
    else:  # same convention as the polling-party cost c_low: reserve on lump sums only
        per_bd = P["reserve"] * (P["po_lump"] + pollo * P["pollo_lump"]) + staff * P["refresh_day"] * P["refresh_days"]
    r["per_booth_day_rs"] = per_bd
    r["booth_staff"] = BD * per_bd / CR
    kit_factor = o.get("kit_LS_factor", D["kit_LS_factor"])
    r["booth_kit"] = B * D["kit"] * kit_factor / CR
    r["booth_kit_full_cash"] = B * D["kit"] / CR
    r["booth_pd"] = BD * staff * P["reserve"] * P["duty_days"]
    # ---- fixed items ----
    ls = o.get("ls_share", P["ls_share"])
    r["certification"] = o.get("certification", P["certification"])
    r["software"] = o.get("software_build", P["software_build"]) / P["software_cycles"] * ls
    r["establishment"] = (o.get("estab_staff", P["estab_staff"]) * o.get("estab_cost", P["estab_cost"])
                          * P["cycle_years"] * ls / CR)
    if "ls_share" in o:  # kit share follows the same allocation rule
        r["booth_kit"] = B * D["kit"] * P["cycle_years"] / P["kit_life"] * ls / CR
    r["omitted_allowance"] = o.get("omitted_per_bd", 0) * BD / CR + o.get("omitted_fixed", 0)
    comps = ["hosted", "sms", "helpdesk", "booth_staff", "certification", "booth_kit", "software",
             "establishment", "omitted_allowance"]
    r["total"] = sum(r[k] for k in comps)
    r["variable"] = r["hosted"] + r["sms"] + r["helpdesk"] + r["booth_staff"]
    r["fixed_alloc"] = r["certification"] + r["booth_kit"] + r["software"] + r["establishment"]
    # workforce
    r["soc_pd"] = P["soc_analysts_shift"] * P["soc_shifts"] * sites * P["soc_days"]
    r["trustee_pd"] = P["trustee_persons"] * P["trustees"] * P["trustee_days"]
    r["auditor_pd"] = P["auditors"] * P["auditor_days"]
    r["added_pd"] = r["booth_pd"] + agent_days + r["soc_pd"] + r["trustee_pd"] + r["auditor_pd"]
    r["permanent_pd_year"] = o.get("estab_staff", P["estab_staff"]) * P["working_days"]
    r["citizen_hours"] = Vs * (1 - q) * P["remote_minutes_saved"] / 60
    return r


# --------------------------------------------------------------------------
# net change and scenario metrics
# --------------------------------------------------------------------------
def net_change(s, q, m, c, P, mode="revised", include_e=True, C=None, options=None, facilities=True):
    D = derived(P)
    if C is None:
        C = digital_cost(s, q, P, mode, facilities=facilities, options=options)["total"]
    closed = m * s * P["PS"]
    e = D["e"] if include_e else 0.0
    saving = closed * (c + e) / CR
    return saving - C, saving, closed


def breakeven_m(s, q, c, P, mode="revised", include_e=True, options=None):
    D = derived(P)
    C = digital_cost(s, q, P, mode, options=options)["total"]
    e = D["e"] if include_e else 0.0
    full = s * P["PS"] * (c + e) / CR
    return C / full if full > 0 else float("inf")


def baseline(P):
    D = derived(P)
    comp = 1732.02 + 500.00
    return {"comparator": comp, "comparator_plus_evm": comp + D["evm_per_LS_cr"],
            "per_vote_plus_evm": (comp + D["evm_per_LS_cr"]) * CR / P["V"],
            "norm_party_pd": P["PS"] * D["station_party_pd"]}


def scenario_row(label, s, q, m, P, mode="revised", c_list=None, options=None, facilities=True,
                 full_replacement=False, note=""):
    """Compose one scenario row. full_replacement closes every station (m ignored)."""
    D = derived(P)
    c_list = c_list or [P["c_low"], P["c_high"]]
    r = digital_cost(s, q, P, mode, facilities=facilities, options=options)
    base = baseline(P)
    closed = P["PS"] if full_replacement else m * s * P["PS"]
    out = {"scenario": label, "s": s, "q": q, "m": (1.0 if full_replacement else m),
           "share_EVM": 1 - s, "share_remote": s * (1 - q), "share_supervised": s * q,
           "stations_removed": round(closed), "stations_retained": round(P["PS"] - closed),
           "busiest_day_booths": r.get("B", 0), "booth_days": r.get("BD", 0),
           "GPUs": r.get("G", 0), "cert_servers": r.get("cert_servers", 0),
           "new_digital_cost_cr": r["total"], "variable_cost_cr": r.get("variable", 0),
           "fixed_alloc_cr": r.get("fixed_alloc", 0), "hosted_cr": r.get("hosted", 0)}
    for tag, c in zip(["low", "high"], c_list):
        sav_op = closed * c / CR
        sav_lr = closed * (c + D["e"]) / CR
        out[f"avoided_conduct_{tag}_cr"] = sav_op
        out[f"net_excl_evm_{tag}_cr"] = sav_op - r["total"]
        out[f"net_incl_evm_{tag}_cr"] = sav_lr - r["total"]
        out[f"system_cost_per_vote_{tag}_rs"] = (base["comparator_plus_evm"] - sav_lr + r["total"]) * CR / P["V"]
    out["avoided_evm_capital_cr"] = closed * D["e"] / CR
    out["cost_per_online_vote_rs"] = r["total"] * CR / (P["V"] * s) if s > 0 else 0
    pd_saved = closed * D["station_party_pd"]
    out["pd_saved_station"] = pd_saved
    out["pd_added_election"] = r.get("added_pd", 0)
    out["pd_net_reduction"] = pd_saved - r.get("added_pd", 0)
    out["permanent_pd_year"] = r.get("permanent_pd_year", 0)
    out["citizen_hours_saved"] = r.get("citizen_hours", 0)
    out["note"] = note
    return out


def pilot_cost(P, include_software=False, mode="alternative"):
    D = derived(P)
    votes = P["pilot_pcs"] * P["pilot_electors_pc"] * 0.660 * P["pilot_s"]
    booths = math.ceil(votes * 0.3 / D["booth_cap"])
    if mode == "revised":
        booths = max(booths, math.ceil(P["pilot_pcs"] * P["booth_floor"] / P["PC_phase4"]))
    fixed = P["certification"] + P["pilot_team"] * P["estab_cost"] / CR + P["pilot_compute"]
    kit = booths * D["kit"] / CR
    if mode == "alternative":
        per_bd = P["reserve"] * (P["po_lump"] + 2 * P["pollo_lump"] + 3 * P["refresh_day"] * 2)
    else:
        per_bd = P["reserve"] * (P["po_lump"] + 2 * P["pollo_lump"]) + 3 * P["refresh_day"] * 2
    staff = booths * per_bd / CR
    sms = votes * (0.7 * 2 * 1.2 + 0.3) * P["sms_price"] * (1 + P["gst"]) / CR
    help_ = votes * 0.7 * 0.05 * 0.1 / 8 * P["helpdesk_rate"] / CR
    sw = P["software_build"] if include_software else 0.0
    total = fixed + kit + staff + sms + help_ + sw
    return {"online_votes": votes, "booths": booths, "fixed": fixed, "variable": kit + staff + sms + help_,
            "software": sw, "total": total, "per_vote_rs": total * CR / votes}


# --------------------------------------------------------------------------
# writers
# --------------------------------------------------------------------------
def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--inputs", default=os.path.join(here, "model_inputs.csv"))
    ap.add_argument("--out", default=os.path.join(here, "outputs"))
    a = ap.parse_args()
    P = load_inputs(a.inputs)
    D = derived(P)
    os.makedirs(a.out, exist_ok=True)
    c_mid = (P["c_low"] + P["c_high"]) / 2
    checks = []

    def chk(name, got, want, tol):
        ok = abs(got - want) <= tol
        checks.append(f"{'PASS' if ok else 'DIFF'}  {name}: model={got:,.4f} reference={want:,.4f} tol={tol}")
        return ok

    # ---------------- baseline anchors ----------------
    b = baseline(P)
    chk("Direct comparator (cr)", b["comparator"], 2232.02, 0.005)
    chk("Comparator + 2026-27 BE (cr)", b["comparator"] + 300, 2532.02, 0.005)
    cyc19 = sum(P[k] for k in ["h1701_2019_20_A", "h1701_2020_21_A", "h1701_2021_22_A",
                               "h1701_2022_23_A", "h1701_2023_24_A"])
    chk("2019 cycle (cr)", cyc19, 5259.21, 0.005)
    env = 1732.02 + 500 + P["h1702_2024_25_A"] + P["h1703_2024_25_A"] + P["h18_2024_25_A"] + P["d66_2024_25_A"]
    chk("Wider envelope (cr)", env, 4957.03, 0.005)
    chk("Cost per elector (Rs)", b["comparator"] * CR / P["E"], 22.78, 0.005)
    chk("Cost per vote (Rs)", b["comparator"] * CR / P["V"], 34.53, 0.005)
    chk("Cost per station (Rs)", b["comparator"] * CR / P["PS"], 21204, 0.5)
    chk("2019 per station (Rs)", cyc19 * CR / P["PS_2019"], 50674, 0.5)
    chk("EVM stock (cr)", D["evm_stock_cr"], 4602.77, 0.005)
    chk("EVM per LS election (cr)", D["evm_per_LS_cr"], 767.13, 0.005)
    chk("EVM per station e (Rs)", D["e"], 7288, 0.5)
    c_low_rebuilt = P["reserve"] * (P["po_lump"] + P["n_pollo_station"] * P["pollo_lump"]) + \
        (1 + P["n_pollo_station"]) * P["refresh_days"] * P["refresh_day"]
    chk("c_low per station (Rs)", c_low_rebuilt, 12160, 0.5)
    chk("Allowance total (cr)", c_low_rebuilt * P["PS"] / CR, 1280, 1.0)
    chk("Norm-based staff floor (million)", P["PS"] * 4 * P["reserve"] / 1e6, 5.05, 0.005)
    chk("Booth kit (Rs)", D["kit"], 161983, 0.5)
    chk("Booth capacity (voters/day)", D["booth_cap"], 924, 0.001)
    chk("Liveness rate (/s)", D["live_rate"], 26.4, 0.05)
    chk("Per-vote system cost (Rs)", b["per_vote_plus_evm"], 46.40, 0.005)
    chk("Turnout V/E", D["turnout"], 0.660, 0.0005)
    # face-index size
    N15 = P["V"] * 0.15 * P["attempts"]
    checks.append(f"NOTE  face-index size at 15%: N = {N15:,.0f} = {N15/1e7:.2f} crore = {N15:.4e}. "
                  f"Per-GPU search rate = {P['search_rate_1M']*1e6/N15:.2f}/s.")

    # ---------------- alternative booth conventions ----------------
    src_rows = []
    want = {0.05: dict(R=354, G=60, gpu=0.53, cert=112, srv=2.07, sto=0.14, sms=0.98, B=1896, BD=10494,
                       kit=15.36, staff=10.33, help=2.12, total=172.78),
            0.15: dict(R=1062, G=190, gpu=1.68, cert=334, srv=2.66, sto=0.27, sms=2.95, B=5688, BD=31482,
                       kit=46.07, staff=30.98, help=6.36, total=232.22),
            0.30: dict(R=2123, G=464, gpu=4.11, cert=668, srv=3.54, sto=0.45, sms=5.89, B=11375, BD=62964,
                       kit=92.13, staff=61.96, help=12.73, total=322.05)}
    for s, w in want.items():
        r = digital_cost(s, 0.30, P, mode="alternative")
        srv = r["cert_cost"] + r["other_server_cost"]
        sto = r["storage_cost"] + r["egress_cost"]
        row = {"s": s, "R": r["R"], "G": r["G"], "gpu_cost": r["gpu_cost"], "cert_servers": r["cert_servers"],
               "servers_hsm_cost": srv, "storage_egress": sto, "sms": r["sms"], "B": r["B"], "BD": r["BD"],
               "kit": r["booth_kit"], "staff": r["booth_staff"], "helpdesk": r["helpdesk"], "hosted": r["hosted"],
               "total": r["total"]}
        src_rows.append(row)
        tag = f"[alt s={s:.2f}]"
        chk(f"{tag} R", r["R"], w["R"], 1.0)
        chk(f"{tag} GPUs", r["G"], w["G"], 0)
        chk(f"{tag} GPU cost", r["gpu_cost"], w["gpu"], 0.006)
        chk(f"{tag} cert servers", r["cert_servers"], w["cert"], 0)
        chk(f"{tag} servers+HSM cost", srv, w["srv"], 0.006)
        chk(f"{tag} storage+egress", sto, w["sto"], 0.006)
        chk(f"{tag} SMS", r["sms"], w["sms"], 0.006)
        chk(f"{tag} busiest-day booths", r["B"], w["B"], 0)
        chk(f"{tag} booth-days", r["BD"], w["BD"], 0)
        chk(f"{tag} kit LS share", r["booth_kit"], w["kit"], 0.006)
        chk(f"{tag} booth staff", r["booth_staff"], w["staff"], 0.006)
        chk(f"{tag} helpdesk", r["helpdesk"], w["help"], 0.006)
        chk(f"{tag} TOTAL", r["total"], w["total"], 0.006)
    r15 = digital_cost(0.15, 0.30, P, mode="alternative")
    chk("[alt] hosted computing at 15% (cr)", r15["hosted"], 4.61, 0.006)
    # ceiling check on certificate servers
    for s in (0.05, 0.15, 0.30):
        rr = digital_cost(s, 0.30, P, mode="revised")
        checks.append(f"NOTE  certificate servers with ceiling at s={s:.2f}: {rr['cert_servers']} "
                      f"(alternative convention {want[s]['cert']}, rounded to nearest)")
    # net change reference values (alternative conventions)
    for c, w_ in ((P["c_low"], -78.7), (P["c_high"], -7.3)):
        n, sav, closed = net_change(0.15, 0.30, 0.5, c, P, mode="alternative")
        chk(f"[alt] net 15%, m=0.5, c={c:.0f}", n, w_, 0.06)
    chk("[alt] stations closed 15% m=0.5", 0.5 * 0.15 * P["PS"], 78950, 0.5)
    chk("[alt] m* incl e, c_high, 15%", breakeven_m(0.15, 0.3, P["c_high"], P, "alternative"), 0.52, 0.006)
    chk("[alt] m* incl e, c_low, 15%", breakeven_m(0.15, 0.3, P["c_low"], P, "alternative"), 0.76, 0.006)
    chk("[alt] m* excl e, c_high, 15%", breakeven_m(0.15, 0.3, P["c_high"], P, "alternative", False), 0.69, 0.006)
    chk("[alt] m* excl e, c_low, 15%", breakeven_m(0.15, 0.3, P["c_low"], P, "alternative", False), 1.21, 0.006)
    chk("[alt] m* incl e, 2019 avg, 15%", breakeven_m(0.15, 0.3, P["c_2019"], P, "alternative"), 0.25, 0.006)
    for s, lo, hi in ((0.30, 0.36, 0.52), (0.05, 1.15, 1.69)):
        chk(f"[alt] m* high c, s={s}", breakeven_m(s, 0.3, P["c_high"], P, "alternative"), lo, 0.006)
        chk(f"[alt] m* low c, s={s}", breakeven_m(s, 0.3, P["c_low"], P, "alternative"), hi, 0.006)
    # person-days (alternative conventions)
    pd_saved = 78950 * D["station_party_pd"]
    chk("[alt] person-days saved 15% m=0.5", pd_saved, 1515840, 1000)
    chk("[alt] booth person-days 15%", r15["booth_pd"], 453341, 2)
    chk("[alt] added person-days 15%", r15["added_pd"], 499140, 5)
    chk("[alt] net person-day reduction 15% m=0.5 (lakh)", (pd_saved - r15["added_pd"]) / 1e5, 10.17, 0.006)
    chk("[alt] citizen hours 15% (crore)", r15["citizen_hours"] / 1e7, 5.66, 0.006)
    # cost per online vote
    for s, w_ in ((0.05, 53.46), (0.15, 23.95), (0.30, 16.61)):
        rr = digital_cost(s, 0.3, P, "alternative")
        chk(f"[alt] cost per online vote s={s}", rr["total"] * CR / (P["V"] * s), w_, 0.02)
    # full replacement (alternative conventions)
    fr = digital_cost(1.0, 1.0, P, "alternative")
    chk("[alt] full replacement booth-days", fr["BD"], 699590, 1)
    chk("[alt] full replacement busiest-day booths", fr["B"], 126387, 5)
    chk("[alt] full replacement kit LS share (cr)", fr["booth_kit"], 1023.6, 0.2)
    chk("[alt] full replacement booth officials (cr)", fr["booth_staff"], 688.4, 0.1)
    chk("[alt] full replacement new cost (cr)", fr["total"], 1880.7, 0.5)
    sav_fr = P["PS"] * (P["c_low"] + D["e"]) / CR
    chk("[alt] full replacement saving (cr)", sav_fr, 2047.2, 0.1)
    chk("[alt] full replacement net (cr)", sav_fr - fr["total"], 166.5, 0.5)
    fra = digital_cost(1.0, 1.0, P, "alternative", options={"booth_mode": "access_all_locations"})
    # access variant: BD = PS, kits = 1.92 lakh
    src_access_staff = P["PS"] * 1.2 * 8200 / CR
    src_access_kit = P["PS_phase4_max"] * D["kit"] * 0.5 / CR
    src_access_total = fr["total"] - fr["booth_staff"] - fr["booth_kit"] + src_access_staff + src_access_kit
    chk("[alt] access-network booth officials (cr)", src_access_staff, 1035.8, 0.1)
    chk("[alt] access-network kits (cr)", src_access_kit, 1555.0, 0.5)
    chk("[alt] access-network new cost (cr)", src_access_total, 2759.5, 0.5)
    chk("[alt] access-network net (cr)", sav_fr - src_access_total, -712.3, 0.5)
    pl = pilot_cost(P)
    chk("[alt] pilot online votes", pl["online_votes"], 594000, 1)
    chk("[alt] pilot booths", pl["booths"], 193, 0)
    chk("[alt] pilot total (cr)", pl["total"], 29.25, 0.01)
    chk("[alt] pilot per vote (Rs)", pl["per_vote_rs"], 493, 1.0)
    write_csv(os.path.join(a.out, "PMM_Alternative_Conventions.csv"), src_rows)

    # ---------------- tornado ----------------
    def mid_net(Pv, mode, opts=None, s=0.15, q=0.30, m=0.5, c=None):
        c = c if c is not None else (Pv["c_low"] + Pv["c_high"]) / 2
        return net_change(s, q, m, c, Pv, mode, True, options=opts)[0]

    def variant(key, val):
        Pv = copy.deepcopy(P)
        Pv[key] = val
        return Pv

    tornado_spec = [
        # label, low-case callable, high-case callable, low label, high label, group
        ("Share of freed equivalents rationalised (base 0.5)", lambda md: mid_net(P, md, m=0.0),
         lambda md: mid_net(P, md, m=1.0), "0", "1", "Policy"),
        # alternative mode applies the share to digital assets only; revised applies it to EVM capital too
        ("Lok Sabha share of shared assets (base 1/2)",
         lambda md: mid_net(P, md, {"ls_share": 1/3}) if md == "alternative" else mid_net(variant("ls_share", 1/3), md),
         lambda md: mid_net(P, md, {"ls_share": 1.0}) if md == "alternative" else mid_net(variant("ls_share", 1.0), md),
         "1/3", "all", "Allocation"),
        ("Internet share s (base 15%)", lambda md: mid_net(P, md, s=0.05), lambda md: mid_net(P, md, s=0.30),
         "5%", "30%", "Uptake"),
        ("Permanent establishment staff (base 150)", lambda md: mid_net(P, md, {"estab_staff": 75}),
         lambda md: mid_net(P, md, {"estab_staff": 300}), "75", "300", "Institution"),
        ("Cost per permanent staff (base Rs 25 lakh)", lambda md: mid_net(P, md, {"estab_cost": 1.5e6}),
         lambda md: mid_net(P, md, {"estab_cost": 4.0e6}), "Rs 15 lakh", "Rs 40 lakh", "Institution"),
        ("Supervised share q (base 30%)", lambda md: mid_net(P, md, q=0.10), lambda md: mid_net(P, md, q=0.50),
         "10%", "50%", "Channel mix"),
        ("Avoidable conduct cost c (base midpoint)", lambda md: mid_net(P, md, c=P["c_low"]),
         lambda md: mid_net(P, md, c=P["c_high"]), "Rs 12,160", "Rs 21,204", "Station cost"),
        ("Software build (base Rs 150 crore)", lambda md: mid_net(P, md, {"software_build": 75}),
         lambda md: mid_net(P, md, {"software_build": 300}), "Rs 75 cr", "Rs 300 cr", "Institution"),
        ("Booth utilisation (base 70%)", lambda md: mid_net(variant("booth_util", 0.9), md),
         lambda md: mid_net(variant("booth_util", 0.5), md), "90%", "50%", "Operations"),
        ("Booth equipment life (base 5 years)", lambda md: mid_net(variant("kit_life", 7), md),
         lambda md: mid_net(variant("kit_life", 3), md), "7 yr", "3 yr", "Operations"),
        ("Certification per election (base Rs 10 crore)", lambda md: mid_net(P, md, {"certification": 5}),
         lambda md: mid_net(P, md, {"certification": 25}), "Rs 5 cr", "Rs 25 cr", "Institution"),
        ("Officials per booth (base 3)", lambda md: mid_net(P, md, {"booth_staff": 2}),
         lambda md: mid_net(P, md, {"booth_staff": 4}), "2", "4", "Operations"),
        ("Helpdesk contact rate (base 5%)", lambda md: mid_net(variant("helpdesk_call_rate", 0.02), md),
         lambda md: mid_net(variant("helpdesk_call_rate", 0.10), md), "2%", "10%", "Operations"),
        ("Service operating window (base 90 days)", lambda md: mid_net(P, md, {"tail_days": 30}),
         lambda md: mid_net(P, md, {"tail_days": 180}), "30 d", "180 d", "Computing"),
        ("GPU price (base IndiaAI)", lambda md: mid_net(P, md),
         lambda md: mid_net(P, md, {"gpu_price_key": "gpu_price_commercial"}), "IndiaAI", "commercial", "Computing"),
        ("Attempts per accepted vote (base 1.2)", lambda md: mid_net(variant("attempts", 1.1), md),
         lambda md: mid_net(variant("attempts", 1.5), md), "1.1", "1.5", "Computing"),
        ("Peak factor (base 2)", lambda md: mid_net(variant("peak_factor", 1.5), md),
         lambda md: mid_net(variant("peak_factor", 3.0), md), "1.5", "3", "Computing"),
        ("Redundancy (base two sites)", lambda md: mid_net(P, md, {"sites": 1}), lambda md: mid_net(P, md),
         "one site", "two sites", "Computing"),
        ("Ballot options (base 16)", lambda md: mid_net(variant("ballot_options", 10), md),
         lambda md: mid_net(variant("ballot_options", 26), md), "10", "26", "Computing"),
        ("Face-search index (base exact)", lambda md: mid_net(P, md, {"approx_search": True}),
         lambda md: mid_net(P, md), "approximate", "exact", "Computing"),
        ("Prompted liveness share (base 20%)", lambda md: mid_net(variant("prompted_share", 0.1), md),
         lambda md: mid_net(variant("prompted_share", 0.5), md), "10%", "50%", "Computing"),
        ("Retention of stored data (base 24 months)", lambda md: mid_net(P, md, {"cool_months": 3}),
         lambda md: mid_net(P, md, {"cool_months": 57}), "6 m", "60 m", "Computing"),
    ]
    ref_tornado_alt = {  # reference values, alternative conventions
        0: (-232.2, 146.3), 1: (17.3, -220.3), 2: (-109.7, 56.4), 3: (3.9, -136.7), 4: (-5.5, -99.2),
        5: (6.2, -92.1), 6: (-78.7, -7.3), 7: (-24.2, -80.5), 8: (-25.9, -73.8), 9: (-29.8, -73.7),
        10: (-38.0, -58.0), 11: (-33.2, -52.8), 12: (-39.2, -49.3), 13: (-41.1, -45.8), 14: (-43.0, -47.4),
        15: (-42.5, -44.4), 16: (-42.4, -44.2), 17: (-40.8, -43.0), 18: (-42.7, -43.5), 19: (-42.6, -43.0),
        20: (-42.9, -43.3), 21: (-42.9, -43.2)}
    chk("[alt] central case midpoint net", mid_net(P, "alternative"), -43.0, 0.06)
    for i, spec in enumerate(tornado_spec):
        lo, hi = spec[1]("alternative"), spec[2]("alternative")
        w = ref_tornado_alt[i]
        tol = 0.15
        chk(f"[alt] tornado row {i+1} low ({spec[0]})", lo, w[0], tol)
        chk(f"[alt] tornado row {i+1} high ({spec[0]})", hi, w[1], tol)
    base_rev = mid_net(P, "revised")
    trows = []
    for spec in tornado_spec:
        lo, hi = spec[1]("revised"), spec[2]("revised")
        trows.append({"input": spec[0], "group": spec[5], "low_label": spec[3], "high_label": spec[4],
                      "net_low_cr": lo, "net_high_cr": hi, "base_cr": base_rev,
                      "swing_cr": abs(hi - lo)})
    # extension rows (revised only)
    ext = [
        ("Supervised-service load (audits, kiosk visits, referrals)",
         lambda: mid_net(variant("audit_rate", 0.0) | {"kiosk_visit_rate": 0.0, "referral_rate": 0.0}, "revised"),
         lambda: mid_net(variant("audit_rate", 0.10) | {"kiosk_visit_rate": 0.05, "referral_rate": 0.01}, "revised"),
         "none", "doubled-plus", "Extension"),
        ("Unpriced items allowance (base none)", lambda: mid_net(P, "revised"),
         lambda: mid_net(P, "revised", {"omitted_per_bd": 5000, "omitted_fixed": 25}),
         "none", "Rs 5,000/booth-day + Rs 25 cr", "Extension"),
        ("Station-cost price uplift to 2026 (c and e)", lambda: mid_net(P, "revised"),
         lambda: mid_net(variant("c_low", P["c_low"] * 1.1) | {"c_high": P["c_high"] * 1.1,
                         "bu_price": P["bu_price"] * 1.1, "cu_price": P["cu_price"] * 1.1,
                         "vvpat_price": P["vvpat_price"] * 1.1}, "revised"),
         "0%", "+10%", "Price basis"),
    ]
    for lab, flo, fhi, ll, hl, g in ext:
        lo, hi = flo(), fhi()
        trows.append({"input": lab, "group": g, "low_label": ll, "high_label": hl, "net_low_cr": lo,
                      "net_high_cr": hi, "base_cr": base_rev, "swing_cr": abs(hi - lo)})
    trows.sort(key=lambda r: -r["swing_cr"])
    write_csv(os.path.join(a.out, "PMM_Tornado.csv"), trows)

    # ---------------- main scenarios (revised) ----------------
    rows = []
    rows.append(scenario_row("S0 EVM/VVPAT only (baseline)", 0.0, 0.0, 0.0, P,
                             note="No internet-channel cost; no project"))
    built_unused = digital_cost(0.15, 0.3, P)
    rows.append({"scenario": "S0b Built but unused service (fixed costs only)", "s": 0, "q": 0, "m": 0,
                 "new_digital_cost_cr": built_unused["certification"] + built_unused["software"] + built_unused["establishment"],
                 "note": "Software, certification and establishment retained with zero uptake; no booths"})
    pl_s = pilot_cost(P)
    pl_r = pilot_cost(P, mode="revised")
    pl_sw = pilot_cost(P, include_software=True, mode="revised")
    rows.append({"scenario": "S1 Limited pilot (5 PCs, 10% online, all stations retained)",
                 "s": "10% in 5 PCs", "q": 0.3, "m": 0, "busiest_day_booths": pl_r["booths"],
                 "new_digital_cost_cr": pl_r["total"], "cost_per_online_vote_rs": pl_r["per_vote_rs"],
                 "net_excl_evm_low_cr": -pl_r["total"], "net_incl_evm_low_cr": -pl_r["total"],
                 "net_excl_evm_high_cr": -pl_r["total"], "net_incl_evm_high_cr": -pl_r["total"],
                 "note": (f"Excludes software build. With full Rs {P['software_build']:.0f} cr build: "
                          f"{pl_sw['total']:.1f} cr, Rs {pl_sw['per_vote_rs']:.0f}/vote. Alternative conventions: {pl_s['total']:.2f} cr")})
    for s in (0.05, 0.15, 0.30):
        rows.append(scenario_row(f"S2 EVM + remote-primary ({s:.0%}), stations retained", s, 0.0, 0.0, P,
                                 note="q=0; minimum supervised facility for verification, referrals and re-voting"))
        rows.append(scenario_row(f"S2 EVM + remote-primary ({s:.0%}), m=0.5", s, 0.0, 0.5, P))
    for s in (0.05, 0.15, 0.30):
        rows.append(scenario_row(f"S3 EVM + supervised only ({s:.0%}), m=0.5", s, 1.0, 0.5, P))
    for s in (0.05, 0.15, 0.30):
        for q in (0.3,):
            for m in (0.0, 0.5, 1.0):
                rows.append(scenario_row(f"S4 EVM + mixed ({s:.0%}, q={q}), m={m}", s, q, m, P))
    for q in (0.1, 0.5):
        rows.append(scenario_row(f"S4 EVM + mixed (15%, q={q}), m=0.5", 0.15, q, 0.5, P))
    rows.append(scenario_row("S5 No EVMs: mixed internet (q=0.3), capacity-sized booths", 1.0, 0.3, 1.0, P,
                             c_list=[P["c_low"], P["c_low"]], full_replacement=True,
                             note="Low c only: premises, transport and security remain for replacement sites"))
    rows.append(scenario_row("S5 No EVMs: mixed internet (q=0.3), booth at every station location", 1.0, 0.3, 1.0, P,
                             c_list=[P["c_low"], P["c_low"]], full_replacement=True,
                             options={"booth_mode": "access_all_locations"}))
    rows.append(scenario_row("S6 No EVMs: all supervised, capacity-sized booths", 1.0, 1.0, 1.0, P,
                             c_list=[P["c_low"], P["c_low"]], full_replacement=True,
                             note="Alternative conventions: approx Rs 1,881 cr new cost"))
    rows.append(scenario_row("S6 No EVMs: all supervised, booth at every station location", 1.0, 1.0, 1.0, P,
                             c_list=[P["c_low"], P["c_low"]], full_replacement=True,
                             options={"booth_mode": "access_all_locations"}, note="Alternative conventions: approx Rs 2,760 cr new cost"))
    rows.append(scenario_row("S7a Remote-primary, no EVMs, minimum supervised services", 1.0, 0.0, 1.0, P,
                             c_list=[P["c_low"], P["c_low"]], full_replacement=True,
                             note="Floor booths + kiosk/referral load; access and secrecy safeguards thin"))
    rows.append(scenario_row("S7b Strict remote-only, no physical facilities (hypothetical)", 1.0, 0.0, 1.0, P,
                             c_list=[P["c_low"], P["c_low"]], full_replacement=True, facilities=False,
                             note=("Lower-bound counterfactual. Omits kiosk view, booth re-voting, identity "
                                   "adjudication, assisted voting. Not an equivalent or recommended design")))
    write_csv(os.path.join(a.out, "PMM_Scenario_Results.csv"), rows)

    # ---------------- sensitivity grid ----------------
    grid = []
    s_vals = [round(0.05 + 0.025 * i, 3) for i in range(15)]  # 0.05 .. 0.40
    m_vals = [round(0.05 * i, 2) for i in range(21)]
    for s in s_vals:
        C = digital_cost(s, 0.3, P)["total"]
        for m in m_vals:
            row = {"s": s, "m": m, "q": 0.3, "C_cr": C}
            for tag, c in (("low", P["c_low"]), ("mid", c_mid), ("high", P["c_high"])):
                row[f"net_excl_evm_{tag}"] = net_change(s, 0.3, m, c, P, include_e=False, C=C)[0]
                row[f"net_incl_evm_{tag}"] = net_change(s, 0.3, m, c, P, include_e=True, C=C)[0]
            grid.append(row)
    write_csv(os.path.join(a.out, "PMM_Sensitivity_Grid.csv"), grid)
    be = []
    for s in s_vals + [0.5, 0.75, 1.0]:
        row = {"s": s, "C_cr": digital_cost(s, 0.3, P)["total"]}
        for tag, c in (("low", P["c_low"]), ("mid", c_mid), ("high", P["c_high"]), ("2019avg", P["c_2019"])):
            row[f"mstar_incl_evm_{tag}"] = breakeven_m(s, 0.3, c, P, include_e=True)
            row[f"mstar_excl_evm_{tag}"] = breakeven_m(s, 0.3, c, P, include_e=False)
        be.append(row)
    write_csv(os.path.join(a.out, "PMM_Breakeven.csv"), be)

    # ---------------- combined scenarios ----------------
    fav = {"estab_staff": 100, "software_build": 100, "certification": 5}
    Pf = variant("kit_life", 7) | {"booth_util": 0.8}
    adv = {"estab_staff": 225, "estab_cost": 3.5e6, "software_build": 300, "certification": 25,
           "omitted_per_bd": 5000, "omitted_fixed": 25}
    Pa = variant("kit_life", 3) | {"booth_util": 0.6, "kiosk_visit_rate": 0.05, "referral_rate": 0.01}
    comb = []
    for lab, Pv, opt, q, c in (("Central (revised base)", P, None, 0.3, c_mid),
                               ("Favourable institutional case", Pf, fav, 0.2, P["c_high"]),
                               ("Adverse institutional case", Pa, adv, 0.4, P["c_low"])):
        for s in (0.15, 0.30):
            C = digital_cost(s, q, Pv, options=opt)["total"]
            n_ex = net_change(s, q, 0.5, c, Pv, include_e=False, C=C)[0]
            n_in = net_change(s, q, 0.5, c, Pv, include_e=True, C=C)[0]
            De = derived(Pv)
            m_in = C / (s * Pv["PS"] * (c + De["e"]) / CR)
            m_ex = C / (s * Pv["PS"] * c / CR)
            comb.append({"case": lab, "s": s, "q": q, "c_rs": c, "C_cr": C, "net_excl_evm_m05": n_ex,
                         "net_incl_evm_m05": n_in, "mstar_incl_evm": m_in, "mstar_excl_evm": m_ex})
    write_csv(os.path.join(a.out, "PMM_Combined_Scenarios.csv"), comb)

    # ---------------- cash view ----------------
    cash = []
    for s, m in ((0.15, 0.5), (0.30, 1.0)):
        r = digital_cost(s, 0.3, P)
        closed = m * s * P["PS"]
        annual_estab = P["estab_staff"] * P["estab_cost"] / CR
        row = {"s": s, "q": 0.3, "m": m,
               "upfront_software_cr": P["software_build"],
               "upfront_booth_kits_full_cr": r["booth_kit_full_cash"],
               "recurrent_establishment_per_year_cr": annual_estab,
               "establishment_5yr_cr": annual_estab * P["cycle_years"],
               "per_LS_election_operating_cr": r["variable"] + r["certification"],
               "cycle_cash_outlay_cr": (P["software_build"] + r["booth_kit_full_cash"] + annual_estab * 5
                                        + r["variable"] + r["certification"]),
               "allowance_saving_per_LS_election_cr": closed * P["c_low"] / CR,
               "allowance_saving_high_c_cr": closed * P["c_high"] / CR,
               "future_EVM_procurement_avoided_at_renewal_cr": m * s * D["evm_stock_cr"],
               "note": "Cash: Union outlay before cost sharing. EVM saving arises only when the fleet is renewed"}
        cash.append(row)
    write_csv(os.path.join(a.out, "PMM_Cash_View.csv"), cash)

    # ---------------- capacity check ----------------
    cap = []
    for s in (0.05, 0.15, 0.30, 0.50, 1.0):
        r = digital_cost(s, 0.3, P)
        cap.append({"s": s, "R_peak_per_s": r["R"], "index_vectors": r["N_index"], "index_GB_fp32": r["index_gb"],
                    "min_index_shards": r["min_shards"], "liveness_GPUs_site": r["n_live"],
                    "embedding_GPUs_site": r["n_emb"], "search_GPUs_site": r["n_search"],
                    "search_GPUs_cover_shards": r["search_gpus_ge_shards"], "GPUs_total": r["G"],
                    "per_GPU_search_rate": P["search_rate_1M"] * 1e6 / r["N_index"],
                    "extrapolation_factor_vs_1M": r["N_index"] / 1e6,
                    "cert_servers_total": r["cert_servers"], "hosted_cost_cr": r["hosted"]})
    write_csv(os.path.join(a.out, "PMM_Capacity_Check.csv"), cap)

    # ---------------- historical ----------------
    hist = [
        {"fy": "2018-19", "stage": "Actual", "h1701_cr": P["h1701_2018_19_A"], "attribution": "Unattributed (pre-2019 poll or 2014 tail)"},
        {"fy": "2019-20", "stage": "Actual", "h1701_cr": P["h1701_2019_20_A"], "attribution": "2019 cycle (inferred)"},
        {"fy": "2020-21", "stage": "Actual", "h1701_cr": P["h1701_2020_21_A"], "attribution": "2019 cycle (inferred)"},
        {"fy": "2021-22", "stage": "Actual", "h1701_cr": P["h1701_2021_22_A"], "attribution": "2019 cycle (inferred)"},
        {"fy": "2022-23", "stage": "Actual", "h1701_cr": P["h1701_2022_23_A"], "attribution": "2019 cycle (inferred)"},
        {"fy": "2023-24", "stage": "Actual", "h1701_cr": P["h1701_2023_24_A"], "attribution": "2019 cycle (inferred); partial 2024 pre-poll not excluded"},
        {"fy": "2024-25", "stage": "Actual", "h1701_cr": P["h1701_2024_25_A"], "attribution": "2024 election"},
        {"fy": "2025-26", "stage": "Revised estimate", "h1701_cr": P["h1701_2025_26_RE"], "attribution": "2024 election"},
        {"fy": "2026-27", "stage": "Budget estimate", "h1701_cr": P["h1701_2026_27_BE"], "attribution": "2024 election"},
    ]
    write_csv(os.path.join(a.out, "PMM_Historical.csv"), hist)
    checks.append(f"NOTE  2019-cycle attribution bounds: excl. 2023-24 = {cyc19 - P['h1701_2023_24_A']:.2f}; "
                  f"base attribution = {cyc19:.2f}; incl. 2018-19 = {cyc19 + P['h1701_2018_19_A']:.2f} crore")
    checks.append(f"NOTE  2014 releases in the inputs sum to {P['rel_2014_1415']+P['rel_2014_1516']+P['rel_2014_1617']:.2f} crore (not independently checked)")

    # revised headline values
    rD = digital_cost(0.15, 0.3, P)
    checks.append("")
    checks.append("REVISED MODEL HEADLINES (s=0.15, q=0.3)")
    for k in ("R", "G", "cert_servers", "B", "BD", "per_booth_day_rs", "hosted", "sms", "helpdesk", "booth_staff",
              "booth_kit", "certification", "software", "establishment", "total", "added_pd"):
        checks.append(f"  {k} = {rD[k]:,.4f}")
    for s in (0.05, 0.15, 0.30):
        checks.append(f"  C(s={s}) revised = {digital_cost(s, 0.3, P)['total']:.2f}; alternative = "
                      f"{digital_cost(s, 0.3, P, 'alternative')['total']:.2f}")
    for tag, c in (("low", P["c_low"]), ("high", P["c_high"])):
        checks.append(f"  m* 15% incl e ({tag}) = {breakeven_m(0.15, 0.3, c, P):.3f}; excl e = "
                      f"{breakeven_m(0.15, 0.3, c, P, include_e=False):.3f}")
    n_lo = net_change(0.15, 0.3, 0.5, P["c_low"], P)[0]
    n_hi = net_change(0.15, 0.3, 0.5, P["c_high"], P)[0]
    checks.append(f"  Net central case, revised, incl e: {n_lo:.1f} to {n_hi:.1f} crore")
    with open(os.path.join(a.out, "PMM_Checks.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(checks) + "\n")
    n_pass = sum(1 for c in checks if c.startswith("PASS"))
    n_diff = sum(1 for c in checks if c.startswith("DIFF"))
    print(f"Checks: {n_pass} pass, {n_diff} differ. See PMM_Checks.txt")


if __name__ == "__main__":
    main()
