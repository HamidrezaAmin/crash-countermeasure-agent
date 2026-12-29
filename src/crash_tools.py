"""Tools for the crash countermeasure agent.

Each public function is one tool. It takes simple values, reads the database,
and returns a small dictionary. The language model never touches the data itself:
it can only call these functions. So every number in a report comes from code.

The database is opened in read-only mode. The agent cannot change it.
"""

from functools import lru_cache
from pathlib import Path
import re
import sqlite3
import threading

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATABASE = ROOT / "Data" / "crash_agent.db"
BUSY_PLACES = ROOT / "Data" / "baseline_simple_rule.csv"

LAT0, LON0, M_PER_DEGREE = 41.85, -87.65, 111_320       # the same values as in notebook 01

# Words of the Chicago police  ->  words of the federal database
POLICE_TO_FEDERAL = {
    "REAR END": "Rear end", "SIDESWIPE SAME DIRECTION": "Sideswipe", "ANGLE": "Angle", "HEAD ON": "Head on",
    "FIXED OBJECT": "Fixed object", "PEDESTRIAN": "Vehicle/pedestrian", "PEDALCYCLIST": "Vehicle/bicycle",
}
FEDERAL_TO_POLICE = {v: k for k, v in POLICE_TO_FEDERAL.items()}
CRASH_TYPES = ["Left turn", "Right turn", *FEDERAL_TO_POLICE, "All"]

LAYOUT_TO_LEGS = {"FOUR WAY": "4-leg", "T-INTERSECTION": "3-leg", "Y-INTERSECTION": "3-leg",
                  "FIVE POINT, OR MORE": "More than 4 legs"}
LEG_VALUES = ("3-leg", "4-leg", "More than 4 legs")
STREET_ENDINGS = {"AVE", "AVENUE", "ST", "STREET", "RD", "ROAD", "BLVD", "BOULEVARD", "DR", "DRIVE", "PKWY",
                  "PARKWAY", "PL", "PLACE", "CT", "COURT", "LN", "LANE", "TER", "WAY", "HWY", "SQ"}


_LOCK = threading.Lock()      # several agents can work at the same time, but only one reads the database at a moment


# ---------- small helpers ----------

@lru_cache(maxsize=1)
def _db():
    if not DATABASE.exists():
        raise FileNotFoundError("Data/crash_agent.db is missing. Run notebook 01 first.")
    return sqlite3.connect(DATABASE.as_uri() + "?mode=ro", uri=True, check_same_thread=False)


def _plain(value):
    """Change numpy and pandas values into normal Python values, so that they can become JSON."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA:
        return None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else round(float(value), 6)
    if isinstance(value, float):
        return round(value, 6)
    return value


def _percent(part, whole):
    return round(100 * part / whole) if whole else 0


def _parts(text):
    return [p.strip() for p in str(text).split(",")] if isinstance(text, str) else []


@lru_cache(maxsize=256)
def _near(latitude, longitude, radius):
    x = (longitude - LON0) * M_PER_DEGREE * np.cos(np.radians(LAT0))
    y = (latitude - LAT0) * M_PER_DEGREE
    query = """
        SELECT * FROM crashes
        WHERE x_m BETWEEN :x - :r AND :x + :r AND y_m BETWEEN :y - :r AND :y + :r
          AND (x_m - :x) * (x_m - :x) + (y_m - :y) * (y_m - :y) <= :r * :r
    """
    with _LOCK:
        return pd.read_sql(query, _db(), params={"x": float(x), "y": float(y), "r": float(radius)}, parse_dates=["crash_date"])


@lru_cache(maxsize=1)
def _years():
    first, last = _db().execute("SELECT MIN(crash_date), MAX(crash_date) FROM crashes").fetchone()
    return (pd.Timestamp(last) - pd.Timestamp(first)).days / 365.25


@lru_cache(maxsize=1)
def _fixes():
    """All published results. Some simple studies report in a comment how crashes changed at places WITHOUT the fix.

    For these, `cmf` is corrected. Example: 0.62 with the fix and a reduction of 37% without it gives 0.62 / 0.63 = 0.98.
    The published value stays in `cmf_published`.
    """
    with _LOCK:
        table = pd.read_sql("SELECT * FROM cmf", _db())
    table["std_error"] = pd.to_numeric(table["std_error"], errors="coerce")
    table["cmf_published"] = table["cmf"]
    found = table["comments"].fillna("").str.extract(r"comparison group was an? ([\d.]+) percent (reduction|increase)")
    change = pd.to_numeric(found[0]) / 100 * found[1].map({"reduction": -1, "increase": 1})
    table["comparison_change"] = change
    table["cmf"] = (table["cmf"] / (1 + change.fillna(0))).round(3)
    return table[~table["fix"].str.startswith("Presence of", na=False)].reset_index(drop=True)      # a driveway is a fact, not a fix


def _select(found, crash_type):
    """Keep the crashes of one type. The type uses the words of the federal database."""
    if crash_type == "All":
        return found
    if crash_type == "Left turn":
        return found[found["crash_type"].eq("TURNING") & found["left_turn"].eq(1)]
    if crash_type == "Right turn":
        return found[found["crash_type"].eq("TURNING") & found["right_turn"].eq(1) & found["left_turn"].eq(0)]
    return found[found["crash_type"].eq(FEDERAL_TO_POLICE.get(crash_type, crash_type))]


def _legs(found):
    votes = found["road_layout"].map(LAYOUT_TO_LEGS).dropna().value_counts()
    if votes.empty:
        return None, 0
    best = sorted(votes.index, key=lambda k: (-votes[k], k))[0]
    return best, _percent(votes[best], votes.sum())


def _streets(found):
    """Streets with at least 5% of the crashes at the place. Three or more names mean an unusual intersection."""
    counts = found["street"].value_counts()
    counts = counts[counts >= 0.05 * len(found)]
    return {name: int(counts[name]) for name in sorted(counts.index, key=lambda n: (-counts[n], n))}


def _phase(text):
    """Which left-turn signal does a text describe?"""
    text = text.lower()
    if re.search(r"protected?[ /-]+permi|permi\w*[ /-]+protect|doghouse", text):
        return "protected/permissive"
    if "flashing yellow" in text:
        return "permissive" if "permissive only" in text else "protected/permissive"
    if "permi" in text:
        return "permissive"
    return "protected" if "protect" in text else None


def signal_change(cmf_id):
    """The left-turn signal before and after the change, for example ('permissive', 'protected').

    Returns (None, None) if the fix is not a change of the left-turn signal. Some studies compare
    'one roadway' with 'both roadways'. For these, the answer describes the road that is changed.
    """
    s = _study(cmf_id)
    name, comment = str(s["fix"]).lower(), str(s["comments"]).lower()
    match = re.search(r"conversion from (.+?) to (.+?) left-turn signal phasing", comment)
    if match:
        before, after = match.groups()
        start = _phase(before)
        if before.startswith("one-roadway"):      # the other road is changed, and it has the weaker signal
            start = {"protected/permissive": "permissive", "protected": "protected/permissive"}.get(start)
        return start, _phase(after)
    if str(s["prior_condition"]).lower().startswith("split approach"):      # each direction has its own green phase
        return "split phases", "other phases"
    if name.startswith(("change left-turn phase to protected", "provide protected left-turn phase")):
        return "permissive", "protected"
    word = " with " if name.startswith("replace") else " to "
    if word in name and _phase(name):
        before, after = name.split(word, 1)
        if _phase(before) and _phase(after):
            return _phase(before), _phase(after)
    return None, None


@lru_cache(maxsize=512)
def _same_change(cmf_id, crash_type):
    """All results at signals for the same change and the same crash type, with 2 or more stars."""
    table, change = _fixes(), signal_change(cmf_id)
    keep = table["control"].eq("Signalized") & table["stars"].ge(2) & table["crash_type"].apply(lambda t: crash_type in _parts(t))
    table = table[keep]
    if change[0]:
        return table[[signal_change(i) == change for i in table["cmf_id"]]]
    return table[table["fix"].eq(_study(cmf_id)["fix"])]


def contrary_studies(cmf_id, crash_type):
    """Results for the same change that did NOT find fewer crashes. The two best ones are returned with details."""
    same = _same_change(int(cmf_id), crash_type)
    against = same[same["cmf"].ge(1) & same["cmf_id"].ne(int(cmf_id))].sort_values(["stars", "cmf_id"], ascending=[False, True])
    before, after = signal_change(cmf_id)
    return _plain({"compared_change": f"{before} -> {after}" if before else _study(cmf_id)["fix"],
                   "results_with_fewer_crashes": int(same["cmf"].lt(1).sum()), "results_without_fewer_crashes": int(same["cmf"].ge(1).sum()),
                   "strongest": [{"cmf_id": s.cmf_id, "cmf": s.cmf, "stars": s.stars, "state": s.state, "year": s.study_year,
                                  "signal_before": signal_change(s.cmf_id)[0], "signal_after": signal_change(s.cmf_id)[1]}
                                 for s in against.head(2).itertuples()]})


def _family(fix):
    """The database has several names for red-light cameras. This function gives them one name."""
    return "red-light cameras" if fix.lower().startswith("install red-light camera") else fix


@lru_cache(maxsize=512)
def _other_effects(cmf_id, crash_type):
    """The best result of the same fix for each OTHER crash type, and for all crashes together (3 or more stars).

    A result from the same study is preferred, then a result for all severities, then the number of stars.
    """
    s, table, change = _study(cmf_id), _fixes(), signal_change(cmf_id)
    table = table[table["control"].eq("Signalized") & table["stars"].ge(3) & table["crash_type"].isin([t for t in CRASH_TYPES if t != crash_type])]
    same = [signal_change(i) == change for i in table["cmf_id"]] if change[0] else table["fix"].map(_family).eq(_family(s["fix"]))
    table = table[same].copy()
    table["same_study"], table["all_severities"] = table["study"].eq(s["study"]), table["severity"].eq("All")
    table = table.sort_values(["same_study", "all_severities", "stars", "cmf_id"], ascending=[False, False, False, True])
    return table.drop_duplicates("crash_type")


def side_effects(cmf_id, latitude, longitude, crash_type, radius_m=60):
    """What the same fix does to other crash types. For increases, the function also calculates crashes per year at this place.

    Reductions are shown only from the same study and without a number per year, so that nobody adds them to the benefit.
    An increase of less than 3% is not reported, because it is close to no effect.
    """
    found = _near(float(latitude), float(longitude), float(radius_m))
    more, fewer = [], []
    for o in _other_effects(int(cmf_id), crash_type).sort_values("cmf", ascending=False).itertuples():
        row = {"crash_type": "All crashes together" if o.crash_type == "All" else o.crash_type, "cmf_id": o.cmf_id, "cmf": o.cmf, "stars": o.stars, "same_study": o.same_study}
        if o.cmf >= 1.03:
            rate = len(_select(found, o.crash_type)) / _years()
            more.append({**row, "added_per_year_here": round(rate * (o.cmf - 1), 1)})
        elif o.cmf < 1 and o.same_study:
            fewer.append(row)
    return _plain({"more_crashes": more, "fewer_crashes": fewer, "note": "'All crashes together' contains the other types. Do not add the numbers."})


def _notes(s, found):
    """Limits of a study that a simple comparison of columns does not show."""
    text = " ".join(str(s[k]) for k in ["description", "prior_condition", "comments"]).lower()
    notes = []
    if pd.notna(s["comparison_change"]):
        notes.append(f"Published CMF {s['cmf_published']}. At places without the fix, crashes also changed by {100 * s['comparison_change']:+.0f}%. "
                     f"The corrected CMF is {s['cmf']}.")
    if len(_parts(s["crash_type"])) > 1:
        notes.append("The CMF is for several crash types together, so the effect on one type is less certain.")
    if "-roadway" in text and len(_streets(found)) > 2:
        notes.append(f"The study compares one road with both roads, but {len(_streets(found))} streets meet here.")
    if "approach treated" in text or ("approach level" in text and "not the treated approach" not in text):
        notes.append("The study counts only crashes on the changed approach. The estimate is valid only if every approach is changed.")
    return notes


@lru_cache(maxsize=1)
def _typical_shares():
    """Median share of each crash type at the busy signals of notebook 02."""
    if not BUSY_PLACES.exists():
        return {}
    places = pd.read_csv(BUSY_PLACES)
    rows = []
    for place in places.itertuples():
        found = _near(place.latitude, place.longitude, 60)
        rows.append({t: 100 * len(_select(found, t)) / len(found) for t in CRASH_TYPES if t != "All"})
    return pd.DataFrame(rows).median().round().to_dict()


# ---------- the tools ----------

def find_intersection(street_a, street_b):
    """Find the coordinates of an intersection from two street names."""
    def points(name):
        words = str(name).upper().replace(".", "").split()
        while len(words) > 1 and words[0] in {"N", "S", "E", "W", "NORTH", "SOUTH", "EAST", "WEST"}:
            words = words[1:]
        while len(words) > 1 and words[-1] in STREET_ENDINGS:
            words = words[:-1]
        core = " ".join(words)
        return pd.read_sql("SELECT latitude, longitude, x_m, y_m, street, COUNT(*) AS n FROM crashes "
                           "WHERE street = :a OR street LIKE :b GROUP BY latitude, longitude, street",
                           _db(), params={"a": core, "b": core + " %"})
    with _LOCK:
        a, b = points(street_a), points(street_b)
    for name, table in [(street_a, a), (street_b, b)]:
        if table.empty:
            return {"error": f"No crash was recorded on a street called '{name}'. Check the spelling."}
    distance = np.hypot(a["x_m"].to_numpy()[:, None] - b["x_m"].to_numpy(), a["y_m"].to_numpy()[:, None] - b["y_m"].to_numpy())
    close = distance.min(axis=1) <= 40
    if not close.any():
        return {"error": "These two streets do not meet in the crash data."}
    both = pd.concat([a, b])
    candidates = a[close]
    totals = [both.loc[np.hypot(both["x_m"] - c.x_m, both["y_m"] - c.y_m) <= 60, "n"].sum() for c in candidates.itertuples()]
    best = candidates.iloc[int(np.argmax(totals))]
    found = _near(float(best["latitude"]), float(best["longitude"]), 60)
    names = found["street"].value_counts()
    return _plain({"latitude": float(best["latitude"]), "longitude": float(best["longitude"]),
                   "streets_within_60_m": sorted(names.index, key=lambda s: (-names[s], s))[:4],
                   "crashes_within_60_m": len(found)})


def crash_summary(latitude, longitude, radius_m=60):
    """Describe all crashes around a point."""
    found = _near(float(latitude), float(longitude), float(radius_m))
    if len(found) == 0:
        return {"error": "No crash was recorded in this circle."}
    typical = _typical_shares()
    rows = []
    for kind in [t for t in CRASH_TYPES if t != "All"]:
        part = _select(found, kind)
        if len(part):
            rows.append({"crash_type": kind, "crashes": len(part), "share_percent": _percent(len(part), len(found)),
                         "typical_share_at_busy_signals_percent": typical.get(kind),
                         "injured_people": int(part["injuries"].sum()),
                         "killed_or_seriously_injured_people": int(part["fatal"].sum() + part["serious"].sum())})
    rows.sort(key=lambda r: (-r["crashes"], r["crash_type"]))
    legs, agreement = _legs(found)
    signal = _percent(found["control"].eq("TRAFFIC SIGNAL").sum(), len(found))
    none = _percent(found["control"].eq("NO CONTROLS").sum(), len(found))
    warnings = ["Traffic volume is not in the data, so do not call this place more dangerous than others."]
    if signal >= 50 and none >= 10:
        warnings.append(f"{none}% of the records say 'no controls' although most records report a signal.")
    if legs and agreement < 70:
        warnings.append(f"The records disagree about the number of legs. Only {agreement}% support '{legs}'.")
    if len(found) < 30:
        warnings.append("There are fewer than 30 crashes, so shares are not reliable.")
    return _plain({
        "radius_m": radius_m, "years_of_data": round(_years(), 2), "crashes": len(found),
        "injured_people": int(found["injuries"].sum()), "killed_people": int(found["fatal"].sum()),
        "seriously_injured_people": int(found["serious"].sum()),
        "killed_or_seriously_injured_people": int(found["fatal"].sum() + found["serious"].sum()), "crash_types": rows,
        "traffic_control": "Signalized" if signal >= 50 else "not clear",
        "signal_recorded_percent": signal, "legs": legs, "legs_agreement_percent": agreement, "streets": _streets(found),
        "most_common_speed_limit": int(found["speed_limit"].mode()[0]), "warnings": warnings,
    })


def crash_details(latitude, longitude, crash_type, radius_m=60):
    """Look closer at one crash type: recorded causes, light, road surface and years."""
    if crash_type not in CRASH_TYPES:
        return {"error": f"Unknown crash type. Use one of {CRASH_TYPES}."}
    part = _select(_near(float(latitude), float(longitude), float(radius_m)), crash_type)
    if len(part) == 0:
        return {"error": "There are no crashes of this type here."}
    causes = part["cause"].str.capitalize().value_counts()
    ordered = sorted(causes.index, key=lambda c: (-causes[c], c))[:6]
    per_year = part.groupby(part["crash_date"].dt.year).size()
    return _plain({
        "crash_type": crash_type, "crashes": len(part), "crashes_per_year": round(len(part) / _years(), 1),
        "crashes_by_year": {int(k): int(v) for k, v in per_year.items()},
        "injured_people": int(part["injuries"].sum()),
        "recorded_causes_percent": {c: _percent(causes[c], len(part)) for c in ordered},
        "in_darkness_percent": _percent(part["light"].str.startswith("DARKNESS", na=False).sum(), len(part)),
        "wet_snowy_or_icy_road_percent": _percent(part["surface"].isin(["WET", "SNOW OR SLUSH", "ICE"]).sum(), len(part)),
        "note": "The police could not determine many causes, so read these numbers as signs and not as proof.",
    })


def crash_hours(latitude, longitude, crash_type, radius_m=60):
    """Count the crashes of one type in four parts of the day."""
    if crash_type not in CRASH_TYPES:
        return {"error": f"Unknown crash type. Use one of {CRASH_TYPES}."}
    part = _select(_near(float(latitude), float(longitude), float(radius_m)), crash_type)
    if len(part) == 0:
        return {"error": "There are no crashes of this type here."}
    hours = part["crash_date"].dt.hour
    return {
        "crash_type": crash_type,
        "crashes": len(part),
        "night_0_to_5": int(hours.between(0, 5).sum()),
        "morning_6_to_11": int(hours.between(6, 11).sum()),
        "afternoon_12_to_17": int(hours.between(12, 17).sum()),
        "evening_18_to_23": int(hours.between(18, 23).sum()),
    }


def search_fixes(crash_type, words=None, legs=None, minimum_stars=1):
    """Search the federal list for fixes studied at traffic signals. Results are grouped by fix."""
    if crash_type not in CRASH_TYPES:
        return {"error": f"Unknown crash type. Use one of {CRASH_TYPES}."}
    table = _fixes()
    keep = table["control"].eq("Signalized") & table["stars"].ge(1)
    keep &= table["crash_type"].apply(lambda t: crash_type in _parts(t))
    if legs:      # a study fits if it covers this number of legs, or if it does not name one
        keep &= table["legs"].apply(lambda t: legs in _parts(t) or not set(_parts(t)) & set(LEG_VALUES))
    if words:
        text = (table["fix"].fillna("") + " " + table["description"].fillna("") + " " + table["prior_condition"].fillna("")).str.lower()
        for word in str(words).lower().split():
            keep &= text.str.contains(word, regex=False)
    everything = table[keep]
    selected = everything[everything["stars"].ge(minimum_stars)]
    hidden = everything["fix"].nunique() - selected["fix"].nunique()
    groups = []
    for fix, g in selected.groupby("fix"):
        g = g.sort_values(["stars", "cmf_id"], ascending=[False, True])
        low, high = g["cmf"].min(), g["cmf"].max()
        groups.append({
            "fix": fix, "results": len(g), "best_stars": int(g["stars"].max()), "cmf_from": low, "cmf_to": high,
            "effect": "fewer crashes" if high < 1 else ("more crashes" if low >= 1 else "mixed"),
            "legs_in_studies": sorted({p for t in g["legs"] for p in _parts(t) if p in LEG_VALUES}) or ["not stated"],
            "best_studies": [{"cmf_id": s.cmf_id, "cmf": s.cmf, "stars": s.stars, "state": s.state, "year": s.study_year}
                             for s in g.head(4).itertuples()],
        })
    groups.sort(key=lambda r: (-r["best_stars"], -r["results"], r["fix"]))
    return _plain({"crash_type": crash_type, "words": words, "legs": legs, "fixes_found": len(groups), "fixes_shown": min(len(groups), 15),
                   "fixes_hidden_because_of_minimum_stars": hidden,
                   "fixes": groups[:15], "hint": "The list shows at most 15 fixes. Use 'words' to see others, for example 'protected' or 'pedestrian'. "
                                             "For an unusual place, the only studies that fit can have few stars."})


def _study(cmf_id):
    row = _fixes()[_fixes()["cmf_id"].eq(int(cmf_id))]
    return None if row.empty else row.iloc[0]


def read_study(cmf_id):
    """Read one published result in full."""
    s = _study(cmf_id)
    if s is None:
        return {"error": f"CMF {cmf_id} does not exist in the database."}
    return _plain({k: s[k] for k in ["cmf_id", "fix", "description", "cmf_published", "comparison_change", "cmf", "std_error", "stars", "crash_type", "severity",
                                     "prior_condition", "control", "legs", "area", "city", "state", "method", "study",
                                     "study_year", "comments"]})


def check_fit(cmf_id, latitude, longitude, crash_type, radius_m=60):
    """Compare one study with one place. The code decides, not the language model."""
    s = _study(cmf_id)
    if s is None:
        return {"error": f"CMF {cmf_id} does not exist in the database."}
    found = _near(float(latitude), float(longitude), float(radius_m))
    legs, agreement = _legs(found)
    study_legs = [p for p in _parts(s["legs"]) if p in LEG_VALUES]
    area = str(s["area"] or "").lower()
    checks = {
        "crash_type": "fits" if crash_type in _parts(s["crash_type"]) else "does not fit",
        "traffic_control": "fits" if s["control"] == "Signalized" and found["control"].eq("TRAFFIC SIGNAL").mean() >= 0.5 else "does not fit",
        "number_of_legs": "unknown" if not study_legs or legs is None else ("fits" if legs in study_legs else "does not fit"),
        "city_area": "fits" if "urban" in area or area == "all" else ("does not fit" if area == "rural" else "unknown"),
        "effect": "fewer crashes" if s["cmf"] < 1 else "not fewer crashes",
    }
    reasons = [k for k, v in checks.items() if v in ("does not fit", "not fewer crashes")]
    if crash_type != "All" and len(_parts(s["crash_type"])) > 1:      # is there a more exact result from the same study?
        table = _fixes()
        exact = table[table["fix"].eq(s["fix"]) & table["study"].eq(s["study"]) & table["crash_type"].eq(crash_type) & table["control"].eq(s["control"])]
        if len(exact):
            reasons.append(f"use CMF {int(exact['cmf_id'].iloc[0])} instead, it is only for {crash_type.lower()} crashes")
    before = s["prior_condition"] if isinstance(s["prior_condition"], str) else None
    return _plain({
        "cmf_id": int(cmf_id), "fix": s["fix"], "checks": checks, "legs_here": legs, "legs_agreement_percent": agreement,
        "legs_in_study": study_legs or None, "stars": int(s["stars"]), "notes": _notes(s, found),
        "other_studies_of_the_same_change": contrary_studies(cmf_id, crash_type),
        "situation_before_the_change": before or "not stated in the study",
        "situation_here": "NOT IN OUR DATA. Ask the engineer, or state it as a condition.",
        "verdict": "reject: " + ", ".join(reasons) if reasons else "possible, if the situation before the change is the same here",
    })


def estimate_benefit(cmf_id, latitude, longitude, crash_type, radius_m=60):
    """Calculate how many crashes per year the fix could prevent, with a range."""
    fit = check_fit(cmf_id, latitude, longitude, crash_type, radius_m)
    if "error" in fit or fit["verdict"].startswith("reject"):
        return {"error": "No estimate, because the study does not fit this place.", "details": fit}
    s = _study(cmf_id)
    rate = len(_select(_near(float(latitude), float(longitude), float(radius_m)), crash_type)) / _years()
    result = {"cmf_id": int(cmf_id), "crash_type": crash_type, "crashes_per_year_now": round(rate, 1), "cmf": s["cmf"],
              "avoided_per_year": round(rate * (1 - s["cmf"]), 1), "avoided_low": None, "avoided_high": None}
    if pd.notna(s["std_error"]):
        result["avoided_low"] = round(rate * (1 - (s["cmf"] + 1.96 * s["std_error"])), 1)
        result["avoided_high"] = round(rate * (1 - max(s["cmf"] - 1.96 * s["std_error"], 0)), 1)
    result["effects_on_other_crashes"] = side_effects(cmf_id, latitude, longitude, crash_type, radius_m)
    result["notes"] = fit["notes"]
    result["caution"] = ("This place has unusually many crashes, and such places often have fewer crashes later without any change. "
                         "So the real benefit is probably smaller.")
    return _plain(result)


# ---------- descriptions for the language model ----------

def _tool(name, description, **properties):
    return {"type": "function", "name": name, "description": description, "strict": True,
            "parameters": {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}}

_LAT = {"type": "number", "description": "Latitude of the center of the intersection"}
_LON = {"type": "number", "description": "Longitude of the center of the intersection"}
_RADIUS = {"type": "number", "description": "Radius of the circle in meters. 60 is a good start for a large intersection."}
_TYPE = {"type": "string", "enum": CRASH_TYPES, "description": "Crash type in the words of the federal database"}
_ID = {"type": "integer", "description": "The cmf_id of one published result"}
_TEXT = lambda text: {"type": "string", "description": text}

TOOLS = [
    _tool("find_intersection", "Get the coordinates of an intersection in Chicago from two street names.",
          street_a=_TEXT("First street, for example 'Stony Island Ave'"), street_b=_TEXT("Second street, for example '79th St'")),
    _tool("crash_summary", "Count the crashes around a point by type, with injuries, a comparison with busy signals, and warnings about the data. Use it before you name a problem.",
          latitude=_LAT, longitude=_LON, radius_m=_RADIUS),
    _tool("crash_details", "Look closer at one crash type at the place: recorded causes, light, road surface and trend. Use it to understand WHY the crashes happen.",
          latitude=_LAT, longitude=_LON, crash_type=_TYPE, radius_m=_RADIUS),
    _tool("crash_hours", "Count the crashes of one type at night, in the morning, in the afternoon and in the evening. Use it when the time of day can change the choice of the fix.",
          latitude=_LAT, longitude=_LON, crash_type=_TYPE, radius_m=_RADIUS),
    _tool("search_fixes", "Search published safety fixes for one crash type at traffic signals. Shows the range of effects, including fixes that INCREASE crashes.",
          crash_type=_TYPE, words={"type": ["string", "null"], "description": "Words that must appear, for example 'protected'. Use null for all fixes."},
          legs={"type": ["string", "null"], "enum": [*LEG_VALUES, None],
                "description": "Keep studies for this number of legs, and studies that do not name one. Use null for all studies."},
          minimum_stars={"type": "integer", "description": "Lowest study quality, from 1 to 5"}),
    _tool("read_study", "Read one published result in full, including the situation before the change and the method.", cmf_id=_ID),
    _tool("check_fit", "Compare one study with this place. A result of 'reject' means that you must not recommend it. It also shows the strongest studies of the same change that did NOT find fewer crashes. Read those studies before you recommend the fix.",
          cmf_id=_ID, latitude=_LAT, longitude=_LON, crash_type=_TYPE, radius_m=_RADIUS),
    _tool("estimate_benefit", "Calculate the crashes avoided per year for a study that fits. It also shows what the same fix does to other crash types and to all crashes together. Never calculate this yourself.",
          cmf_id=_ID, latitude=_LAT, longitude=_LON, crash_type=_TYPE, radius_m=_RADIUS),
    _tool("ask_engineer", "Ask a traffic engineer about a fact that is not in the data, for example how the left-turn signal works today. Ask one clear question.",
          question=_TEXT("One clear question"), reason=_TEXT("Why the answer changes the recommendation")),
    _tool("submit_report", "Finish the work. The report is checked by code. If it is not accepted, correct it and submit it again.",
          crashes={"type": "integer", "description": "Total crashes from crash_summary"},
          main_problem=_TEXT("The problem to solve, with its numbers"),
          likely_reason=_TEXT("Why these crashes probably happen, and how sure you are"),
          recommendations={"type": "array", "description": "Zero to three fixes. An empty list is a valid answer.", "items": {
              "type": "object", "additionalProperties": False, "required": ["cmf_id", "only_if", "avoided_per_year", "reason", "contrary_studies", "answer_to_contrary_studies", "side_effect_studies", "answer_to_side_effects"],
              "properties": {"cmf_id": _ID,
                             "only_if": _TEXT("The condition that must be true at the place"),
                             "avoided_per_year": {"type": "number", "description": "The number from estimate_benefit"},
                             "reason": _TEXT("Why this study and this fix"),
                             "contrary_studies": {"type": "array", "items": {"type": "integer"}, "description": "The cmf_ids that check_fit lists under 'strongest'. An empty list if there are none."},
                             "answer_to_contrary_studies": _TEXT("What the contrary studies found, and why the fix is still an option. Write 'none' if there are no contrary studies."),
                             "side_effect_studies": {"type": "array", "items": {"type": "integer"}, "description": "The cmf_ids that estimate_benefit lists under 'more_crashes'. An empty list if there are none."},
                             "answer_to_side_effects": _TEXT("Which other crashes can increase, by how many per year at this place, and why the fix is still worth it. Write 'none' if there are none.")}}},
          rejected={"type": "array", "description": "Fixes that looked good but do not fit", "items": {
              "type": "object", "additionalProperties": False, "required": ["cmf_id", "reason"],
              "properties": {"cmf_id": _ID, "reason": _TEXT("Why it was rejected")}}},
          left_turn_signal_today={"type": "string", "enum": ["permissive", "protected/permissive", "protected", "unknown"], "description": "What the engineer said. Use 'unknown' if nobody told you."},
          signals_without_a_fix={"type": "array", "items": {"type": "string", "enum": ["permissive", "protected/permissive"]},
                                 "description": "Only if the signal is unknown and you recommend a change of the left-turn signal: the signals for which you searched and found no fix that fits."},
          open_questions={"type": "array", "items": {"type": "string"}, "description": "Facts that a person must check at the place"},
          confidence={"type": "string", "enum": ["low", "medium", "high"], "description": "How sure you are about the recommendation"}),
]

FUNCTIONS = {f.__name__: f for f in [find_intersection, crash_summary, crash_details, crash_hours, search_fixes, read_study, check_fit, estimate_benefit]}


# ---------- the checker ----------

def check_report(report, trace):
    """Return a list of problems. An empty list means that the report is accepted.

    `trace` is the list of tool calls of this run: {"tool", "arguments", "result"}.
    """
    problems = []
    used = lambda name: [t for t in trace if t["tool"] == name and "error" not in t["result"]]
    summaries = used("crash_summary")
    if not summaries:
        problems.append("Call crash_summary before you submit a report.")
    elif report["crashes"] not in [t["result"]["crashes"] for t in summaries]:
        problems.append(f"'crashes' must be a number from crash_summary, not {report['crashes']}.")
    read = {t["arguments"]["cmf_id"] for t in used("read_study")}
    fits = {t["arguments"]["cmf_id"]: t["result"] for t in used("check_fit")}
    benefits, side = {}, {}
    for t in used("estimate_benefit"):
        benefits.setdefault(t["arguments"]["cmf_id"], []).append(t["result"]["avoided_per_year"])
        side[t["arguments"]["cmf_id"]] = t["result"]["effects_on_other_crashes"]["more_crashes"]
    for item in report["recommendations"]:
        n = item["cmf_id"]
        if n not in read:
            problems.append(f"CMF {n}: read the study with read_study before you recommend it.")
        if n not in fits:
            problems.append(f"CMF {n}: use check_fit before you recommend it.")
        elif fits[n]["verdict"].startswith("reject"):
            problems.append(f"CMF {n}: check_fit rejected this study ({fits[n]['verdict']}). Remove it.")
        else:
            for other in fits[n]["other_studies_of_the_same_change"]["strongest"]:
                if other["cmf_id"] not in read:
                    problems.append(f"CMF {n}: study {other['cmf_id']} did not find fewer crashes after the same change. Read it with read_study.")
                if other["cmf_id"] not in item["contrary_studies"]:
                    problems.append(f"CMF {n}: add study {other['cmf_id']} to 'contrary_studies' and explain it.")
        if n not in benefits:
            problems.append(f"CMF {n}: use estimate_benefit for the number of avoided crashes.")
        elif all(abs(item["avoided_per_year"] - b) > 0.06 for b in benefits[n]):
            problems.append(f"CMF {n}: avoided_per_year must be {benefits[n][-1]}, not {item['avoided_per_year']}.")
        for other in side.get(n, []):
            if other["cmf_id"] not in item["side_effect_studies"]:
                problems.append(f"CMF {n}: the same fix increases '{other['crash_type']}' (CMF {other['cmf']}, study {other['cmf_id']}, about {other['added_per_year_here']} more per year here). "
                                "Add the study to 'side_effect_studies' and explain it in 'answer_to_side_effects'.")
        start = signal_change(n)[0]
        if start and report["left_turn_signal_today"] not in ("unknown", start):
            problems.append(f"CMF {n}: the study starts from '{start}', but the signal today is '{report['left_turn_signal_today']}'. Remove it.")
        if len(item["only_if"].strip()) < 10:
            problems.append(f"CMF {n}: write the condition that must be true at the place in 'only_if'.")
    starts = {signal_change(item["cmf_id"])[0] for item in report["recommendations"]} - {None}
    if starts and report["left_turn_signal_today"] == "unknown":
        for signal in {"permissive", "protected/permissive"} - starts - set(report["signals_without_a_fix"]):
            problems.append(f"The signal today is unknown. Give an option for '{signal}' too, or search for one and add '{signal}' to 'signals_without_a_fix'.")
    for item in report["rejected"]:
        if _study(item["cmf_id"]) is None:
            problems.append(f"CMF {item['cmf_id']} in 'rejected' does not exist in the database.")
    if not used("ask_engineer") and not report["open_questions"]:
        problems.append("Ask the engineer about today's situation, or list the missing facts in 'open_questions'.")
    return problems


def add_facts(report, trace):
    """Add the facts and warnings from the database to an accepted report. The language model cannot change them."""
    fits = {t["arguments"]["cmf_id"]: t for t in trace if t["tool"] == "check_fit" and "error" not in t["result"]}
    benefits = {t["arguments"]["cmf_id"]: t["result"] for t in trace if t["tool"] == "estimate_benefit" and "error" not in t["result"]}
    for item in report["recommendations"]:
        s = _study(item["cmf_id"])
        if s is None:
            continue
        warnings = []
        crash_type = fits[item["cmf_id"]]["arguments"]["crash_type"] if item["cmf_id"] in fits else _parts(s["crash_type"])[0]
        for other in contrary_studies(item["cmf_id"], crash_type)["strongest"]:
            warnings.append(f"Contrary study: CMF {other['cmf_id']} ({other['stars']} stars, {other['state']} {other['year']}) found a CMF of {other['cmf']} for the same kind of change.")
        for other in benefits.get(item["cmf_id"], {}).get("effects_on_other_crashes", {}).get("more_crashes", []):
            warnings.append(f"Side effect: CMF {other['cmf_id']} ({other['stars']} stars) found an increase for '{other['crash_type']}' (CMF {other['cmf']}). "
                            f"Here this means about {other['added_per_year_here']} more per year.")
        if s["stars"] <= 2:
            warnings.append(f"Weak evidence: only {s['stars']} of 5 stars.")
        if str(s["method"]).lower().startswith("simple before"):
            warnings.append("Simple before and after study. A part of the reduction may have other causes.")
        fit = fits.get(item["cmf_id"])
        if fit:
            warnings += fit["result"].get("notes", [])
            unknown = [k.replace("_", " ") for k, v in fit["result"]["checks"].items() if v == "unknown"]
            if unknown:
                warnings.append(f"The study does not say enough about: {', '.join(unknown)}.")
        benefit = benefits.get(item["cmf_id"], {})
        if benefit and benefit["avoided_low"] is None:
            warnings.append("The study gives no standard error, so there is no range for the benefit.")
        item["facts_from_database"] = _plain({
            "fix": s["fix"], "cmf": s["cmf"], "stars": s["stars"], "crash_type": fit["arguments"]["crash_type"] if fit else s["crash_type"],
            "situation_before": s["prior_condition"], "study": s["study"], "study_year": s["study_year"], "state": s["state"],
            "avoided_low": benefit.get("avoided_low"), "avoided_high": benefit.get("avoided_high"), "warnings": warnings})
    return report
