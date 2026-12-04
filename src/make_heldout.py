"""Build data/heldout.jsonl: tasks whose PHRASING (and, for multi-step, structure) is not used in any training file.
Categories: calc/convert/date/search = single tool with new phrasings; multi_seen = multi-step types that round-4 training contains
(with new wording and numbers); multi_unseen = multi-step structures that no training file contains. Gold is computed with the tools.
usage: python src/make_heldout.py"""
import json, sys, datetime as dt
sys.path.insert(0, "src")
from tools import RATES, make_registry
R = make_registry(); T = []
def add(cat, q, gold, kind="num", tools=()):
    T.append({"id": f"h{len(T)+1:02d}", "category": cat, "question": q, "gold": gold, "kind": kind, "expected_tools": list(tools)})
D = dt.date.fromisoformat
# calc (8), new phrasings
add("calc", "Work out 15 percent of 3,200.", 480, tools=["calculator"])
add("calc", "Find 35% of the number 640.", 224, tools=["calculator"])
add("calc", "Give me the product of 17 and 23.", 391, tools=["calculator"])
add("calc", "Compute 6 raised to the 4th power.", 1296, tools=["calculator"])
add("calc", "Take the mean of 14, 22, 31 and 45.", 28, tools=["calculator"])
add("calc", "Sales rose from 80 to 100. What is the percentage increase?", 25, tools=["calculator"])
add("calc", "If 2,400 is divided equally into 8 parts, how big is each part?", 300, tools=["calculator"])
add("calc", "Calculate the square root of 2025.", 45, tools=["calculator"])
# convert (6)
for a, f, t in [(120, "EUR", "USD"), (5000, "EGP", "SAR"), (75, "GBP", "AED"), (2500, "USD", "IQD"), (900, "JPY", "EUR"), (60, "SAR", "GBP")]:
    add("convert", f"I have {a:,} {f}. How many {t} is that worth?", round(a / RATES[f] * RATES[t], 2), tools=["convert"])
# date (6)
add("date", "Tell me the number of days between 2026-02-10 and 2026-05-20.", (D("2026-05-20") - D("2026-02-10")).days, tools=["date_diff"])
add("date", "Between 2025-11-03 and 2026-01-09, how many days pass?", (D("2026-01-09") - D("2025-11-03")).days, tools=["date_diff"])
add("date", "On which weekday does 2026-09-14 fall?", D("2026-09-14").strftime("%A"), "str", ["weekday"])
add("date", "Name the weekday of 2027-03-08.", D("2027-03-08").strftime("%A"), "str", ["weekday"])
add("date", "Counting 75 days forward from 2026-04-12, which date do we reach?", (D("2026-04-12") + dt.timedelta(75)).isoformat(), "str", ["add_days"])
add("date", "What is the date 21 days later than 2026-12-20?", (D("2026-12-20") + dt.timedelta(21)).isoformat(), "str", ["add_days"])
# search (4): single fact, year answer, new phrasing; banks absent from training
for bank, y in [("Central Bank of Chile", "1925"), ("Central Bank of Aruba", "1986"), ("Central Bank of the Dominican Republic", "1947"), ("Central Bank of Bosnia and Herzegovina", "1997")]:
    assert any(y in p["text"][:450] for p in R["search"].rows if p["title"] == bank), bank
    add("search", f"Which year saw the {bank} come into being?", y, "str", ["search"])
# multi_seen (6): same structure as training types A (search -> years to 2026), B (convert -> multiply), D (date_diff -> weeks)
for bank, y in [("Central Bank of Chile", 1925), ("Central Bank of Aruba", 1986), ("Central Bank of the Dominican Republic", 1947)]:
    add("multi_seen", f"Counting up to 2026, how many years has the {bank} existed?", 2026 - y, tools=["search", "calculator"])
add("multi_seen", "7 units cost 45 EUR each. What is the total in USD?", round(45 / RATES["EUR"] * RATES["USD"], 2) * 7, tools=["convert", "calculator"])
add("multi_seen", "A pack costs 30 USD and I buy 4 of them. What is the total in SAR?", round(30 * RATES["SAR"], 2) * 4, tools=["convert", "calculator"])
add("multi_seen", "How many weeks from 2026-03-01 to 2026-06-14? Give a decimal.", (D("2026-06-14") - D("2026-03-01")).days / 7, tools=["date_diff", "calculator"])
# multi_unseen (8): structures absent from every training file
for d, n in [("2026-02-03", 50), ("2026-08-19", 120), ("2027-01-10", 33)]:
    add("multi_unseen", f"What weekday is it {n} days after {d}?", (D(d) + dt.timedelta(n)).strftime("%A"), "str", ["add_days", "weekday"])
for a, f, t, n in [(300, "USD", "EUR", 25), (1000, "SAR", "USD", 50), (80, "GBP", "EUR", 10)]:
    add("multi_unseen", f"Convert {a} {f} to {t} and then subtract {n}.", round(a / RATES[f] * RATES[t], 2) - n, tools=["convert", "calculator"])
add("multi_unseen", "How many years apart were the Central Bank of Chile and the Central Bank of Aruba established?", 1986 - 1925, tools=["search", "calculator"])
add("multi_unseen", "How many years apart were the Central Bank of the Dominican Republic and the Central Bank of Bosnia and Herzegovina established?", 1997 - 1947, tools=["search", "calculator"])
with open("data/heldout.jsonl", "w", encoding="utf-8") as f:
    for t in T: f.write(json.dumps(t, ensure_ascii=False) + "\n")
import collections; print(len(T), collections.Counter(t["category"] for t in T))
