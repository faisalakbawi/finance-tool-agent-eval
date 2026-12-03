"""Build data/tasks.jsonl: 44 tasks with gold answers. Gold values are computed with Python or read from the bundled passages
(search facts are asserted to be present in the passage text)."""
import json, sys, datetime as dt
sys.path.insert(0, "src")
from tools import RATES, make_registry
R = make_registry(); P = {}
for r in R["search"].rows: P[r["title"]] = P.get(r["title"], "") + " " + r["text"]
T = []
def add(cat, q, gold, kind="num", tools=(), fact=None):
    if fact: assert fact[1] in P[fact[0]], fact
    T.append({"id": f"t{len(T)+1:02d}", "category": cat, "question": q, "gold": gold, "kind": kind, "expected_tools": list(tools)})
# calculator (10)
add("calc", "What is 15% of 2,340?", 351, tools=["calculator"])
add("calc", "I invest 1000 at 5% annual compound interest for 3 years. What is the final amount?", 1000 * 1.05 ** 3, tools=["calculator"])
add("calc", "What is the average of 12, 18 and 30?", 20, tools=["calculator"])
add("calc", "What is 7 times 13?", 91, tools=["calculator"])
add("calc", "What is 2 to the power of 10?", 1024, tools=["calculator"])
add("calc", "What is 18% of 250?", 45, tools=["calculator"])
add("calc", "A yearly cost of 1500 is split evenly over 12 months. What is the monthly cost?", 125, tools=["calculator"])
add("calc", "A price went from 30 to 45. By what percent did it increase?", 50, tools=["calculator"])
add("calc", "What is 7.5% of 250?", 18.75, tools=["calculator"])
add("calc", "What is the square root of 1764?", 42, tools=["calculator"])
# convert (8)
for a, f, t in [(250, "USD", "EUR"), (1000, "SAR", "USD"), (100, "GBP", "EUR"), (500, "AED", "SAR"), (1000000, "IQD", "USD"), (200, "EUR", "JPY"), (50, "USD", "EGP"), (300, "USD", "AED")]:
    add("convert", f"Convert {a:,} {f} to {t}.", round(a / RATES[f] * RATES[t], 2), tools=["convert"])
# date (6)
def D(s): return dt.date.fromisoformat(s)
add("date", "How many days are there from 2026-01-15 to 2026-03-01?", (D("2026-03-01") - D("2026-01-15")).days, tools=["date_diff"])
add("date", "What day of the week is 2026-12-25?", D("2026-12-25").strftime("%A"), "str", ["weekday"])
add("date", "What date is 30 days after 2026-02-20?", (D("2026-02-20") + dt.timedelta(30)).isoformat(), "str", ["add_days"])
add("date", "How many days from 2025-12-31 to 2026-06-30?", (D("2026-06-30") - D("2025-12-31")).days, tools=["date_diff"])
add("date", "What day of the week is 2026-07-04?", D("2026-07-04").strftime("%A"), "str", ["weekday"])
add("date", "How many days from 2026-12-03 to 2027-01-01?", (D("2027-01-01") - D("2026-12-03")).days, tools=["date_diff"])
# search (8): gold is a string that must appear in the final answer
S = [("In which year did the Central Bank of Chile get established?", "1925", ("Central Bank of Chile", "1925")),
     ("In what year was the Central Bank of the Dominican Republic established by law?", "1947", ("Central Bank of the Dominican Republic", "1947")),
     ("On what date was the Central Bank of Bahrain established?", "6 September 2006", ("Central Bank of Bahrain", "6 September 2006")),
     ("When did the Central Bank of Aruba start its operations?", "1986", ("Central Bank of Aruba", "1986")),
     ("Where was Michael J. Saylor born?", "Lincoln", ("Michael J. Saylor", "Lincoln, Nebraska")),
     ("What was the peak monthly inflation estimate for Zimbabwe's hyperinflation?", "79.6 billion", ("Hyperinflation in Zimbabwe", "79.6 billion")),
     ("When did the Central Bank of Nigeria commence operations?", "1 July 1959", ("Central Bank of Nigeria", "1 July 1959")),
     ("On what date was the Currency Board that preceded the central bank of the UAE established?", "19 May 1973", ("Central Bank of the United Arab Emirates", "19 May 1973"))]
for q, g, f in S: add("search", q, g, "str", ["search"], fact=f)
# multi-step (12): search then calculator, or dates
M = [("How many years passed between the Central Bank of Chile's establishment and the Central Bank of Nigeria's 1958 Act?", 1958 - 1925, ["search", "calculator"], ("Central Bank of Chile", "1925")),
     ("The Bahamas had a currency board from 1919 and its central bank was established in 1974. How many years apart is that?", 1974 - 1919, ["calculator"], None),
     ("How many years between the Central Bank of Aruba starting operations and the Central Bank of Bahrain being established?", 2006 - 1986, ["search", "calculator"], ("Central Bank of Aruba", "1986")),
     ("How old was Michael J. Saylor when he stopped being CEO of MicroStrategy in 2022? Use his birth year from the text.", 2022 - 1965, ["search", "calculator"], ("Michael J. Saylor", "1965")),
     ("For how many years was Michael J. Saylor CEO of MicroStrategy, from 1989 to 2022?", 2022 - 1989, ["calculator"], None),
     ("How many years after the Central Bank of Chile was established was the Central Bank of the Dominican Republic established?", 1947 - 1925, ["search", "calculator"], ("Central Bank of the Dominican Republic", "1947")),
     ("Convert 250 USD to EUR, then add 20 EUR.", 250 * 0.92 + 20, ["convert", "calculator"], None),
     ("Convert 100 USD to SAR and then to AED.", round(100 * 3.75 / 3.75 * 3.6725, 2), ["convert"], None),
     ("What is 20% of the EUR value of 500 USD?", 500 * 0.92 * 0.2, ["convert", "calculator"], None),
     ("What day of the week is 100 days after 2026-01-01?", (D("2026-01-01") + dt.timedelta(100)).strftime("%A"), ["add_days", "weekday"], None),
     ("How many days from 2026-12-03 to the date 45 days later, minus 5?", 40, ["calculator"], None),
     ("How many years between the UAE currency board (1973) and the start of Oman's central bank operations on 1 April 1975? Answer in years rounded to nearest whole number.", 2, ["calculator"], None)]
for q, g, tl, f in M:
    add("multi", q, g, "str" if isinstance(g, str) else "num", tl, fact=f)
json.dump(T, open("data/tasks.json", "w"), indent=1, ensure_ascii=False)
with open("data/tasks.jsonl", "w", encoding="utf-8") as fo:
    for t in T: fo.write(json.dumps(t, ensure_ascii=False) + "\n")
import collections; print(len(T), collections.Counter(t["category"] for t in T))
