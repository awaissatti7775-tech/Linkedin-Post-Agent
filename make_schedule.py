"""
Build schedule.csv from topics.txt.

  python make_schedule.py --start 2026-12-14 --time 09:30 --days 30

One topic per line in topics.txt -> one post per day. If you give fewer topics
than days, the remaining days are left blank and the agent invents a topic
(from the NICHE setting) when that day arrives.
"""
import argparse
import csv
from datetime import datetime, timedelta

p = argparse.ArgumentParser()
p.add_argument("--start", required=True, help="first posting day, YYYY-MM-DD")
p.add_argument("--time", default="09:30", help="local time HH:MM (default 09:30)")
p.add_argument("--days", type=int, default=30)
p.add_argument("--topics", default="topics.txt")
p.add_argument("--tone", default="Professional")
p.add_argument("--audience", default="")
p.add_argument("--out", default="schedule.csv")
a = p.parse_args()

with open(a.topics, encoding="utf-8") as f:
    topics = [t.strip() for t in f if t.strip() and not t.startswith("#")]

day0 = datetime.strptime(f"{a.start} {a.time}", "%Y-%m-%d %H:%M")
with open(a.out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["datetime", "topic", "tone", "audience", "status", "post_url"])
    for i in range(a.days):
        topic = topics[i] if i < len(topics) else ""
        w.writerow([(day0 + timedelta(days=i)).strftime("%Y-%m-%d %H:%M"),
                    topic, a.tone, a.audience, "", ""])

print(f"Wrote {a.out}: {a.days} days, {min(len(topics), a.days)} with your topics, "
      f"{max(a.days - len(topics), 0)} left for the agent to invent.")
