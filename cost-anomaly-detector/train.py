import csv
from model import ROOT, predict, train

model = train()
print("Saved model.json; learned baselines:")
for service, baseline in model["services"].items():
    print(f"  {service}: ${baseline['median']:.2f}/day ({baseline['samples']} days)")
with (ROOT / "data" / "evaluate.csv").open(newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))
correct = sum(predict(model, row["service"], float(row["cost_usd"]))["is_anomaly"] == bool(int(row["is_anomaly"])) for row in rows)
print(f"Illustrative held-out examples: {correct}/{len(rows)} correct (too few to establish real-world accuracy)")
