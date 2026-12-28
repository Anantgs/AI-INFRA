"""A small, explainable per-service cost anomaly model, using only Python."""
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.json"


def train(dataset=ROOT / "data" / "train.csv", output=MODEL_PATH):
    values = defaultdict(list)
    with open(dataset, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            service = row["service"].strip().lower()
            cost = float(row["cost_usd"])
            if not service or not math.isfinite(cost) or cost < 0:
                raise ValueError("Every row needs a service and a finite, nonnegative cost")
            values[service].append(cost)
    if not values or any(len(costs) < 5 for costs in values.values()):
        raise ValueError("Provide at least five training rows for each service")
    services = {}
    for service, costs in sorted(values.items()):
        median = statistics.median(costs)
        mad = statistics.median(abs(cost - median) for cost in costs)
        # A 20% floor prevents tiny or zero MAD from producing fragile thresholds.
        margin = max(3 * 1.4826 * mad, median * 0.20, 1.0)
        services[service] = {"median": median, "mad": mad, "margin": margin, "samples": len(costs)}
    model = {"version": 1, "method": "median and median absolute deviation", "services": services}
    Path(output).write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    return model


def load_model(path=MODEL_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def predict(model, service, cost):
    if not isinstance(service, str) or not service.strip():
        raise ValueError("service must be a nonempty string")
    service = service.strip().lower()
    if service not in model["services"]:
        raise ValueError("Unknown service; available: " + ", ".join(model["services"]))
    if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(cost) or cost < 0:
        raise ValueError("cost_usd must be a finite, nonnegative number")
    baseline = model["services"][service]
    median, margin = baseline["median"], baseline["margin"]
    lower, upper = max(0, median - margin), median + margin
    return {"service": service, "cost_usd": cost, "is_anomaly": cost < lower or cost > upper,
            "baseline_usd": round(median, 2), "expected_range_usd": [round(lower, 2), round(upper, 2)],
            "direction": "low" if cost < lower else "high" if cost > upper else "normal"}
