# Cloud cost anomaly detector

This learning project trains an explainable statistical model on synthetic daily costs in USD. It learns the median and median absolute deviation for each service, then flags costs outside its learned range. Everything runs on the CPU with Python 3 and its standard library; no packages or cloud credentials are needed.

## Train and run in WSL

```bash
cd /mnt/d/AI-PRACTICLES/03-cost-anomaly-detector
python3 train.py
python3 server.py
```

In another terminal:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"service":"compute","cost_usd":165}'
```

The prediction includes the learned baseline, expected range, anomaly flag, and direction. The server listens only on localhost. Stop it with Ctrl+C. Restart it after retraining to load the updated model.

## Data and limitations

`data/train.csv` contains 14 synthetic daily costs for each of compute, storage, and database. `data/evaluate.csv` holds six separate labelled examples for a basic demonstration. The samples are intentionally simple; their score is not evidence of production performance. Replace them with representative complete daily billing data, validate on later dates, and tune thresholds before relying on results. This model does not account for seasonality, growth, service changes, or billing delays. Unexpected drops are flagged as well as spikes. Unknown services are rejected until trained. Data is processed locally.
