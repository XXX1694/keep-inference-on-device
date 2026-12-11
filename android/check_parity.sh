#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
OUT=$(mktemp -d)
javac -d "$OUT" app/src/main/java/kz/finbench/Json.java app/src/main/java/kz/finbench/Categorizer.java \
    app/src/main/java/kz/finbench/Stats.java app/src/main/java/kz/finbench/Anomaly.java \
    app/src/main/java/kz/finbench/Platform.java app/src/main/java/kz/finbench/Bench.java \
    jvmcheck/kz/finbench/JvmMain.java
java -cp "$OUT" kz.finbench.JvmMain ../ios/FinBench/Resources "${1:-1}" "$OUT/jvm.json"
python3 - "$OUT/jvm.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
for a in r["accuracy"]:
    print(a["split"], "acc", a["acc_fp32"], a["acc_int8"], "match python", a["match_python_fp32"], a["match_python_int8"])
print("anomaly AUC", r["anomaly_auc_device"], "python", r["anomaly_auc_python_reference"])
PY
