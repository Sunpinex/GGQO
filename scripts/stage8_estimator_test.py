#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 8：基础估计器的留一查询验证与梯度检查。"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ggqo import estimator  # noqa: E402


def main() -> int:
    recs = [json.loads(line) for line in
            (ROOT / "results/stage8/cardinality.jsonl").read_text().splitlines() if line]
    queries = sorted({r["query"] for r in recs})
    errs = []
    for q in queries:
        train = [r for r in recs if r["query"] != q]
        test = [r for r in recs if r["query"] == q]
        params = estimator.fit(train)
        for r in test:
            pred = estimator.predict_rows(params, r)
            actual = max(1.0, r["out_card"])
            errs.append(abs(pred - actual) / actual)
    params = estimator.fit(recs)
    loss, grad = estimator.loss_grad(params, recs)

    # 数值梯度检查
    eps = 1e-4
    numeric = []
    for i in range(len(params["weights"])):
        up = {"weights": list(params["weights"])}
        dn = {"weights": list(params["weights"])}
        up["weights"][i] += eps
        dn["weights"][i] -= eps
        lu, _ = estimator.loss_grad(up, recs)
        ld, _ = estimator.loss_grad(dn, recs)
        numeric.append((lu - ld) / (2 * eps))
    rel = [abs(a - b) / max(1e-9, abs(a) + abs(b)) for a, b in zip(grad, numeric)]

    out = {
        "n_records": len(recs),
        "n_queries": len(queries),
        "leave_query_out_median_rel_error": round(float(np.median(errs)), 4),
        "leave_query_out_p90_rel_error": round(float(np.percentile(errs, 90)), 4),
        "loss": round(loss, 6),
        "weights": params["weights"],
        "gradient_max_rel_diff": round(float(max(rel)), 6),
        "gradient_finite": all(math.isfinite(g) for g in grad),
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))
    p = ROOT / "results/stage8"
    p.mkdir(parents=True, exist_ok=True)
    (p / "estimator.json").write_text(
        json.dumps({"params": params, "metrics": out}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
