import glob
import json
from pathlib import Path

base_dir = Path(__file__).resolve().parent.parent
files = sorted(glob.glob(str(base_dir / "**/eval*.json"), recursive=True))
result = {"models": {}}

for path_str in files:
  data = json.loads(Path(path_str).read_text(encoding="utf-8"))
  summary = data.get("summary", {})
  rows = data.get("rows", [])
  model = summary.get("model", path_str)
  mode = summary.get("mode", "unknown")
  key = f"{model} ({mode})"

  answered = [r for r in rows if not r.get("refused")]
  refused = [r for r in rows if r.get("refused")]

  tp = sum(1 for r in answered if r.get("correct") is True)
  fp = sum(1 for r in answered if r.get("correct") is False)
  tn = sum(1 for r in refused if r.get("correct") is True)
  fn = sum(1 for r in refused if r.get("correct") is False)

  precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
  recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
  area_under_point = (
      round(precision * recall, 4)
      if (precision is not None and recall is not None)
      else 0.0
  )

  result["models"][key] = {
      "file": path_str,
      "model": model,
      "mode": mode,
      "source_recall": summary.get("source_recall"),
      "precision": precision,
      "recall": recall,
      "площадь_под_кривой": area_under_point,
      "accuracy": summary.get("accuracy"),
      "counts": {
          "total": len(rows),
          "tp_answered_correct": tp,
          "fp_answered_wrong": fp,
          "tn_refused_correct": tn,
          "fn_refused_wrong": fn,
      },
  }

# Площадь под PR-кривой по точкам (recall, precision) между режимами (метод трапеций)
points = []
for v in result["models"].values():
  p = v["precision"] if v["precision"] is not None else 0.0
  r = v["recall"] if v["recall"] is not None else 0.0
  points.append((r, p))

points.sort(key=lambda x: x[0])
auc_pr_trapezoid = 0.0
for i in range(1, len(points)):
  r0, p0 = points[i - 1]
  r1, p1 = points[i]
  auc_pr_trapezoid += (r1 - r0) * (p0 + p1) / 2.0
auc_pr_trapezoid = round(auc_pr_trapezoid, 4)

result["auc_pr_по_режимам"] = auc_pr_trapezoid

out_path = Path(__file__).resolve().parent / "metrics_by_model.json"
out_path.write_text(
    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(f"Сохранено в {out_path} (файлов обработано: {len(files)})")
print(f"Общая площадь под кривой (трапеции по режимам): {auc_pr_trapezoid}")

for k, v in result["models"].items():
  print(
      f"{k}: precision={v['precision']}, recall={v['recall']}, "
      f"площадь под кривой={v['площадь_под_кривой']}"
  )