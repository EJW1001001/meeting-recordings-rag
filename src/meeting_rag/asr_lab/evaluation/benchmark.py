"""Offline benchmark: run several models on files with a known real text and compare.

Files: data/eval/<name>.<mp4|wav|…> + data/eval/<name>.reference.txt
Out:   data/eval_output/results.csv, report.md, quality_by_model.png, speed_by_model.png, sweet_spot.png
"""
import csv
import threading
import time

import psutil

from .. import config
from ..transcribers import get_transcriber
from .metrics import cer, wer

MEDIA = {".mp4", ".m4a", ".mp3", ".wav", ".webm", ".mkv", ".mov"}


class PeakRam:
    def __init__(self):
        self.proc, self.peak, self._on = psutil.Process(), 0, True

    def __enter__(self):
        threading.Thread(target=self._watch, daemon=True).start()
        return self

    def _watch(self):
        while self._on:
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(0.05)

    def __exit__(self, *_):
        self._on = False


def run(models, data_dir=None, out_dir=None, log=print):
    data, out = data_dir or config.EVAL_DIR, out_dir or config.EVAL_OUT
    files = [p for p in sorted(data.iterdir()) if p.suffix.lower() in MEDIA and p.with_name(p.stem + ".reference.txt").exists()]
    if not files:
        raise SystemExit(f"No test files: add <name>.mp4 + <name>.reference.txt to {data}")
    rows = []
    for spec in models:
        with PeakRam() as ram:
            model = get_transcriber(spec)
            model.transcribe(str(files[0]))          # warm-up (excluded from timing)
            for f in files:
                ref = f.with_name(f.stem + ".reference.txt").read_text(encoding="utf-8")
                t0 = time.time()
                res = model.transcribe(str(f))
                secs = time.time() - t0
                rows.append({"model": spec, "file": f.name, "language": res.language, "audio_s": res.duration_s,
                             "processing_s": round(secs, 2), "rtf": round(secs / res.duration_s, 3) if res.duration_s else None,
                             "wer": round(wer(ref, res.text), 3), "cer": round(cer(ref, res.text), 3), "hypothesis": res.text})
                log(f"{spec:24} {f.name:28} WER {rows[-1]['wer']:.1%}  CER {rows[-1]['cer']:.1%}  RTF {rows[-1]['rtf']}")
        for r in rows:
            if r["model"] == spec:
                r["peak_ram_mb"] = round(ram.peak / 2**20)
    _write(rows, models, out)
    log(f"Saved: {out / 'report.md'} (+ results.csv and 3 charts)")


def _write(rows, models, out):
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    agg = []
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        audio = sum(r["audio_s"] for r in rs)
        agg.append({"model": m, "wer": sum(r["wer"] * r["audio_s"] for r in rs) / audio,
                    "cer": sum(r["cer"] * r["audio_s"] for r in rs) / audio,
                    "rtf": sum(r["processing_s"] for r in rs) / audio, "ram": rs[0]["peak_ram_mb"]})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names, x = [a["model"] for a in agg], range(len(agg))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([i - 0.2 for i in x], [a["wer"] * 100 for a in agg], 0.4, label="WER %")
    ax.bar([i + 0.2 for i in x], [a["cer"] * 100 for a in agg], 0.4, label="CER %")
    ax.set_xticks(list(x)); ax.set_xticklabels(names, rotation=15); ax.set_ylabel("error % (lower is better)")
    ax.set_title("Transcription quality by model"); ax.legend(); fig.tight_layout(); fig.savefig(out / "quality_by_model.png", dpi=120)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(names, [a["rtf"] for a in agg], color="#E07A2F")
    ax.set_ylabel("processing / audio time (lower is faster)"); ax.set_title("Speed by model (CPU)")
    plt.xticks(rotation=15); fig.tight_layout(); fig.savefig(out / "speed_by_model.png", dpi=120)
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, a in enumerate(agg):
        ax.scatter(a["rtf"], a["wer"] * 100, s=max(a["ram"], 50) / 2, alpha=0.6)
        ax.annotate(a["model"], (a["rtf"], a["wer"] * 100), textcoords="offset points", xytext=(8, 8 + 14 * (i % 3)))
    ax.set_xlabel("real-time factor (left = faster)"); ax.set_ylabel("WER % (down = better)")
    ax.set_title("Sweet spot: bottom-left is best (bubble = peak RAM)"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "sweet_spot.png", dpi=120)
    lines = ["# Model comparison", "", f"Files: {len({r['file'] for r in rows})}", "",
             "| Model | WER | CER | RTF | Peak RAM (MB) | 1 h of audio takes |", "|---|---|---|---|---|---|"]
    lines += [f"| {a['model']} | {a['wer']:.1%} | {a['cer']:.1%} | {a['rtf']:.2f} | {a['ram']} | {a['rtf'] * 60:.0f} min |" for a in agg]
    best = min(agg, key=lambda a: a["wer"] + 0.1 * a["rtf"])
    lines += ["", f"**Sweet spot on this data:** `{best['model']}`", "",
              "![quality](quality_by_model.png)", "![speed](speed_by_model.png)", "![sweet spot](sweet_spot.png)"]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
