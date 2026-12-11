import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
P = [1, 2, 4, 8, 16]


def mean_unicity(folder, rep):
    runs = [json.loads(f.read_text()) for f in sorted((ROOT / "results" / folder).glob("run_seed*.json"))]
    return [float(np.mean([r["unicity"][rep][f"p{p}"] for r in runs])) for p in P]


def sim_unicity():
    rows = (ROOT / "figures" / "data" / "unicity.csv").read_text().strip().splitlines()
    head = rows[0].split(",")
    col = head.index("R3catweekbucket")
    return [float(r.split(",")[col]) for r in rows[1:]]


def svg(series, path):
    W, H, L, R, T, B = 640, 360, 70, 170, 30, 60
    pw, ph = W - L - R, H - T - B
    def x(i):
        return L + pw * i / (len(P) - 1)
    def y(v):
        return T + ph * (1 - v)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica,Arial,sans-serif" font-size="13">',
           f'<rect width="{W}" height="{H}" fill="white"/>']
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        out.append(f'<line x1="{L}" y1="{y(v):.1f}" x2="{L + pw}" y2="{y(v):.1f}" stroke="#e5e5e5"/>')
        out.append(f'<text x="{L - 8}" y="{y(v) + 4:.1f}" text-anchor="end" fill="#444">{int(v * 100)}%</text>')
    for i, p in enumerate(P):
        out.append(f'<text x="{x(i):.1f}" y="{T + ph + 20}" text-anchor="middle" fill="#444">{p}</text>')
    out.append(f'<text x="{L + pw / 2}" y="{H - 15}" text-anchor="middle" fill="#222">Records known to the adversary</text>')
    out.append(f'<text transform="translate(18,{T + ph / 2}) rotate(-90)" text-anchor="middle" fill="#222">Users re-identified</text>')
    for k, (name, vals, color) in enumerate(series):
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(vals))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for i, v in enumerate(vals):
            out.append(f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="4" fill="{color}"/>')
        ly = T + 20 + 24 * k
        out.append(f'<line x1="{L + pw + 20}" y1="{ly}" x2="{L + pw + 44}" y2="{ly}" stroke="{color}" stroke-width="2.5"/>')
        out.append(f'<text x="{L + pw + 50}" y="{ly + 4}" fill="#222">{name}</text>')
    out.append("</svg>")
    path.write_text("\n".join(out))


if __name__ == "__main__":
    series = [
        ("Simulation", sim_unicity(), "#7f7f7f"),
        ("Berka", mean_unicity("berka", "R3_category_week_bucket"), "#1f77b4"),
        ("TTRS", mean_unicity("ttrs", "R3_category_week_bucket"), "#d62728"),
    ]
    svg(series, ROOT / "figures" / "r3_unicity.svg")
