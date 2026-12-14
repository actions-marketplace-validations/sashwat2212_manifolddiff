"""Self-contained zero-CDN static HTML report renderer with strict XSS escaping."""

from __future__ import annotations

import html
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from pathlib import Path

    from manifolddiff.io.schema import DiffReport, LayerMetricsRecord

_SVG_WIDTH: Final[int] = 760
_SVG_HEIGHT: Final[int] = 280
_PAD_LEFT: Final[int] = 56
_PAD_RIGHT: Final[int] = 24
_PAD_TOP: Final[int] = 28
_PAD_BOTTOM: Final[int] = 44
_MAX_DENSE_X_LABELS: Final[int] = 12


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _render_svg_chart(layers: list[LayerMetricsRecord]) -> str:
    ordered = sorted(layers, key=lambda rec: rec.layer_idx)
    plot_w = _SVG_WIDTH - _PAD_LEFT - _PAD_RIGHT
    plot_h = _SVG_HEIGHT - _PAD_TOP - _PAD_BOTTOM
    count = len(ordered)

    def _x_pos(idx: int) -> float:
        if count == 1:
            return _PAD_LEFT + plot_w / 2.0
        return _PAD_LEFT + (idx / (count - 1)) * plot_w

    def _y_pos(val: float) -> float:
        clamped = max(0.0, min(1.0, val))
        return _PAD_TOP + (1.0 - clamped) * plot_h

    cka_points: list[str] = []
    msa_points: list[str] = []
    circles: list[str] = []
    x_labels: list[str] = []

    for i, rec in enumerate(ordered):
        x = _x_pos(i)
        y_cka = _y_pos(rec.cka_linear)
        y_msa = _y_pos(rec.msa_similarity)
        cka_points.append(f"{x:.1f},{y_cka:.1f}")
        msa_points.append(f"{x:.1f},{y_msa:.1f}")
        circles.append(
            f'<circle cx="{x:.1f}" cy="{y_cka:.1f}" r="4" fill="#E69F00">'
            f"<title>{_esc(rec.layer_name)} CKA={rec.cka_linear:.4f}</title></circle>"
        )
        circles.append(
            f'<circle cx="{x:.1f}" cy="{y_msa:.1f}" r="4" fill="#0072B2">'
            f"<title>{_esc(rec.layer_name)} MSA Sim={rec.msa_similarity:.4f}</title></circle>"
        )
        if count <= _MAX_DENSE_X_LABELS or i in {0, count - 1} or i % max(1, count // 8) == 0:
            x_labels.append(
                f'<text x="{x:.1f}" y="{_SVG_HEIGHT - 16}" text-anchor="middle" '
                f'font-size="11" fill="#475569">L{rec.layer_idx}</text>'
            )

    grid_lines: list[str] = []
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = _y_pos(tick)
        grid_lines.append(
            f'<line x1="{_PAD_LEFT}" y1="{y:.1f}" x2="{_SVG_WIDTH - _PAD_RIGHT}" '
            f'y2="{y:.1f}" stroke="#E2E8F0" stroke-width="1" />'
        )
        grid_lines.append(
            f'<text x="{_PAD_LEFT - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#475569">{tick:.2f}</text>'
        )

    cka_poly = (
        f'<polyline fill="none" stroke="#E69F00" stroke-width="2.5" '
        f'points="{" ".join(cka_points)}" />'
        if count > 1
        else ""
    )
    msa_poly = (
        f'<polyline fill="none" stroke="#0072B2" stroke-width="2.5" '
        f'points="{" ".join(msa_points)}" />'
        if count > 1
        else ""
    )

    return (
        f'<svg viewBox="0 0 {_SVG_WIDTH} {_SVG_HEIGHT}" width="100%" '
        f'role="img" aria-label="Layerwise Linear CKA vs MSA Similarity">'
        f'<rect x="0" y="0" width="{_SVG_WIDTH}" height="{_SVG_HEIGHT}" '
        f'fill="#FFFFFF" rx="8" />'
        f"{''.join(grid_lines)}"
        f"{cka_poly}{msa_poly}{''.join(circles)}{''.join(x_labels)}"
        f'<rect x="{_PAD_LEFT}" y="6" width="12" height="12" fill="#E69F00" rx="2" />'
        f'<text x="{_PAD_LEFT + 18}" y="16" font-size="12" fill="#0F172A">Linear CKA</text>'
        f'<rect x="{_PAD_LEFT + 110}" y="6" width="12" height="12" fill="#0072B2" rx="2" />'
        f'<text x="{_PAD_LEFT + 128}" y="16" font-size="12" fill="#0F172A">'
        f"MSA Similarity (1 - d_SR)</text>"
        f"</svg>"
    )


def render_html_report(report: DiffReport) -> str:
    """Render a zero-CDN, XSS-safe standalone HTML summary report."""
    prov = report.provenance
    ordered_layers = sorted(report.layers, key=lambda rec: rec.layer_idx)
    svg_chart = _render_svg_chart(ordered_layers)

    rows_html: list[str] = []
    for rec in ordered_layers:
        flag_text = "YES" if rec.degenerate_flag else "no"
        rows_html.append(
            "<tr>"
            f"<td>{rec.layer_idx}</td>"
            f"<td><code>{_esc(rec.layer_name)}</code></td>"
            f"<td>{rec.msa_distance:.4f}</td>"
            f"<td>{rec.msa_similarity:.4f}</td>"
            f"<td>{rec.cka_linear:.4f}</td>"
            f"<td>{rec.divergence_gap:+.4f}</td>"
            f"<td>{rec.hilbert_distance:.4f}</td>"
            f"<td>{rec.eff_rank_a:.2f} / {rec.eff_rank_b:.2f}</td>"
            f"<td>{_esc(rec.ad_backend)}</td>"
            f"<td>{flag_text}</td>"
            "</tr>"
        )

    triton_display = _esc(prov.triton_version or "none")
    provenance_items = [
        ("Schema Version", _esc(prov.schema_version)),
        ("ManifoldDiff", _esc(prov.manifolddiff_version)),
        ("Git SHA", _esc(prov.git_sha)),
        ("PyTorch", _esc(prov.pytorch_version)),
        ("Triton", triton_display),
        ("Device / Dtype", f"{_esc(prov.device)} / {_esc(prov.dtype)}"),
        ("Engine / AD", f"{_esc(prov.engine)} / {_esc(prov.ad_backend)}"),
        ("Seed / Damping", f"{prov.seed} / {prov.damping_eps:.2e}"),
        ("Probes / Samples", f"{prov.probe_count} / {prov.sample_count}"),
        ("Model A", f"{_esc(prov.model_a_id)}@{_esc(prov.model_a_revision)}"),
        ("Model B", f"{_esc(prov.model_b_id)}@{_esc(prov.model_b_revision)}"),
        ("Created (UTC)", _esc(prov.created_at_utc)),
    ]
    prov_rows = "".join(
        f"<div><dt>{label}</dt><dd>{val}</dd></div>" for label, val in provenance_items
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>ManifoldDiff Report — {_esc(report.title)}</title>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    margin: 0;
    padding: 24px;
    background: #F8FAFC;
    color: #0F172A;
    line-height: 1.5;
  }}
  .container {{ max-width: 1040px; margin: 0 auto; }}
  h1 {{ margin: 0 0 4px 0; font-size: 1.6rem; }}
  .subtitle {{ color: #475569; margin: 0 0 20px 0; }}
  .kpis {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 12px;
    margin-bottom: 20px;
  }}
  .card {{
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 14px 16px;
  }}
  .card-label {{ font-size: 0.78rem; color: #475569; text-transform: uppercase; }}
  .card-value {{ font-size: 1.35rem; font-weight: 700; margin-top: 4px; }}
  .section {{ margin-bottom: 24px; }}
  dl.prov {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 8px 16px;
    margin: 0;
  }}
  dl.prov dt {{ font-size: 0.75rem; color: #475569; text-transform: uppercase; }}
  dl.prov dd {{
    margin: 0;
    font-family: ui-monospace, SFMono-Regular, monospace;
    font-size: 0.85rem;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    font-size: 0.88rem;
  }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #E2E8F0; text-align: left; }}
  th {{ background: #F1F5F9; font-weight: 600; }}
  code {{ font-family: ui-monospace, SFMono-Regular, monospace; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>{_esc(report.title)}</h1>
    <p class="subtitle">
      Study ID: <code>{_esc(report.study_id)}</code> — {_esc(report.description)}
    </p>
  </header>

  <section class="kpis">
    <div class="card">
      <div class="card-label">Layers</div>
      <div class="card-value">{len(ordered_layers)}</div>
    </div>
    <div class="card">
      <div class="card-label">Max MSA Distance</div>
      <div class="card-value">{report.max_msa_distance():.4f}</div>
    </div>
    <div class="card">
      <div class="card-label">Mean MSA Similarity</div>
      <div class="card-value">{report.mean_msa_similarity():.4f}</div>
    </div>
    <div class="card">
      <div class="card-label">Max Divergence Gap</div>
      <div class="card-value">{report.max_divergence_gap():+.4f}</div>
    </div>
  </section>

  <section class="section card">
    <h2>CKA vs. MSA Layer Profile</h2>
    {svg_chart}
  </section>

  <section class="section card">
    <h2>Provenance Metadata</h2>
    <dl class="prov">{prov_rows}</dl>
  </section>

  <section class="section">
    <h2>Layer Metrics</h2>
    <table>
      <thead>
        <tr>
          <th>Idx</th>
          <th>Layer</th>
          <th>MSA Dist</th>
          <th>MSA Sim</th>
          <th>Linear CKA</th>
          <th>Div Gap</th>
          <th>Hilbert</th>
          <th>Eff Rank (A / B)</th>
          <th>AD Backend</th>
          <th>Degen</th>
        </tr>
      </thead>
      <tbody>
        {"".join(rows_html)}
      </tbody>
    </table>
  </section>
</div>
</body>
</html>
"""


def write_html_report(report: DiffReport, out_path: Path) -> Path:
    """Write a standalone HTML report to ``out_path`` and return its path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_html_report(report), encoding="utf-8")
    return out_path
