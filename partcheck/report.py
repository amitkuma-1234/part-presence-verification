"""Self-contained HTML inspection report (images embedded)."""
import base64, html, os

CSS = """
:root{--bg:#eef1f4;--panel:#fff;--ink:#16222c;--mute:#5d6b78;--line:#d3dae1;--ok:#1b8a57;--bad:#c62f2f;--na:#8a96a1;--acc:#1d5c87;
--okbg:#e2f3ea;--badbg:#fbe5e5;--nabg:#eceff2}
@media (prefers-color-scheme:dark){:root{--bg:#10171d;--panel:#18222b;--ink:#e6edf3;--mute:#93a1ae;--line:#2b3946;--ok:#52c58a;--bad:#ff7b72;--na:#7d8b97;--acc:#7cb7e3;--okbg:#14301f;--badbg:#3a1a1a;--nabg:#1f2a33}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 "Avenir Next","Segoe UI",system-ui,sans-serif}
main{max-width:1240px;margin:0 auto;padding:32px 20px 80px}
h1{font-size:28px;margin:0 0 6px;letter-spacing:-.01em}h2{font-size:20px;margin:40px 0 10px}h3{font-size:16px;margin:0}
.sub{color:var(--mute);max-width:70ch;margin:0 0 24px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:18px;margin:14px 0}
table{border-collapse:collapse;width:100%;font-size:13.5px}th,td{padding:7px 9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{color:var(--mute);font-weight:600;font-size:12.5px}.num{font-family:ui-monospace,"SF Mono",Menlo,monospace;font-size:12.5px}
.chip{display:inline-block;padding:1px 8px;border-radius:99px;font-size:12px;font-weight:600;white-space:nowrap}
.PRESENT{background:var(--okbg);color:var(--ok)}.ABSENT{background:var(--badbg);color:var(--bad)}.NOT_VERIFIABLE{background:var(--nabg);color:var(--na)}
.scroll{overflow-x:auto}img{max-width:100%;height:auto;border-radius:6px;border:1px solid var(--line);display:block}
.head{display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap;margin-bottom:10px}
.pill{font-size:13px;color:var(--mute)}.match{font-weight:600}.match.ok{color:var(--ok)}.match.no{color:var(--bad)}
.legend span{margin-right:16px}.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px}
details summary{cursor:pointer;color:var(--acc);font-weight:600;margin:10px 0}code{font-family:ui-monospace,Menlo,monospace;font-size:13px}
td.mx{text-align:center;padding:5px 4px}
"""

def _b64(path):
    return base64.b64encode(open(path, "rb").read()).decode()

def _chip(s):
    t = {"PRESENT": "present", "ABSENT": "ABSENT", "NOT_VERIFIABLE": "not verifiable"}[s]
    return f'<span class="chip {s}">{t}</span>'

def build_report(results, out_dir, out_path):
    h = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
         f"<title>Part presence inspection</title><style>{CSS}</style></head><body><main>"]
    h.append("<h1>Part presence inspection: CAD vs. real photo</h1>"
             "<p class='sub'>Every part in the CAD part list was checked against the real photo using the CAD stencil mask. "
             "A part is <b>present</b> only if its CAD outline is backed by real edges all the way round, with matching texture. "
             "Parts that the camera cannot see in this view are reported as <b>not verifiable</b> rather than wrongly called absent.</p>")
    # ---- one summary matrix per group of photos that share a part list / view
    groups = {}
    for r in results:
        groups.setdefault(r.get("group", "Test photos"), []).append(r)
    for gname, grp in groups.items():
        vis_ids = [p["id"] for p in grp[0]["parts"] if p["status"] != "NOT_VERIFIABLE"]
        names = {p["id"]: p for p in grp[0]["parts"]}
        h.append(f"<div class='card scroll'><h3>Summary: {html.escape(gname)}</h3><table><tr><th>Part</th><th>Location</th>")
        for r in grp:
            h.append(f"<th>{html.escape(r['tag'])}</th>")
        h.append("</tr>")
        for v in vis_ids:
            h.append(f"<tr><td>{html.escape(names[v]['short'])}</td><td>{names[v]['zone']}</td>")
            for r in grp:
                p = next(q for q in r["parts"] if q["id"] == v)
                h.append(f"<td class='mx'>{_chip(p['status'])}</td>")
            h.append("</tr>")
        h.append("<tr><td colspan='2'><b>expected (my reading of the photo)</b></td>")
        for r in grp:
            e = ", ".join(str(i) for i in r["expected_absent"]) or "none absent"
            h.append(f"<td class='mx num'>{e}</td>")
        h.append("</tr></table></div>")
    # ---- per case
    for r in results:
        ok = r["got_absent"] == sorted(r["expected_absent"])
        h.append(f"<h2>{html.escape(r['tag'])}: {html.escape(r['title'])}</h2>")
        c = r["counts"]
        h.append(f"<div class='card'><div class='head'><span class='pill'>{c['present']} present · {c['absent']} absent · {c['not_verifiable']} not verifiable in this view</span>"
                 f"<span class='match {'ok' if ok else 'no'}'>{'matches expectation' if ok else 'differs from expectation'}</span></div>"
                 f"<img alt='CAD and real overlay' src='data:image/jpeg;base64,{_b64(os.path.join(out_dir, r['tag']+'_panel.jpg'))}'>"
                 "<p class='legend pill'><span><i class='dot' style='background:#2ea05a'></i>present (outline drawn)</span>"
                 "<span><i class='dot' style='background:#d62d2d'></i>absent (filled)</span></p>"
                 "<details><summary>Evidence table</summary><div class='scroll'><table><tr><th>id</th><th>part</th><th>location</th><th>status</th><th>confidence</th>"
                 "<th>outline cov.</th><th>edge z</th><th>texture ×</th><th>offset px</th><th>why</th></tr>")
        for p in r["parts"]:
            if p["status"] == "NOT_VERIFIABLE":
                h.append(f"<tr><td class='num'>{p['id']}</td><td>{html.escape(p['short'])}</td><td>-</td><td>{_chip(p['status'])}</td><td colspan='5'></td><td>{html.escape(p['reason'])}</td></tr>")
            else:
                h.append(f"<tr><td class='num'>{p['id']}</td><td>{html.escape(p['short'])}</td><td>{p['zone']}</td><td>{_chip(p['status'])}</td>"
                         f"<td class='num'>{p['score']:.2f}</td><td class='num'>{p['outline_coverage']*100:.0f}%</td><td class='num'>{p['edge_z']:.1f}</td>"
                         f"<td class='num'>{'-' if p['texture_ratio'] is None else p['texture_ratio']}</td><td class='num'>{tuple(p['residual_offset_px'])}</td><td>{html.escape(p['reason'])}</td></tr>")
        h.append("</table></div></details></div>")
    h.append("<h2>How it decides</h2><div class='card'><ol>"
             "<li><b>Clean the mask.</b> The BMP stencil has stray anti-aliasing pixels along label borders; only solid connected blobs count as parts.</li>"
             "<li><b>Align.</b> A robust global translation is estimated from the large outlines, then each part may move a few pixels.</li>"
             "<li><b>Structure test.</b> Does the photo contain edges running along the part's CAD outline? Scored as a z-value against the same outline slid over bare paint, plus the share of the outline that is edge-backed, overall and per sector.</li>"
             "<li><b>Texture test.</b> Interior texture compared with the box paint around the same part in the same photo (no CAD-vs-photo colour comparison).</li>"
             "<li><b>Fuse.</b> All channels must agree (minimum rule), so one fooled cue, such as scribble edges, cannot make a missing part look present.</li></ol>"
             "<p class='pill'>Limits: a single view cannot see hidden parts; the coverage thresholds is calibrated on only these photos; offsets of up to about 20 px are normal CAD-to-photo mismatch, not evidence of displacement.</p></div>")
    h.append("</main></body></html>")
    open(out_path, "w").write("".join(h))
