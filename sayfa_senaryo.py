import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fizik import *
from metinler import TXT

try:
    st.set_page_config(page_title="MERAL Senaryo Laboratuvarı", layout="wide")
except Exception:
    pass
st.title("MERAL Senaryo Laboratuvarı")
st.caption("Beklenen ve beklenmeyen senaryolar • anti-kT jetler • pile-up • tetik • Bethe–Bloch • Pb–Pb • makine öğrenmesi • Higgs • açık veri • operasyon")


def info(key):
    with st.popover("Açıklama (ayrıntılı)"):
        st.markdown(TXT[key])


def add_anim(fig, names, dur=60, labels=None):
    labels = labels or [str(n) for n in names]
    fig.update_layout(
        updatemenus=[dict(type="buttons", showactive=False, x=0.0, y=-0.12, xanchor="left", buttons=[
            dict(label="Oynat", method="animate", args=[None, dict(frame=dict(duration=dur, redraw=True), fromcurrent=True, transition=dict(duration=0))]),
            dict(label="Durdur", method="animate", args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(x=0.2, len=0.8, y=-0.05, currentvalue=dict(visible=True, prefix="", font=dict(size=12)), steps=[
            dict(method="animate", label=lb, args=[[n], dict(mode="immediate", frame=dict(duration=0, redraw=True))]) for n, lb in zip(names, labels)])])


def circle(r, n=200):
    t = np.linspace(0, 2 * np.pi, n)
    return r * np.cos(t), r * np.sin(t)


def anim_labels(NF):
    return [f"{k * 3.6 / (NF - 1) / 0.2998:.1f} ns" for k in range(NF)]


def wire_traces():
    out = []
    t = np.linspace(0, 2 * np.pi, 48)
    for rr, zz, col, nm in ((1.1, 2.7, "#8a8a8a", "iz dedektörü"), (1.8, 3.7, "#c98a8a", "EM kalorimetre"), (2.9, 5.4, "#8a8ac9", "hadron kalorimetre")):
        xs, ys, zs = [], [], []
        for z0 in np.linspace(-zz, zz, 5):
            xs += list(rr * np.cos(t)) + [None]
            ys += list(rr * np.sin(t)) + [None]
            zs += [z0] * len(t) + [None]
        for a in np.linspace(0, 2 * np.pi, 13)[:-1]:
            xs += [rr * np.cos(a), rr * np.cos(a), None]
            ys += [rr * np.sin(a), rr * np.sin(a), None]
            zs += [-zz, zz, None]
        out.append(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=col, width=1.5), name=nm, hoverinfo="skip", opacity=0.5))
    return out


def tower_traces(dfr, topn=150, visible=True):
    ec, pc, Hem, Hhad = calo_towers(dfr)
    out = []
    for H, r0, zz, col, nm in ((Hem, 1.8, 3.7, "#e8413c", "EM çubukları (ET)"), (Hhad, 2.9, 5.4, "#2b7de9", "HCAL çubukları (ET)")):
        thr = max(1.0, 0.04 * float(H.max())) if H.size else 1.0
        idx = [tuple(v) for v in np.argwhere(H > thr)]
        idx = sorted(idx, key=lambda ij: -H[ij[0], ij[1]])[:topn]
        xs, ys, zs = [], [], []
        for i, j in idx:
            L = min(1.4, 0.015 * H[i, j] + 0.08)
            sh = math.sinh(ec[i])
            rb = min(r0, zz / max(abs(sh), 1e-6))
            for rho in (rb, rb + L):
                xs.append(rho * math.cos(pc[j]))
                ys.append(rho * math.sin(pc[j]))
                zs.append(rho * sh)
            xs.append(None)
            ys.append(None)
            zs.append(None)
        out.append(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=col, width=7), name=nm, visible=visible))
    return out


def cone_trace(eta, phi, R, L=3.0, visible=True):
    d = np.array([math.cos(phi), math.sin(phi), math.sinh(eta)])
    d = d / np.linalg.norm(d)
    a = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
    e1 = np.cross(d, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    rad = L * math.tan(min(R / math.cosh(eta), 1.2))
    t = np.linspace(0, 2 * np.pi, 25)
    ring = L * d[None, :] + rad * (np.cos(t)[:, None] * e1[None, :] + np.sin(t)[:, None] * e2[None, :])
    pts = np.vstack([[0, 0, 0], ring])
    n = len(t)
    return go.Mesh3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], i=[0] * (n - 1), j=list(range(1, n)), k=list(range(2, n + 1)),
                     color="orange", opacity=0.18, name="jet (anti-kT)", showlegend=False, hoverinfo="skip", visible=visible)


def tracks_by_kind(recs):
    by = {}
    for r in recs:
        d = by.setdefault(r["kind"], ([], [], []))
        d[0].extend(list(r["x"]) + [None])
        d[1].extend(list(r["y"]) + [None])
        d[2].extend(list(r["z"]) + [None])
    return by


def fig_xy(recs, X, Y, res, R_jet, dfr):
    fig = go.Figure()
    for nm, rr in (("İz dedektörü", 1.1), ("EM kalorimetre", 1.8), ("Hadron kalorimetre", 2.9)):
        cx, cy = circle(rr)
        fig.add_scatter(x=cx, y=cy, mode="lines", line=dict(color="gray", dash="dot"), name=nm, hoverinfo="skip")
    for k, jt in enumerate(res["jets"].head(8).itertuples()):
        xs = [0, 2.9 * np.cos(jt.phi - R_jet), 2.9 * np.cos(jt.phi + R_jet), 0]
        ys = [0, 2.9 * np.sin(jt.phi - R_jet), 2.9 * np.sin(jt.phi + R_jet), 0]
        fig.add_scatter(x=xs, y=ys, mode="lines", fill="toself", fillcolor="rgba(245,166,35,0.18)", line=dict(color="rgba(245,166,35,0.6)", width=1),
                        name="jet (anti-kT)", legendgroup="jet", showlegend=(k == 0), hovertext=f"jet pT = {jt.pt:.0f} GeV", hoverinfo="text")
    by = {}
    for r in recs:
        d = by.setdefault(r["kind"], ([], []))
        d[0].extend(list(r["x"]) + [None])
        d[1].extend(list(r["y"]) + [None])
    for kd, (xs, ys) in by.items():
        fig.add_scatter(x=xs, y=ys, mode="lines", opacity=0.55, name=KIND_NAME[kd],
                        line=dict(color=KIND_COL[kd], width=2.5 if kd in ("mu", "e", "mono") else 1.2, dash="dash" if kd in ("gam", "llp") else "solid"))
    if res["MET"] > 20:
        L = min(3.2, 0.8 + res["MET"] / 150)
        fig.add_scatter(x=[0, L * np.cos(res["MET_phi"])], y=[0, L * np.sin(res["MET_phi"])], mode="lines+markers+text", text=["", f"MET {res['MET']:.0f} GeV"],
                        textposition="top center", line=dict(color="#c0392b", width=3, dash="dash"), marker=dict(size=[1, 12], symbol="arrow", color="#c0392b"), name="MET (görünmeyen)")
    disp = dfr[(dfr.x0 != 0) | (dfr.y0 != 0)]
    if len(disp):
        fig.add_scatter(x=[disp.x0.iloc[0]], y=[disp.y0.iloc[0]], mode="markers+text", text=["yer değiştirmiş vertex"], textposition="bottom center",
                        marker=dict(size=13, symbol="x", color="black"), name="ikincil vertex")
    fig.add_scatter(x=[0], y=[0], mode="markers", marker=dict(size=10, color="yellow", line=dict(color="black", width=1)), name="çarpışma noktası")
    hi = len(fig.data)
    kinds = [r["kind"] for r in recs]
    fig.add_scatter(x=X[:, -1], y=Y[:, -1], mode="markers", name="parçacıklar (baş)",
                    marker=dict(size=[9 if k in ("mu", "e", "mono") else 5 for k in kinds], color=[KIND_COL[k] for k in kinds], line=dict(width=0.5, color="black")))
    NF = X.shape[1]
    fig.frames = [go.Frame(data=[go.Scatter(x=X[:, k], y=Y[:, k])], traces=[hi], name=str(k)) for k in range(NF)]
    fig.update_layout(height=640, xaxis=dict(range=[-3.4, 3.4], title="x (m)"), yaxis=dict(range=[-3.4, 3.4], scaleanchor="x", title="y (m)"), margin=dict(b=70))
    add_anim(fig, [str(k) for k in range(NF)], 70, anim_labels(NF))
    return fig


def fig_rz(recs, X, Y, Z, res, R_jet):
    fig = go.Figure()
    for nm, rr, zz in (("İz dedektörü", 1.1, 2.7), ("EM kalorimetre", 1.8, 3.7), ("Hadron kalorimetre", 2.9, 5.4)):
        fig.add_scatter(x=[-zz, zz, zz, -zz, -zz], y=[-rr, -rr, rr, rr, -rr], mode="lines", line=dict(color="gray", dash="dot"), name=nm, hoverinfo="skip")
    for k, jt in enumerate(res["jets"].head(8).itertuples()):
        dy, dz = math.sin(jt.phi) / math.cosh(jt.eta), math.tanh(jt.eta)
        t = min(2.9 / max(abs(dy), 1e-6), 5.4 / max(abs(dz), 1e-6))
        fig.add_scatter(x=[0, t * dz], y=[0, t * dy], mode="lines", line=dict(color="rgba(245,166,35,0.8)", width=6), name="jet ekseni",
                        legendgroup="jet", showlegend=(k == 0), hovertext=f"jet pT = {jt.pt:.0f} GeV, η = {jt.eta:.2f}", hoverinfo="text")
    by = {}
    for r in recs:
        d = by.setdefault(r["kind"], ([], []))
        d[0].extend(list(r["z"]) + [None])
        d[1].extend(list(r["y"]) + [None])
    for kd, (zs, ys) in by.items():
        fig.add_scatter(x=zs, y=ys, mode="lines", opacity=0.55, name=KIND_NAME[kd],
                        line=dict(color=KIND_COL[kd], width=2.5 if kd in ("mu", "e", "mono") else 1.2, dash="dash" if kd in ("gam", "llp") else "solid"))
    fig.add_scatter(x=[0], y=[0], mode="markers", marker=dict(size=10, color="yellow", line=dict(color="black", width=1)), name="çarpışma noktası")
    hi = len(fig.data)
    kinds = [r["kind"] for r in recs]
    fig.add_scatter(x=Z[:, -1], y=Y[:, -1], mode="markers", name="parçacıklar (baş)",
                    marker=dict(size=[9 if k in ("mu", "e", "mono") else 5 for k in kinds], color=[KIND_COL[k] for k in kinds], line=dict(width=0.5, color="black")))
    NF = X.shape[1]
    fig.frames = [go.Frame(data=[go.Scatter(x=Z[:, k], y=Y[:, k])], traces=[hi], name=str(k)) for k in range(NF)]
    fig.update_layout(height=520, xaxis=dict(range=[-6.4, 6.4], title="z (m) — ışın ekseni"), yaxis=dict(range=[-3.4, 3.4], scaleanchor="x", title="y (m)"), margin=dict(b=70))
    add_anim(fig, [str(k) for k in range(NF)], 70, anim_labels(NF))
    return fig


def fig_3d(recs, X, Y, Z, res, R_jet, dfr):
    fig = go.Figure()
    for tr in wire_traces():
        fig.add_trace(tr)
    for tr in tower_traces(dfr):
        fig.add_trace(tr)
    for jt in res["jets"].head(6).itertuples():
        fig.add_trace(cone_trace(jt.eta, jt.phi, R_jet))
    for kd, (xs, ys, zs) in tracks_by_kind(recs).items():
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", name=KIND_NAME[kd], opacity=0.7,
                                   line=dict(color=KIND_COL[kd], width=6 if kd in ("mu", "e", "mono") else 2, dash="dash" if kd in ("gam", "llp") else "solid")))
    if res["MET"] > 20:
        L = min(3.2, 0.8 + res["MET"] / 150)
        fig.add_trace(go.Scatter3d(x=[0, L * math.cos(res["MET_phi"])], y=[0, L * math.sin(res["MET_phi"])], z=[0, 0], mode="lines+text",
                                   text=["", f"MET {res['MET']:.0f} GeV"], line=dict(color="#c0392b", width=7, dash="dash"), name="MET (görünmeyen)"))
    hi = len(fig.data)
    kinds = [r["kind"] for r in recs]
    fig.add_trace(go.Scatter3d(x=X[:, -1], y=Y[:, -1], z=Z[:, -1], mode="markers", name="parçacıklar (baş)",
                               marker=dict(size=[5 if k in ("mu", "e", "mono") else 3 for k in kinds], color=[KIND_COL[k] for k in kinds])))
    NF = X.shape[1]
    fig.frames = [go.Frame(data=[go.Scatter3d(x=X[:, k], y=Y[:, k], z=Z[:, k])], traces=[hi], name=str(k)) for k in range(NF)]
    fig.update_layout(height=680, scene=dict(aspectmode="data", xaxis_title="x (m)", yaxis_title="y (m)", zaxis_title="z (m)"), margin=dict(b=70, l=0, r=0, t=10))
    add_anim(fig, [str(k) for k in range(NF)], 90, anim_labels(NF))
    return fig


def fig_genesis(df, dfr, recs, story, chain, res, R_jet):
    rng = np.random.default_rng(5)
    fig = go.Figure()
    for tr in wire_traces():
        fig.add_trace(tr)
    order, vis_at, kinds_t = [], {}, {}

    def reg(name, stages, trace, kind="s3d"):
        order.append(name)
        vis_at[name] = set(stages)
        kinds_t[name] = kind
        trace.visible = 5 in stages
        fig.add_trace(trace)

    ZB, nb = 4.8, 36
    bx, by_, bz = rng.normal(0, 0.05, nb), rng.normal(0, 0.05, nb), rng.normal(0, 0.3, nb)
    reg("bL", {0}, go.Scatter3d(x=bx, y=by_, z=-ZB + bz, mode="markers", marker=dict(size=4, color="#2b7de9"), name="proton demeti 1"))
    reg("bR", {0}, go.Scatter3d(x=bx, y=by_, z=ZB + bz, mode="markers", marker=dict(size=4, color="#2ca02c"), name="proton demeti 2"))
    reg("star", {1, 2, 3, 4, 5}, go.Scatter3d(x=[0], y=[0], z=[0], mode="markers", name="sert saçılma",
                                              marker=dict(size=9, color="gold", symbol="diamond", line=dict(color="black", width=1))))

    def arrow_trace(items, color, name, width=6, dash="solid"):
        xs, ys, zs, tx = [], [], [], []
        for p, lab in items:
            v = np.array(p[1:4], float)
            P = float(np.linalg.norm(v))
            if P < 1e-6:
                continue
            d = v / P
            L = min(2.6, 0.5 + 0.55 * math.log10(1 + P))
            xs += [0, L * d[0], None]
            ys += [0, L * d[1], None]
            zs += [0, L * d[2], None]
            tx += ["", lab, ""]
        return go.Scatter3d(x=xs, y=ys, z=zs, mode="lines+text", text=tx, textposition="top center", line=dict(color=color, width=width, dash=dash), name=name)

    res_items = [(p, lab) for p, lab in story.get("res", [])]
    if not res_items:
        res_items = [(p, "parton") for p, src in story.get("par", []) if src != "ISR"][:6]
    reg("res", {1, 2}, arrow_trace(res_items, "#8e44ad", "sert saçılma ürünleri / ana parçacık", 8))
    reg("dec", {2, 3}, arrow_trace(story.get("dec", []), "#16a085", "ara bozunum ürünleri", 6))
    fin = {}
    for r in df[df.kind.isin(["e", "mu", "gam", "nu", "mono"])].itertuples():
        fin.setdefault(r.kind, []).append(([r.E, r.px, r.py, r.pz], {"nu": "ν", "mu": "μ", "e": "e", "gam": "γ", "mono": "monopol"}[r.kind]))
    for kd, items in fin.items():
        reg(f"fin_{kd}", {2, 3, 4, 5}, arrow_trace(items, "#888888" if kd == "nu" else KIND_COL[kd], {"nu": "görünmeyen (ν / LSP)"}.get(kd, KIND_NAME.get(kd, kd)), 5, "dot" if kd == "nu" else "solid"))
    xs, ys, zs = [], [], []
    for p, src in story.get("par", [])[:30]:
        v = np.array(p[1:4], float)
        P = float(np.linalg.norm(v))
        if P < 1e-6:
            continue
        d = v / P
        a = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
        e1 = np.cross(d, a)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(d, e1)
        for _ in range(8):
            d2 = d + 0.10 * (rng.normal() * e1 + rng.normal() * e2)
            d2 /= np.linalg.norm(d2)
            xs += [0, 1.2 * d2[0], None]
            ys += [0, 1.2 * d2[1], None]
            zs += [0, 1.2 * d2[2], None]
    reg("par", {3}, go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color="#e67e22", width=2), name="parton duşu (QCD ışıması)"))
    hd = df[df.kind.isin(["had", "had0"])].copy()
    hd["pt"] = np.hypot(hd.px, hd.py)
    hd = hd.nlargest(220, "pt")
    for charged, col, nm in ((True, "#4c9be8", "yüklü hadronlar"), (False, "#9a9a9a", "nötr hadronlar")):
        xs, ys, zs = [], [], []
        for r in hd[(hd.q != 0) == charged].itertuples():
            v = np.array([r.px, r.py, r.pz])
            d = v / max(float(np.linalg.norm(v)), 1e-9)
            xs += [r.x0, r.x0 + 1.4 * d[0], None]
            ys += [r.y0, r.y0 + 1.4 * d[1], None]
            zs += [0, 1.4 * d[2], None]
        reg("had_c" if charged else "had_n", {4}, go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=col, width=2), name=nm))
    for kd, (xs, ys, zs) in tracks_by_kind(recs).items():
        reg(f"trk_{kd}", {5}, go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", opacity=0.8, name="iz: " + KIND_NAME[kd],
                                            line=dict(color=KIND_COL[kd], width=5 if kd in ("mu", "e", "mono") else 2)))
    for i, tr in enumerate(tower_traces(dfr, visible=True)):
        reg(f"tow_{i}", {5}, tr)
    for i, jt in enumerate(res["jets"].head(6).itertuples()):
        reg(f"cone_{i}", {5}, cone_trace(jt.eta, jt.phi, R_jet), "mesh")

    base = len(wire_traces())
    pos = {nm: base + i for i, nm in enumerate(order)}
    titles = ["1. İki proton demeti yaklaşır — partonlar x₁, x₂ momentum kesri taşır",
              "2. Sert saçılma: " + (chain[0] if chain else "yumuşak çarpışma"),
              "3. Bozunumlar: " + (chain[1] if len(chain) > 1 else "ağır parçacıklar bozunur; lepton, foton ve ν doğrudan dedektöre gider"),
              "4. Parton duşu: kuark ve gluonlar QCD ışıması yapar",
              "5. Hadronlaşma: renk hapsi → renksiz hadronlar (jetler)",
              "6. Dedektör: izler, kalorimetre çubukları ve jet konileri"]
    frames, names, labels = [], [], []

    def frame(stage, zc=None, nm=""):
        data, idx = [], []
        for name in order:
            v = stage in vis_at[name]
            if name in ("bL", "bR") and zc is not None:
                sgn = -1 if name == "bL" else 1
                data.append(go.Scatter3d(x=bx, y=by_, z=sgn * zc + bz, visible=v))
            elif kinds_t[name] == "mesh":
                data.append(go.Mesh3d(visible=v))
            else:
                data.append(go.Scatter3d(visible=v))
            idx.append(pos[name])
        frames.append(go.Frame(data=data, traces=idx, layout=go.Layout(title_text=titles[stage]), name=nm))
        names.append(nm)

    for a in range(5):
        frame(0, ZB * (1 - a / 4) + 0.12, f"a{a}")
        labels.append(f"1. t−{4 - a}")
    for s in range(1, 6):
        frame(s, None, f"s{s}")
        labels.append(titles[s].split(":")[0].split("—")[0].strip())
    fig.frames = frames
    fig.update_layout(height=700, title=dict(text=titles[5], font=dict(size=14)), scene=dict(aspectmode="data", xaxis_title="x (m)", yaxis_title="y (m)", zaxis_title="z (m)"),
                      margin=dict(b=70, l=0, r=0, t=40))
    add_anim(fig, names, 900, labels)
    return fig


for _k, _v in (("lab_seed", 7), ("pu_seed", 1), ("mu_seed", 1), ("od_seed", 1), ("st_seed", 11)):
    if _k not in st.session_state:
        st.session_state[_k] = _v

KIND_COL = {"had": "#4c9be8", "e": "#2ca02c", "mu": "#e8413c", "gam": "#d4a017", "mono": "#d62ce8", "llp": "#888888"}
KIND_NAME = {"had": "yüklü hadron", "e": "elektron", "mu": "müon", "gam": "foton", "mono": "monopol", "llp": "uzun ömürlü parçacık"}
CAT_COL = {"Beklenen": "#2b7de9", "Nadir": "#f5a623", "Varsayımsal": "#e8413c", "Ağır iyon": "#9467bd"}

tabs = st.tabs(["Senaryolar", "Olay Oluşumu (3B)", "Detektör", "Pile-up", "Tetikleme", "Bethe–Bloch & Duş", "Pb–Pb", "Makine Öğrenmesi", "Higgs", "İstatistik", "Açık Veri Hattı", "Operasyon"])


@st.cache_data(show_spinner=False)
def get_event(name, seed, params, use_py):
    e = pythia_event(name, seed) if use_py else None
    used = "Pythia8"
    if e is None:
        e = generate(name, seed, dict(params))
        used = "oyuncak üreteç (RAMBO + iki cisim bozunumu + fragmentasyon)"
    return e.df(), list(e.chain), e.M_true, dict(e.meta), used, {k: list(v) for k, v in e.story.items()}


@st.cache_data(show_spinner=False)
def get_analysis(df, R, ptmin, met_extra=(0.0, 0.0)):
    return analyse(df, R, ptmin, True, tuple(met_extra))


@st.cache_data(show_spinner=True)
def compare_all(R, ptmin, n_ev=6):
    rows = []
    for name in SC:
        acc = []
        for k in range(n_ev):
            r = analyse(generate(name, 500 + k).df(), R, ptmin)
            acc.append([r["n_tracks"], len(r["jets"]), len(r["leptons"]), r["HT"], r["MET"], r["meff"]])
        rows.append([name, *np.mean(acc, axis=0)])
    return pd.DataFrame(rows, columns=["Senaryo", "İz", "Jet", "Lepton", "HT", "MET", "m_eff"])


def fmt(x):
    return "—" if x is None else f"{x:.3g}"


with tabs[0]:
    cl, cr = st.columns([1, 3])
    with cl:
        name = st.selectbox("Senaryo", list(SC), index=5, format_func=lambda n: f"{n}  [{SC[n]['cat']}]")
        st.caption(f"{SC[name]['cat']} • {SC[name]['obs']}")
        P = {}
        if name == "Z′ → μμ":
            P["mzp"] = st.slider("Z′ kütlesi (GeV)", 1000, 6000, 3000, 100)
        if name == "Mikro kara delik":
            P["mbh"] = st.slider("Kara delik kütlesi (GeV)", 3000, 9000, 6000, 250)
        if name == "Uzun ömürlü parçacık":
            P["ctau"] = st.slider("cτ (m)", 0.05, 5.0, 0.6, 0.05)
            P["mllp"] = st.slider("X kütlesi (GeV)", 200, 1500, 500, 50)
        if name == "SUSY gluino çifti":
            P["mgl"] = st.slider("Gluino kütlesi (GeV)", 1200, 2500, 1800, 50)
            P["mchi"] = st.slider("LSP kütlesi (GeV)", 100, 900, 700, 50)
        B_det = st.slider("Dedektör alanı B (T)", 0.5, 4.0, 3.8, 0.1)
        R_jet = st.slider("Jet R (anti-kT)", 0.2, 1.0, 0.4, 0.1)
        pt_jet = st.slider("Jet pT eşiği (GeV)", 10, 100, 20, 5)
        use_py = st.checkbox("Pythia8 kullan (kuruluysa)", False) if name in PY_SET else False
        det_name = st.selectbox("Detektör modeli", list(DET), index=1)
        view = st.radio("Görünüm", ["x–y (enine)", "r–z (yan)", "3B"], horizontal=True)
        if st.button("Yeni olay"):
            st.session_state.lab_seed += 1

    df, chain, M_true, meta, used, story = get_event(name, st.session_state.lab_seed, tuple(sorted(P.items())), use_py)
    det_cfg = DET[det_name]
    dfr, met_x = detector_sim(df, det_cfg, st.session_state.lab_seed)
    res = get_analysis(dfr, R_jet, pt_jet, tuple(met_x))
    res_t = get_analysis(df, R_jet, pt_jet, (0.0, 0.0))
    recs, X, Y, Z = build_paths(dfr, B_det)

    with cr:
        st.subheader(f"{name} — parçacık yolculuğu ({view})")
        if view.startswith("x–y"):
            fig = fig_xy(recs, X, Y, res, R_jet, dfr)
        elif view.startswith("r–z"):
            fig = fig_rz(recs, X, Y, Z, res, R_jet)
        else:
            fig = fig_3d(recs, X, Y, Z, res, R_jet, dfr)
        st.plotly_chart(fig, use_container_width=True)
        info("gorunum3d" if not view.startswith("x–y") else "senaryo")

    st.caption(f"Üreteç: {used}")
    for c_ in chain:
        st.markdown(f"- {c_}")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Yüklü iz", res["n_tracks"])
    m2.metric("Jet", len(res["jets"]))
    m3.metric("Lepton", len(res["leptons"]))
    m4.metric("MET", f"{res['MET']:.0f} GeV")
    m5.metric("HT", f"{res['HT']:.0f} GeV")
    n1, n2, n3 = st.columns(3)
    n1.metric("m_eff = HT + MET", f"{res['meff']:.0f} GeV")
    if res["M_rec"] is not None:
        n2.metric("Yeniden oluşturulan kütle", f"{res['M_rec']:.1f} GeV")
    if M_true is not None:
        n3.metric("Gerçek (üretilen) kütle", f"{M_true:.1f} GeV")
    if res["mT"] is not None:
        st.info(f"Enine kütle mT(ℓ, MET) = {res['mT']:.1f} GeV  (W bozunumu için Jacobi tepesi ≈ 80 GeV)")
    t1, t2, t3 = st.columns(3)
    if len(res["jets"]):
        t1.markdown("**Jetler**")
        t1.dataframe(res["jets"].round(2), hide_index=True, use_container_width=True)
    if len(res["leptons"]):
        t2.markdown("**Leptonlar**")
        t2.dataframe(res["leptons"].round(2), hide_index=True, use_container_width=True)
    if len(res["photons"]):
        t3.markdown("**Fotonlar**")
        t3.dataframe(res["photons"].round(2), hide_index=True, use_container_width=True)

    vis = dfr[dfr.kind.isin(VIS)].copy()
    vis["pt"] = np.hypot(vis.px, vis.py)
    vis["eta"] = eta_of(vis.px, vis.py, vis.pz)
    vis["phi"] = np.arctan2(vis.py, vis.px)
    H, ex, ey = np.histogram2d(vis.eta, vis.phi, bins=[30, 24], range=[[-4.5, 4.5], [-np.pi, np.pi]], weights=vis.pt)
    figl = go.Figure(go.Heatmap(z=H.T, x=(ex[:-1] + ex[1:]) / 2, y=(ey[:-1] + ey[1:]) / 2, colorscale="Inferno", colorbar=dict(title="ET (GeV)")))
    for jt in res["jets"].head(8).itertuples():
        t_ = np.linspace(0, 2 * np.pi, 60)
        figl.add_scatter(x=jt.eta + R_jet * np.cos(t_), y=jt.phi + R_jet * np.sin(t_), mode="lines", line=dict(color="cyan", width=2), showlegend=False)
    figl.update_layout(title="Kalorimetre ET haritası (η–φ) ve anti-kT jet daireleri", xaxis_title="η", yaxis_title="φ (rad)", height=420,
                       xaxis_range=[-4.5, 4.5], yaxis_range=[-np.pi, np.pi])
    st.plotly_chart(figl, use_container_width=True)

    st.subheader("Hangi senaryo ne kadar sık?")
    e1, e2 = st.columns(2)
    Lint = e1.select_slider("Bütünleşik ışıklılık (fb⁻¹)", [1, 10, 100, 300, 1000, 3000], value=300)
    Linst = e2.select_slider("Ani ışıklılık (cm⁻² s⁻¹)", [1e33, 5e33, 1e34, 2e34], value=2e34, format_func=lambda v: f"{v:.0e}")
    rows = [{"Senaryo": n, "Kategori": s["cat"], "Durum": s["obs"], "σ×BR (fb)": fmt(s["sig"]),
             "Olay / saniye": fmt(s["sig"] * 1e-39 * Linst if s["sig"] else None),
             f"Beklenen olay ({Lint} fb⁻¹)": fmt(s["sig"] * Lint if s["sig"] else None)} for n, s in SC.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    sub = [(n, s["sig"] * Lint, s["cat"]) for n, s in SC.items() if s["sig"]]
    figs = go.Figure(go.Bar(y=[a for a, _, _ in sub], x=[b for _, b, _ in sub], orientation="h", marker_color=[CAT_COL[c] for _, _, c in sub]))
    figs.add_vline(x=1, line_dash="dash", line_color="black", annotation_text="1 olay")
    figs.update_layout(xaxis_type="log", xaxis_title=f"Beklenen olay sayısı ({Lint} fb⁻¹)", height=420, margin=dict(l=10))
    st.plotly_chart(figs, use_container_width=True)
    st.caption("Mikro kara delik, monopol ve uzun ömürlü parçacık için tesir kesiti bilinmediğinden gösterilmez; deneyler bunlar için yalnızca üst sınır koyar.")
    info("beklenti")

    st.subheader("Tüm senaryoların karşılaştırması")
    if st.button("Karşılaştırmayı hesapla (≈ 1–2 sn)"):
        cmp_ = compare_all(R_jet, pt_jet)
        num = cmp_.drop(columns="Senaryo")
        z = (num / num.max().replace(0, 1)).values
        figc = go.Figure(go.Heatmap(z=z, x=list(num.columns), y=list(cmp_.Senaryo), text=num.round(1).values, texttemplate="%{text}", colorscale="Viridis", showscale=False))
        figc.update_layout(height=520, yaxis_autorange="reversed")
        st.plotly_chart(figc, use_container_width=True)
        st.dataframe(cmp_.round(1), hide_index=True, use_container_width=True)
        info("karsilastirma")

with tabs[3]:
    c1, c2 = st.columns(2)
    mu = c1.slider("Ortalama pile-up μ", 1, 140, 60)
    delta = c2.slider("Vertex birleştirme mesafesi δ (mm)", 0.1, 3.0, 1.0, 0.1)
    if st.button("Yeni demet geçişi"):
        st.session_state.pu_seed += 1
    rng = np.random.default_rng(st.session_state.pu_seed)
    z, sp, ntr = pileup_crossing(mu, rng)
    npu = len(z) - 1
    y_pu = rng.uniform(-10, 10, npu)
    sz = 5 + 2.2 * np.log10(sp[1:] + 1)
    fig = go.Figure()
    fig.add_scatter(x=z[1:], y=y_pu, mode="markers", name="pile-up vertexleri", marker=dict(size=sz, color="#2b7de9", opacity=0.7))
    th_ = 2 * np.arctan(np.exp(-rng.uniform(-2.4, 2.4, 14)))
    xs, ys = [], []
    for t_ in th_:
        xs += [z[0], z[0] + 70 * np.cos(t_), None]
        ys += [0, 70 * np.sin(t_), None]
    fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color="#e8413c", width=1.5), name="sert vertex izleri")
    fig.add_scatter(x=[z[0]], y=[0], mode="markers", marker=dict(size=18, symbol="star", color="#e8413c", line=dict(color="black", width=1)), name="sert çarpışma")
    steps = np.unique(np.linspace(0, npu, min(npu, 40) + 1).astype(int)) if npu else np.array([0])
    fig.frames = [go.Frame(data=[go.Scatter(x=z[1:][:k], y=y_pu[:k], marker=dict(size=sz[:k], color="#2b7de9", opacity=0.7))], traces=[0], name=str(i)) for i, k in enumerate(steps)]
    fig.update_layout(height=430, xaxis=dict(title="z (mm) — ışın ekseni", range=[-170, 170]), yaxis=dict(title="(gösterim için rastgele)", range=[-80, 80]), margin=dict(b=70))
    add_anim(fig, [str(i) for i in range(len(steps))], 120, [f"{k} / {npu} vertex" for k in steps])
    st.plotly_chart(fig, use_container_width=True)
    order = np.argsort(-sp)
    pick = pick_hard_vertex(z, sp, delta)
    near = np.min(np.abs(z[1:] - z[0])) if npu else np.nan
    mm1, mm2, mm3 = st.columns(3)
    mm1.metric("Vertex sayısı", len(z))
    mm2.metric("Sert vertexe en yakın pile-up", "—" if npu == 0 else f"{near:.2f} mm")
    mm3.metric("Σ pT² algoritması", "doğru vertexi seçti" if pick else "yanlış vertex")
    tab = pd.DataFrame({"z (mm)": z[order[:8]].round(2), "Σ pT² (GeV²)": sp[order[:8]].round(0), "iz sayısı": ntr[order[:8]],
                        "tür": ["SERT" if i == 0 else "pile-up" for i in order[:8]]})
    st.dataframe(tab, hide_index=True, use_container_width=True)

    @st.cache_data(show_spinner=False)
    def eff_curve(d):
        mus = [5, 20, 40, 60, 80, 100, 120, 140]
        return mus, vertex_efficiency(mus, d, 70), vertex_efficiency(mus, d / 4, 70)

    mus, e_a, e_b = eff_curve(delta)
    fe = go.Figure()
    fe.add_scatter(x=mus, y=e_a, mode="lines+markers", name=f"δ = {delta} mm")
    fe.add_scatter(x=mus, y=e_b, mode="lines+markers", name=f"δ = {delta / 4:.2f} mm (daha iyi çözünürlük)")
    fe.update_layout(height=340, xaxis_title="ortalama pile-up μ", yaxis_title="doğru sert vertex seçim verimi", yaxis_range=[0, 1.05])
    st.plotly_chart(fe, use_container_width=True)
    info("pileup")

PROCS = ["Minimum bias", "QCD dijet (pT̂>50)", "W → ℓν", "Z → ℓℓ", "t t̄", "H → γγ"]


@st.cache_data(show_spinner=True)
def trig_features(n=120):
    rows = []
    for i, p in enumerate(PROCS):
        for k in range(n):
            f = quick_features(generate(p, 9000 + 97 * i + k).df())
            f["proc"] = p
            rows.append(f)
    return pd.DataFrame(rows)


with tabs[4]:
    F = trig_features()
    a1, a2, a3, a4 = st.columns(4)
    l1_lep = a1.slider("L1 lepton pT (GeV)", 5, 50, 20)
    l1_g = a2.slider("L1 foton pT (GeV)", 5, 50, 25)
    l1_ht = a3.slider("L1 HT (GeV)", 50, 400, 150, 10)
    l1_met = a4.slider("L1 MET (GeV)", 20, 200, 100, 5)
    b1, b2, b3, b4 = st.columns(4)
    h_lep = b1.slider("HLT izole lepton pT", 10, 60, 27)
    h_g = b2.slider("HLT γγ (lider pT)", 15, 60, 30)
    h_ht = b3.slider("HLT HT", 100, 800, 350, 10)
    h_met = b4.slider("HLT MET", 40, 300, 150, 5)
    Linst3 = st.select_slider("Ani ışıklılık", [1e33, 5e33, 1e34, 2e34], value=2e34, format_func=lambda v: f"{v:.0e}", key="li_trig")
    l1 = (F.lep >= l1_lep) | (F.g1 >= l1_g) | (F.HT >= l1_ht) | (F.MET >= l1_met)
    hl = l1 & ((F.lep_iso >= h_lep) | ((F.g1 >= h_g) & (F.g2 >= h_g - 10)) | (F.HT >= h_ht) | (F.MET >= h_met))
    rows = []
    for p in PROCS:
        m = F.proc == p
        rate = SC[p]["sig"] * 1e-39 * Linst3
        e1_, e2_ = l1[m].mean(), hl[m].mean()
        rows.append(dict(süreç=p, giriş_Hz=rate, L1_verim=e1_, L1_Hz=rate * e1_, HLT_verim=e2_, HLT_Hz=rate * e2_))
    T = pd.DataFrame(rows)
    tot1, tot2 = T.L1_Hz.sum(), T.HLT_Hz.sum()
    show = T.copy()
    for c_ in ("giriş_Hz", "L1_Hz", "HLT_Hz"):
        show[c_] = show[c_].map(lambda v: f"{v:.3g}")
    for c_ in ("L1_verim", "HLT_verim"):
        show[c_] = show[c_].map(lambda v: f"{100 * v:.1f} %")
    st.dataframe(show, hide_index=True, use_container_width=True)
    q1, q2, q3 = st.columns(3)
    q1.metric("L1 toplam hız", f"{tot1:.3g} Hz", f"hedef ≈ 1×10⁵ Hz")
    q2.metric("HLT toplam hız", f"{tot2:.3g} Hz", f"hedef ≈ 1×10³ Hz")
    q3.metric("Gerekli HLT prescale", f"{max(1.0, tot2 / 1000):.1f}×")
    ft = go.Figure(go.Bar(y=["Demet geçişi", "L1 çıkışı", "HLT çıkışı (diske)"], x=[4e7, max(tot1, 1e-3), max(tot2, 1e-3)], orientation="h", marker_color=["#888", "#f5a623", "#2ca02c"]))
    ft.update_layout(xaxis_type="log", xaxis_title="hız (Hz)", height=280)
    st.plotly_chart(ft, use_container_width=True)
    st.caption("Toy modelde minimum bias olayları sert kuyruk içermediği için eşikleri geçmez; gerçekte kuyruk büyük bir fon üretir. Hızlar büyüklük mertebesidir.")
    info("tetik")

with tabs[5]:
    c1, c2, c3 = st.columns(3)
    mname = c1.selectbox("Malzeme", list(MAT), key="bb_mat")
    pname = c2.selectbox("Parçacık", list(PART), index=0)
    lp = c3.slider("log₁₀ p (GeV/c)", -0.7, 3.0, 1.0, 0.05)
    mt, Mp, p0 = MAT[mname], PART[pname], 10**lp
    pg = np.logspace(-0.7, 3.2, 300)
    fb = go.Figure()
    for nm, mm_ in PART.items():
        fb.add_scatter(x=pg, y=bethe_bloch(pg, mm_, mt), mode="lines", name=nm, line=dict(width=4 if nm == pname else 2))
    fb.add_scatter(x=[p0], y=[float(bethe_bloch(p0, Mp, mt))], mode="markers", marker=dict(size=14, color="red"), name="seçili")
    fb.update_layout(xaxis_type="log", yaxis_type="log", xaxis_title="p (GeV/c)", yaxis_title="−dE/dx (MeV cm²/g)", height=380, xaxis_range=[-0.7, 3.2])
    st.plotly_chart(fb, use_container_width=True)
    mip = float(np.nanmin(bethe_bloch(np.logspace(-0.3, 3.2, 400) * Mp, Mp, mt)))
    plist = [0.2, 0.5, 1, 3, 10, 100]
    val = bethe_bloch(np.array(plist, float), Mp, mt)
    st.dataframe(pd.DataFrame({"p (GeV/c)": plist, "βγ": (np.array(plist) / Mp).round(2), "dE/dx (MeV cm²/g)": np.round(val, 3),
                               "dE/dx (MeV/cm)": np.round(val * mt["rho"], 3), "× MIP": np.round(val / mip, 2)}), hide_index=True, use_container_width=True)
    st.markdown("**Katmanlardan geçiş (Landau dalgalanması)**")
    d1, d2, d3 = st.columns(3)
    thick = d1.slider("Katman kalınlığı (µm)", 50, 1000, 300, 50) / 1e4
    nl = d2.slider("Katman sayısı", 3, 12, 8)
    if d3.button("Yeni geçiş", key="landau_new"):
        st.session_state.mu_seed += 1
    L = landau_layers(p0, Mp, mt, thick, nl, np.random.default_rng(st.session_state.mu_seed))
    fl = go.Figure()
    fl.add_bar(x=L.katman, y=L.dE_keV, name="biriken enerji (keV)", marker_color="#e8413c")
    fl.add_scatter(x=L.katman, y=L.p_GeV, name="kalan momentum (GeV/c)", yaxis="y2", mode="lines+markers", line=dict(color="#2b7de9"))
    fl.frames = [go.Frame(data=[go.Bar(x=L.katman[:k], y=L.dE_keV[:k]), go.Scatter(x=L.katman[:k], y=L.p_GeV[:k])], traces=[0, 1], name=str(k)) for k in range(1, nl + 1)]
    fl.update_layout(height=360, yaxis=dict(title="ΔE (keV)"), yaxis2=dict(title="p (GeV/c)", overlaying="y", side="right"), xaxis_title="katman", margin=dict(b=70))
    add_anim(fl, [str(k) for k in range(1, nl + 1)], 400, [f"{k} katman" for k in range(1, nl + 1)])
    st.plotly_chart(fl, use_container_width=True)
    ds_, mpv = landau_samples(p0, Mp, mt, thick, 4000, np.random.default_rng(5))
    fh = go.Figure(go.Histogram(x=np.clip(ds_, 0, mpv * 6), nbinsx=70, marker_color="#9467bd"))
    fh.add_vline(x=mpv, line_dash="dash", annotation_text="en olası değer")
    fh.add_vline(x=float(ds_.mean()), line_dash="dot", line_color="red", annotation_text="ortalama")
    fh.update_layout(height=300, xaxis_title="tek katmanda ΔE (keV)", yaxis_title="olay", title="Landau dağılımı (4000 geçiş)")
    st.plotly_chart(fh, use_container_width=True)
    info("bethe")

    st.markdown("---")
    st.markdown("**Kalorimetrede duş gelişimi**")
    s1, s2 = st.columns(2)
    E0 = s1.slider("Gelen enerji E₀ (GeV)", 1, 1000, 50, key="E0")
    kind = s2.radio("Duş türü", ["EM", "HAD"], format_func=lambda k: "Elektromanyetik (e, γ)" if k == "EM" else "Hadronik", horizontal=True)
    unit = mt["X0"] if kind == "EM" else mt["lam"]
    tmax_plot = 30 if kind == "EM" else 12
    tt = np.linspace(0, tmax_plot, 200)
    prof, tm = shower_profile(float(E0), mt, kind, tt)
    depth = tt * unit
    cum = np.cumsum(prof) / max(prof.sum(), 1e-12)
    d95 = float(depth[min(np.searchsorted(cum, 0.95), len(depth) - 1)])
    fs = go.Figure()
    fs.add_scatter(x=depth, y=prof, mode="lines", line=dict(color="#bbb", dash="dot"), name="tam profil")
    fs.add_scatter(x=depth, y=prof, mode="lines", fill="tozeroy", line=dict(color="#e8413c"), name="derinliğe kadar biriken")
    nf = 30
    ks = np.linspace(5, len(depth), nf).astype(int)
    fs.frames = [go.Frame(data=[go.Scatter(x=depth, y=prof), go.Scatter(x=depth[:k], y=prof[:k])], traces=[0, 1], name=str(i)) for i, k in enumerate(ks)]
    fs.add_vline(x=d95, line_dash="dash", annotation_text=f"%95 tutulum: {d95:.1f} cm")
    fs.update_layout(height=360, xaxis_title="derinlik (cm)", yaxis_title="dE/dt (GeV / birim)", margin=dict(b=70))
    add_anim(fs, [str(i) for i in range(nf)], 80, [f"{depth[k - 1]:.1f} cm" for k in ks])
    st.plotly_chart(fs, use_container_width=True)
    z1, z2, z3 = st.columns(3)
    z1.metric("Duş maksimumu", f"{tm * unit:.1f} cm")
    z2.metric("%95 tutulum derinliği", f"{d95:.1f} cm")
    z3.metric("Ölçek uzunluğu", f"{unit:.2f} cm ({'X₀' if kind == 'EM' else 'λ_I'})")
    info("dus")

@st.cache_data(show_spinner=True)
def glauber_cached(n=1200):
    g, (NA, NB) = glauber(n)
    return g, NA, NB


with tabs[6]:
    g, NA, NB = glauber_cached()
    ctab, gs = centrality_table(g)
    cls = st.select_slider("Merkezîlik sınıfı (0 % = en merkezî)", options=list(ctab["sınıf"]), value=ctab["sınıf"].iloc[0])
    lo, hi = [int(v) for v in cls.replace(" %", "").split("–")]
    sub = gs.iloc[int(len(gs) * lo / 100): int(len(gs) * hi / 100)]
    ev = sub.iloc[len(sub) // 2]
    a_, b_, pa, pb = glauber_detail(NA[int(ev.ev)], NB[int(ev.ev)], float(ev.b))
    cf = 0.12
    zA0, zB0 = a_[:, 2] * cf, b_[:, 2] * cf
    xA, xB = a_[:, 0], b_[:, 0]

    def snapshot(t):
        zA_, zB_ = zA0 + t, zB0 - t
        px_ = np.concatenate([xA[pa], xB[pb]])
        pz_ = np.concatenate([zA_[pa], zB_[pb]])
        if t > 0:
            zc = np.concatenate([zA0[pa], zB0[pb]])
            pz_ = zc * 0.2 + np.cos(np.arctan2(px_, zc + 1e-9)) * t * 0.35
            px_ = px_ * (1 + t * 0.06)
        return (zA_[~pa], xA[~pa]), (zB_[~pb], xB[~pb]), (pz_, px_)

    (sa0, sb0, pp0) = snapshot(-9)
    fg = go.Figure()
    fg.add_scatter(x=sa0[0], y=sa0[1], mode="markers", marker=dict(size=7, color="#7fb2e5"), name="seyirci (A)")
    fg.add_scatter(x=sb0[0], y=sb0[1], mode="markers", marker=dict(size=7, color="#8fd19e"), name="seyirci (B)")
    fg.add_scatter(x=pp0[0], y=pp0[1], mode="markers", marker=dict(size=8, color="#e8413c"), name="katılımcı")
    ts = list(np.linspace(-9, 9, 37))
    fr = []
    for i, t in enumerate(ts):
        sa_, sb_, pp_ = snapshot(t)
        fr.append(go.Frame(data=[go.Scatter(x=sa_[0], y=sa_[1]), go.Scatter(x=sb_[0], y=sb_[1]), go.Scatter(x=pp_[0], y=pp_[1])], traces=[0, 1, 2], name=str(i)))
    fg.frames = fr
    fg.update_layout(height=440, xaxis=dict(range=[-22, 22], title="z (ışın ekseni, ölçeksiz)"), yaxis=dict(range=[-14, 14], title="x (çarpışma parametresi yönü, fm)"), margin=dict(b=70))
    add_anim(fg, [str(i) for i in range(len(ts))], 110, [f"t = {t:.1f}" for t in ts])
    st.plotly_chart(fg, use_container_width=True)
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("b", f"{ev.b:.1f} fm")
    g2.metric("N_part", int(ev.Npart))
    g3.metric("N_coll", int(ev.Ncoll))
    g4.metric("ε₂", f"{ev.eps2:.2f}")
    kappa = st.slider("v₂ = κ·ε₂ ölçek katsayısı κ", 0.1, 0.4, 0.22, 0.01)
    v2 = kappa * float(ev.eps2)
    rng_ = np.random.default_rng(11)
    ph = rng_.uniform(-np.pi, np.pi, 40000)
    keep = rng_.uniform(0, 1 + 2 * v2, 40000) < 1 + 2 * v2 * np.cos(2 * ph)
    hh, ee = np.histogram(ph[keep], bins=36, range=(-np.pi, np.pi))
    fp = go.Figure(go.Barpolar(theta=np.degrees((ee[:-1] + ee[1:]) / 2), r=hh, marker_color="#e8413c"))
    fp.update_layout(height=360, title=f"Azimut dağılımı dN/dφ  (v₂ = {v2:.3f})", polar=dict(radialaxis=dict(visible=False)))
    st.plotly_chart(fp, use_container_width=True)
    show = ctab.copy()
    show["v₂ ≈ κ·ε₂"] = (kappa * show.eps2).round(3)
    st.dataframe(show.round(2), hide_index=True, use_container_width=True)
    fn_ = go.Figure(go.Histogram(x=g[g.Npart > 0].Npart, nbinsx=60, marker_color="#9467bd"))
    fn_.update_layout(height=300, xaxis_title="N_part", yaxis_title="olay", title="N_part dağılımı (1200 Glauber olayı)")
    st.plotly_chart(fn_, use_container_width=True)
    info("glauber")

with tabs[7]:
    try:
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.metrics import roc_curve, roc_auc_score
        HAVE_SK = True
    except Exception:
        HAVE_SK = False
        st.warning("scikit-learn kurulu değil:  pip install scikit-learn")
    if HAVE_SK:
        use_m = st.checkbox("m_γγ özelliğini dahil et (kütle doğrudan verilir)", False)
        feats = ["pT1", "pT2", "dEta", "dPhi", "iso1", "iso2"] + (["m"] if use_m else [])

        @st.cache_data(show_spinner=True)
        def train_bdt(feats_t):
            D = ml_dataset(6000, 4)
            idx = np.random.default_rng(1).permutation(len(D))
            ntr_ = int(0.7 * len(D))
            tr, te = D.iloc[idx[:ntr_]], D.iloc[idx[ntr_:]]
            clf = GradientBoostingClassifier(n_estimators=60, max_depth=3, learning_rate=0.15, subsample=0.8, random_state=0).fit(tr[list(feats_t)], tr.y)
            staged = [p[:, 1] for p in clf.staged_predict_proba(te[list(feats_t)])]
            return te.reset_index(drop=True), staged, clf.feature_importances_

        te, staged, imp = train_bdt(tuple(feats))
        stages = list(range(4, 60, 5)) + [59]
        bins = np.linspace(0, 1, 31)
        ctr_ = (bins[:-1] + bins[1:]) / 2
        yb = te.y.values

        def hists(s):
            return np.histogram(s[yb == 0], bins)[0], np.histogram(s[yb == 1], bins)[0]

        fm = go.Figure()
        hb, hs = hists(staged[-1])
        fm.add_bar(x=ctr_, y=hb, name="fon", marker_color="#4c9be8", opacity=0.65)
        fm.add_bar(x=ctr_, y=hs, name="sinyal (H→γγ)", marker_color="#e8413c", opacity=0.65)
        fm.frames = [go.Frame(data=[go.Bar(y=hists(staged[k])[0]), go.Bar(y=hists(staged[k])[1])], traces=[0, 1],
                              layout=go.Layout(title_text=f"{k + 1} ağaç — AUC = {roc_auc_score(yb, staged[k]):.3f}"), name=str(i)) for i, k in enumerate(stages)]
        fm.update_layout(barmode="overlay", height=400, xaxis_title="BDT skoru", yaxis_title="olay", title="Ağaç sayısı arttıkça skor dağılımı", margin=dict(b=70))
        add_anim(fm, [str(i) for i in range(len(stages))], 350, [f"{k + 1} ağaç" for k in stages])
        st.plotly_chart(fm, use_container_width=True)
        s_fin = staged[-1]
        fpr, tpr, thr = roc_curve(yb, s_fin)
        auc_ = roc_auc_score(yb, s_fin)
        cut = st.slider("Skor kesimi", 0.05, 0.99, 0.6, 0.01)
        es, eb = float((s_fin[yb == 1] > cut).mean()), float((s_fin[yb == 0] > cut).mean())
        fr_ = go.Figure()
        fr_.add_scatter(x=fpr, y=tpr, mode="lines", name=f"ROC (AUC = {auc_:.3f})", line=dict(width=3))
        fr_.add_scatter(x=[eb], y=[es], mode="markers", marker=dict(size=14, color="red"), name="seçili kesim")
        fr_.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color="gray"), name="rastgele")
        fr_.update_layout(height=340, xaxis_title="fon verimi (yanlış pozitif)", yaxis_title="sinyal verimi", margin=dict(b=40))
        k1, k2 = st.columns(2)
        k1.plotly_chart(fr_, use_container_width=True)
        fi = go.Figure(go.Bar(x=imp, y=feats, orientation="h", marker_color="#2ca02c"))
        fi.update_layout(height=340, title="özellik önemi", margin=dict(b=40))
        k2.plotly_chart(fi, use_container_width=True)
        S0 = st.slider("Beklenen sinyal olayı (kesim öncesi)", 200, 5000, 1000, 100)
        B0 = st.slider("Beklenen fon olayı (kesim öncesi)", 5000, 100000, 20000, 1000)
        win = (np.abs(te.m - M_H) < 3.4).values
        ws, wb = float(win[yb == 1].mean()), float(win[yb == 0].mean())
        both = win & (s_fin > cut)
        bs, bb = float(both[yb == 1].mean()), float(both[yb == 0].mean())

        def zsig(s, b):
            return s / math.sqrt(max(b, 1e-9))

        zt = pd.DataFrame([
            ("Kesim yok", S0, B0, zsig(S0, B0)),
            ("Yalnızca kütle penceresi (±3,4 GeV)", S0 * ws, B0 * wb, zsig(S0 * ws, B0 * wb)),
            (f"Yalnızca BDT (> {cut:.2f})", S0 * es, B0 * eb, zsig(S0 * es, B0 * eb)),
            ("BDT + kütle penceresi", S0 * bs, B0 * bb, zsig(S0 * bs, B0 * bb)),
        ], columns=["strateji", "S", "B", "S/√B (σ)"])
        st.dataframe(zt.round(2), hide_index=True, use_container_width=True)
        info("ml")

def wavy(x0, y0, x1, y1, amp=0.13, per=6, n=90):
    t = np.linspace(0, 1, n)
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    nx, ny = -dy / L, dx / L
    off = amp * np.sin(2 * np.pi * per * t) * np.sin(np.pi * t) ** 0.3
    return x0 + dx * t + nx * off, y0 + dy * t + ny * off


def feyn(kind, decay):
    seg = []
    end = {"γγ": ("w", "γ", "γ"), "ZZ*→4ℓ": ("w", "Z", "Z*"), "b b̄": ("f", "b", "b̄")}[decay]
    if kind == "ggF":
        seg = [(-3, 1.6, -1.2, 0.8, "w", "g"), (-3, -1.6, -1.2, -0.8, "w", "g"), (-1.2, 0.8, -1.2, -0.8, "f", "t"),
               (-1.2, -0.8, 0.4, 0, "f", "t"), (0.4, 0, -1.2, 0.8, "f", "t"), (0.4, 0, 2.2, 0, "h", "H"),
               (2.2, 0, 4, 1.1, end[0], end[1]), (2.2, 0, 4, -1.1, end[0], end[2])]
    elif kind == "VBF":
        seg = [(-3, 2, -1, 2, "f", "q"), (-1, 2, 1.4, 3.1, "f", "q"), (-3, -2, -1, -2, "f", "q"), (-1, -2, 1.4, -3.1, "f", "q"),
               (-1, 2, 0.4, 0, "w", "W/Z"), (-1, -2, 0.4, 0, "w", "W/Z"), (0.4, 0, 2.4, 0, "h", "H"),
               (2.4, 0, 4.2, 1.1, end[0], end[1]), (2.4, 0, 4.2, -1.1, end[0], end[2])]
    elif kind == "VH":
        seg = [(-3, 1.2, -1.4, 0, "f", "q"), (-3, -1.2, -1.4, 0, "f", "q̄"), (-1.4, 0, 0.2, 0, "w", "V*"), (0.2, 0, 2.4, 1.3, "w", "W/Z"),
               (0.2, 0, 2.0, -1.3, "h", "H"), (2.0, -1.3, 3.8, -0.2, end[0], end[1]), (2.0, -1.3, 3.8, -2.4, end[0], end[2])]
    else:
        seg = [(-3, 1.6, -1.2, 0.8, "w", "g"), (-3, -1.6, -1.2, -0.8, "w", "g"), (-1.2, 0.8, -1.2, -0.8, "f", "t"),
               (-1.2, 0.8, 0.8, 0.8, "f", "t"), (0.8, 0.8, 2.8, 1.6, "f", "t"), (-1.2, -0.8, 2.8, -1.6, "f", "t̄"),
               (0.8, 0.8, 2.4, -0.1, "h", "H"), (2.4, -0.1, 3.9, 0.6, end[0], end[1]), (2.4, -0.1, 3.9, -0.8, end[0], end[2])]
    fig = go.Figure()
    for x0, y0, x1, y1, st_, lb in seg:
        if st_ == "w":
            xs, ys = wavy(x0, y0, x1, y1)
            fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color="#d4a017", width=2), showlegend=False, hoverinfo="skip")
        else:
            fig.add_scatter(x=[x0, x1], y=[y0, y1], mode="lines", line=dict(color="#e8413c" if st_ == "h" else "#2b7de9", width=2.5, dash="dash" if st_ == "h" else "solid"),
                            showlegend=False, hoverinfo="skip")
        fig.add_annotation(x=(x0 + x1) / 2, y=(y0 + y1) / 2 + 0.25, text=lb, showarrow=False, font=dict(size=15))
    fig.update_layout(height=360, xaxis=dict(visible=False, range=[-3.4, 4.6]), yaxis=dict(visible=False, range=[-3.6, 3.6], scaleanchor="x"), margin=dict(t=10, b=10))
    return fig


with tabs[8]:
    h1, h2 = st.columns(2)
    Lh = h1.select_slider("Bütünleşik ışıklılık (fb⁻¹)", [140, 300, 1000, 3000], value=140, key="Lh")
    dec = h2.radio("Bozunum (diyagram için)", ["γγ", "ZZ*→4ℓ", "b b̄"], horizontal=True)
    sig_tot = sum(HIGGS_PROD.values())
    NH = sig_tot * 1000 * Lh
    st.metric("Üretilen Higgs sayısı", f"{NH:.2e}", f"σ_toplam ≈ {sig_tot:.1f} pb (13 TeV)")
    pc1, pc2 = st.columns(2)
    pc1.plotly_chart(go.Figure(go.Pie(labels=list(HIGGS_BR), values=list(HIGGS_BR.values()), hole=0.4)).update_layout(height=340, title="Bozunum dallanma oranları"), use_container_width=True)
    pc2.plotly_chart(go.Figure(go.Bar(x=list(HIGGS_PROD), y=list(HIGGS_PROD.values()), marker_color="#2b7de9")).update_layout(height=340, yaxis_type="log", yaxis_title="σ (pb)", title="Üretim mekanizmaları"), use_container_width=True)
    st.dataframe(pd.DataFrame({"kanal": list(HIGGS_BR), "BR (%)": list(HIGGS_BR.values()), f"beklenen olay ({Lh} fb⁻¹)": [f"{NH * v / 100:.3g}" for v in HIGGS_BR.values()]}), hide_index=True, use_container_width=True)
    mech = st.radio("Üretim diyagramı", ["ggF", "VBF", "VH", "ttH"], horizontal=True, format_func=lambda k: {"ggF": "gluon füzyonu", "VBF": "vektör bozon füzyonu", "VH": "Higgsstrahlung (WH/ZH)", "ttH": "t t̄ H"}[k])
    st.plotly_chart(feyn(mech, dec), use_container_width=True)
    info("higgs")

with tabs[11]:
    st.subheader("Fill ömrü ve ışıklılık seviyelemesi")
    f1, f2, f3 = st.columns(3)
    tau_h = f1.slider("Işın ömrü τ (saat)", 4, 30, 12)
    Lt = f2.select_slider("Seviyeleme hedefi", [1e34, 1.5e34, 2e34], value=2e34, format_func=lambda v: f"{v:.1e}")
    ta_h = f3.slider("Dönüş süresi (saat)", 1.0, 8.0, 3.5, 0.5)
    t, Lc, cumL, avg, kopt = fill_model(tau_h=tau_h, L_target=Lt, ta_h=ta_h)
    Lnat = 2.4e34 / (1 + t / tau_h) ** 2
    ff = go.Figure()
    ff.add_scatter(x=t, y=Lc / 1e34, fill="tozeroy", mode="lines", line=dict(color="#2b7de9"), name="seviyelenmiş L")
    ff.add_scatter(x=t, y=Lnat / 1e34, mode="lines", line=dict(color="gray", dash="dot"), name="doğal düşüş")
    ff.add_scatter(x=[t[kopt]], y=[Lc[kopt] / 1e34], mode="markers", marker=dict(size=14, color="red"), name="en iyi boşaltma")
    ks_ = np.unique(np.linspace(2, len(t), 40).astype(int))
    ff.frames = [go.Frame(data=[go.Scatter(x=t[:k], y=Lc[:k] / 1e34)], traces=[0], name=str(i)) for i, k in enumerate(ks_)]
    ff.update_layout(height=360, xaxis_title="fill süresi (saat)", yaxis_title="L (10³⁴ cm⁻² s⁻¹)", margin=dict(b=70))
    add_anim(ff, [str(i) for i in range(len(ks_))], 90, [f"{t[k - 1]:.1f} h" for k in ks_])
    st.plotly_chart(ff, use_container_width=True)
    o1, o2, o3 = st.columns(3)
    o1.metric("Optimum fill süresi", f"{t[kopt]:.1f} h")
    o2.metric("O ana kadar veri", f"{cumL[kopt]:.2f} fb⁻¹")
    o3.metric("μ (başlangıç)", f"{Lc[0] * 80e-27 / (2544 * 11245):.0f}")
    fo2 = go.Figure(go.Scatter(x=t, y=avg, mode="lines", line=dict(color="#2ca02c")))
    fo2.add_scatter(x=[t[kopt]], y=[avg[kopt]], mode="markers", marker=dict(size=12, color="red"))
    fo2.update_layout(height=260, xaxis_title="fill süresi (saat)", yaxis_title="ortalama (fb⁻¹/saat)", showlegend=False)
    st.plotly_chart(fo2, use_container_width=True)
    info("fill")

    st.markdown("---")
    st.subheader("Mıknatıs quench yayılımı (oyuncak model)")
    q1, q2 = st.columns(2)
    prot = q1.radio("Koruma sistemi", [True, False], format_func=lambda v: "Koruma VAR (quench heater + dump)" if v else "Koruma YOK", horizontal=True)
    j0 = q2.slider("İlk quench olan dipol", 0, 153, 77)
    tq, Tm = quench_model(154, j0, prot)
    fq = go.Figure(go.Bar(x=np.arange(154), y=Tm[-1], marker_color="#e8413c"))
    fq.frames = [go.Frame(data=[go.Bar(x=np.arange(154), y=Tm[k], marker_color=np.where(Tm[k] > 9, "#e8413c", "#2b7de9"))], traces=[0], name=str(k)) for k in range(len(tq))]
    fq.add_hline(y=9, line_dash="dash", annotation_text="Tc ≈ 9 K")
    fq.update_layout(height=360, yaxis=dict(type="log", range=[0, 2.7], title="T (K)"), xaxis_title="dipol numarası (sektör)", margin=dict(b=70))
    add_anim(fq, [str(k) for k in range(len(tq))], 120, [f"{x:.2f} s" for x in tq])
    st.plotly_chart(fq, use_container_width=True)
    r1, r2 = st.columns(2)
    r1.metric("Tepe sıcaklık (model)", f"{Tm.max():.0f} K")
    r2.metric("Quench olan dipol sayısı", int((Tm[-1] > 9).sum()))
    info("quench")


with tabs[1]:
    st.subheader(f"{name} — olayın oluşum hikâyesi (6 aşama)")
    if not (story.get("res") or story.get("par") or story.get("dec")) and name not in ("Minimum bias", "Pb–Pb (QGP)", "Manyetik monopol"):
        st.caption("Bu üreteç (Pythia8) bozunum zinciri bilgisi vermediği için basitleştirilmiş sahne gösterilir.")
    st.plotly_chart(fig_genesis(df, dfr, recs, story, chain, res, R_jet), use_container_width=True)
    st.caption("Oynat ile aşamaları sırayla izleyin; kaydırıcıyla herhangi bir aşamaya dönebilirsiniz. Senaryo ve parametreleri 'Senaryolar' sekmesinden seçilir.")
    info("olusum")


@st.cache_data(show_spinner=False)
def get_pair(ch, n, seed):
    return pair_sample(ch, n, seed)


def w68(x):
    a, b = np.percentile(x, [16, 84])
    return float((b - a) / 2)


with tabs[2]:
    d1, d2 = st.columns(2)
    chan_lbl = d1.radio("Kanal", ["Z → μμ", "H → γγ"], horizontal=True, key="det_chan")
    ch = "Z" if chan_lbl.startswith("Z") else "H"
    prof = d2.selectbox("Hazır ayar", list(DET)[1:], key="det_prof")
    cfg = dict(DET[prof])
    s1, s2, s3, s4 = st.columns(4)
    cfg["a_em"] = s1.slider("a_EM (√GeV)", 0.02, 0.40, float(cfg["a_em"]), 0.01, key="det_aem")
    cfg["b_em"] = s2.slider("b_EM sabit terim", 0.001, 0.03, float(cfg["b_em"]), 0.001, key="det_bem")
    cfg["b_mu"] = s3.slider("müon b (×10⁻⁴ /GeV)", 0.2, 6.0, float(cfg["b_mu"] * 1e4), 0.1, key="det_bmu") / 1e4
    cfg["eff_trk"] = s4.slider("iz verimi", 0.5, 1.0, float(cfg["eff_trk"]), 0.01, key="det_trk")
    dpair = get_pair(ch, 2500, 3)
    scales = np.linspace(0, 1, 13)
    lo_, hi_ = (70.0, 110.0) if ch == "Z" else (118.0, 132.0)
    bins_ = np.linspace(lo_, hi_, 61)
    ctr_ = 0.5 * (bins_[1:] + bins_[:-1])
    ht_ = np.histogram(dpair.m.values, bins_)[0]

    def reco_hist(s):
        m_, ok_ = pair_reco(dpair, ch, cfg, s)
        return np.histogram(m_[ok_], bins_)[0]

    hr_ = reco_hist(1.0)
    fd = go.Figure()
    fd.add_bar(x=ctr_, y=ht_, name="truth (mükemmel ölçüm)", marker_color="#bbbbbb")
    fd.add_bar(x=ctr_, y=hr_, name="reco (smear + verimlilik)", marker_color="#2b7de9", opacity=0.75)
    fd.frames = [go.Frame(data=[go.Bar(y=reco_hist(s))], traces=[1], name=str(i)) for i, s in enumerate(scales)]
    fd.update_layout(barmode="overlay", height=400, xaxis_title="değişmez kütle (GeV)", yaxis_title="olay", yaxis_range=[0, max(ht_.max(), hr_.max()) * 1.25], margin=dict(b=70))
    add_anim(fd, [str(i) for i in range(len(scales))], 250, [f"çözünürlük ×{s:.2f}" for s in scales])
    st.plotly_chart(fd, use_container_width=True)
    mr_, ok_ = pair_reco(dpair, ch, cfg, 1.0)
    q1, q2, q3 = st.columns(3)
    q1.metric("Kütle genişliği (truth)", f"{w68(dpair.m.values):.2f} GeV")
    q2.metric("Kütle genişliği (reco)", f"{w68(mr_[ok_]):.2f} GeV")
    q3.metric("Çift verimi (kabul × kimlik)", f"{100 * ok_.mean():.1f} %")
    Eg = np.logspace(0, 3, 200)
    fr_ = go.Figure()
    fr_.add_scatter(x=Eg, y=100 * sig_em(Eg, cfg), name="e / γ  σ/E")
    fr_.add_scatter(x=Eg, y=100 * sig_mu(Eg, cfg), name="müon  σ/pT")
    fr_.add_scatter(x=Eg, y=100 * sig_had(Eg, cfg), name="hadron  σ/E")
    fr_.update_layout(xaxis_type="log", yaxis_type="log", xaxis_title="E veya pT (GeV)", yaxis_title="göreli çözünürlük (%)", height=340)
    st.plotly_chart(fr_, use_container_width=True)
    info("detektor")

    st.markdown("**Kabul × verimlilik**")
    et_ = np.linspace(-3.2, 3.2, 400)
    fe = go.Figure()
    fe.add_scatter(x=et_, y=acc_em(et_) * cfg["eff_e"], name="elektron", line=dict(shape="hv"))
    fe.add_scatter(x=et_, y=acc_em(et_) * cfg["eff_g"], name="foton", line=dict(shape="hv"))
    fe.add_scatter(x=et_, y=(np.abs(et_) < 2.7) * cfg["eff_mu"], name="müon", line=dict(shape="hv"))
    fe.add_scatter(x=et_, y=(np.abs(et_) < 2.5) * cfg["eff_trk"], name="yüklü iz", line=dict(shape="hv"))
    fe.update_layout(xaxis_title="η", yaxis_title="kabul × verim (pT büyük)", height=320)
    st.plotly_chart(fe, use_container_width=True)
    pt_ = np.linspace(2, 120, 200)
    fp2 = go.Figure()
    fp2.add_scatter(x=pt_, y=eff_id(pt_, cfg["eff_e"]), name="elektron kimlik")
    fp2.add_scatter(x=pt_, y=eff_id(pt_, cfg["eff_g"]), name="foton kimlik")
    fp2.add_scatter(x=pt_, y=np.full_like(pt_, cfg["eff_mu"]), name="müon")
    fp2.update_layout(xaxis_title="pT (GeV)", yaxis_title="kimlik verimi", height=300, yaxis_range=[0, 1.05])
    st.plotly_chart(fp2, use_container_width=True)
    nlep = [1, 2, 3, 4]
    st.dataframe(pd.DataFrame({"olaydaki lepton sayısı": nlep, "μ için olay verimi": [f"{100 * cfg['eff_mu'] ** n:.1f} %" for n in nlep],
                               "e için olay verimi (pT≈40)": [f"{100 * float(eff_id(40.0, cfg['eff_e'])) ** n:.1f} %" for n in nlep]}), hide_index=True, use_container_width=True)
    info("verimlilik")
    st.markdown(f"**Seçili senaryo ({name}): truth ↔ reco**")
    cmpd = pd.DataFrame({"": ["parçacık sayısı", "yüklü iz", "jet", "MET (GeV)", "HT (GeV)", "yeniden oluşturulan kütle (GeV)"],
                         "truth": [len(df), res_t["n_tracks"], len(res_t["jets"]), round(res_t["MET"], 1), round(res_t["HT"], 1), None if res_t["M_rec"] is None else round(res_t["M_rec"], 1)],
                         "reco": [len(dfr), res["n_tracks"], len(res["jets"]), round(res["MET"], 1), round(res["HT"], 1), None if res["M_rec"] is None else round(res["M_rec"], 1)]})
    st.dataframe(cmpd.astype(str), hide_index=True, use_container_width=True)


@st.cache_data(show_spinner=True)
def ladder(S, B, res_, scu, ru):
    m = SBModel(np.linspace(105, 160, 56), S, M_H, res_, scu, ru)
    truth = dict(mu=1.0, lnNb=math.log(B), k1=3.0, k2=0.0, a=0.0, b=0.0)
    sw = np.abs(m.ctr - M_H) < 2 * res_
    Sw, Bw = float(m.sig()[sw].sum()), float(m.bkg(truth["lnNb"], 3.0, 0.0)[sw].sum())
    rows = [("S/√B (pencere ±2σ)", Sw / math.sqrt(Bw)), ("Asimov formülü (pencere)", math.sqrt(max(2 * ((Sw + Bw) * math.log(1 + Sw / Bw) - Sw), 0)))]
    for lab, free in (("profil: fon normalizasyonu serbest", ["mu", "lnNb"]), ("+ fon eğimi serbest", ["mu", "lnNb", "k1"]),
                      ("+ fon eğriliği serbest", ["mu", "lnNb", "k1", "k2"]), ("+ enerji ölçeği ve çözünürlük belirsizliği", ["mu", "lnNb", "k1", "k2", "a", "b"])):
        rows.append((lab, asimov_z(m, truth, free)))
    return rows


@st.cache_data(show_spinner=True)
def toy_fit(S, B, res_, scu, ru, mu_true, seed):
    m = SBModel(np.linspace(105, 160, 56), S, M_H, res_, scu, ru)
    truth = dict(mu=mu_true, lnNb=math.log(B), k1=3.0, k2=0.0, a=0.0, b=0.0)
    rng = np.random.default_rng(seed)
    n = rng.poisson(m.nu(truth)).astype(float)
    free = ["mu", "lnNb", "k1", "k2", "a", "b"]
    q0, pb = m.q0(n, free)
    mus = np.linspace(0, max(2.5, pb["mu"] * 1.8 + 1.0), 31)
    q_tot, _ = m.scan(n, free, mus)
    q_stat = np.maximum(np.array([2 * (m.nll(n, dict(pb, mu=x)) - m.nll(n, pb)) for x in mus]), 0)
    NF = 12
    chunks = np.zeros((NF, len(n)))
    for i, c in enumerate(n.astype(int)):
        chunks[:, i] = np.cumsum(rng.multinomial(c, [1.0 / NF] * NF))
    return dict(ctr=m.ctr, n=n, pb=pb, q0=q0, mus=mus, q_tot=q_tot, q_stat=q_stat, bkg=m.bkg(pb["lnNb"], pb["k1"], pb["k2"]), tot=m.nu(pb), chunks=chunks)


def crossings(mus, q, mhat, level):
    lo_x, hi_x = None, None
    for i in range(len(mus) - 1, -1, -1):
        if mus[i] <= mhat and q[i] >= level:
            lo_x = mus[i] + (mus[i + 1] - mus[i]) * (q[i] - level) / max(q[i] - q[i + 1], 1e-12) if i + 1 < len(mus) else mus[i]
            break
    for i in range(len(mus)):
        if mus[i] >= mhat and q[i] >= level:
            hi_x = mus[i - 1] + (mus[i] - mus[i - 1]) * (level - q[i - 1]) / max(q[i] - q[i - 1], 1e-12) if i > 0 else mus[i]
            break
    return lo_x, hi_x


with tabs[9]:
    if "st_seed" not in st.session_state:
        st.session_state.st_seed = 11
    a1, a2, a3 = st.columns(3)
    S_ = a1.slider("Beklenen sinyal (tüm aralık, olay)", 50, 600, 150, 10, key="st_S")
    B_ = a2.slider("Beklenen fon (tüm aralık, olay)", 5000, 60000, 20000, 1000, key="st_B")
    mu_true = a3.slider("Gerçek sinyal şiddeti μ", 0.0, 2.0, 1.0, 0.1, key="st_mu")
    b1, b2, b3 = st.columns(3)
    res_s = b1.slider("Kütle çözünürlüğü σ (GeV)", 1.0, 3.0, 1.7, 0.1, key="st_res")
    scu = b2.slider("Enerji ölçeği belirsizliği (%)", 0.05, 1.0, 0.3, 0.05, key="st_scu") / 100
    ru = b3.slider("Çözünürlük belirsizliği (%)", 5, 30, 10, 1, key="st_ru") / 100
    lad = ladder(S_, B_, res_s, scu, ru)
    fz = go.Figure(go.Bar(y=[r[0] for r in lad], x=[r[1] for r in lad], orientation="h", marker_color=["#bbb", "#9fc5e8", "#4c9be8", "#2b7de9", "#1f5fb0", "#e8413c"]))
    fz.add_vline(x=3, line_dash="dot", annotation_text="3σ")
    fz.add_vline(x=5, line_dash="dash", annotation_text="5σ")
    fz.update_layout(height=330, xaxis_title="beklenen anlamlılık Z (σ)", yaxis_autorange="reversed", margin=dict(l=10))
    st.plotly_chart(fz, use_container_width=True)
    st.dataframe(pd.DataFrame(lad, columns=["yöntem", "Z (σ)"]).round(2), hide_index=True, use_container_width=True)
    info("istatistik")

    st.markdown("**Rastgele deney (toy) verisine uydurma ve profil tarama**")
    if st.button("Yeni veri", key="st_new"):
        st.session_state.st_seed += 1
    tf = toy_fit(S_, B_, res_s, scu, ru, mu_true, st.session_state.st_seed)
    NFc = tf["chunks"].shape[0]
    ymax = float(tf["chunks"][-1].max() * 1.25 + 5)
    fdv = go.Figure()
    fdv.add_scatter(x=tf["ctr"], y=tf["chunks"][-1], mode="markers", error_y=dict(type="data", array=np.sqrt(np.maximum(tf["chunks"][-1], 1))), marker=dict(color="black", size=6), name="veri")
    fdv.add_scatter(x=tf["ctr"], y=tf["bkg"], mode="lines", line=dict(color="#2b7de9", dash="dash"), name="fon uydurması")
    fdv.add_scatter(x=tf["ctr"], y=tf["tot"], mode="lines", line=dict(color="#e8413c", width=3), name="sinyal + fon")
    fdv.frames = [go.Frame(data=[go.Scatter(y=tf["chunks"][k], error_y=dict(type="data", array=np.sqrt(np.maximum(tf["chunks"][k], 1))))], traces=[0], name=str(k)) for k in range(NFc)]
    fdv.update_layout(height=380, xaxis_title="m (GeV)", yaxis_title="olay / bin", yaxis_range=[0, ymax], margin=dict(b=70))
    add_anim(fdv, [str(k) for k in range(NFc)], 300, [f"veri %{int(100 * (k + 1) / NFc)}" for k in range(NFc)])
    st.plotly_chart(fdv, use_container_width=True)
    fres = go.Figure()
    fres.add_scatter(x=tf["ctr"], y=tf["chunks"][-1] - tf["bkg"], mode="markers", error_y=dict(type="data", array=np.sqrt(np.maximum(tf["chunks"][-1], 1))), marker=dict(color="black", size=6), name="veri − fon")
    fres.add_scatter(x=tf["ctr"], y=tf["tot"] - tf["bkg"], mode="lines", line=dict(color="#e8413c", width=3), name="sinyal uydurması")
    fres.update_layout(height=260, xaxis_title="m (GeV)", yaxis_title="veri − fon", margin=dict(t=10))
    st.plotly_chart(fres, use_container_width=True)
    pb = tf["pb"]
    ct, ht2 = crossings(tf["mus"], tf["q_tot"], pb["mu"], 1.0)
    cs, hs2 = crossings(tf["mus"], tf["q_stat"], pb["mu"], 1.0)
    fq2 = go.Figure()
    fq2.add_scatter(x=tf["mus"], y=tf["q_tot"], mode="lines", line=dict(width=3), name="toplam (nuisance profilli)")
    fq2.add_scatter(x=tf["mus"], y=tf["q_stat"], mode="lines", line=dict(dash="dash"), name="yalnızca istatistik")
    fq2.add_hline(y=1, line_dash="dot", annotation_text="q = 1 (%68)")
    fq2.add_hline(y=3.84, line_dash="dot", annotation_text="q = 3,84 (%95)")
    fq2.add_vline(x=pb["mu"], line_color="gray")
    fq2.update_layout(height=340, xaxis_title="sinyal şiddeti μ", yaxis_title="−2Δln L", yaxis_range=[0, 10], margin=dict(b=40))
    st.plotly_chart(fq2, use_container_width=True)
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("μ̂ (en iyi uyum)", f"{pb['mu']:.2f}")
    r2.metric("%68 aralık (toplam)", "—" if ct is None or ht2 is None else f"[{ct:.2f}, {ht2:.2f}]")
    r3.metric("%68 aralık (yalnız ist.)", "—" if cs is None or hs2 is None else f"[{cs:.2f}, {hs2:.2f}]")
    r4.metric("Gözlenen anlamlılık Z", f"{math.sqrt(tf['q0']):.2f} σ")
    info("tarama")


@st.cache_data(show_spinner=True)
def run_synth(n_inj, n_bkg, seed, cfg_t):
    cfg_ = dict(zip(("tight", "iso", "pt1", "pt2", "rel", "lo", "hi"), cfg_t))
    ev_ = synth_gamgam(n_inj, n_bkg, seed)
    cf_, ms_ = select_gamgam(ev_, cfg_, 1000.0)
    evs_ = synth_gamgam(n_inj, 0, seed)
    _, ms_s = select_gamgam(evs_, cfg_, 1000.0)
    return cf_, ms_, int(((ms_s > cfg_["lo"]) & (ms_s < cfg_["hi"])).sum())


@st.cache_data(show_spinner=True)
def fit_masses(masses, res_, S_ref=100.0):
    edges = np.linspace(105, 160, 56)
    m = SBModel(edges, S_ref, M_H, res_)
    n = np.histogram(masses, edges)[0].astype(float)
    free = ["mu", "lnNb", "k1", "k2", "a", "b"]
    q0, pb = m.q0(n, free)
    mus = np.linspace(0, max(pb["mu"] * 2.2 + 1.0, 2.0), 25)
    q_tot, _ = m.scan(n, free, mus)
    return dict(ctr=m.ctr, n=n, pb=pb, q0=q0, mus=mus, q=q_tot, bkg=m.bkg(pb["lnNb"], pb["k1"], pb["k2"]), tot=m.nu(pb), S_ref=S_ref)


with tabs[10]:
    if "od_seed" not in st.session_state:
        st.session_state.od_seed = 1
    mode = st.radio("Veri kaynağı", ["Sentetik (varsayılan)", "ROOT dosyası", "CSV (m ya da pt/eta/phi)"], horizontal=True, key="od_mode")
    info("acikveri")
    sc1, sc2, sc3, sc4 = st.columns(4)
    use_tight = sc1.checkbox("tight kimlik", True, key="od_tight")
    use_iso = sc2.checkbox("izolasyon", True, key="od_iso")
    iso_v = sc2.slider("ptcone30 / pT <", 0.02, 0.30, 0.065, 0.005, key="od_isov")
    pt1c = sc3.slider("pT1 > (GeV)", 25, 60, 40, 1, key="od_pt1")
    pt2c = sc3.slider("pT2 > (GeV)", 20, 50, 30, 1, key="od_pt2")
    relc = sc4.checkbox("pT/mγγ kesimi (0,35 / 0,25)", False, key="od_rel")
    res_fit = sc4.slider("Uydurma çözünürlüğü σ (GeV)", 1.0, 3.0, 1.7, 0.1, key="od_res2")
    cfg_t = (use_tight, iso_v if use_iso else None, float(pt1c), float(pt2c), relc, 105.0, 160.0)
    cf, masses, inj_exp = None, None, None
    if mode.startswith("Sentetik"):
        k1_, k2_, k3_ = st.columns(3)
        n_inj = k1_.slider("Enjekte edilen sinyal olayı", 0, 800, 300, 50, key="od_ninj")
        n_bkg = k2_.slider("Fon olayı", 3000, 30000, 12000, 1000, key="od_nbkg")
        if k3_.button("Yeni sentetik veri", key="od_new"):
            st.session_state.od_seed += 1
        cf, masses, inj_exp = run_synth(n_inj, n_bkg, st.session_state.od_seed, cfg_t)
    elif mode == "ROOT dosyası":
        up = st.file_uploader("ROOT dosyası (uproot gerekir)", type=["root"], key="od_root")
        tr1, tr2, tr3 = st.columns(3)
        tree_n = tr1.text_input("Ağaç adı", "mini", key="od_tree")
        b_pt = tr2.text_input("pT dalı", "photon_pt", key="od_bpt")
        b_eta = tr2.text_input("η dalı", "photon_eta", key="od_beta")
        b_phi = tr3.text_input("φ dalı", "photon_phi", key="od_bphi")
        b_tight = tr3.text_input("tight kimlik dalı (boş olabilir)", "photon_isTightID", key="od_btight")
        b_cone = tr3.text_input("izolasyon dalı (boş olabilir)", "photon_ptcone30", key="od_bcone")
        if up is not None:
            try:
                import tempfile
                with tempfile.NamedTemporaryFile(suffix=".root", delete=False) as tf_:
                    tf_.write(up.getvalue())
                evr = read_root_gamgam(tf_.name, tree_n, dict(pt=b_pt, eta=b_eta, phi=b_phi, tight=b_tight, cone=b_cone))
                unit_ = 1000.0 if np.median(np.concatenate([np.asarray(x, float) for x in evr["photon_pt"][:1000] if len(x)] or [np.array([0.0])])) > 1000 else 1.0
                cfg_d = dict(zip(("tight", "iso", "pt1", "pt2", "rel", "lo", "hi"), cfg_t))
                cf, masses = select_gamgam(evr, cfg_d, unit_)
                st.caption(f"Birim algılandı: {'MeV → GeV (÷1000)' if unit_ == 1000.0 else 'GeV'}")
            except Exception as ex_:
                st.error(f"ROOT okunamadı: {ex_}")
        else:
            st.info("Bir ROOT dosyası yükleyin ya da 'Sentetik' modu kullanın.")
    else:
        upc = st.file_uploader("CSV dosyası", type=["csv"], key="od_csv")
        if upc is not None:
            dd = pd.read_csv(upc)
            if "m" in dd.columns:
                masses = dd["m"].values.astype(float)
            elif {"pt1", "eta1", "phi1", "pt2", "eta2", "phi2"} <= set(dd.columns):
                masses = np.sqrt(np.maximum(2 * dd.pt1 * dd.pt2 * (np.cosh(dd.eta1 - dd.eta2) - np.cos(dd.phi1 - dd.phi2)), 0)).values
            else:
                st.error("Sütunlar bulunamadı: 'm' ya da pt1,eta1,phi1,pt2,eta2,phi2 gerekli.")
        else:
            st.info("Bir CSV yükleyin ya da 'Sentetik' modu kullanın.")
    if cf is not None:
        fcf = go.Figure(go.Bar(y=list(cf.kesim), x=list(cf.olay), orientation="h", marker_color="#2b7de9"))
        fcf.update_layout(height=340, xaxis_type="log", yaxis_autorange="reversed", xaxis_title="kalan olay", margin=dict(l=10))
        st.plotly_chart(fcf, use_container_width=True)
        shw = cf.copy()
        shw["verim (önceki adıma göre)"] = shw["verim (önceki adıma göre)"].map(lambda v: f"{100 * v:.1f} %")
        st.dataframe(shw, hide_index=True, use_container_width=True)
    if masses is not None and len(masses) > 20:
        ff = fit_masses(np.asarray(masses, float), res_fit)
        nsig = ff["pb"]["mu"] * ff["S_ref"]
        fo = go.Figure()
        fo.add_scatter(x=ff["ctr"], y=ff["n"], mode="markers", error_y=dict(type="data", array=np.sqrt(np.maximum(ff["n"], 1))), marker=dict(color="black", size=6), name="veri")
        fo.add_scatter(x=ff["ctr"], y=ff["bkg"], mode="lines", line=dict(color="#2b7de9", dash="dash"), name="fon uydurması")
        fo.add_scatter(x=ff["ctr"], y=ff["tot"], mode="lines", line=dict(color="#e8413c", width=3), name="sinyal + fon")
        fo.update_layout(height=380, xaxis_title="mγγ (GeV)", yaxis_title="olay / GeV", margin=dict(b=40))
        st.plotly_chart(fo, use_container_width=True)
        fr2 = go.Figure()
        fr2.add_scatter(x=ff["ctr"], y=ff["n"] - ff["bkg"], mode="markers", error_y=dict(type="data", array=np.sqrt(np.maximum(ff["n"], 1))), marker=dict(color="black", size=6), name="veri − fon")
        fr2.add_scatter(x=ff["ctr"], y=ff["tot"] - ff["bkg"], mode="lines", line=dict(color="#e8413c", width=3), name="sinyal")
        fr2.update_layout(height=250, xaxis_title="mγγ (GeV)", yaxis_title="veri − fon", margin=dict(t=10))
        st.plotly_chart(fr2, use_container_width=True)
        ctx, htx = crossings(ff["mus"], ff["q"], ff["pb"]["mu"], 1.0)
        z1, z2, z3 = st.columns(3)
        z1.metric("N_sig (uydurma)", f"{nsig:.0f}" if ctx is None or htx is None else f"{nsig:.0f}", None if ctx is None or htx is None else f"[{ctx * ff['S_ref']:.0f}, {htx * ff['S_ref']:.0f}] (%68)")
        z2.metric("Anlamlılık Z", f"{math.sqrt(ff['q0']):.2f} σ")
        z3.metric("Seçimi geçen sinyal beklentisi", "—" if inj_exp is None else f"{inj_exp}")
        info("cutflow")
