import math
import numpy as np
import pandas as pd

M_P, C_LIGHT = 0.9382720813, 299_792_458.0
M_Z, G_Z, M_W, G_W, M_H, M_T, M_B = 91.1876, 2.4952, 80.377, 2.085, 125.25, 172.5, 4.18
VIS = ("had", "had0", "e", "mu", "gam", "mono")


def p4_ptetaphim(pt, eta, phi, m=0.0):
    px, py, pz = pt * math.cos(phi), pt * math.sin(phi), pt * math.sinh(eta)
    return np.array([math.sqrt(px * px + py * py + pz * pz + m * m), px, py, pz])


def parent4(M, pt, y, phi):
    mt = math.sqrt(M * M + pt * pt)
    return np.array([mt * math.cosh(y), pt * math.cos(phi), pt * math.sin(phi), mt * math.sinh(y)])


def inv_mass(p):
    return math.sqrt(max(p[0] ** 2 - p[1] ** 2 - p[2] ** 2 - p[3] ** 2, 0.0))


def boost_to_lab(p, parent):
    E, px, py, pz = parent
    M = inv_mass(parent)
    b = np.array([px, py, pz]) / E
    b2 = float(b @ b)
    if b2 < 1e-14 or M <= 0:
        return p.copy()
    g = E / M
    bp = float(b @ p[1:])
    pv = p[1:] + ((g - 1) / b2) * bp * b + g * p[0] * b
    return np.array([g * (p[0] + bp), *pv])


def decay2(parent, m1, m2, rng):
    M = inv_mass(parent)
    k2 = (M * M - (m1 + m2) ** 2) * (M * M - (m1 - m2) ** 2) / (4 * M * M) if M > 0 else 0
    k = math.sqrt(max(k2, 0.0))
    c, ph = rng.uniform(-1, 1), rng.uniform(0, 2 * math.pi)
    s = math.sqrt(1 - c * c)
    n = np.array([s * math.cos(ph), s * math.sin(ph), c])
    a = np.array([math.sqrt(k * k + m1 * m1), *(k * n)])
    b = np.array([math.sqrt(k * k + m2 * m2), *(-k * n)])
    return boost_to_lab(a, parent), boost_to_lab(b, parent)


def rambo_massless(n, M, rng):
    c = rng.uniform(-1, 1, n)
    ph = rng.uniform(0, 2 * np.pi, n)
    e = -np.log(rng.uniform(1e-12, 1, n) * rng.uniform(1e-12, 1, n))
    q = np.column_stack([e, e * np.sqrt(1 - c**2) * np.cos(ph), e * np.sqrt(1 - c**2) * np.sin(ph), e * c])
    Q = q.sum(axis=0)
    Mq = inv_mass(Q)
    b = -Q[1:] / Q[0]
    g = Q[0] / Mq
    bp = q[:, 1:] @ b
    b2 = float(b @ b)
    pv = q[:, 1:] + ((g - 1) / b2) * bp[:, None] * b[None, :] + g * q[:, :1] * b[None, :]
    ee = g * (q[:, 0] + bp)
    x = M / Mq
    return np.column_stack([ee, pv]) * x


def bw(rng, m0, gam, lo, hi):
    for _ in range(200):
        m = m0 + gam / 2 * math.tan(math.pi * (rng.uniform() - 0.5))
        if lo < m < hi:
            return m
    return m0


def eta_of(px, py, pz):
    return np.arcsinh(pz / np.maximum(np.hypot(px, py), 1e-9))


def label_of(M):
    for lab, m0, w in (("W", M_W, 5), ("Z", M_Z, 6), ("H", M_H, 1.5), ("t", M_T, 5)):
        if abs(M - m0) < w:
            return lab
    return f"X ({M:.0f} GeV)"


class Evt:
    def __init__(self, rng):
        self.rng, self.rows, self.chain, self.M_true, self.meta = rng, [], [], None, {}
        self.story = {"res": [], "dec": [], "par": []}

    def add(self, p4, kind, q=0, x0=0.0, y0=0.0, src="", stop=np.nan):
        self.rows.append(dict(E=p4[0], px=p4[1], py=p4[2], pz=p4[3], kind=kind, q=q, x0=x0, y0=y0, src=src, stop=stop))
        return len(self.rows) - 1

    def dec(self, parent, m1, m2):
        a, b = decay2(parent, m1, m2, self.rng)
        for p in (a, b):
            M = inv_mass(p)
            if M > 5:
                self.story["dec"].append((p.tolist(), label_of(M)))
        return a, b

    def df(self):
        return pd.DataFrame(self.rows)


def add_soft(evt, n, mean_pt=0.6, etamax=2.5):
    r = evt.rng
    if n < 1:
        return
    pt = r.gamma(2.0, mean_pt / 2.0, n) + 0.15
    eta, phi = r.uniform(-etamax, etamax, n), r.uniform(-np.pi, np.pi, n)
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    if n > 2:
        px, py = px - px.mean(), py - py.mean()
    E = np.sqrt(px**2 + py**2 + pz**2 + 0.1396**2)
    for i in range(n):
        q = int(r.choice([-1, 1])) if r.random() < 0.67 else 0
        evt.add(np.array([E[i], px[i], py[i], pz[i]]), "had" if q else "had0", q, src="UE")


def fragment(evt, p4, x0=0.0, y0=0.0, src="jet"):
    r = evt.rng
    px, py, pz = p4[1], p4[2], p4[3]
    P = math.sqrt(px * px + py * py + pz * pz)
    if P < 1.0:
        return
    evt.story["par"].append((list(map(float, p4)), src))
    n = 3 + r.poisson(1.6 * math.log(max(P, 3.0)))
    z = r.dirichlet(np.full(n, 0.8))
    d = np.array([px, py, pz]) / P
    a = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
    e1 = np.cross(d, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    for zi in z:
        kt = r.normal(0, 0.35, 2)
        v = zi * P * d + kt[0] * e1 + kt[1] * e2
        Ei = math.sqrt(float(v @ v) + 0.1396**2)
        q = int(r.choice([-1, 1])) if r.random() < 0.67 else 0
        evt.add(np.array([Ei, *v]), "had" if q else "had0", q, x0, y0, src)


def recoil(evt, pt, phi):
    if pt > 6:
        eta = float(np.clip(evt.rng.normal(0, 1.5), -2.5, 2.5))
        fragment(evt, p4_ptetaphim(pt, eta, phi + math.pi), src="ISR")


def lepton(evt, p4, flav=None, q=None, src="res"):
    r = evt.rng
    flav = flav or ("e" if r.random() < 0.5 else "mu")
    q = q if q is not None else int(r.choice([-1, 1]))
    return evt.add(p4, flav, q, src=src)


def resonance(evt, M, ptmean):
    r = evt.rng
    pt = float(r.gamma(2.0, ptmean / 2.0))
    y = float(np.clip(r.normal(0, 1.2), -2.4, 2.4))
    phi = float(r.uniform(-np.pi, np.pi))
    recoil(evt, pt, phi)
    par = parent4(M, pt, y, phi)
    evt.story["res"].append((par.tolist(), label_of(M)))
    return par


def sc_minbias(e, P):
    add_soft(e, e.rng.poisson(28) + 3)
    e.chain = ["p + p → yumuşak (düşük momentum transferli) çarpışma → çok sayıda düşük pT'li hadron"]


def sc_dijet(e, P):
    r = e.rng
    pt, phi = 45 + r.exponential(40), r.uniform(-np.pi, np.pi)
    for eta, ph in ((r.uniform(-2, 2), phi), (r.uniform(-2, 2), phi + math.pi)):
        fragment(e, p4_ptetaphim(pt, eta, ph), src="jet")
    add_soft(e, 25)
    e.chain = [f"q/g + q/g → 2 parton (pT̂ ≈ {pt:.0f} GeV) → hadronlaşma → 2 jet (geri geri)"]


def sc_W(e, P):
    M = bw(e.rng, M_W, G_W, 60, 100)
    par = resonance(e, M, 12)
    l, nu = e.dec(par, 0, 0)
    lepton(e, l)
    e.add(nu, "nu", src="res")
    add_soft(e, 25)
    e.M_true = None
    e.chain = [f"W → ℓ ν  (M_W = {M:.1f} GeV)", "nötrino dedektörde görünmez → büyük MET"]


def sc_Z(e, P):
    M = bw(e.rng, M_Z, G_Z, 70, 110)
    par = resonance(e, M, 12)
    a, b = e.dec(par, 0, 0)
    fl, q = ("e" if e.rng.random() < 0.5 else "mu"), int(e.rng.choice([-1, 1]))
    lepton(e, a, fl, q)
    lepton(e, b, fl, -q)
    add_soft(e, 25)
    e.M_true = M
    e.chain = [f"Z → {fl}⁺{fl}⁻  (M = {M:.2f} GeV)"]


def sc_Hgg(e, P):
    par = resonance(e, M_H, 30)
    a, b = e.dec(par, 0, 0)
    e.add(a, "gam", src="res")
    e.add(b, "gam", src="res")
    add_soft(e, 28)
    e.M_true = M_H
    e.chain = ["g g → H (gluon füzyonu, üst kuark döngüsü)", f"H → γ γ  (M = {M_H} GeV, BR ≈ 0,23 %)"]


def sc_H4l(e, P):
    r = e.rng
    par = resonance(e, M_H, 30)
    M1 = float(np.clip(r.normal(88, 4), 70, 100))
    M2 = float(r.uniform(12, max(13, M_H - M1 - 0.5)))
    z1, z2 = e.dec(par, M1, M2)
    for zz in (z1, z2):
        fl, q = ("e" if r.random() < 0.5 else "mu"), int(r.choice([-1, 1]))
        a, b = e.dec(zz, 0, 0)
        lepton(e, a, fl, q)
        lepton(e, b, fl, -q)
    add_soft(e, 28)
    e.M_true = M_H
    e.chain = ["H → Z Z*", f"Z (M={M1:.1f}) → ℓ⁺ℓ⁻ ;  Z* (M={M2:.1f}) → ℓ⁺ℓ⁻", "4 lepton → m₄ℓ = 125 GeV 'altın kanal'"]


def sc_ttbar(e, P):
    r = e.rng
    Mtt = 2 * M_T + 20 + float(r.gamma(2, 60))
    par = resonance(e, Mtt, 25)
    t1, t2 = e.dec(par, M_T, M_T)
    desc = []
    for t in (t1, t2):
        b, w = e.dec(t, M_B, bw(r, M_W, G_W, 70, 90))
        fragment(e, b, src="b-jet")
        if r.random() < 0.22:
            l, nu = e.dec(w, 0, 0)
            lepton(e, l, src="W")
            e.add(nu, "nu", src="W")
            desc.append("W → ℓν")
        else:
            q1, q2 = e.dec(w, 0, 0)
            fragment(e, q1, src="W-jet")
            fragment(e, q2, src="W-jet")
            desc.append("W → qq'")
    add_soft(e, 25)
    e.chain = [f"g g → t t̄  (M_tt = {Mtt:.0f} GeV)", "t → b W ;  " + " , ".join(desc)]


def sc_HH(e, P):
    r = e.rng
    Mhh = 260 + float(r.gamma(2, 60))
    par = resonance(e, Mhh, 20)
    h1, h2 = e.dec(par, M_H, M_H)
    b1, b2 = e.dec(h1, M_B, M_B)
    fragment(e, b1, src="b-jet")
    fragment(e, b2, src="b-jet")
    g1, g2 = e.dec(h2, 0, 0)
    e.add(g1, "gam", src="res")
    e.add(g2, "gam", src="res")
    add_soft(e, 28)
    e.M_true = M_H
    e.chain = [f"HH üretimi (M_HH = {Mhh:.0f} GeV) — Higgs öz-etkileşimini sınar", "H → b b̄ ;  H → γ γ  ('bbγγ' kanalı)"]


def sc_susy(e, P):
    r = e.rng
    mg, mx, mchi = P.get("mgl", 1800), 1000.0, P.get("mchi", 700)
    Mpair = 2 * mg + 40 + float(r.exponential(150))
    par = resonance(e, Mpair, 80)
    g1, g2 = e.dec(par, mg, mg)
    for g in (g1, g2):
        q, X = e.dec(g, 0, mx)
        fragment(e, q, src="jet")
        q2, chi = e.dec(X, 0, mchi)
        fragment(e, q2, src="jet")
        e.add(chi, "nu", src="LSP")
    add_soft(e, 25)
    e.chain = [f"g̃ g̃ üretimi (M = {mg} GeV, varsayımsal)", f"g̃ → q q̄ χ̃⁰₁ (LSP, M = {mchi} GeV)", "LSP etkileşmez → çok büyük MET + çok jet"]


def sc_Zp(e, P):
    r = e.rng
    m0 = P.get("mzp", 3000)
    M = bw(r, m0, 0.03 * m0, 0.7 * m0, 1.3 * m0)
    par = resonance(e, M, 60)
    a, b = e.dec(par, 0, 0)
    q = int(r.choice([-1, 1]))
    lepton(e, a, "mu", q)
    lepton(e, b, "mu", -q)
    add_soft(e, 25)
    e.M_true = M
    e.chain = [f"Z′ → μ⁺μ⁻ (M = {M:.0f} GeV, varsayımsal ağır ayar bozonu)", "çok yüksek pT'li müonlar: iz neredeyse düz"]


def sc_BH(e, P):
    r = e.rng
    M = P.get("mbh", 6000)
    n = int(r.poisson(7)) + 6
    q = rambo_massless(n, M, r)
    boost = parent4(M, float(r.gamma(2, 80)), float(r.normal(0, 1)), float(r.uniform(-np.pi, np.pi)))
    e.story["res"].append((boost.tolist(), "BH"))
    for p in q:
        p = boost_to_lab(p, boost)
        u = r.random()
        if u < 0.72:
            fragment(e, p, src="res")
        elif u < 0.84:
            lepton(e, p, src="res")
        elif u < 0.92:
            e.add(p, "gam", src="res")
        else:
            e.add(p, "nu", src="res")
    add_soft(e, 25)
    e.M_true = M
    e.chain = [f"Mikro kara delik (M = {M:.0f} GeV) — varsayımsal, gözlenmedi", f"Hawking buharlaşması → {n} nicelik, izotropik, 'demokratik' (jet:lepton:foton:ν ≈ 72:12:8:8)"]


def sc_LLP(e, P):
    r = e.rng
    mX, ctau = P.get("mllp", 500), P.get("ctau", 0.6)
    pt = 60 + float(r.gamma(2, 50))
    phi = float(r.uniform(-np.pi, np.pi))
    y = float(np.clip(r.normal(0, 0.8), -1.5, 1.5))
    par = parent4(mX, pt, y, phi)
    recoil(e, pt, phi)
    ptot = math.sqrt(par[1] ** 2 + par[2] ** 2 + par[3] ** 2)
    L = float(r.exponential(ptot / mX * ctau))
    Lxy = float(np.clip(L * pt / ptot, 0.05, 2.6))
    x0, y0 = Lxy * math.cos(phi), Lxy * math.sin(phi)
    e.add(par, "llp", 0, stop=Lxy, src="LLP")
    a, b = e.dec(par, 0, 0)
    fragment(e, a, x0, y0, src="res")
    fragment(e, b, x0, y0, src="res")
    add_soft(e, 25)
    e.meta["Lxy"] = Lxy
    e.M_true = mX
    e.chain = [f"Uzun ömürlü parçacık X (M = {mX} GeV, cτ = {ctau} m)", f"orijinden {Lxy:.2f} m uzakta bozunur → yer değiştirmiş vertex (displaced vertex)", "X → q q̄ : iki jet çarpışma noktasından değil, vertexten çıkar"]


def sc_mono(e, P):
    r = e.rng
    pt, phi, eta = 450 + float(r.exponential(150)), float(r.uniform(-np.pi, np.pi)), float(r.uniform(-1.5, 1.5))
    e.add(p4_ptetaphim(pt, eta, phi, 1500.0), "mono", 0, src="mono")
    recoil(e, pt, phi)
    add_soft(e, 25)
    e.chain = ["Dirac manyetik monopolü (g ≈ 68,5 e, varsayımsal)", "B alanı boyunca (z) ivmelenir → enine düzlemde DÜZ iz", "iyonlaşma ≈ 4700× MIP (çok parlak iz)"]


def sc_PbPb(e, P):
    add_soft(e, 700, mean_pt=0.75)
    e.chain = ["Pb + Pb (merkezî çarpışma): QGP oluşumu, ≈ 8000 yüklü parçacık", "(ekranda 700 parçacıklık örnek gösterilir)"]


SC = {
    "Minimum bias": dict(fn=sc_minbias, cat="Beklenen", sig=8.0e13, obs="gözlendi"),
    "QCD dijet (pT̂>50)": dict(fn=sc_dijet, cat="Beklenen", sig=1.5e9, obs="gözlendi"),
    "W → ℓν": dict(fn=sc_W, cat="Beklenen", sig=4.0e7, obs="gözlendi"),
    "Z → ℓℓ": dict(fn=sc_Z, cat="Beklenen", sig=3.8e6, obs="gözlendi"),
    "t t̄": dict(fn=sc_ttbar, cat="Beklenen", sig=8.3e5, obs="gözlendi"),
    "H → γγ": dict(fn=sc_Hgg, cat="Nadir", sig=125.0, obs="gözlendi (2012)"),
    "H → ZZ* → 4ℓ": dict(fn=sc_H4l, cat="Nadir", sig=6.8, obs="gözlendi (2012)"),
    "HH → bbγγ": dict(fn=sc_HH, cat="Nadir", sig=0.08, obs="henüz gözlenmedi (SM beklentisi)"),
    "SUSY gluino çifti": dict(fn=sc_susy, cat="Varsayımsal", sig=1.0, obs="gözlenmedi (σ model varsayımı)"),
    "Z′ → μμ": dict(fn=sc_Zp, cat="Varsayımsal", sig=1.0, obs="gözlenmedi (σ model varsayımı)"),
    "Uzun ömürlü parçacık": dict(fn=sc_LLP, cat="Varsayımsal", sig=None, obs="gözlenmedi (σ bilinmiyor)"),
    "Mikro kara delik": dict(fn=sc_BH, cat="Varsayımsal", sig=None, obs="gözlenmedi (σ bilinmiyor)"),
    "Manyetik monopol": dict(fn=sc_mono, cat="Varsayımsal", sig=None, obs="gözlenmedi (σ bilinmiyor)"),
    "Pb–Pb (QGP)": dict(fn=sc_PbPb, cat="Ağır iyon", sig=None, obs="gözlendi (ALICE vb.)"),
}


def generate(name, seed, P=None):
    rng = np.random.default_rng(int(seed))
    e = Evt(rng)
    SC[name]["fn"](e, P or {})
    return e


PY_SET = {
    "Minimum bias": ["SoftQCD:nonDiffractive = on"],
    "QCD dijet (pT̂>50)": ["HardQCD:all = on", "PhaseSpace:pTHatMin = 50"],
    "W → ℓν": ["WeakSingleBoson:ffbar2W = on", "24:onMode = off", "24:onIfAny = 11 13"],
    "Z → ℓℓ": ["WeakSingleBoson:ffbar2gmZ = on", "WeakZ0:gmZmode = 2", "23:onMode = off", "23:onIfAny = 11 13"],
    "t t̄": ["Top:gg2ttbar = on", "Top:qqbar2ttbar = on"],
    "H → γγ": ["HiggsSM:gg2H = on", "25:onMode = off", "25:onIfMatch = 22 22"],
}


def pythia_event(name, seed, sqrt_s=13600.0):
    try:
        try:
            import pythia8mc as pythia8
        except ImportError:
            import pythia8
    except Exception:
        return None
    if name not in PY_SET:
        return None
    py = pythia8.Pythia("", False)
    for s in ["Beams:eCM = %g" % sqrt_s, "Print:quiet = on", "Random:setSeed = on", "Random:seed = %d" % (int(seed) % 900000000 + 1),
              "PartonLevel:ISR = on"] + PY_SET[name]:
        py.readString(s)
    if not py.init():
        return None
    for _ in range(50):
        if py.next():
            break
    ev = py.event
    e = Evt(np.random.default_rng(int(seed)))
    for i in range(ev.size()):
        p = ev[i]
        if not p.isFinal():
            continue
        pid, apid = p.id(), abs(p.id())
        mom = abs(ev[p.mother1()].id()) if p.mother1() > 0 else 0
        pt = math.hypot(p.px(), p.py())
        if pt < 0.2 and apid not in (12, 14, 16):
            continue
        p4 = np.array([p.e(), p.px(), p.py(), p.pz()])
        if apid in (12, 14, 16):
            kind, q = "nu", 0
        elif apid in (11, 13) and mom < 100:
            kind, q = ("e" if apid == 11 else "mu"), (-1 if pid > 0 else 1)
        elif apid == 22 and mom < 100:
            kind, q = "gam", 0
        else:
            ch = p.charge()
            kind, q = ("had", int(round(ch))) if abs(ch) > 0.1 else ("had0", 0)
        if kind in ("had", "had0") and abs(eta_of(p4[1], p4[2], p4[3])) > 4.5:
            continue
        e.add(p4, kind, q, src="py8")
    e.chain = [f"Pythia8 ile gerçek olay: {name} (ISR/FSR, MPI, Lund hadronlaşması dahil)"]
    return e


def antikt(px, py, pz, E, R=0.4, ptmin=15.0):
    P = np.column_stack([E, px, py, pz]).astype(float)
    members = [[i] for i in range(len(P))]
    jets, jmem = [], []
    while len(P):
        pt2 = P[:, 1] ** 2 + P[:, 2] ** 2 + 1e-12
        y = 0.5 * np.log(np.maximum(P[:, 0] + P[:, 3], 1e-12) / np.maximum(P[:, 0] - P[:, 3], 1e-12))
        phi = np.arctan2(P[:, 2], P[:, 1])
        diB = 1.0 / pt2
        if len(P) > 1:
            dy = y[:, None] - y[None, :]
            dphi = np.abs(phi[:, None] - phi[None, :])
            dphi = np.minimum(dphi, 2 * np.pi - dphi)
            dij = np.minimum(diB[:, None], diB[None, :]) * (dy * dy + dphi * dphi) / (R * R)
            np.fill_diagonal(dij, np.inf)
            flat = int(np.argmin(dij))
            i, j = divmod(flat, len(P))
            dmin = dij[i, j]
        else:
            dmin = np.inf
        k = int(np.argmin(diB))
        if diB[k] <= dmin:
            jets.append(P[k].copy())
            jmem.append(members[k])
            P = np.delete(P, k, axis=0)
            members.pop(k)
        else:
            P[i] = P[i] + P[j]
            members[i] = members[i] + members[j]
            P = np.delete(P, j, axis=0)
            members.pop(j)
    rows, mem = [], []
    for p, m in zip(jets, jmem):
        pt = math.hypot(p[1], p[2])
        if pt >= ptmin:
            rows.append(dict(pt=pt, eta=float(np.arcsinh(p[3] / pt)), phi=math.atan2(p[2], p[1]), m=inv_mass(p), n=len(m)))
            mem.append(m)
    df = pd.DataFrame(rows, columns=["pt", "eta", "phi", "m", "n"])
    order = np.argsort(-df.pt.values) if len(df) else []
    return df.iloc[order].reset_index(drop=True), [mem[i] for i in order]


def lepton_iso(df, dR=0.3):
    vis = df[df.kind.isin(VIS)].copy()
    vis["pt"] = np.hypot(vis.px, vis.py)
    vis["eta"] = eta_of(vis.px, vis.py, vis.pz)
    vis["phi"] = np.arctan2(vis.py, vis.px)
    vis = vis[vis.pt > 0.5]
    out = {}
    for idx, r in vis[vis.kind.isin(["e", "mu", "gam"])].iterrows():
        d = vis.drop(index=idx)
        dphi = np.abs(d.phi - r.phi)
        dphi = np.minimum(dphi, 2 * np.pi - dphi)
        near = d[np.hypot(d.eta - r.eta, dphi) < dR]
        out[idx] = near.pt.sum() / r.pt
    return out


def analyse(df, R=0.4, jet_ptmin=20.0, do_jets=True, met_extra=(0.0, 0.0)):
    vis = df[df.kind.isin(VIS)].copy()
    vis["pt"] = np.hypot(vis.px, vis.py)
    vis["eta"] = eta_of(vis.px, vis.py, vis.pz)
    vis["phi"] = np.arctan2(vis.py, vis.px)
    mex, mey = -vis.px.sum() + met_extra[0], -vis.py.sum() + met_extra[1]
    res = dict(MET=math.hypot(mex, mey), MET_phi=math.atan2(mey, mex))
    cl = vis[vis.kind.isin(["had", "had0"]) & (vis.pt > 0.5) & (vis.eta.abs() < 4.5)].nlargest(200, "pt")
    res["jets"], res["jet_members"], res["cl_index"] = pd.DataFrame(columns=["pt", "eta", "phi", "m", "n"]), [], cl.index.values
    if do_jets and len(cl) > 1:
        j, m = antikt(cl.px.values, cl.py.values, cl.pz.values, cl.E.values, R, jet_ptmin)
        res["jets"], res["jet_members"] = j, m
    res["HT"] = float(res["jets"].pt.sum()) if len(res["jets"]) else 0.0
    lep = vis[vis.kind.isin(["e", "mu"]) & (vis.pt > 10)]
    res["leptons"] = lep[["kind", "q", "pt", "eta", "phi"]].sort_values("pt", ascending=False)
    gam = vis[(vis.kind == "gam") & (vis.pt > 10)]
    res["photons"] = gam[["pt", "eta", "phi"]].sort_values("pt", ascending=False)
    res["n_tracks"] = int(((vis.q != 0) & (vis.pt > 0.5)).sum())
    res["meff"] = res["HT"] + res["MET"]
    tag = vis[(vis.src == "res") & (vis.kind != "nu")]
    if len(tag) >= 2:
        s = tag[["E", "px", "py", "pz"]].sum().values
        res["M_rec"] = inv_mass(s)
    else:
        res["M_rec"] = None
    if len(res["leptons"]) and res["MET"] > 20:
        l = res["leptons"].iloc[0]
        res["mT"] = math.sqrt(max(2 * l.pt * res["MET"] * (1 - math.cos(l.phi - res["MET_phi"])), 0))
    else:
        res["mT"] = None
    return res


def quick_features(df):
    vis = df[df.kind.isin(VIS)]
    pt = np.hypot(vis.px, vis.py)
    eta = eta_of(vis.px, vis.py, vis.pz)
    phi = np.arctan2(vis.py, vis.px)
    mex, mey = -vis.px.sum(), -vis.py.sum()
    iso = lepton_iso(df)
    lp = [(pt[i], iso.get(i, 9.9)) for i in vis.index[(vis.kind.isin(["e", "mu"])) & (np.abs(eta) < 2.5)]]
    gp = sorted([pt[i] for i in vis.index[(vis.kind == "gam") & (np.abs(eta) < 2.5)]], reverse=True)
    had = (vis.kind.isin(["had", "had0", "gam"])) & (pt > 1) & (np.abs(eta) < 2.5)
    return dict(
        lep=max([p for p, _ in lp], default=0.0),
        lep_iso=max([p for p, i in lp if i < 0.15], default=0.0),
        g1=gp[0] if gp else 0.0,
        g2=gp[1] if len(gp) > 1 else 0.0,
        HT=float(pt[had].sum()),
        MET=math.hypot(mex, mey),
    )


DET = {
    "İdeal (smear yok)": None,
    "ATLAS/CMS benzeri": dict(a_em=0.10, b_em=0.007, c_em=0.3, a_mu=0.015, b_mu=1.2e-4, a_h=0.50, b_h=0.03,
                              eff_e=0.85, eff_g=0.90, eff_mu=0.95, eff_trk=0.95),
    "Düşük kalite (×2,5)": dict(a_em=0.25, b_em=0.0175, c_em=0.75, a_mu=0.0375, b_mu=3.0e-4, a_h=1.25, b_h=0.075,
                                eff_e=0.65, eff_g=0.70, eff_mu=0.80, eff_trk=0.80),
}


def sig_em(E, cfg):
    E = np.maximum(E, 0.1)
    return np.sqrt((cfg["a_em"] / np.sqrt(E)) ** 2 + cfg["b_em"] ** 2 + (cfg["c_em"] / E) ** 2)


def sig_mu(pt, cfg):
    return np.sqrt(cfg["a_mu"] ** 2 + (cfg["b_mu"] * pt) ** 2)


def sig_had(E, cfg):
    return np.sqrt((cfg["a_h"] / np.sqrt(np.maximum(E, 0.5))) ** 2 + cfg["b_h"] ** 2)


def acc_em(eta):
    a = np.abs(eta)
    return (a < 2.47) & ~((a > 1.37) & (a < 1.52))


def eff_id(pt, eff_max):
    return eff_max * (1 - 0.4 * np.exp(-np.asarray(pt, float) / 20.0))


def detector_sim(df, cfg, seed=0):
    if cfg is None or len(df) == 0:
        return df.copy(), (0.0, 0.0)
    rng = np.random.default_rng(int(seed) + 12345)
    d = df.copy().reset_index(drop=True)
    n = len(d)
    px, py, pz, E = d.px.values.copy(), d.py.values.copy(), d.pz.values.copy(), d.E.values.copy()
    kind = d.kind.values.astype(object)
    pt = np.hypot(px, py)
    eta = np.arcsinh(pz / np.maximum(pt, 1e-9))
    ae = np.abs(eta)
    em, mu, chg = np.isin(kind, ["e", "gam"]), kind == "mu", kind == "had"
    neu = kind == "had0"
    keep = np.ones(n, bool)
    keep &= ~em | (acc_em(eta) & (rng.random(n) < np.where(kind == "e", eff_id(pt, cfg["eff_e"]), eff_id(pt, cfg["eff_g"]))))
    keep &= ~mu | ((ae < 2.7) & (rng.random(n) < cfg["eff_mu"]))
    tracked = chg & (ae < 2.5) & (pt > 0.5) & (rng.random(n) < cfg["eff_trk"])
    lost = chg & ~tracked
    kind[lost] = "had0"
    d.loc[lost, "q"] = 0
    keep &= ~(chg | neu) | (ae < 4.9)
    sig = np.where(em, sig_em(E, cfg), np.where(mu, sig_mu(pt, cfg), np.where(chg | neu, sig_had(E, cfg), 0.0)))
    f = np.clip(1 + sig * rng.normal(size=n), 0.05, None)
    dphi = np.where(em | mu, 0.001, 0.005) * rng.normal(size=n)
    m2 = np.maximum(E**2 - px**2 - py**2 - pz**2, 0)
    c_, s_ = np.cos(dphi), np.sin(dphi)
    npx, npy = f * (px * c_ - py * s_), f * (px * s_ + py * c_)
    npz = f * pz
    invis = np.isin(kind, ["nu", "llp"])
    d["px"], d["py"], d["pz"] = np.where(invis, px, npx), np.where(invis, py, npy), np.where(invis, pz, npz)
    d["E"] = np.where(invis, E, np.sqrt(d.px**2 + d.py**2 + d.pz**2 + m2))
    d["kind"] = kind
    d = d[keep].reset_index(drop=True)
    HT = float(np.hypot(d.px, d.py)[d.kind.isin(VIS)].sum())
    sm = (cfg["a_h"] / 0.5) * 0.5 * math.sqrt(max(HT, 1.0))
    return d, (float(rng.normal(0, sm)), float(rng.normal(0, sm)))


def calo_towers(df, d=0.1, etamax=2.5):
    vis = df[df.kind.isin(VIS) & (df.kind != "mu")]
    pt = np.hypot(vis.px, vis.py).values
    eta = eta_of(vis.px, vis.py, vis.pz).values
    phi = np.arctan2(vis.py, vis.px).values
    fr = np.where(vis.kind.isin(["e", "gam"]), 1.0, np.where(vis.kind == "had0", 0.8, 0.3))
    ne, nph = int(2 * etamax / d), int(2 * np.pi / d)
    rng_ = [[-etamax, etamax], [-np.pi, np.pi]]
    Hem = np.histogram2d(eta, phi, bins=[ne, nph], range=rng_, weights=pt * fr)[0]
    Hhad = np.histogram2d(eta, phi, bins=[ne, nph], range=rng_, weights=pt * (1 - fr))[0]
    ec = -etamax + d * (np.arange(ne) + 0.5)
    pc = -np.pi + d * (np.arange(nph) + 0.5)
    return ec, pc, Hem, Hhad


def build_paths(df, B=3.8, N=40, s_max=3.6, ds=0.02, max_had=260):
    d = df[df.kind.isin(["had", "e", "mu", "gam", "mono", "llp"])].copy()
    d["pt"] = np.hypot(d.px, d.py)
    keep = pd.concat([d[d.kind != "had"], d[d.kind == "had"].nlargest(max_had, "pt")])
    keep = keep[(keep.pt > 0.4) | (keep.kind == "llp")]
    s = np.arange(0, s_max + ds, ds)
    stops = {"had": 2.9, "e": 1.8, "gam": 1.8, "mu": 3.3, "mono": 3.3}
    zstops = {"had": 5.4, "e": 3.7, "gam": 3.7, "mu": 6.0, "mono": 6.0, "llp": 6.0}
    recs, X, Y, Z = [], [], [], []
    for r in keep.itertuples():
        phi0 = math.atan2(r.py, r.px)
        r0 = math.hypot(r.x0, r.y0)
        rs = float(r.stop) if r.kind == "llp" else max(stops[r.kind], r0 + 0.2)
        sh = r.pz / max(r.pt, 1e-9)
        kap = r.q * 0.3 * B / r.pt if (r.q != 0 and r.kind in ("had", "e", "mu")) else 0.0
        phi = phi0 - kap * s
        x = np.concatenate([[r.x0], r.x0 + np.cumsum(np.cos(phi)) * ds])
        y = np.concatenate([[r.y0], r.y0 + np.cumsum(np.sin(phi)) * ds])
        z = np.concatenate([[0.0], s[: len(x) - 1] * 0 + np.arange(1, len(x)) * ds * sh]) if len(x) > 1 else np.zeros(1)
        out = np.where((np.hypot(x, y) > rs) | (np.abs(z) > zstops[r.kind]))[0]
        k = out[0] + 1 if len(out) else len(x)
        x, y, z = x[:k], y[:k], z[:k]
        fx, fy, fz = np.zeros(N), np.zeros(N), np.zeros(N)
        for f in range(N):
            sf = f * s_max / (N - 1) - r0
            ix = 0 if sf <= 0 else min(int(sf / ds), len(x) - 1)
            fx[f], fy[f], fz[f] = x[ix], y[ix], z[ix]
        recs.append(dict(kind=r.kind, pt=r.pt, x=x, y=y, z=z, row=r.Index, src=r.src))
        X.append(fx)
        Y.append(fy)
        Z.append(fz)
    return recs, np.array(X), np.array(Y), np.array(Z)


def pileup_crossing(mu, rng, sigma_z=45.0, tail=2e-3):
    n_pu = rng.poisson(mu)
    z_hard = rng.normal(0, sigma_z)
    z = np.concatenate([[z_hard], rng.normal(0, sigma_z, n_pu)])
    sp = np.zeros(len(z))
    ntr = np.zeros(len(z), int)
    for i in range(len(z)):
        k = rng.poisson(14)
        pt = rng.gamma(2.0, 0.4, k) + 0.4
        if i == 0:
            kh = rng.poisson(12) + 4
            pt = np.concatenate([pt, rng.exponential(22.0, kh) + 3])
            k += kh
        elif rng.random() < tail:
            pt = np.concatenate([pt, rng.exponential(15.0, 6) + 20])
            k += 6
        sp[i], ntr[i] = float((pt**2).sum()), k
    return z, sp, ntr


def pick_hard_vertex(z, sp, delta):
    order = np.argsort(z)
    zs, ss = z[order], sp[order]
    ids = np.concatenate([[0], np.cumsum(np.diff(zs) > delta)])
    tot = np.bincount(ids, weights=ss)
    best = int(np.argmax(tot))
    hard_cluster = ids[np.where(order == 0)[0][0]]
    return best == hard_cluster


def vertex_efficiency(mus, delta, n_trials=120, seed=3):
    rng = np.random.default_rng(seed)
    eff = []
    for mu in mus:
        ok = 0
        for _ in range(n_trials):
            z, sp, _ = pileup_crossing(mu, rng)
            ok += pick_hard_vertex(z, sp, delta)
        eff.append(ok / n_trials)
    return np.array(eff)


MAT = {
    "Silisyum": dict(ZA=0.49848, I=173e-6, rho=2.329, X0=9.37, Ec=40.2, lam=46.5, Cb=4.4351, x0=0.2014, x1=2.8715, a=0.1492, m=3.2546),
    "Demir": dict(ZA=0.46556, I=286e-6, rho=7.874, X0=1.757, Ec=21.7, lam=16.8, Cb=4.2911, x0=-0.0012, x1=3.1531, a=0.1468, m=2.9632),
    "Kurşun": dict(ZA=0.39575, I=823e-6, rho=11.35, X0=0.5612, Ec=7.43, lam=17.6, Cb=6.2018, x0=0.3776, x1=3.8073, a=0.0936, m=3.1608),
    "Sıvı argon": dict(ZA=0.45059, I=188e-6, rho=1.396, X0=14.0, Ec=32.0, lam=85.7, Cb=5.2146, x0=0.2, x1=3.0, a=0.19559, m=3.0),
}
PART = {"müon": 0.10566, "pion": 0.13957, "kaon": 0.49368, "proton": 0.93827}
K_BB, M_E = 0.307075, 0.51099895


def density_delta(bg, mt):
    x = np.log10(np.maximum(bg, 1e-6))
    d = np.where(x >= mt["x1"], 2 * np.log(10) * x - mt["Cb"], 0.0)
    mid = (x >= mt["x0"]) & (x < mt["x1"])
    d = np.where(mid, 2 * np.log(10) * x - mt["Cb"] + mt["a"] * np.abs(mt["x1"] - x) ** mt["m"], d)
    return np.maximum(d, 0.0)


def bethe_bloch(p, M, mt):
    p = np.asarray(p, float)
    bg = p / M
    g2 = 1 + bg**2
    b2 = bg**2 / g2
    Wmax = 2 * M_E * bg**2 / (1 + 2 * np.sqrt(g2) * (M_E / 1000) / M + ((M_E / 1000) / M) ** 2)
    arg = 2 * M_E * bg**2 * Wmax / mt["I"] ** 2
    val = K_BB * mt["ZA"] / b2 * (0.5 * np.log(np.maximum(arg, 1e-9)) - b2 - density_delta(bg, mt) / 2)
    return np.where(bg > 0.1, np.maximum(val, 0), np.nan)


def landau_layers(p0, M, mt, thick_cm, n_layers, rng):
    p, rows = p0, []
    for i in range(n_layers):
        bg = p / M
        b2 = bg**2 / (1 + bg**2)
        xg = thick_cm * mt["rho"]
        xi = 0.5 * K_BB * mt["ZA"] * xg / b2
        dl = float(density_delta(bg, mt))
        mpv = xi * (math.log(2 * M_E * bg**2 / mt["I"]) + math.log(xi / mt["I"]) + 0.2 - b2 - dl)
        z = rng.normal()
        dE = max(mpv + xi * (-math.log(z * z + 1e-12)) * 1.0, 0.05 * mpv)
        dE = min(dE, 0.5 * p * 1000)
        E = math.sqrt(p * p + M * M) - dE / 1000.0
        p_new = math.sqrt(max(E * E - M * M, 1e-12))
        rows.append(dict(katman=i + 1, dE_keV=dE * 1000, p_GeV=p_new))
        p = p_new
    return pd.DataFrame(rows)


def landau_samples(p, M, mt, thick_cm, n, rng):
    bg = p / M
    b2 = bg**2 / (1 + bg**2)
    xi = 0.5 * K_BB * mt["ZA"] * thick_cm * mt["rho"] / b2
    dl = float(density_delta(bg, mt))
    mpv = xi * (math.log(2 * M_E * bg**2 / mt["I"]) + math.log(xi / mt["I"]) + 0.2 - b2 - dl)
    z = rng.normal(size=n)
    dE = np.maximum(mpv + xi * (-np.log(z * z + 1e-12)), 0.05 * mpv)
    return dE * 1000.0, mpv * 1000.0


def shower_profile(E0, mt, kind, t):
    if kind == "EM":
        b = 0.5
        tmax = max(math.log(E0 * 1000 / mt["Ec"]) - 0.5, 0.5)
    else:
        b = 0.4
        tmax = 0.2 * math.log(max(E0, 1.0)) + 0.7
    a = 1 + b * tmax
    t = np.asarray(t, float)
    pdf = np.where(t > 0, b * (b * t) ** (a - 1) * np.exp(-b * t - math.lgamma(a)), 0.0)
    return E0 * pdf, tmax


def glauber(n_ev, seed=2, sigma_nn_mb=67.6, A=208, R=6.62, a=0.546, bmax=20.0):
    rng = np.random.default_rng(seed)
    d2 = sigma_nn_mb * 0.1 / math.pi
    rmax = 15.0

    def nucleus(n):
        out = []
        need = n * A
        while sum(len(o) for o in out) < need:
            r = rng.uniform(0, rmax, 12000)
            keep = rng.uniform(0, 1, 12000) * 1.0 < 1 / (1 + np.exp((r - R) / a))
            keep &= rng.uniform(0, 1, 12000) < (r / rmax) ** 2
            out.append(r[keep])
        r = np.concatenate(out)[:need].reshape(n, A)
        c, ph = rng.uniform(-1, 1, (n, A)), rng.uniform(0, 2 * np.pi, (n, A))
        s = np.sqrt(1 - c**2)
        return np.stack([r * s * np.cos(ph), r * s * np.sin(ph), r * c], axis=-1)

    NA, NB = nucleus(n_ev), nucleus(n_ev)
    b = np.sqrt(rng.uniform(0, 1, n_ev)) * bmax
    res = []
    for i in range(n_ev):
        a_ = NA[i].copy()
        b_ = NB[i].copy()
        a_[:, 0] += b[i] / 2
        b_[:, 0] -= b[i] / 2
        D = (a_[:, None, 0] - b_[None, :, 0]) ** 2 + (a_[:, None, 1] - b_[None, :, 1]) ** 2
        hit = D < d2
        pa, pb = hit.any(axis=1), hit.any(axis=0)
        npart = int(pa.sum() + pb.sum())
        if npart < 2:
            res.append((i, b[i], 0, 0, 0.0))
            continue
        xs = np.concatenate([a_[pa, 0], b_[pb, 0]])
        ys = np.concatenate([a_[pa, 1], b_[pb, 1]])
        xs, ys = xs - xs.mean(), ys - ys.mean()
        sx, sy, sxy = (xs**2).mean(), (ys**2).mean(), (xs * ys).mean()
        eps = math.sqrt((sy - sx) ** 2 + 4 * sxy**2) / (sx + sy)
        res.append((i, b[i], npart, int(hit.sum()), eps))
    out = pd.DataFrame(res, columns=["ev", "b", "Npart", "Ncoll", "eps2"])
    return out, (NA, NB)


def glauber_detail(NA_i, NB_i, b, sigma_nn_mb=67.6):
    d2 = sigma_nn_mb * 0.1 / math.pi
    a_, b_ = NA_i.copy(), NB_i.copy()
    a_[:, 0] += b / 2
    b_[:, 0] -= b / 2
    D = (a_[:, None, 0] - b_[None, :, 0]) ** 2 + (a_[:, None, 1] - b_[None, :, 1]) ** 2
    hit = D < d2
    return a_, b_, hit.any(axis=1), hit.any(axis=0)


def centrality_table(g, edges=(0, 5, 10, 20, 30, 40, 50, 60, 70, 80)):
    g = g[g.Npart > 0].sort_values("Npart", ascending=False).reset_index(drop=True)
    n = len(g)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = g.iloc[int(n * lo / 100): int(n * hi / 100)]
        if len(s):
            rows.append(dict(sınıf=f"{lo}–{hi} %", b_fm=s.b.mean(), Npart=s.Npart.mean(), Ncoll=s.Ncoll.mean(), eps2=s.eps2.mean(),
                             dNch_deta=10.1 * s.Npart.mean() / 2))
    return pd.DataFrame(rows), g


def ml_dataset(n, seed=0):
    rng = np.random.default_rng(seed)
    ns = n // 2
    rows = []
    for _ in range(ns):
        pt = float(rng.gamma(2, 15))
        par = parent4(M_H, pt, float(rng.normal(0, 1.2)), 0.0)
        a, b = decay2(par, 0, 0, rng)
        rows.append(_gg_features(a, b, rng.exponential(0.8), rng.exponential(0.8), 1))
    for _ in range(n - ns):
        fake = rng.random() < 0.6
        pt1, pt2 = 28 + rng.exponential(14), 22 + rng.exponential(10)
        e1, e2 = rng.normal(0, 1.2), rng.normal(0, 1.2)
        dphi = np.pi - abs(rng.normal(0, 1.3)) if rng.random() < 0.5 else rng.uniform(0, np.pi)
        a, b = p4_ptetaphim(pt1, e1, 0.0), p4_ptetaphim(pt2, e2, dphi)
        iso = (rng.exponential(3.5) if fake else rng.exponential(0.8), rng.exponential(3.5) if fake else rng.exponential(0.8))
        rows.append(_gg_features(a, b, iso[0], iso[1], 0))
    return pd.DataFrame(rows)


def _gg_features(a, b, iso1, iso2, y):
    pt1, pt2 = math.hypot(a[1], a[2]), math.hypot(b[1], b[2])
    if pt2 > pt1:
        pt1, pt2, iso1, iso2 = pt2, pt1, iso2, iso1
        a, b = b, a
    e1, e2 = math.asinh(a[3] / max(math.hypot(a[1], a[2]), 1e-9)), math.asinh(b[3] / max(math.hypot(b[1], b[2]), 1e-9))
    dphi = abs(math.atan2(a[2], a[1]) - math.atan2(b[2], b[1]))
    dphi = min(dphi, 2 * math.pi - dphi)
    return dict(pT1=pt1, pT2=pt2, dEta=abs(e1 - e2), dPhi=dphi, iso1=iso1, iso2=iso2, m=inv_mass(a + b), y=y)


def fill_model(L0=2.0e34, tau_h=12.0, L_target=2.0e34, ta_h=3.0, horizon=24.0, n=300):
    t = np.linspace(0, horizon, n)
    Lnat = 2.4e34 * 1.0 / (1 + t / tau_h) ** 2 * (L0 / 2.0e34)
    L = np.minimum(Lnat, L_target)
    dt = t[1] - t[0]
    cum = np.cumsum(L) * dt * 3600 * 1e-39 / 1e0
    avg = cum / (t + ta_h)
    k = int(np.argmax(avg))
    return t, L, cum, avg, k


def quench_model(n_mag=154, j0=77, protect=True, n_frames=40, t_end=3.0, L_mag=14.3, v=20.0):
    t = np.linspace(0, t_end, n_frames)
    idx = np.arange(n_mag)
    T0, Tpk = 1.9, (180.0 if protect else 420.0)
    out = []
    for tt in t:
        if protect:
            ta = np.where(idx == j0, 0.0, 0.25 + np.abs(idx - j0) * 0.012)
        else:
            ta = np.abs(idx - j0) * L_mag / v
        x = np.clip((tt - ta) / 0.35, 0, 1)
        s = x * x * (3 - 2 * x)
        out.append(T0 + (Tpk - T0) * s)
    return t, np.array(out)


HIGGS_BR = {"b b̄": 58.2, "W W*": 21.4, "g g": 8.2, "τ τ": 6.3, "c c̄": 2.9, "Z Z*": 2.6, "γ γ": 0.227, "Z γ": 0.153, "μ μ": 0.022}
HIGGS_PROD = {"gg → H (ggF)": 48.6, "VBF": 3.78, "WH": 1.37, "ZH": 0.88, "t t̄ H": 0.51, "b b̄ H": 0.49}


def erf_np(x):
    x = np.asarray(x, float)
    s, x = np.sign(x), np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-x * x)
    return s * y


def gauss_bins(edges, mean, sig):
    z = (np.asarray(edges) - mean) / (sig * math.sqrt(2))
    c = 0.5 * (1 + erf_np(z))
    return np.diff(c)


def nelder_mead(f, x0, step=0.2, maxit=900, tol=1e-11):
    x0 = np.asarray(x0, float)
    n = len(x0)
    for rep in range(3):
        sim = np.vstack([x0] + [x0 + step * np.eye(n)[i] for i in range(n)])
        fs = np.array([f(x) for x in sim])
        for _ in range(maxit):
            o = np.argsort(fs)
            sim, fs = sim[o], fs[o]
            if abs(fs[-1] - fs[0]) < tol:
                break
            c = sim[:-1].mean(axis=0)
            xr = c + (c - sim[-1])
            fr = f(xr)
            if fr < fs[0]:
                xe = c + 2 * (c - sim[-1])
                fe = f(xe)
                sim[-1], fs[-1] = (xe, fe) if fe < fr else (xr, fr)
            elif fr < fs[-2]:
                sim[-1], fs[-1] = xr, fr
            else:
                xc = c + 0.5 * (sim[-1] - c) if fr >= fs[-1] else c + 0.5 * (xr - c)
                fc = f(xc)
                if fc < min(fr, fs[-1]):
                    sim[-1], fs[-1] = xc, fc
                else:
                    sim[1:] = sim[0] + 0.5 * (sim[1:] - sim[0])
                    fs[1:] = [f(x) for x in sim[1:]]
        o = np.argsort(fs)
        x0, step = sim[o][0], step * 0.4
    return x0, float(fs[o][0])


PNAMES = ["mu", "lnNb", "k1", "k2", "a", "b"]


class SBModel:

    def __init__(self, edges, S, m0, res, sc_unc=0.003, res_unc=0.10):
        self.edges, self.S, self.m0, self.res, self.sc_unc, self.res_unc = np.asarray(edges, float), S, m0, res, sc_unc, res_unc
        self.ctr = 0.5 * (self.edges[1:] + self.edges[:-1])
        self.x = (self.ctr - self.edges[0]) / (self.edges[-1] - self.edges[0])

    def sig(self, a=0.0, b=0.0):
        return self.S * gauss_bins(self.edges, self.m0 * (1 + self.sc_unc * a), self.res * (1 + self.res_unc * b))

    def bkg(self, lnNb, k1, k2):
        v = np.exp(-k1 * self.x - k2 * self.x**2)
        return math.exp(lnNb) * v / v.sum()

    def nu(self, p):
        return p["mu"] * self.sig(p["a"], p["b"]) + self.bkg(p["lnNb"], p["k1"], p["k2"])

    def nll(self, n, p):
        v = np.maximum(self.nu(p), 1e-9)
        return float(np.sum(v - n * np.log(v)) + 0.5 * (p["a"] ** 2 + p["b"] ** 2))

    def fit(self, n, free, fixed=None):
        n = np.asarray(n, float)
        base = dict(mu=1.0, lnNb=math.log(max(n.sum() - self.S, 10.0)), k1=2.0, k2=0.0, a=0.0, b=0.0)
        try:
            base["k1"] = float(np.clip(-np.polyfit(self.x, np.log(n + 1.0), 1)[0], -2, 12))
        except Exception:
            pass
        base.update(fixed or {})

        def f(v):
            p = dict(base)
            for nm, val in zip(free, v):
                p[nm] = float(val)
            return self.nll(n, p)

        x0 = [base[nm] for nm in free]
        xb, fb = nelder_mead(f, x0)
        p = dict(base)
        for nm, val in zip(free, xb):
            p[nm] = float(val)
        return p, fb

    def q0(self, n, free):
        pb, fb = self.fit(n, free)
        fixed0 = {"mu": 0.0, "a": 0.0, "b": 0.0}
        f0 = [x for x in free if x not in fixed0]
        _, f_0 = self.fit(n, f0, fixed0)
        return (max(2 * (f_0 - fb), 0.0) if pb["mu"] > 0 else 0.0), pb

    def scan(self, n, free, mus):
        pb, fb = self.fit(n, free)
        out = []
        for m in mus:
            fr = [x for x in free if x != "mu"]
            _, fm = self.fit(n, fr, {"mu": float(m)})
            out.append(max(2 * (fm - fb), 0.0))
        return np.array(out), pb


def asimov_z(model, true_p, free):
    n = model.nu(true_p)
    q, _ = model.q0(n, free)
    return math.sqrt(q)


def synth_gamgam(n_sig, n_bkg, seed=0, cfg=None, mu_scale=1.0, shift=0.0):
    rng = np.random.default_rng(seed)
    cfg = cfg or DET["ATLAS/CMS benzeri"]
    ev = {"photon_pt": [], "photon_eta": [], "photon_phi": [], "photon_isTightID": [], "photon_ptcone30": []}

    def push(pts, etas, phis, tight, cone):
        ev["photon_pt"].append(np.array(pts) * 1000.0)
        ev["photon_eta"].append(np.array(etas))
        ev["photon_phi"].append(np.array(phis))
        ev["photon_isTightID"].append(np.array(tight, bool))
        ev["photon_ptcone30"].append(np.array(cone) * 1000.0)

    for _ in range(int(n_sig)):
        par = parent4(M_H + shift, float(rng.gamma(2, 15)), float(rng.normal(0, 1.2)), float(rng.uniform(-3.1, 3.1)))
        a, b = decay2(par, 0, 0, rng)
        ps = []
        for p in (a, b):
            pt = math.hypot(p[1], p[2])
            f = 1 + float(sig_em(p[0], cfg)) * rng.normal()
            ps.append((pt * f, math.asinh(p[3] / pt), math.atan2(p[2], p[1]), rng.random() < 0.88, abs(rng.exponential(0.8))))
        push(*zip(*ps))
    for i in range(int(n_bkg)):
        fake = rng.random() < 0.55
        pt1, pt2 = 30 + rng.exponential(16), 24 + rng.exponential(9)
        e1, e2 = rng.normal(0, 1.25), rng.normal(0, 1.25)
        dphi = math.pi - abs(rng.normal(0, 1.3)) if rng.random() < 0.5 else rng.uniform(0, math.pi)
        f1, f2 = 1 + float(sig_em(pt1 * math.cosh(e1), cfg)) * rng.normal(), 1 + float(sig_em(pt2 * math.cosh(e2), cfg)) * rng.normal()
        tight = (rng.random() < (0.45 if fake else 0.88), rng.random() < (0.45 if fake else 0.88))
        cone = (rng.exponential(3.0 if fake else 0.8), rng.exponential(3.0 if fake else 0.8))
        push((pt1 * f1, pt2 * f2), (e1, e2), (0.0, dphi), tight, cone)
    for _ in range(int((n_sig + n_bkg) * 0.25)):
        push((25 + rng.exponential(15),), (rng.normal(0, 1.3),), (rng.uniform(-3, 3),), (True,), (rng.exponential(1.0),))
    order = rng.permutation(len(ev["photon_pt"]))
    return {k: [v[i] for i in order] for k, v in ev.items()}


def select_gamgam(ev, cfg, unit=1000.0):
    rows, masses = [], []
    n0 = len(ev["photon_pt"])
    cnt = dict(ge2=0, tight=0, acc=0, iso=0, pt=0, rel=0, win=0)
    has_t = ev.get("photon_isTightID") is not None
    has_i = ev.get("photon_ptcone30") is not None
    for k in range(n0):
        pt = np.asarray(ev["photon_pt"][k], float) / unit
        eta, phi = np.asarray(ev["photon_eta"][k], float), np.asarray(ev["photon_phi"][k], float)
        if len(pt) < 2:
            continue
        cnt["ge2"] += 1
        m = np.ones(len(pt), bool)
        if cfg["tight"] and has_t:
            m &= np.asarray(ev["photon_isTightID"][k], bool)
        if m.sum() < 2:
            continue
        cnt["tight"] += 1
        a = np.abs(eta)
        m &= (a < 2.37) & ~((a > 1.37) & (a < 1.52))
        if m.sum() < 2:
            continue
        cnt["acc"] += 1
        if cfg["iso"] is not None and has_i:
            m &= (np.asarray(ev["photon_ptcone30"][k], float) / unit) / np.maximum(pt, 1e-6) < cfg["iso"]
        if m.sum() < 2:
            continue
        cnt["iso"] += 1
        idx = np.where(m)[0]
        idx = idx[np.argsort(-pt[idx])][:2]
        i, j = idx
        if not (pt[i] > cfg["pt1"] and pt[j] > cfg["pt2"]):
            continue
        cnt["pt"] += 1
        mgg = math.sqrt(max(2 * pt[i] * pt[j] * (math.cosh(eta[i] - eta[j]) - math.cos(phi[i] - phi[j])), 0))
        if cfg["rel"] and not (pt[i] / mgg > 0.35 and pt[j] / mgg > 0.25):
            continue
        cnt["rel"] += 1
        masses.append(mgg)
        if cfg["lo"] < mgg < cfg["hi"]:
            cnt["win"] += 1
    flow = [("Tüm olaylar", n0), ("≥ 2 foton", cnt["ge2"]), ("tight kimlik" if cfg["tight"] else "tight kimlik (kapalı)", cnt["tight"]),
            ("kabul |η|<2,37 (crack dışı)", cnt["acc"]), ("izolasyon" if cfg["iso"] is not None else "izolasyon (kapalı)", cnt["iso"]),
            (f"pT1>{cfg['pt1']:.0f}, pT2>{cfg['pt2']:.0f} GeV", cnt["pt"]), ("pT/mγγ kesimi" if cfg["rel"] else "pT/mγγ (kapalı)", cnt["rel"]),
            (f"{cfg['lo']:.0f} < mγγ < {cfg['hi']:.0f} GeV", cnt["win"])]
    cf = pd.DataFrame(flow, columns=["kesim", "olay"])
    cf["verim (önceki adıma göre)"] = [1.0] + [cf.olay[i] / cf.olay[i - 1] if cf.olay[i - 1] else 0 for i in range(1, len(cf))]
    return cf, np.array(masses)


def read_root_gamgam(path, tree, br, max_events=60000):
    import uproot
    t = uproot.open(path)[tree]
    names = [v for v in br.values() if v]
    arr = t.arrays(names, library="np", entry_stop=max_events)
    ev = {"photon_pt": list(arr[br["pt"]]), "photon_eta": list(arr[br["eta"]]), "photon_phi": list(arr[br["phi"]]),
          "photon_isTightID": list(arr[br["tight"]]) if br.get("tight") else None,
          "photon_ptcone30": list(arr[br["cone"]]) if br.get("cone") else None}
    return ev


def pair_sample(chan, n, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        M = bw(rng, M_Z, G_Z, 70, 110) if chan == "Z" else M_H
        par = parent4(M, float(rng.gamma(2, 15)), float(np.clip(rng.normal(0, 1.2), -2.4, 2.4)), 0.0)
        a, b = decay2(par, 0, 0, rng)
        pa, pb = math.hypot(a[1], a[2]), math.hypot(b[1], b[2])
        rows.append((M, a[0], b[0], pa, pb, math.asinh(a[3] / pa), math.asinh(b[3] / pb)))
    d = pd.DataFrame(rows, columns=["m", "E1", "E2", "pt1", "pt2", "eta1", "eta2"])
    rz = np.random.default_rng(seed + 1)
    d["z1"], d["z2"], d["u1"], d["u2"] = rz.normal(size=n), rz.normal(size=n), rz.random(n), rz.random(n)
    return d


def pair_reco(d, chan, cfg, scale=1.0):
    if cfg is None:
        return d.m.values.copy(), np.ones(len(d), bool)
    if chan == "Z":
        s1, s2 = sig_mu(d.pt1.values, cfg), sig_mu(d.pt2.values, cfg)
        ok = (np.abs(d.eta1) < 2.7) & (np.abs(d.eta2) < 2.7) & (d.u1 < cfg["eff_mu"]) & (d.u2 < cfg["eff_mu"])
    else:
        s1, s2 = sig_em(d.E1.values, cfg), sig_em(d.E2.values, cfg)
        ok = (acc_em(d.eta1.values) & acc_em(d.eta2.values) & (d.u1 < eff_id(d.pt1.values, cfg["eff_g"])) & (d.u2 < eff_id(d.pt2.values, cfg["eff_g"])))
    f1, f2 = np.clip(1 + scale * s1 * d.z1.values, 0.05, None), np.clip(1 + scale * s2 * d.z2.values, 0.05, None)
    return d.m.values * np.sqrt(f1 * f2), np.asarray(ok)
