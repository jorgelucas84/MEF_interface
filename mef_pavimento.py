#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MEF axissimétrico para pavimento flexível em camadas (elástico-linear)
=====================================================================

Modelo
------
* Roda representada por pressão uniforme q sobre um círculo de raio a
  (carga de eixo padrão: 20,5 kN por roda, q = 0,56 MPa -> a ~ 10,8 cm).
* Problema axissimétrico (r, z): o pavimento é um "cilindro" de raio R e
  profundidade H; z cresce para baixo, z = 0 é a superfície.
* Elementos quadrilaterais de 9 nós (Q9, Lagrange), integração 3x3 de Gauss.
  O Q9 representa bem a flexão da camada asfáltica fina e não trava
  com coeficientes de Poisson altos (subleito ~0,45).
* Camadas perfeitamente aderidas, materiais elásticos lineares isotrópicos.
* Contornos: eixo (r = 0) e borda lateral (r = R) com u_r = 0;
  fundo (z = H) engastado.

Convenção de sinais: TRAÇÃO POSITIVA, COMPRESSÃO NEGATIVA.
Deslocamento vertical w positivo = para baixo (deflexão).

Resultados
----------
* deslocamentos u_r, w; tensões σr, σz, σθ, τrz; deformações εr, εz, εθ, γrz
* tensões principais, cisalhamento máximo τmax = (σ1 - σ3)/2
* densidade de energia de deformação  W = ½ σ:ε  (= ∫σ dε, material linear),
  separada em parcela volumétrica e distorcional (cisalhamento)
* ZONAS (compressão / tração / cisalhamento) e médias PONDERADAS PELA ÁREA:
      ε̄ = ∫ ε dA / ∫ dA            (área da seção meridiana r-z)
      ε̄_V = ∫ ε dV / ∫ dV          (volume, dV = 2πr dA)
  e a energia contida em cada zona  U_zona = ∫ W dV.
* respostas críticas clássicas: deflexão D0, εt na fibra inferior do
  revestimento, εv no topo do subleito.

Uso
---
    python mef_pavimento.py                 # roda com os dados padrão
    python mef_pavimento.py meu_caso.json   # roda com dados de um arquivo
    python mef_pavimento.py --validar       # compara com Boussinesq

O arquivo JSON tem a mesma estrutura do dicionário CONFIG_PADRAO abaixo
(chaves omitidas assumem o valor padrão).
"""
import json
import os
import sys
import copy

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# ----------------------------------------------------------------------------
# Dados de entrada padrão (unidades: m, MPa, kN)
# ----------------------------------------------------------------------------
CONFIG_PADRAO = {
    "carga": {
        "q_MPa": 0.56,        # pressão de contato (pressão do pneu)
        "P_kN": 20.5,         # carga por roda -> a = sqrt(P/(π q))
        "a_m": None,          # raio de contato; se None, calculado de P e q
    },
    # camadas de cima para baixo; a última é o subleito (vai até H)
    "camadas": [
        {"nome": "Revestimento (CA)", "h_m": 0.040, "E_MPa": 3000.0, "nu": 0.30, "nz": 10},
        {"nome": "Base granular",     "h_m": 0.200, "E_MPa": 300.0,  "nu": 0.35, "nz": 10},
        {"nome": "Sub-base",          "h_m": 0.200, "E_MPa": 150.0,  "nu": 0.35, "nz": 8},
        {"nome": "Subleito",          "h_m": None,  "E_MPa": 80.0,   "nu": 0.45, "nz": 18},
    ],
    "dominio": {
        "R_m": 3.0,           # raio do modelo
        "H_m": 4.0,           # profundidade total do modelo
        "nr_carga": 12,       # elementos sob a roda (0 <= r <= a)
        "nr_perto": 22,       # elementos de a até r_perto
        "r_perto_m": 0.60,
        "nr_longe": 12,       # elementos de r_perto até R
    },
    "zonas": {
        # As zonas são definidas por níveis SIGNIFICATIVOS, relativos ao pico
        # de cada camada (podem se sobrepor):
        # tração:       σ1 >= frac_tracao * (maior σ1 da camada)
        "frac_tracao": 0.10,
        # compressão:   σ3 <= frac_compressao * (menor σ3 da camada)
        "frac_compressao": 0.10,
        # cisalhamento: τmax >= frac_cis * (maior τmax da camada)
        "frac_cis": 0.50,
    },
    "saida": "resultados",
}


def mesclar(base, novo):
    out = copy.deepcopy(base)
    for k, v in novo.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = mesclar(out[k], v)
        else:
            out[k] = v
    return out


# ----------------------------------------------------------------------------
# Malha
# ----------------------------------------------------------------------------
def graduar(x0, x1, n, razao=1.0):
    """n divisões de x0 a x1 com crescimento geométrico (razão entre o último
    e o primeiro elemento = razao)."""
    if n <= 0:
        return np.array([x0])
    if abs(razao - 1.0) < 1e-12:
        return np.linspace(x0, x1, n + 1)
    g = razao ** (1.0 / max(n - 1, 1))
    h = np.cumsum(np.r_[0.0, g ** np.arange(n)])
    return x0 + (x1 - x0) * h / h[-1]


def gerar_malha(cfg):
    car, dom, cams = cfg["carga"], cfg["dominio"], cfg["camadas"]
    a = car["a_m"]
    R, H = dom["R_m"], dom["H_m"]

    # --- coordenadas radiais dos vértices
    hr0 = a / dom["nr_carga"]
    r_v = np.r_[
        graduar(0.0, a, dom["nr_carga"]),
        graduar(a, dom["r_perto_m"], dom["nr_perto"], razao=(dom["r_perto_m"] - a) / dom["nr_perto"] / hr0 * 1.6)[1:],
    ]
    hr_last = r_v[-1] - r_v[-2]
    n_l = dom["nr_longe"]
    # crescimento até R
    r_v = np.r_[r_v, graduar(dom["r_perto_m"], R, n_l, razao=max(1.0, (R - dom["r_perto_m"]) / n_l / hr_last * 1.8))[1:]]

    # --- coordenadas verticais dos vértices, camada por camada
    z_v = [0.0]
    lay_of_ez = []
    ztop = 0.0
    for i, c in enumerate(cams):
        h = c["h_m"] if c["h_m"] is not None else H - ztop
        zbot = ztop + h
        if i == 0:
            zz = graduar(ztop, zbot, c["nz"])
        elif i < len(cams) - 1:
            zz = graduar(ztop, zbot, c["nz"], razao=2.0)
        else:
            dz0 = z_v[-1] - z_v[-2]
            zz = graduar(ztop, zbot, c["nz"], razao=max(1.0, h / c["nz"] / dz0 * 1.8))
        z_v += list(zz[1:])
        lay_of_ez += [i] * c["nz"]
        ztop = zbot
    z_v = np.array(z_v)

    # --- grade Q9 (vértices + pontos médios)
    def com_meios(v):
        out = np.empty(2 * len(v) - 1)
        out[0::2] = v
        out[1::2] = 0.5 * (v[:-1] + v[1:])
        return out

    rg, zg = com_meios(r_v), com_meios(z_v)
    nR, nZ = len(rg), len(zg)
    RR, ZZ = np.meshgrid(rg, zg)            # (nZ, nR)
    coords = np.c_[RR.ravel(), ZZ.ravel()]  # nó id = iz*nR + ir

    ner, nez = len(r_v) - 1, len(z_v) - 1
    # ordem local: k = j*3 + i  (i -> ξ ao longo de r, j -> η ao longo de z)
    conn = np.empty((ner * nez, 9), dtype=int)
    lay = np.empty(ner * nez, dtype=int)
    e = 0
    for ez in range(nez):
        for er in range(ner):
            ids = [(2 * ez + j) * nR + (2 * er + i) for j in range(3) for i in range(3)]
            conn[e] = ids
            lay[e] = lay_of_ez[ez]
            e += 1
    return dict(coords=coords, conn=conn, lay=lay, nR=nR, nZ=nZ, ner=ner, nez=nez,
                r_v=r_v, z_v=z_v)


# ----------------------------------------------------------------------------
# Elemento Q9 axissimétrico
# ----------------------------------------------------------------------------
def lagr1d(x):
    """funções de forma 1D quadráticas nos nós -1, 0, 1 e derivadas"""
    x = np.asarray(x, float)
    N = np.stack([0.5 * x * (x - 1), 1 - x ** 2, 0.5 * x * (x + 1)], -1)
    dN = np.stack([x - 0.5, -2 * x, x + 0.5], -1)
    return N, dN


def forma_q9(xi, eta):
    Nx, dNx = lagr1d(xi)
    Ne, dNe = lagr1d(eta)
    # k = j*3 + i
    N = np.einsum("...j,...i->...ji", Ne, Nx).reshape(*np.shape(xi), 9)
    dxi = np.einsum("...j,...i->...ji", Ne, dNx).reshape(*np.shape(xi), 9)
    deta = np.einsum("...j,...i->...ji", dNe, Nx).reshape(*np.shape(xi), 9)
    return N, dxi, deta


g3 = np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)])
w3 = np.array([5 / 9, 8 / 9, 5 / 9])
XI_G, ETA_G = [a.ravel() for a in np.meshgrid(g3, g3)]
W_G = np.outer(w3, w3).ravel()
XI_N, ETA_N = [a.ravel() for a in np.meshgrid([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0])]


def matriz_D(E, nu):
    c = E / ((1 + nu) * (1 - 2 * nu))
    D = np.zeros((len(E), 4, 4))
    D[:, 0, 0] = D[:, 1, 1] = D[:, 2, 2] = c * (1 - nu)
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        D[:, i, j] = D[:, j, i] = c * nu
    D[:, 3, 3] = c * (1 - 2 * nu) / 2
    return D


def matriz_B(X, xi, eta):
    """B para todos os elementos nos pontos (xi, eta).
    X: (ne, 9, 2). Retorna B (ne, np, 4, 18), detJ (ne, np), r (ne, np).
    ordem de deformações: [εr, εz, εθ, γrz]"""
    N, dxi, deta = forma_q9(xi, eta)               # (np, 9)
    dN = np.stack([dxi, deta], 1)                  # (np, 2, 9)
    J = np.einsum("pak,ekb->epab", dN, X)          # (ne, np, 2, 2)
    detJ = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
    Jinv = np.linalg.inv(J)
    dNx = np.einsum("epab,pbk->epak", Jinv, dN)    # (ne, np, 2, 9): d/dr, d/dz
    r = np.einsum("pk,ek->ep", N, X[..., 0])
    ne, npt = r.shape
    B = np.zeros((ne, npt, 4, 18))
    B[:, :, 0, 0::2] = dNx[:, :, 0]
    B[:, :, 1, 1::2] = dNx[:, :, 1]
    # εθ = u/r ; no eixo (r = 0) usa-se o limite u/r -> du/dr
    with np.errstate(divide="ignore", invalid="ignore"):
        Nr = N[None] / r[..., None]
    eixo = r < 1e-12
    Nr[eixo] = dNx[:, :, 0][eixo]
    B[:, :, 2, 0::2] = Nr
    B[:, :, 3, 0::2] = dNx[:, :, 1]
    B[:, :, 3, 1::2] = dNx[:, :, 0]
    return B, detJ, r


# ----------------------------------------------------------------------------
# Solução
# ----------------------------------------------------------------------------
def resolver(cfg):
    car = cfg["carga"]
    if car.get("a_m") is None:
        car["a_m"] = float(np.sqrt(car["P_kN"] * 1e-3 / (np.pi * car["q_MPa"])))
    a, q = car["a_m"], car["q_MPa"]
    malha = gerar_malha(cfg)
    coords, conn, lay = malha["coords"], malha["conn"], malha["lay"]
    nn, ne = len(coords), len(conn)

    Eel = np.array([cfg["camadas"][i]["E_MPa"] for i in lay])
    nuel = np.array([cfg["camadas"][i]["nu"] for i in lay])
    D = matriz_D(Eel, nuel)

    X = coords[conn]                                # (ne, 9, 2)
    B, detJ, r = matriz_B(X, XI_G, ETA_G)
    if np.any(detJ <= 0):
        raise RuntimeError("Jacobiano não positivo: verifique a malha")
    peso = 2 * np.pi * r * detJ * W_G[None]         # dV em cada ponto de Gauss
    Ke = np.einsum("epai,eab,epbj,ep->eij", B, D, B, peso, optimize=True)

    dofs = np.empty((ne, 18), dtype=int)
    dofs[:, 0::2] = 2 * conn
    dofs[:, 1::2] = 2 * conn + 1
    I = np.repeat(dofs, 18, axis=1).ravel()
    Jx = np.tile(dofs, (1, 18)).ravel()
    K = sp.coo_matrix((Ke.ravel(), (I, Jx)), shape=(2 * nn, 2 * nn)).tocsr()

    # --- carga: pressão q (MN/m²) para baixo (+z) em r <= a, z = 0
    F = np.zeros(2 * nn)
    nR = malha["nR"]
    r_v = malha["r_v"]
    for er in range(len(r_v) - 1):
        r0, r1 = r_v[er], r_v[er + 1]
        if r1 > a + 1e-12:
            break
        ids = [2 * er, 2 * er + 1, 2 * er + 2]      # nós da linha z = 0
        N1, _ = lagr1d(g3)
        rr = 0.5 * (r0 + r1) + 0.5 * (r1 - r0) * g3
        fe = np.einsum("pk,p->k", N1, w3 * q * 2 * np.pi * rr * 0.5 * (r1 - r0))
        F[2 * np.array(ids) + 1] += fe

    # --- condições de contorno
    R, H = cfg["dominio"]["R_m"], coords[:, 1].max()
    fix = set()
    for n in np.where(coords[:, 0] < 1e-12)[0]:
        fix.add(2 * n)
    for n in np.where(np.abs(coords[:, 0] - R) < 1e-9)[0]:
        fix.add(2 * n)
    for n in np.where(np.abs(coords[:, 1] - H) < 1e-9)[0]:
        fix.add(2 * n); fix.add(2 * n + 1)
    fix = np.array(sorted(fix))
    livre = np.setdiff1d(np.arange(2 * nn), fix)

    U = np.zeros(2 * nn)
    U[livre] = spla.spsolve(K[livre][:, livre].tocsc(), F[livre])

    Ue = U[dofs]                                    # (ne, 18)
    eps_g = np.einsum("epai,ei->epa", B, Ue)
    sig_g = np.einsum("eab,epb->epa", D, eps_g)

    # valores nos nós de cada elemento (avaliação direta do B no nó)
    Bn, _, rn = matriz_B(X, XI_N, ETA_N)
    eps_n = np.einsum("epai,ei->epa", Bn, Ue)
    sig_n = np.einsum("eab,epb->epa", D, eps_n)

    return dict(cfg=cfg, malha=malha, U=U, Eel=Eel, nuel=nuel,
                eps_g=eps_g, sig_g=sig_g, r_g=r, dA_g=detJ * W_G[None], dV_g=peso,
                eps_n=eps_n, sig_n=sig_n)


# ----------------------------------------------------------------------------
# Pós-processamento
# ----------------------------------------------------------------------------
def principais(s):
    """s[..., 4] = [sr, sz, st, trz] -> (s1, s2, s3) ordenadas (s1 >= s3),
    e o cisalhamento máximo (s1 - s3)/2. Para deformação, passar γ/2."""
    sr, sz, st, t = s[..., 0], s[..., 1], s[..., 2], s[..., 3]
    c = 0.5 * (sr + sz)
    rad = np.sqrt((0.5 * (sr - sz)) ** 2 + t ** 2)
    p = np.stack([c + rad, c - rad, st], -1)
    p = -np.sort(-p, axis=-1)
    return p[..., 0], p[..., 1], p[..., 2], 0.5 * (p[..., 0] - p[..., 2])


def energia(sig, eps):
    """W total, volumétrica e distorcional (MJ/m³ = MPa)"""
    W = 0.5 * np.einsum("...a,...a->...", sig, eps)
    sm = (sig[..., 0] + sig[..., 1] + sig[..., 2]) / 3
    ev = eps[..., 0] + eps[..., 1] + eps[..., 2]
    Wv = 0.5 * sm * ev
    return W, Wv, W - Wv


def medias_nodais(res, campo_n):
    """média nodal por camada (não mistura camadas com materiais diferentes).
    retorna dict camada -> (ids_nos, valores)"""
    conn, lay = res["malha"]["conn"], res["malha"]["lay"]
    nn = len(res["malha"]["coords"])
    out = {}
    for L in np.unique(lay):
        el = lay == L
        soma = np.zeros((nn,) + campo_n.shape[2:])
        cont = np.zeros(nn)
        np.add.at(soma, conn[el].ravel(), campo_n[el].reshape(-1, *campo_n.shape[2:]))
        np.add.at(cont, conn[el].ravel(), 1)
        ids = np.where(cont > 0)[0]
        out[int(L)] = (ids, soma[ids] / cont[ids].reshape(-1, *([1] * (soma.ndim - 1))))
    return out


def analisar_zonas(res):
    """classifica cada ponto de Gauss e integra áreas, volumes, médias
    ponderadas e energia por zona e por camada."""
    cfg = res["cfg"]
    q = cfg["carga"]["q_MPa"]
    lay = res["malha"]["lay"]
    sig, eps = res["sig_g"], res["eps_g"]
    s1, s2, s3, tmax = principais(sig)
    epsT = eps.copy(); epsT[..., 3] *= 0.5        # tensor (γ/2)
    e1, e2, e3, gmax_half = principais(epsT)
    W, Wv, Wd = energia(sig, eps)
    dA, dV = res["dA_g"], res["dV_g"]
    layG = np.repeat(lay[:, None], dA.shape[1], 1)

    zc = cfg["zonas"]
    tabela = []
    for L, cam in enumerate(cfg["camadas"]):
        m = layG == L
        tmax_pico = tmax[m].max()
        s1_pico = max(s1[m].max(), 0.0)
        s3_pico = min(s3[m].min(), 0.0)
        zonas = {
            f"Tração (σ1 ≥ {zc['frac_tracao']:.0%} do pico)": m & (s1 > 0) & (s1 >= zc["frac_tracao"] * s1_pico),
            f"Compressão (σ3 ≤ {zc['frac_compressao']:.0%} do pico)": m & (s3 < 0) & (s3 <= zc["frac_compressao"] * s3_pico),
            f"Cisalham. (τmax ≥ {zc['frac_cis']:.0%} do pico)": m & (tmax >= zc["frac_cis"] * tmax_pico),
            "Camada inteira (até R)": m,
        }
        U_cam = (W * dV)[m].sum()
        for nome, z in zonas.items():
            A = dA[z].sum(); V = dV[z].sum()
            if A == 0:
                tabela.append(dict(camada=cam["nome"], zona=nome, A_cm2=0.0, V_cm3=0.0))
                continue
            Uz = (W * dV)[z].sum()
            tabela.append(dict(
                camada=cam["nome"], zona=nome,
                A_cm2=A * 1e4, V_cm3=V * 1e6,
                # médias ponderadas pela ÁREA da seção r-z
                eps1_medA=(e1 * dA)[z].sum() / A,
                eps3_medA=(e3 * dA)[z].sum() / A,
                gmax_medA=(2 * gmax_half * dA)[z].sum() / A,
                s1_medA=(s1 * dA)[z].sum() / A,
                tmax_medA=(tmax * dA)[z].sum() / A,
                # médias ponderadas pelo VOLUME (dV = 2πr dA)
                eps1_medV=(e1 * dV)[z].sum() / V,
                W_medV=Uz / V,
                # energia
                U_J=Uz * 1e6,                     # MPa·m³ = MJ -> J
                U_dist_J=(Wd * dV)[z].sum() * 1e6,
                frac_U_camada=Uz / U_cam if U_cam > 0 else np.nan,
            ))
    pontos = dict(s1=s1, s3=s3, tmax=tmax, e1=e1, e3=e3, W=W, Wv=Wv, Wd=Wd)
    return tabela, pontos


def respostas_criticas(res):
    cfg = res["cfg"]
    coords, U = res["malha"]["coords"], res["U"]
    nR = res["malha"]["nR"]
    # deflexão na superfície (linha z = 0)
    r_sup = coords[:nR, 0]
    w_sup = U[2 * np.arange(nR) + 1]
    h1 = cfg["camadas"][0]["h_m"]
    out = dict(D0_mm=w_sup[0] * 1e3, D0_centesimos=w_sup[0] * 1e5,
               r_sup=r_sup, w_sup=w_sup)

    medias = medias_nodais(res, res["eps_n"])
    ids, ev = medias[0]                                  # revestimento
    base = np.abs(coords[ids, 1] - h1) < 1e-9            # fibra inferior
    rb = coords[ids[base], 0]; o = np.argsort(rb)
    er_b, et_b = ev[base][o, 0], ev[base][o, 2]
    out.update(r_fibra=rb[o], er_fibra=er_b, et_fibra=et_b)
    eh = np.maximum(er_b, et_b)
    k = np.argmax(eh)
    out.update(et_max=eh[k], r_et_max=rb[o][k])

    # topo do subleito
    Ls = len(cfg["camadas"]) - 1
    z_sl = sum(c["h_m"] for c in cfg["camadas"][:-1])
    ids, ev = medias[Ls]
    topo = (np.abs(coords[ids, 1] - z_sl) < 1e-9) & (coords[ids, 0] < 1e-12)
    out.update(ev_subleito=ev[topo][0, 1], z_subleito=z_sl)
    return out


# ----------------------------------------------------------------------------
# Gráficos
# ----------------------------------------------------------------------------
def triangular_camada(res, L):
    """triangulação dos nós de uma camada (cada Q9 -> 4 subquads -> 8 tri)"""
    conn, lay = res["malha"]["conn"], res["malha"]["lay"]
    tris = []
    for e in conn[lay == L]:
        g = e.reshape(3, 3)          # g[j, i]
        for j in range(2):
            for i in range(2):
                a, b, c, d = g[j, i], g[j, i + 1], g[j + 1, i + 1], g[j + 1, i]
                tris += [[a, b, c], [a, c, d]]
    return np.array(tris)


def graficos(res, crit, pontos, pasta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    from matplotlib.colors import TwoSlopeNorm

    cfg = res["cfg"]
    coords = res["malha"]["coords"]
    a = cfg["carga"]["a_m"]; q = cfg["carga"]["q_MPa"]
    cams = cfg["camadas"]
    zint = np.cumsum([c["h_m"] for c in cams[:-1]])
    nl = len(cams)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    # campos nodais (por camada)
    s1n, s2n, s3n, tmn = principais(res["sig_n"])
    epsT = res["eps_n"].copy(); epsT[..., 3] *= 0.5
    e1n, _, e3n, _ = principais(epsT)
    Wn, _, Wdn = energia(res["sig_n"], res["eps_n"])
    campos = {
        "sigma_z":  (res["sig_n"][..., 1], "σz (MPa)  [compressão < 0]", "div"),
        "sigma_r":  (res["sig_n"][..., 0], "σr (MPa)  [tração > 0]", "div"),
        "tau_rz":   (res["sig_n"][..., 3], "τrz (MPa)", "div"),
        "tau_max":  (tmn, "τmax = (σ1 − σ3)/2 (MPa)", "seq"),
        "eps_r":    (res["eps_n"][..., 0] * 1e6, "εr (με)  [tração > 0]", "div"),
        "eps_z":    (res["eps_n"][..., 1] * 1e6, "εz (με)", "div"),
        "energia":  (Wn * 1e6, "W = ½σ:ε (J/m³)", "seq"),
        "energia_dist": (Wdn * 1e6, "W distorcional (J/m³)", "seq"),
    }

    def contorno(ax, campo, titulo, tipo, zmax, rmax):
        med = medias_nodais(res, campo)
        vals = np.concatenate([v for _, v in med.values()])
        # limites robustos dentro da janela de visualização
        allids = np.concatenate([i for i, _ in med.values()])
        jan = (coords[allids, 0] <= rmax) & (coords[allids, 1] <= zmax)
        vv = vals[jan]
        if tipo == "div":
            lim = np.percentile(np.abs(vv), 99.5) or 1.0
            norm = TwoSlopeNorm(0.0, -lim, lim); cmap = "RdBu_r"
            levels = np.linspace(-lim, lim, 25)
        else:
            lim = np.percentile(vv, 99.5) or 1.0
            norm = None; cmap = "Blues"
            levels = np.linspace(0, lim, 25)
        for L in med:
            ids, v = med[L]
            tri = triangular_camada(res, L)
            T = mtri.Triangulation(coords[:, 0], coords[:, 1], tri)
            vfull = np.zeros(len(coords)); vfull[ids] = v
            cs = ax.tricontourf(T, np.clip(vfull, levels[0], levels[-1]), levels=levels,
                                cmap=cmap, norm=norm, extend="neither")
        for zi in zint:
            ax.axhline(zi, color="#333", lw=0.6)
        ax.plot([0, a], [0, 0], color="#c0392b", lw=4, solid_capstyle="butt")
        ax.set_xlim(0, rmax); ax.set_ylim(zmax, 0)
        ax.set_xlabel("r (m)"); ax.set_ylabel("profundidade z (m)")
        ax.set_title(titulo)
        plt.colorbar(cs, ax=ax, shrink=0.85)

    # 1) campos: vista geral e zoom no revestimento
    for nome, (campo, titulo, tipo) in campos.items():
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.4]})
        contorno(axs[0], campo, titulo + " — visão geral", tipo, zmax=1.2, rmax=1.0)
        h1 = cams[0]["h_m"]
        contorno(axs[1], campo, titulo + " — revestimento", tipo, zmax=h1 * 1.0, rmax=max(4 * a, 0.4))
        axs[1].set_aspect("auto")
        fig.tight_layout(); fig.savefig(os.path.join(pasta, f"campo_{nome}.png"), dpi=150); plt.close(fig)

    # 2) mapa de zonas no revestimento (tração / compressão / cisalhamento)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    h1 = cams[0]["h_m"]; rmax = max(4 * a, 0.4)
    med_s1 = medias_nodais(res, s1n)[0]; med_tm = medias_nodais(res, tmn)[0]
    tri = triangular_camada(res, 0)
    T = mtri.Triangulation(coords[:, 0], coords[:, 1], tri)
    v1 = np.zeros(len(coords)); v1[med_s1[0]] = med_s1[1]
    vt = np.zeros(len(coords)); vt[med_tm[0]] = med_tm[1]
    med_s3 = medias_nodais(res, s3n)[0]
    v3 = np.zeros(len(coords)); v3[med_s3[0]] = med_s3[1]
    zc = cfg["zonas"]
    lim_t = zc["frac_tracao"] * max(v1.max(), 1e-12)
    lim_c = zc["frac_compressao"] * min(v3.min(), -1e-12)
    ax.tricontourf(T, v3, levels=[v3.min() - 1, lim_c], colors=["#d6e4f0"])
    ax.tricontourf(T, v1, levels=[lim_t, v1.max() + 1], colors=["#f4c7b8"], alpha=0.85)
    lim_cis = cfg["zonas"]["frac_cis"] * vt.max()
    ax.tricontourf(T, vt, levels=[lim_cis, vt.max() + 1], colors="none", hatches=["////"])
    ax.tricontour(T, vt, levels=[lim_cis], colors="#333", linewidths=1.0)
    ax.tricontour(T, v1, levels=[lim_t], colors="#a03018", linewidths=1.2)
    ax.plot([0, a], [0, 0], color="#c0392b", lw=5, solid_capstyle="butt")
    ax.set_xlim(0, rmax); ax.set_ylim(h1, 0)
    ax.set_xlabel("r (m)"); ax.set_ylabel("z (m)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc="#d6e4f0", label=f"compressão (σ3 ≤ {zc['frac_compressao']:.0%} do pico)"),
                       Patch(fc="#f4c7b8", label=f"tração (σ1 ≥ {zc['frac_tracao']:.0%} do pico)"),
                       Patch(fc="white", ec="#333", hatch="////", label=f"cisalhamento (τmax ≥ {cfg['zonas']['frac_cis']:.0%} do pico)")],
              loc="lower right", fontsize=8, framealpha=0.95)
    ax.set_title(f"Zonas no revestimento ({h1*1000:.0f} mm) — seção meridiana r–z")
    fig.tight_layout(); fig.savefig(os.path.join(pasta, "zonas_revestimento.png"), dpi=150); plt.close(fig)

    # 3) bacia de deflexão
    fig, ax = plt.subplots(figsize=(7, 3.6))
    m = crit["r_sup"] <= 1.5
    ax.plot(crit["r_sup"][m], crit["w_sup"][m] * 1e5, color="#1f5f99", lw=2)
    ax.invert_yaxis()
    ax.set_xlabel("distância ao centro da carga r (m)"); ax.set_ylabel("deflexão (0,01 mm)")
    ax.set_title(f"Bacia de deflexão — D0 = {crit['D0_centesimos']:.1f} × 0,01 mm")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(pasta, "bacia_deflexao.png"), dpi=150); plt.close(fig)

    # 4) deformação horizontal na fibra inferior do revestimento
    fig, ax = plt.subplots(figsize=(7, 3.6))
    mm = crit["r_fibra"] <= max(5 * a, 0.5)
    ax.plot(crit["r_fibra"][mm], crit["er_fibra"][mm] * 1e6, color="#1f5f99", lw=2, label="εr (radial)")
    ax.plot(crit["r_fibra"][mm], crit["et_fibra"][mm] * 1e6, color="#c26a1b", lw=2, label="εθ (tangencial)")
    ax.axhline(0, color="#888", lw=0.8); ax.axvline(a, color="#c0392b", lw=0.8, ls="--")
    ax.text(a, ax.get_ylim()[1], " borda da roda", color="#c0392b", va="top", fontsize=8)
    ax.set_xlabel("r (m)"); ax.set_ylabel("deformação (με)  [tração > 0]")
    ax.set_title("Fibra inferior do revestimento")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(pasta, "fibra_inferior.png"), dpi=150); plt.close(fig)

    # 5) perfis no eixo da carga (r = 0)
    eixo = coords[:, 0] < 1e-12
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    for L in range(nl):
        cor = ["#1f5f99", "#c26a1b", "#2e8b57", "#7a4ea3", "#555"][L % 5]
        for k, (campo, lab, ax, esc) in enumerate([
                (res["sig_n"][..., 1], "σz", axs[0], 1), (res["sig_n"][..., 0], "σr", axs[0], 1),
                (res["eps_n"][..., 0], "εr", axs[1], 1e6), (res["eps_n"][..., 1], "εz", axs[1], 1e6),
                (Wn, "W", axs[2], 1e6)]):
            ids, v = medias_nodais(res, campo)[L]
            s = eixo[ids]; z = coords[ids[s], 1]; o = np.argsort(z)
            ls = "-" if lab in ("σz", "εz", "W") else "--"
            ax.plot(v[s][o] * esc, z[o], ls, color=cor, lw=1.8,
                    label=f"{lab} — {cams[L]['nome']}" if (ax is not axs[2] or True) else None)
    for ax, xl in zip(axs, ["tensão (MPa)", "deformação (με)", "W (J/m³)"]):
        for zi in zint:
            ax.axhline(zi, color="#999", lw=0.6)
        ax.set_xlabel(xl); ax.grid(alpha=0.3); ax.axvline(0, color="#888", lw=0.8)
    axs[0].set_ylim(1.0, 0); axs[0].set_ylabel("profundidade z (m)")
    axs[0].set_title("Tensões no eixo (— σz, -- σr)")
    axs[1].set_title("Deformações no eixo (— εz, -- εr)")
    axs[2].set_title("Energia de deformação no eixo")
    handles = [plt.Line2D([], [], color=["#1f5f99", "#c26a1b", "#2e8b57", "#7a4ea3", "#555"][L % 5], lw=2, label=cams[L]["nome"]) for L in range(nl)]
    axs[2].legend(handles=handles, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(pasta, "perfis_eixo.png"), dpi=150); plt.close(fig)

    # 6) malha: domínio completo e zoom perto da roda
    from matplotlib.collections import PolyCollection
    conn, lay = res["malha"]["conn"], res["malha"]["lay"]
    cores = ["#f4c7b8", "#e8d9a8", "#cfe3c5", "#d6e4f0", "#e0d4ec"]
    polys = coords[conn[:, [0, 2, 8, 6]]]
    R_dom, H_dom = cfg["dominio"]["R_m"], coords[:, 1].max()
    fig, axs = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.5]})
    for ax, (rx, zx, tit) in zip(axs, [(R_dom, H_dom, "domínio completo"), (1.0, min(zint[-1] + 0.4, H_dom) if len(zint) else 0.8, "zoom perto da roda")]):
        pc = PolyCollection(polys, facecolors=[cores[l % 5] for l in lay], edgecolors="#555", linewidths=0.25)
        ax.add_collection(pc)
        ax.plot([0, a], [0, 0], color="#c0392b", lw=4, solid_capstyle="butt", clip_on=False)
        ax.set_xlim(0, rx); ax.set_ylim(zx, 0); ax.set_xlabel("r (m)"); ax.set_ylabel("z (m)")
        ax.set_title(f"Malha — {tit}")
    axs[0].text(R_dom * 0.03, H_dom * 0.97, "fundo engastado; u_r = 0 no eixo e em r = R", fontsize=8, va="bottom")
    axs[1].legend(handles=[Patch(fc=cores[L % 5], ec="#555", label=cams[L]["nome"]) for L in range(nl)], loc="lower right", fontsize=8)
    fig.suptitle(f"Malha de elementos finitos: {len(conn)} elementos Q9, {len(coords)} nós, R = {R_dom:g} m, H = {H_dom:g} m")
    fig.tight_layout(); fig.savefig(os.path.join(pasta, "malha.png"), dpi=150); plt.close(fig)

    # 7) malha deformada com zonas de tração, compressão e cisalhamento em todas as camadas
    malha_deformada(res, pontos, pasta)


def malha_deformada(res, pontos, pasta):
    """Elementos deformados (deslocamentos ampliados) coloridos por: deflexão w,
    zonas de tração/compressão e zona de cisalhamento, em todas as camadas."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Patch

    cfg = res["cfg"]; cams = cfg["camadas"]; zc = cfg["zonas"]
    coords, conn, lay = res["malha"]["coords"], res["malha"]["conn"], res["malha"]["lay"]
    U = res["U"]; a = cfg["carga"]["a_m"]
    ur, w = U[0::2], U[1::2]
    zint = np.cumsum([c["h_m"] for c in cams[:-1]])
    H = coords[:, 1].max()
    zmax = min((zint[-1] if len(zint) else 0.4) + 0.4, H)
    rmax = 1.0
    fator = 0.06 * zmax / max(np.abs(w).max(), 1e-15)
    fator = float(f"{fator:.1g}") if fator < 10 else float(round(fator, -int(np.floor(np.log10(fator)))))
    defo = coords + fator * np.c_[ur, w]

    # contorno de cada Q9 pelos 8 nós de borda (arestas curvas após deformar)
    borda = [0, 1, 2, 5, 8, 7, 6, 3]
    vis = coords[conn[:, 4], 0] <= rmax * 1.05
    vis &= coords[conn[:, 4], 1] <= zmax * 1.05
    P0 = coords[conn[vis]][:, borda]
    P1 = defo[conn[vis]][:, borda]
    layv = lay[vis]

    # zonas por elemento: fração dos pontos de Gauss do elemento dentro da zona
    s1, s3, tmax = pontos["s1"], pontos["s3"], pontos["tmax"]
    nG = s1.shape[1]
    layG = np.repeat(lay[:, None], nG, 1)
    zt = np.zeros_like(s1, bool); zcmp = np.zeros_like(s1, bool); zs = np.zeros_like(s1, bool)
    for L in range(len(cams)):
        m = layG == L
        s1p = max(s1[m].max(), 0.0); s3p = min(s3[m].min(), 0.0); tp = tmax[m].max()
        zt |= m & (s1 > 0) & (s1 >= zc["frac_tracao"] * s1p)
        zcmp |= m & (s3 < 0) & (s3 <= zc["frac_compressao"] * s3p)
        zs |= m & (tmax >= zc["frac_cis"] * tp)
    ft, fc, fs = zt.mean(1)[vis], zcmp.mean(1)[vis], zs.mean(1)[vis]
    w_el = w[conn[vis]].mean(1) * 1e3      # mm

    cores_cam = ["#f4c7b8", "#e8d9a8", "#cfe3c5", "#d6e4f0", "#e0d4ec"]
    fig, axs = plt.subplots(4, 1, figsize=(12, 17))

    def base(ax, titulo):
        ax.add_collection(PolyCollection(P0, facecolors="none", edgecolors="#bbb", linewidths=0.3, linestyles="--"))
        for zi in zint:
            ax.axhline(zi, color="#999", lw=0.6, ls=":")
        # superfície e interfaces deformadas
        for zi in [0.0] + list(zint):
            ids = np.where(np.abs(coords[:, 1] - zi) < 1e-9)[0]
            ids = ids[np.argsort(coords[ids, 0])]
            ax.plot(defo[ids, 0], defo[ids, 1], color="#222", lw=1.4)
            if zi == 0.0:
                mc = coords[ids, 0] <= a + 1e-12
                ax.plot(defo[ids[mc], 0], defo[ids[mc], 1] - 0.004 * zmax, color="#c0392b", lw=5, solid_capstyle="butt")
        topo = np.r_[0.0, zint]
        for L, c in enumerate(cams):
            zb = zint[L] if L < len(zint) else zmax
            zm = 0.5 * (topo[L] + min(zb, zmax))
            ax.text(rmax * 1.01, zm, c["nome"], fontsize=8, va="center", ha="left", clip_on=False)
        ax.set_xlim(0, rmax); ax.set_ylim(zmax, -0.03 * zmax)
        ax.set_xlabel("r (m)"); ax.set_ylabel("profundidade z (m)")
        ax.set_title(titulo)

    # (a) deslocamento vertical
    ax = axs[0]
    pc = PolyCollection(P1, array=w_el, cmap="viridis_r", edgecolors="#333", linewidths=0.25)
    ax.add_collection(pc)
    base(ax, f"Malha deformada (deslocamentos ampliados ×{fator:g}) — cor = deflexão w")
    cax = ax.inset_axes([0.62, 0.20, 0.33, 0.04])
    cb = fig.colorbar(pc, cax=cax, orientation="horizontal"); cb.set_label("w (mm)", fontsize=8)
    cax.tick_params(labelsize=7)
    cax.set_facecolor("white")

    # (b), (c), (d) zonas: elemento destacado se >= 50% dos seus pontos de Gauss estão na zona
    for ax, frac, cor, titulo, rot in [
            (axs[1], ft, "#e0533c", "Zona de TRAÇÃO", f"tração (σ1 ≥ {zc['frac_tracao']:.0%} do pico de σ1 da camada)"),
            (axs[2], fs, "#e2a33b", "Zona de CISALHAMENTO", f"cisalhamento (τmax ≥ {zc['frac_cis']:.0%} do pico de τmax da camada)"),
            (axs[3], fc, "#3f7fbf", "Zona de COMPRESSÃO", f"compressão (σ3 ≤ {zc['frac_compressao']:.0%} do pico de σ3 da camada)")]:
        fcor = [cor if f >= 0.5 else cores_cam[L % 5] for f, L in zip(frac, layv)]
        ax.add_collection(PolyCollection(P1, facecolors=fcor, edgecolors="#555", linewidths=0.25))
        base(ax, f"{titulo} na malha deformada (×{fator:g}) — todas as camadas")
        ax.legend(handles=[Patch(fc=cor, ec="#555", label=rot)]
                  + [Patch(fc=cores_cam[L % 5], ec="#555", label=f"{c['nome']} (fora da zona)") for L, c in enumerate(cams)],
                  loc="lower right", fontsize=8, framealpha=0.95)
    fig.text(0.01, 0.002, "Limites relativos ao pico de cada camada (cada camada tem a sua zona). "
             "O revestimento é fino nesta escala: veja também 'Zonas no revestimento'.", fontsize=8, color="#555")

    fig.tight_layout(); fig.savefig(os.path.join(pasta, "malha_deformada.png"), dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------
# Relatório
# ----------------------------------------------------------------------------
def relatorio(res, crit, tabela, pasta):
    cfg = res["cfg"]; car = cfg["carga"]
    L = []
    L.append("MEF AXISSIMÉTRICO — PAVIMENTO FLEXÍVEL (elástico-linear)")
    L.append("=" * 64)
    L.append(f"Carga: q = {car['q_MPa']:.3f} MPa, raio a = {car['a_m']*100:.2f} cm, "
             f"P = {car['q_MPa']*np.pi*car['a_m']**2*1e3:.2f} kN")
    L.append("Camadas:")
    for c in cfg["camadas"]:
        h = "semi-inf." if c["h_m"] is None else f"{c['h_m']*1000:.0f} mm"
        L.append(f"  - {c['nome']:<22s} h = {h:>9s}  E = {c['E_MPa']:8.1f} MPa  ν = {c['nu']:.2f}")
    m = res["malha"]
    L.append(f"Malha: {len(m['conn'])} elementos Q9, {len(m['coords'])} nós, "
             f"R = {cfg['dominio']['R_m']} m, H = {cfg['dominio']['H_m']} m")
    L.append("")
    L.append("RESPOSTAS CRÍTICAS (tração > 0)")
    L.append(f"  Deflexão máxima D0 ........................ {crit['D0_mm']:.4f} mm  ({crit['D0_centesimos']:.1f} × 0,01 mm)")
    L.append(f"  εt máx. na fibra inferior do revestimento .. {crit['et_max']*1e6:.1f} με  (em r = {crit['r_et_max']*100:.1f} cm)")
    L.append(f"  εr na fibra inferior, no eixo .............. {crit['er_fibra'][0]*1e6:.1f} με")
    L.append(f"  εv no topo do subleito (z = {crit['z_subleito']*100:.0f} cm), eixo .. {crit['ev_subleito']*1e6:.1f} με")
    L.append("")
    L.append("ZONAS E MÉDIAS PONDERADAS (A = área da seção r–z; V = volume de revolução)")
    L.append("  ε1 = maior deformação principal, ε3 = menor; γmax = ε1 − ε3")
    L.append("  médias _A = ∫(·)dA/∫dA ;  médias _V = ∫(·)dV/∫dV ;  U = ∫W dV")
    cab = f"  {'zona':<36s}{'A(cm²)':>9s}{'V(cm³)':>11s}{'ε1_A(με)':>10s}{'ε3_A(με)':>10s}{'γmax_A(με)':>11s}{'τmax_A(MPa)':>12s}{'U(J)':>9s}{'%U cam.':>8s}"
    atual = None
    for t in tabela:
        if t["camada"] != atual:
            atual = t["camada"]; L.append(""); L.append(f" [{atual}]"); L.append(cab)
        if t["A_cm2"] == 0:
            L.append(f"  {t['zona']:<36s}{0:9.1f}  (zona vazia)"); continue
        L.append(f"  {t['zona']:<36s}{t['A_cm2']:9.1f}{t['V_cm3']:11.0f}{t['eps1_medA']*1e6:10.1f}"
                 f"{t['eps3_medA']*1e6:10.1f}{t['gmax_medA']*1e6:11.1f}{t['tmax_medA']:12.4f}"
                 f"{t['U_J']:9.3f}{t['frac_U_camada']*100:7.1f}%")
    Ut = sum(t["U_J"] for t in tabela if t["zona"].startswith("Camada"))
    L.append("")
    L.append(f"Energia de deformação total U = ∫W dV = {Ut:.3f} J")
    texto = "\n".join(L)
    with open(os.path.join(pasta, "relatorio.txt"), "w", encoding="utf-8") as f:
        f.write(texto + "\n")
    # tabela CSV
    import csv
    chaves = ["camada", "zona", "A_cm2", "V_cm3", "eps1_medA", "eps3_medA", "gmax_medA", "s1_medA",
              "tmax_medA", "eps1_medV", "W_medV", "U_J", "U_dist_J", "frac_U_camada"]
    with open(os.path.join(pasta, "zonas.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=chaves); w.writeheader()
        for t in tabela:
            w.writerow({k: t.get(k, "") for k in chaves})
    return texto


def trabalho_externo(res):
    """½ Fᵀu — deve igualar a energia interna (verificação)"""
    cfg = res["cfg"]
    coords, U = res["malha"]["coords"], res["U"]
    a, q = cfg["carga"]["a_m"], cfg["carga"]["q_MPa"]
    nR = res["malha"]["nR"]
    r = coords[:nR, 0]; w = U[2 * np.arange(nR) + 1]
    m = r <= a + 1e-12
    return 0.5 * np.trapezoid(q * w[m] * 2 * np.pi * r[m], r[m]) * 1e6


# ----------------------------------------------------------------------------
# Validação: semi-espaço homogêneo x Boussinesq (carga circular uniforme)
# ----------------------------------------------------------------------------
def validar(pasta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    E, nu = 100.0, 0.35
    cfg = mesclar(CONFIG_PADRAO, {
        "camadas": [
            {"nome": "topo", "h_m": 0.04, "E_MPa": E, "nu": nu, "nz": 6},
            {"nome": "meio", "h_m": 0.40, "E_MPa": E, "nu": nu, "nz": 14},
            {"nome": "semi-espaço", "h_m": None, "E_MPa": E, "nu": nu, "nz": 24},
        ],
        "dominio": {"R_m": 8.0, "H_m": 8.0, "nr_longe": 18},
    })
    res = resolver(cfg)
    a, q = cfg["carga"]["a_m"], cfg["carga"]["q_MPa"]
    coords, U = res["malha"]["coords"], res["U"]
    eixo = np.where(coords[:, 0] < 1e-12)[0]
    z = coords[eixo, 1]; o = np.argsort(z); z = z[o]
    w_mef = U[2 * eixo + 1][o]
    rho = np.sqrt(a ** 2 + z ** 2)
    # Boussinesq integrado (Ahlvin & Ulery) no eixo, tração > 0
    w_an = (1 + nu) * q * a / E * (a / rho + (1 - 2 * nu) * (rho - z) / a)
    sz_an = -q * (1 - z ** 3 / rho ** 3)
    sr_an = -q / 2 * ((1 + 2 * nu) - 2 * (1 + nu) * z / rho + z ** 3 / rho ** 3)
    # o modelo tem fundo fixo em H: comparar deslocamento relativo ao fundo
    wH = (1 + nu) * q * a / E * (a / np.sqrt(a**2 + 8.0**2) + (1 - 2 * nu) * (np.sqrt(a**2 + 8.0**2) - 8.0) / a)
    w_an_rel = w_an - wH

    sz = np.concatenate([v for _, v in medias_nodais(res, res["sig_n"][..., 1]).values()])
    ids = np.concatenate([i for i, _ in medias_nodais(res, res["sig_n"][..., 1]).values()])
    sr = np.concatenate([v for _, v in medias_nodais(res, res["sig_n"][..., 0]).values()])
    s = coords[ids, 0] < 1e-12
    zz = coords[ids[s], 1]; oo = np.argsort(zz)
    zz, szm, srm = zz[oo], sz[s][oo], sr[s][oo]
    rhoz = np.sqrt(a ** 2 + zz ** 2)
    sz_an2 = -q * (1 - zz ** 3 / rhoz ** 3)
    sr_an2 = -q / 2 * ((1 + 2 * nu) - 2 * (1 + nu) * zz / rhoz + zz ** 3 / rhoz ** 3)

    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    axs[0].plot(w_an_rel * 1e3, z, color="#888", lw=4, alpha=0.6, label="Boussinesq")
    axs[0].plot(w_mef * 1e3, z, color="#1f5f99", lw=1.5, label="MEF")
    axs[0].set_xlabel("w (mm)")
    axs[1].plot(sz_an2, zz, color="#888", lw=4, alpha=0.6, label="Boussinesq")
    axs[1].plot(szm, zz, color="#1f5f99", lw=1.5, label="MEF"); axs[1].set_xlabel("σz (MPa)")
    axs[2].plot(sr_an2, zz, color="#888", lw=4, alpha=0.6, label="Boussinesq")
    axs[2].plot(srm, zz, color="#1f5f99", lw=1.5, label="MEF"); axs[2].set_xlabel("σr (MPa)")
    for ax, t in zip(axs, ["Deslocamento vertical no eixo", "σz no eixo", "σr no eixo"]):
        ax.set_title(t); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    axs[0].set_ylim(1.0, 0); axs[0].set_ylabel("z (m)")
    fig.suptitle(f"Validação: semi-espaço homogêneo (E = {E:.0f} MPa, ν = {nu}) × solução de Boussinesq")
    fig.tight_layout(); fig.savefig(os.path.join(pasta, "validacao_boussinesq.png"), dpi=150); plt.close(fig)

    msk = zz < 1.0
    err_w = (w_mef[0] - w_an_rel[0]) / w_an_rel[0]
    err_sz = np.max(np.abs(szm[msk] - sz_an2[msk])) / q
    err_sr = np.max(np.abs(srm[msk] - sr_an2[msk])) / q
    txt = (f"VALIDAÇÃO (semi-espaço, E={E} MPa, ν={nu}, a={a*100:.2f} cm, q={q} MPa)\n"
           f"  deflexão no centro: MEF = {w_mef[0]*1e3:.4f} mm | Boussinesq (rel. ao fundo) = {w_an_rel[0]*1e3:.4f} mm "
           f"| erro = {err_w*100:+.2f}%\n"
           f"  Boussinesq semi-espaço infinito: {w_an[0]*1e3:.4f} mm\n"
           f"  erro máx. em σz no eixo (z<1 m): {err_sz*100:.2f}% de q\n"
           f"  erro máx. em σr no eixo (z<1 m): {err_sr*100:.2f}% de q\n")
    with open(os.path.join(pasta, "validacao.txt"), "w", encoding="utf-8") as f:
        f.write(txt)
    return txt


# ----------------------------------------------------------------------------
def main(argv):
    cfg = copy.deepcopy(CONFIG_PADRAO)
    args = [x for x in argv if not x.startswith("--")]
    if args:
        with open(args[0], encoding="utf-8") as f:
            cfg = mesclar(cfg, json.load(f))
    pasta = cfg["saida"]
    os.makedirs(pasta, exist_ok=True)

    if "--validar" in argv:
        print(validar(pasta))

    res = resolver(cfg)
    crit = respostas_criticas(res)
    tabela, pontos = analisar_zonas(res)
    texto = relatorio(res, crit, tabela, pasta)
    Wext = trabalho_externo(res)
    extra = f"Verificação de energia: ½·∫q·w dA (trabalho externo) = {Wext:.3f} J"
    with open(os.path.join(pasta, "relatorio.txt"), "a", encoding="utf-8") as f:
        f.write(extra + "\n")
    print(texto); print(extra)
    if "--sem-graficos" not in argv:
        graficos(res, crit, pontos, pasta)
        print(f"\nFiguras e tabelas salvas em: {os.path.abspath(pasta)}")
    return res


if __name__ == "__main__":
    main(sys.argv[1:])
