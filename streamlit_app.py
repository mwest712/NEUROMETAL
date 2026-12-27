import html, requests, torch
import numpy as np
import pandas as pd
import torch.nn as nn
import streamlit as st
from transformers import AutoTokenizer, AutoModel

APP_NAME = "NEUROMETAL"
st.set_page_config(page_title=f"{APP_NAME} — Biometal Coordination AI", page_icon="◆", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');

.stApp {
    background:
        radial-gradient(ellipse 80% 50% at 50% -10%, rgba(56, 189, 248, 0.12), transparent),
        radial-gradient(ellipse 50% 40% at 90% 10%, rgba(45, 212, 191, 0.06), transparent),
        #05070E !important;
    color: #E2E8F0 !important;
    font-family: 'Inter', sans-serif !important;
}
[data-testid="stHeader"] {
    background: rgba(5, 7, 14, 0.72) !important;
    backdrop-filter: blur(12px);
    border-bottom: 1px solid rgba(255, 255, 255, 0.06);
}
h1, h2, h3, .stMarkdown, label { color: #F1F5F9 !important; }
.nm-nav { display: flex; justify-content: space-between; align-items: center; padding: 10px 0 18px 0; border-bottom: 1px solid rgba(255, 255, 255, 0.08); margin-bottom: 22px; }
.nm-brand { font-family: 'Space Grotesk', sans-serif; font-size: 1.35rem; font-weight: 700; letter-spacing: 0.14em; color: #F8FAFC; display: flex; align-items: center; gap: 10px; }
.nm-mark { display: inline-block; width: 10px; height: 10px; background: linear-gradient(135deg, #38BDF8, #2DD4BF); transform: rotate(45deg); box-shadow: 0 0 12px rgba(56, 189, 248, 0.65); }
.nm-meta { font-family: 'JetBrains Mono', monospace; font-size: 0.74rem; color: #94A3B8; border: 1px solid rgba(255, 255, 255, 0.10); background: rgba(255, 255, 255, 0.03); padding: 5px 12px; border-radius: 999px; display: inline-flex; align-items: center; gap: 8px; }
.nm-live-dot { width: 7px; height: 7px; border-radius: 50%; background: #2DD4BF; box-shadow: 0 0 8px #2DD4BF; }
.nm-hero { padding: 8px 0 22px 0; }
.nm-eyebrow { font-family: 'JetBrains Mono', monospace; font-size: 0.74rem; letter-spacing: 0.16em; text-transform: uppercase; color: #38BDF8; margin-bottom: 8px; }
.nm-headline { font-family: 'Space Grotesk', sans-serif; font-size: 2.55rem; font-weight: 700; line-height: 1.12; letter-spacing: -0.02em; background: linear-gradient(180deg, #FFFFFF 0%, #94A3B8 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 0 0 10px 0; }
.nm-sub { font-size: 1.0rem; color: #94A3B8; max-width: 780px; line-height: 1.55; margin-bottom: 20px; }
.nm-stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); background: rgba(15, 23, 42, 0.45); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 12px; margin-bottom: 24px; overflow: hidden; }
.nm-stat { padding: 14px 18px; border-right: 1px solid rgba(255, 255, 255, 0.07); }
.nm-stat:last-child { border-right: none; }
.nm-stat-val { font-family: 'Space Grotesk', sans-serif; font-size: 1.25rem; font-weight: 600; color: #F8FAFC; }
.nm-stat-lbl { font-family: 'JetBrains Mono', monospace; font-size: 0.70rem; color: #64748B; letter-spacing: 0.06em; text-transform: uppercase; margin-top: 3px; }
.nm-card { background: rgba(13, 18, 32, 0.78); border: 1px solid rgba(255, 255, 255, 0.09); border-radius: 12px; padding: 18px 22px; margin: 12px 0 16px 0; }
.nm-card-title { font-family: 'Space Grotesk', sans-serif; font-size: 1.35rem; font-weight: 600; color: #F8FAFC; margin-bottom: 6px; }
.nm-card-meta { font-family: 'JetBrains Mono', monospace; font-size: 0.80rem; color: #94A3B8; line-height: 1.6; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; background: transparent; border-bottom: 1px solid rgba(255, 255, 255, 0.08); padding-bottom: 6px; margin-bottom: 14px; }
.stTabs [data-baseweb="tab"] { background: transparent !important; border: 1px solid transparent !important; border-radius: 8px !important; color: #64748B !important; font-family: 'Space Grotesk', sans-serif !important; font-weight: 600 !important; font-size: 0.90rem !important; padding: 8px 14px !important; }
.stTabs [aria-selected="true"] { background: rgba(255, 255, 255, 0.05) !important; border: 1px solid rgba(255, 255, 255, 0.14) !important; color: #F8FAFC !important; }
.stButton > button { background: rgba(255, 255, 255, 0.03) !important; color: #CBD5E1 !important; border: 1px solid rgba(255, 255, 255, 0.10) !important; border-radius: 8px !important; font-family: 'JetBrains Mono', monospace !important; font-size: 0.78rem !important; transition: all 0.18s ease; }
.stButton > button:hover { background: rgba(56, 189, 248, 0.10) !important; border-color: rgba(56, 189, 248, 0.45) !important; color: #F8FAFC !important; }
.nm-seq { font-family: 'JetBrains Mono', monospace; font-size: 0.84rem; line-height: 2.05; word-wrap: break-word; background: #080C17; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 12px; padding: 18px; color: #64748B; }
.nm-legend { display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0; font-family: 'JetBrains Mono', monospace; font-size: 0.73rem; }
.nm-beta { border: 1px solid rgba(245, 158, 11, 0.35); border-left: 4px solid #F59E0B; background: rgba(245, 158, 11, 0.06); padding: 16px 20px; border-radius: 10px; margin-bottom: 16px; }
.nm-footer { margin-top: 38px; padding-top: 14px; border-top: 1px solid rgba(255, 255, 255, 0.07); font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: #475569; display: flex; justify-content: space-between; }
</style>
""", unsafe_allow_html=True)

HEADERS = {"User-Agent": "NEUROMETAL-Platform/4.1"}
COORD_AAS = set("HCDEMYN")
METALS = ["Cu", "Zn", "Fe", "Mn", "Mg", "Ca"]
ION_STYLE = {
    "Cu": ("rgba(245, 158, 11, 0.16)", "rgba(245, 158, 11, 0.55)", "#FCD34D"),
    "Zn": ("rgba(56, 189, 248, 0.16)", "rgba(56, 189, 248, 0.55)", "#7DD3FC"),
    "Fe": ("rgba(244, 63, 94, 0.16)",  "rgba(244, 63, 94, 0.55)",  "#FDA4AF"),
    "Mn": ("rgba(168, 85, 247, 0.16)", "rgba(168, 85, 247, 0.55)", "#D8B4FE"),
    "Mg": ("rgba(45, 212, 191, 0.16)", "rgba(45, 212, 191, 0.55)", "#5EEAD4"),
    "Ca": ("rgba(250, 204, 21, 0.14)", "rgba(250, 204, 21, 0.50)", "#FEF08A"),
}

class Stage1Detector(nn.Module):
    def __init__(self, dim=480):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 192), nn.ReLU(), nn.Dropout(0.25), nn.Linear(192, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

class Stage2MetalType(nn.Module):
    def __init__(self, dim=480, n_metals=6):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 192), nn.ReLU(), nn.Dropout(0.25), nn.Linear(192, 96), nn.ReLU(), nn.Dropout(0.2), nn.Linear(96, n_metals))
    def forward(self, x): return self.net(x)

@st.cache_resource
def load_models():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t12_35M_UR50D")
    esm = AutoModel.from_pretrained("facebook/esm2_t12_35M_UR50D").to(device).eval()
    ckpt = torch.load("ndd_metal_coord_net_v4_1.pt", map_location=device)
    m1 = Stage1Detector().to(device)
    m2 = Stage2MetalType(480, len(METALS)).to(device)
    m1.load_state_dict(ckpt["stage1"]); m2.load_state_dict(ckpt["stage2"])
    m1.eval(); m2.eval()
    return device, tok, esm, m1, m2

@st.cache_data
def load_atlas():
    df = pd.read_csv("ndd_atlas_v4_1.csv")
    return df.drop_duplicates(subset=["UniProt", "Range"]).reset_index(drop=True)

device, tokenizer, esm, m1_model, m2_model = load_models()
atlas_df = load_atlas()

def get_tier(pct):
    if pct >= 85.0: return "🟢 High (>=85%)"
    if pct >= 70.0: return "🟡 Moderate (70-84%)"
    return "⚪ Tentative (<70%)"

def classify_donor_geometry(aas):
    h_c, c_c, o_c, m_c = aas.count("H"), aas.count("C"), aas.count("D")+aas.count("E")+aas.count("Y"), aas.count("M")
    if c_c >= 2 and h_c >= 1: return "Cys-His (ZnF / Cu+ / MTBD)"
    if c_c >= 3 and h_c == 0: return "Cys-cluster (Thiol / Zn / Fe-S)"
    if h_c >= 3 and o_c == 0 and c_c == 0 and m_c == 0: return "His-rich (4N / Cu-Zn buffer)"
    if h_c >= 2 and (o_c + m_c) >= 1: return "His + O/Met (3N1O / Redox-Risk)"
    if o_c >= 3 and h_c <= 1: return "Carboxylate-rich (Fe/Mn/Mg/Ca)"
    return "Mixed-Donor Pocket"

CURATED_EPR_DB = {
    "APP": [
        ("Cu2+ (Abeta Comp. I, pH 6-7)", "Confirmed (EPR/NMR)", "Abeta 1-14 (672-685)", "Asp1 (NH2, COO-), His6 (Ne), His13 or His14 (Ne)", "3N1O distorted sq.planar; redox-active ROS generator"),
        ("Cu2+ (Abeta Comp. II, high pH)", "Confirmed (EPR/NMR)", "Abeta 2-14 (673-685)", "His6, His13, His14 + Ala2 carbonyl O", "3N1O sq.planar; pH-dependent equilibrium with Comp. I"),
        ("Cu+ (Abeta reduced)", "Confirmed (EPR/NMR)", "Abeta 13-14 (684-685)", "His13 (Nd), His14 (Nd)", "Linear 2-coordinate bis-His; dynamic switch drives ROS cycling"),
        ("Zn2+ (Abeta)", "Confirmed (NMR/XAS)", "Abeta 1-14 (672-685)", "His6, His13, His14 + Asp1/Glu11/Asp7", "Tetrahedral; triggers rapid oligomeric/amorphous precipitation"),
        ("Cu2+/Cu+ (APP CuBD)", "Confirmed (X-ray/EPR)", "E1 CuBD (147-168)", "His147, His151, Tyr168 + 2 H2O", "5-coord sq.pyramidal; shifts APP away from Abeta"),
    ],
    "ABETA42": [
        ("Cu2+ (Comp. I, pH 6-7)", "Confirmed (EPR/NMR)", "1-14", "Asp1 (NH2, COO-), His6 (Ne), His13 or His14 (Ne)", "3N1O distorted sq.planar; redox-active ROS generator"),
        ("Cu2+ (Comp. II, high pH)", "Confirmed (EPR/NMR)", "2-14", "His6, His13, His14 + Ala2 carbonyl O", "3N1O sq.planar; equilibrates with Comp. I"),
        ("Cu+ (Reduced)", "Confirmed (EPR/NMR)", "13-14", "His13 (Nd), His14 (Nd)", "Linear 2-coordinate bis-His"),
        ("Zn2+", "Confirmed (NMR/XAS)", "1-14", "His6, His13, His14 + Asp1/Glu11/Asp7", "Tetrahedral; drives rapid aggregation"),
    ],
    "MAPT": [
        ("Cu2+ (Tau441 MTBD)", "Confirmed (EPR/NMR)", "R2-R3 (299-330)", "His329, His330 (R3), His299 (R2) + O ligand", "Axial / sq.planar; accelerates fibril formation"),
        ("Cu+ (Reduced Tau441)", "Confirmed (XAS/NMR)", "R2-R3 (291-330)", "His299, Cys322 + Cys291 (or His329/330)", "Trigonal 3-coordinate"),
        ("Zn2+ (Tau441)", "Confirmed (NMR/ITC)", "MTBD + N-term", "His299, His330, Cys322, Asp295 (+ N-term sites)", "Tetrahedral; mutating Cys291/Cys322 abolishes Zn toxicity"),
    ],
    "SNCA": [
        ("Cu2+ (Non-acetylated, in vitro)", "Confirmed (EPR/NMR)", "N-term (1-50)", "Met1 (NH2), Asp2 (N-, COO-), His50 (Nim)", "2N2O / 3N1O sq.planar; catalyzes ROS & dopamine oxidation"),
        ("Cu2+ (N-acetylated, in vivo)", "Confirmed (EPR/NMR)", "His50 & C-term", "His50 (Nim, Val49/His50 amides, H2O) + C-term Asp121", "Met1 blocked in vivo; shifts coordination to His50 / C-term"),
        ("Cu+ (Reduced)", "Confirmed (NMR/XAS)", "N-term (1-5)", "Met1, Met5 thioethers", "Redox-inert when membrane-bound"),
        ("Zn2+", "Confirmed (NMR)", "50, 121-135", "Asp121, Asp135, His50", "Accelerates fibrillation"),
    ],
    "PRNP": [
        ("Cu2+ (Octarepeat, High Cu)", "Confirmed (EPR/X-ray)", "Octarepeats (60-91)", "1 His (Ne) + 2 Gly amides (N-) + Gly carbonyl O", "3N1O sq.planar per repeat"),
        ("Cu2+ (Octarepeat, Low Cu)", "Confirmed (EPR)", "Octarepeats (60-91)", "4 Octarepeat His imidazoles", "4N sq.planar; high-affinity redox-silent copper buffer"),
        ("Cu2+ (Non-OR & Cis-Site)", "Confirmed (ESEEM/DEER)", "96, 111 & C-term 177", "His96, His111 + 3 N-term His + C-term His176/177", "Long-range cis-tether suppresses PrP neurotoxicity"),
        ("Zn2+", "Confirmed (EPR/NMR)", "Octarepeats", "Octarepeat His imidazoles", "Drives cis-compaction & LRP1-mediated endocytosis"),
    ],
    "SOD1": [
        ("Cu2+/Cu+ (Catalytic)", "Confirmed (X-ray)", "Active Site", "His46, His48, His63, His120", "Superoxide disproportionation"),
        ("Zn2+ (Structural)", "Confirmed (X-ray)", "Zn Loop", "His63, His71, His80, Asp83", "Tetrahedral; loss destabilizes ALS mutants"),
        ("Cu (ALS Mutant Aberrant)", "Confirmed (MS/EPR)", "Dimer Interface", "Exposed Cys111", "Aberrant thiol coordination & disulfide oligomerization"),
    ],
    "HTT": [("Cu2+ -> Cu+ (N171/Exon-1)", "Confirmed (TIMS-MS/EPR)", "N-term (1-171)", "His82, His98 (Cu2+); Met8 + 4 N-term Cys (Cu+)", "Cys stabilizes Cu+ & drives Cu-induced oligomerization")],
    "TARDBP": [("Cu2+ / Zn2+ (RRM1 & RRM2)", "Confirmed (NMR/MS)", "166-175 & RRM2", "His166, Met167, Cys173, Cys175 (RRM1) + RRM2", "Cu2+ drives C173-175 disulfide misfolding; Zn2+ aggregates RRM2")],
    "FUS": [("Zn2+", "Confirmed (NMR)", "RanBP2 ZnF (422-453)", "Cys428, Cys433, Cys444, Cys447", "Tetrahedral Cys4 zinc finger")],
    "PRKN": [("Zn2+", "Confirmed (X-ray)", "RING0/IBR/RING1/2", "8 structural Zn2+ ions (Cys/His RING fingers)", "Oxidative/NO stress strips Zn2+ and unfolds Parkin")],
    "SLC31A1": [("Cu2+ -> Cu+ (CTR1)", "Confirmed (EPR/X-ray)", "N-term (1-14) & TM", "Met1, Asp2, His3, His5, His6, Met7, Met9", "Reduces & imports Cu+")],
    "MT3": [("Zn2+, Cu+", "Confirmed (NMR/MS)", "Alpha & Beta domains", "20 conserved Cys thiolates", "Swaps Cu safely with Abeta and alpha-synuclein")],
}

CURATED_DISEASE_TAGS = {
    "APP":"AD","ABETA42":"AD","MAPT":"AD, FTD","SNCA":"PD, DLB, MSA","PRNP":"Prion, AD","SOD1":"ALS",
    "HTT":"HD","TARDBP":"ALS, FTD","FUS":"ALS, FTD","PRKN":"PD","SLC31A1":"PD","MT3":"AD, PD, HD",
    "NOX4":"AD","ELOVL7":"PD","PIKFYVE":"AD, PD","UNC13A":"ALS","QPCT":"AD, PD","CP":"NBIA, AD, PD"
}
SEQ_CACHE = {"ABETA42": ("Abeta 1-42 Peptide (APP 672-713)", "P05067_Abeta", "DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVVIA")}
DISEASE_MAP = {"All NDDs": None, "Alzheimer's Disease (AD)": "AD", "Parkinson's Disease (PD)": "PD", "ALS / FTD": "ALS|FTD", "Huntington's Disease (HD)": "HD", "Prion Disease": "Prion", "NBIA": "NBIA"}

@st.cache_data(ttl=3600)
def fetch_uniprot_full(gene_or_acc):
    sym = (gene_or_acc or "").strip().split()[0].upper()
    if sym in SEQ_CACHE:
        pn, acc, seq = SEQ_CACHE[sym]
        return sym, pn, acc, seq, [], "Extracellular/Secreted (Synaptic Cleft)", []
    q = f"accession:{sym}" if (len(sym)==6 and sym[0].isalnum() and any(c.isdigit() for c in sym)) else f"gene_exact:{sym} AND organism_id:9606 AND reviewed:true"
    try:
        r = requests.get("https://rest.uniprot.org/uniprotkb/search", params={"query": q, "format": "json", "size": 1}, headers=HEADERS, timeout=15).json()
        if r.get("results"):
            e = r["results"][0]
            acc = e["primaryAccession"]
            rg = (e.get("genes") or [{}])[0].get("geneName", {}).get("value", sym)
            pn = e.get("proteinDescription", {}).get("recommendedName", {}).get("fullName", {}).get("value", rg)
            seq = e["sequence"]["value"]
            u_sites, disulf = [], []
            for f in e.get("features", []):
                if f.get("type") == "Disulfide bond":
                    loc = f.get("location") or {}
                    sv, ev = (loc.get("start") or {}).get("value"), (loc.get("end") or {}).get("value")
                    if isinstance(sv, int): disulf.append(sv - 1)
                    if isinstance(ev, int): disulf.append(ev - 1)
                elif f.get("type") in ("Binding site", "Metal binding"):
                    lig = (f.get("ligand") or {}).get("name", "") or ""
                    desc = f.get("description", "") or ""
                    if any(t in f"{lig} {desc}".lower() for t in ["copper","cu(","zinc","zn(","iron","fe(","manganese","mn(","magnesium","mg(","calcium","ca(","heme"]):
                        pos = ((f.get("location") or {}).get("start") or {}).get("value")
                        if isinstance(pos, int) and 1 <= pos <= len(seq):
                            u_sites.append((lig or "Metal", f"{seq[pos-1]}{pos}"))
            locs = [(sl.get("location") or {}).get("value", "") for c in e.get("comments", []) if c.get("commentType")=="SUBCELLULAR LOCATION" for sl in c.get("subcellularLocations", [])]
            comp = ", ".join([x for x in locs if x][:3]) or "Unannotated"
            return rg, pn, acc, seq, u_sites, comp, disulf
    except Exception:
        pass
    return sym, sym, "N/A", "", [], "Unknown", []

@torch.no_grad()
def predict_sequence_probs(seq, disulf_list=None):
    disulf_idx = set(disulf_list or [])
    best_pos = {}
    for start in range(0, len(seq), 850):
        chunk = seq[start:start+1000][:1022]
        inputs = tokenizer(chunk, return_tensors="pt", add_special_tokens=True).to(device)
        emb = esm(**inputs).last_hidden_state[0, 1:1 + len(chunk)]
        p_bin = torch.sigmoid(m1_model(emb)).cpu().numpy()
        p_ion = torch.softmax(m2_model(emb), dim=-1).cpu().numpy()
        for j, aa in enumerate(chunk):
            gi = start + j
            if gi in disulf_idx:
                pm, ion, i_probs = 0.0, "None", [0.0]*6
            else:
                pm = float(p_bin[j])
                i_probs = [float(x) for x in p_ion[j]]
                ion = METALS[int(np.argmax(p_ion[j]))]
            if gi not in best_pos or pm > best_pos[gi][0]:
                best_pos[gi] = (pm, aa, ion, i_probs)
        if start + 1000 >= len(seq): break
    return best_pos

def render_legend_html():
    pills = [f"<span style='background:{bg}; border:1px solid {bdr}; color:{fg}; padding:2px 9px; border-radius:999px; font-weight:600;'>{m}</span>" for m, (bg, bdr, fg) in ION_STYLE.items()]
    return "<div class='nm-legend'><span style='color:#64748B; padding-top:2px;'>ION KEY</span> " + " ".join(pills) + "</div>"

def render_highlighted_html(seq, best_pos, thresh):
    parts = ["<div class='nm-seq'>"]
    flagged = {}
    for i, aa in enumerate(seq):
        pm, _, ion, _ = best_pos[i]
        if pm >= thresh and aa in COORD_AAS:
            bg, bdr, fg = ION_STYLE.get(ion, ("rgba(148,163,184,0.15)", "#64748B", "#F8FAFC"))
            parts.append(f"<span title='{aa}{i+1} · {ion} ({100*pm:.1f}%)' style='background:{bg}; border:1px solid {bdr}; color:{fg}; font-weight:600; padding:1px 5px; margin:0 2px; border-radius:4px;'>{aa}{i+1}:{ion}</span>")
            flagged[i] = (pm, aa, ion)
        else:
            parts.append(html.escape(aa))
    parts.append("</div>")
    return "".join(parts), flagged

def cluster_pockets(flagged):
    pockets = []
    if not flagged: return pockets
    s_pos = sorted(flagged.keys())
    clusters, cur = [], [s_pos[0]]
    for p in s_pos[1:]:
        if p - cur[-1] <= 25: cur.append(p)
        else: clusters.append(cur); cur = [p]
    clusters.append(cur)
    for cl in clusters:
        if len(cl) >= 2:
            isc = {m: 0.0 for m in METALS}
            aas, labs, tot = [], [], 0.0
            for idx in cl:
                pm, aa, ion = flagged[idx]
                isc[ion] += pm; tot += pm; aas.append(aa); labs.append(f"{aa}{idx+1}({ion})")
            avg_pct = round(100.0 * tot / len(cl), 1)
            pockets.append({"Range": f"{cl[0]+1}-{cl[-1]+1}", "Pred_Metal": max(isc, key=isc.get), "AI_Confidence (%)": avg_pct, "Confidence_Tier": get_tier(avg_pct), "Ligands_Found": len(cl), "Donor_Geometry": classify_donor_geometry(aas), "Coordinating_Residues": ", ".join(labs[:10]) + ("..." if len(labs)>10 else "")})
    return pockets

def get_gene_choices(disease_label="All NDDs"):
    all_g = set(atlas_df["Gene"].dropna().unique()) | set(CURATED_EPR_DB.keys()) | set(CURATED_DISEASE_TAGS.keys())
    code = DISEASE_MAP.get(disease_label)
    if code:
        matched = set(atlas_df[atlas_df["Diseases"].str.contains(code, na=False)]["Gene"].dropna().unique())
        for g, dt in CURATED_DISEASE_TAGS.items():
            if any(c in dt for c in code.split("|")): matched.add(g)
        return sorted(matched) + sorted(all_g - matched)
    return sorted(all_g)

n_genes, n_pockets = atlas_df["Gene"].nunique(), len(atlas_df)
st.markdown(f"""
<div class="nm-nav">
  <div class="nm-brand"><span class="nm-mark"></span> {APP_NAME}</div>
  <div class="nm-meta"><span class="nm-live-dot"></span> v4.1 ENGINE · {device.upper()} · UCSC MILLHAUSER LAB</div>
</div>
<div class="nm-hero">
  <div class="nm-eyebrow">Computational Biometal Intelligence</div>
  <div class="nm-headline">Mapping Metal Coordination Across the Neurodegenerative Proteome</div>
  <div class="nm-sub">Uniting experimentally solved EPR/NMR coordination spheres with two-stage ESM-2 deep learning to uncover redox-active and structural metal sites across Alzheimer's, Parkinson's, ALS, and prion biology.</div>
</div>
<div class="nm-stats">
  <div class="nm-stat"><div class="nm-stat-val">{n_genes}</div><div class="nm-stat-lbl">NDD Proteins Indexed</div></div>
  <div class="nm-stat"><div class="nm-stat-val">{n_pockets}</div><div class="nm-stat-lbl">Coordination Pockets</div></div>
  <div class="nm-stat"><div class="nm-stat-val">Cu · Zn · Fe · Mn · Mg · Ca</div><div class="nm-stat-lbl">6 Metal Ion Classes</div></div>
  <div class="nm-stat"><div class="nm-stat-val">ESM-2 + 2-Stage</div><div class="nm-stat-lbl">Disorder-Aware Model</div></div>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    "01 · Protein & Disease Lookup",
    "02 · NDD Metallome Explorer",
    "03 · Sequence & Mutant Scanner",
    "04 · Complex Bridge [BETA]"
])

with tab1:
    st.markdown("<span style='font-family:JetBrains Mono,monospace;font-size:0.75rem;color:#64748B;'>FLAGSHIP BENCHMARKS &amp; NOVEL HITS</span>", unsafe_allow_html=True)
    qcols = st.columns(7)
    quick_targets = ["ABETA42", "PRNP", "MAPT", "SNCA", "NOX4", "ELOVL7", "SLC39A6"]
    if "prot_dropdown" not in st.session_state: st.session_state["prot_dropdown"] = "ABETA42"
    for qc, qg in zip(qcols, quick_targets):
        if qc.button(qg, use_container_width=True):
            st.session_state["prot_dropdown"] = qg
            st.session_state["custom_gene_input"] = ""

    c1, c2 = st.columns([1, 2])
    with c1: dis_sel = st.selectbox("1. Disease Context", list(DISEASE_MAP.keys()), index=1)
    choices = get_gene_choices(dis_sel)
    if st.session_state["prot_dropdown"] not in choices: st.session_state["prot_dropdown"] = choices[0]
    with c2: prot_sel = st.selectbox("2. Protein / Gene Symbol", choices, key="prot_dropdown")

    custom_gene = st.text_input("Or query ANY human gene symbol from UniProt:", key="custom_gene_input", placeholder="e.g. NOX4, ELOVL7, TREM2, APOE, BACE1, PIKFYVE...")
    target_gene = custom_gene.strip() if custom_gene.strip() else prot_sel

    with st.spinner(f"Querying NEUROMETAL for {target_gene}..."):
        sym, pname, acc, seq, u_sites, comp, disulf = fetch_uniprot_full(target_gene)
        if not seq:
            st.error(f"Could not find human protein `{target_gene}` in UniProt.")
        else:
            am = atlas_df[atlas_df["Gene"].str.upper() == sym.upper()]
            dtags = set()
            if not am.empty:
                for dt in am["Diseases"].dropna(): dtags.update(x.strip() for x in dt.split(","))
            if sym.upper() in CURATED_DISEASE_TAGS:
                dtags.update(x.strip() for x in CURATED_DISEASE_TAGS[sym.upper()].split(","))
            d_str = ", ".join(sorted(dtags)) if dtags else "General / User Query"
            rows = []
            for key in (target_gene.upper(), sym.upper()):
                if key in CURATED_EPR_DB:
                    for met, ev, reg, ligs, geom in CURATED_EPR_DB[key]:
                        rows.append({"Metal_Ion": met, "Evidence_&_Confidence": ev, "Region": reg, "Coordinating_Residues_&_Donors": ligs, "Geometry_&_Mechanism": geom})
                    break
            if u_sites:
                by_m = {}
                for m, pos in u_sites: by_m.setdefault(m, []).append(pos)
                for m, plist in by_m.items():
                    rows.append({"Metal_Ion": m, "Evidence_&_Confidence": "Confirmed (UniProt/Crystal)", "Region": "Annotated Domain", "Coordinating_Residues_&_Donors": ", ".join(plist), "Geometry_&_Mechanism": "Folded metal site in UniProtKB"})
            bp = predict_sequence_probs(seq, disulf)
            seq_html, flagged = render_highlighted_html(seq, bp, 0.65)
            for pk in cluster_pockets(flagged):
                rows.append({"Metal_Ion": f"{pk['Pred_Metal']} (AI Predicted)", "Evidence_&_Confidence": f"AI: {pk['AI_Confidence (%)']}% {pk['Confidence_Tier']} ({pk['Ligands_Found']} ligands)", "Region": f"Residues {pk['Range']}", "Coordinating_Residues_&_Donors": pk["Coordinating_Residues"], "Geometry_&_Mechanism": pk["Donor_Geometry"]})
            if not rows:
                rows.append({"Metal_Ion": "None Detected", "Evidence_&_Confidence": "No curated sites & no AI pocket >= 65%", "Region": "-", "Coordinating_Residues_&_Donors": "-", "Geometry_&_Mechanism": "Try Tab 03 with lower threshold"})
            metals_summary = ", ".join(dict.fromkeys(r["Metal_Ion"].split(" (")[0] for r in rows))
            st.markdown(f"""
            <div class="nm-card">
              <div class="nm-card-title">{html.escape(sym)} <span style="color:#64748B;font-weight:400;">— {html.escape(pname)}</span></div>
              <div class="nm-card-meta">UniProt: <span style="color:#38BDF8;">{acc}</span> &nbsp;·&nbsp; Length: {len(seq)} aa &nbsp;·&nbsp; NDDs: <span style="color:#E2E8F0;">{html.escape(d_str)}</span><br>Compartment: {html.escape(comp)} &nbsp;·&nbsp; Metals Identified: <span style="color:#FCD34D;font-weight:600;">{html.escape(metals_summary)}</span></div>
            </div>
            """, unsafe_allow_html=True)
            st.caption("`AI_Confidence (%)` = average AI certainty across **all** flagged coordinating ligands in the pocket.")
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.markdown("**Molecular Sequence Readout** *(hover highlighted ligands for probability)*")
            st.markdown(render_legend_html() + seq_html, unsafe_allow_html=True)

with tab2:
    f1, f2, f3 = st.columns(3)
    with f1: gf = st.text_input("Filter Gene / UniProt")
    with f2: df_dis = st.selectbox("Disease", ["All","AD","PD","ALS","FTD","HD","Prion","NBIA"])
    with f3: df_met = st.selectbox("Predicted Metal", ["All"] + METALS)
    f4, f5, f6 = st.columns(3)
    with f4: cf = st.selectbox("Brain Compartment", ["Synapse / Extracellular / Endosome / ER / Mito Only", "All Compartments"])
    with f5: sf = st.selectbox("Status", ["Unstudied_Target", "Known_Metal_Protein", "All"])
    with f6: zf = st.checkbox("Hide Skin/Muscle/Canonical ZNF TFs", value=True)
    d = atlas_df.copy()
    if gf.strip(): d = d[d["Gene"].str.upper().str.contains(gf.strip().upper(), na=False) | d["UniProt"].str.upper().str.contains(gf.strip().upper(), na=False)]
    if df_dis != "All": d = d[d["Diseases"].str.contains(df_dis, na=False)]
    if df_met != "All": d = d[d["Pred_Metal"] == df_met]
    if cf != "All Compartments": d = d[d["Compartment"].str.contains("Synapse|Extracellular|Endosome|ER|Mitochondria", na=False)]
    if sf != "All": d = d[d["Status"] == sf]
    if zf: d = d[~d["Gene"].isin(["FLG","HRNR","TTN"]) & ~d["Gene"].str.startswith(("ZNF","ZKSCAN","ZSCAN","ZBTB"))]
    st.caption(f"Showing top {min(150, len(d))} of {len(d)} matching pockets. `AI_Confidence (%)` = average across all ligands in pocket.")
    st.dataframe(d[["Gene","UniProt","Status","Diseases","Compartment","Pred_Metal","AI_Confidence (%)","Confidence_Tier","Ligands_Found","Range","Donor_Geometry","Coordinating_Residues"]].head(150), use_container_width=True, hide_index=True)

with tab3:
    st.markdown("Paste any peptide, truncated variant (e.g., `Aβ4-42`), or pathogenic mutant to predict residue-level metal coordination.")
    seq_in = st.text_area("Amino Acid Sequence (1-letter code)", value="FRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVVIA", height=110)
    thr_pct = st.slider("Minimum Per-Residue Confidence (%)", 40, 90, 65, 5)
    if st.button("Run Sequence Scanner", type="primary"):
        clean_s = "".join(c for c in seq_in.upper() if c.isalpha())
        if len(clean_s) < 5: st.warning("Enter at least 5 amino acids.")
        else:
            bp_c = predict_sequence_probs(clean_s)
            html_c, fl_c = render_highlighted_html(clean_s, bp_c, thr_pct / 100.0)
            pks = cluster_pockets(fl_c)
            st.success(f"Scanned {len(clean_s)} aa · Flagged {len(fl_c)} ligands forming {len(pks)} pocket(s).")
            st.markdown(render_legend_html() + html_c, unsafe_allow_html=True)
            if pks: st.dataframe(pd.DataFrame(pks).sort_values(["AI_Confidence (%)","Ligands_Found"], ascending=False), use_container_width=True, hide_index=True)

with tab4:
    st.markdown("""
    <div class="nm-beta">
      <div style="font-family:'JetBrains Mono',monospace;font-size:0.74rem;color:#F59E0B;font-weight:700;letter-spacing:0.1em;margin-bottom:4px;">EXPERIMENTAL BETA v0.1 · INTERMOLECULAR METAL-BRIDGE SCREEN</div>
      <div style="font-size:0.88rem;color:#CBD5E1;line-height:1.5;">Pre-screens two NDD proteins independently to rank compatible <code>Cu / Zn</code> co-ligands (e.g., <code>PrP–Cu2+–Aβ</code>). Sequence-level hypothesis generator only—does not yet compute 3D steric fit or pH competition.</div>
    </div>
    """, unsafe_allow_html=True)
    KNOWN_PRIORS = {"PRNP":["ABETA42","APP","LRP1","CLU","MAPT","SNCA","SLC39A6","SLC39A10","GRIN2B"],"APP":["PRNP","CLU","APOE","LRP1","BACE1","TREM2","MAPT","SLC31A1","MT3"],"ABETA42":["PRNP","CLU","APOE","LRP1","TREM2","MAPT","SNCA","MT3","SLC31A1"],"MAPT":["SNCA","APP","PRNP","CLU","BIN1","LRP1"],"SNCA":["MAPT","APP","PRNP","PRKN","LRRK2","ATP13A2","MT3"]}
    all_choices = get_gene_choices("All NDDs")
    c_pa, c_pb = st.columns(2)
    with c_pa: pa = st.selectbox("[BETA] Step 1 · Protein A", all_choices, index=all_choices.index("PRNP") if "PRNP" in all_choices else 0)
    priors = KNOWN_PRIORS.get(pa.upper(), ["ABETA42", "APP", "PRNP", "CLU", "MAPT"])
    with c_pb: pb = st.selectbox("[BETA] Step 2 · Protein B (AI-Prioritized)", priors + [g for g in all_choices if g not in priors], index=0)
    st.caption("AI-Suggested Compatible Partners for `" + pa + "`: **" + ", ".join(priors[:6]) + "**")
    thr_b = st.slider("[BETA] Minimum Per-Residue Confidence (%)", 45, 90, 65, 5)
    if st.button("Run Beta Bridge Screen"):
        rA, rB = fetch_uniprot_full(pa), fetch_uniprot_full(pb)
        if not rA[3] or not rB[3]: st.error("Could not resolve one or both sequences.")
        else:
            bpA, bpB = predict_sequence_probs(rA[3], rA[6]), predict_sequence_probs(rB[3], rB[6])
            hA, flA = render_highlighted_html(rA[3], bpA, thr_b / 100.0)
            hB, flB = render_highlighted_html(rB[3], bpB, thr_b / 100.0)
            hitsA = sorted([(i+1, v[1], v[2], v[0]) for i, v in flA.items()], key=lambda x: x[3], reverse=True)
            hitsB = sorted([(i+1, v[1], v[2], v[0]) for i, v in flB.items()], key=lambda x: x[3], reverse=True)
            pairs = []
            for pA, aA, iA, prA in hitsA[:10]:
                for pB, aB, iB, prB in hitsB[:10]:
                    if iA in ("Cu","Zn") and iB in ("Cu","Zn"):
                        bpct = round(100.0*(prA+prB)/2, 1)
                        pairs.append({f"{rA[0]}_Ligand": f"{aA}{pA} ({iA}, {round(100*prA,1)}%)", f"{rB[0]}_Ligand": f"{aB}{pB} ({iB}, {round(100*prB,1)}%)", "Bridge_Confidence (%)": bpct, "Confidence_Tier": get_tier(bpct), "Metal": iA if iA==iB else "Cu/Zn"})
            cA, cB = st.columns(2)
            with cA: st.markdown(f"**{rA[0]} Ligands**"); st.markdown(hA, unsafe_allow_html=True)
            with cB: st.markdown(f"**{rB[0]} Ligands**"); st.markdown(hB, unsafe_allow_html=True)
            if pairs: st.dataframe(pd.DataFrame(pairs).sort_values("Bridge_Confidence (%)", ascending=False).head(25), use_container_width=True, hide_index=True)

st.markdown("""
<div class="nm-footer">
  <span>NEUROMETAL // Computational Biometal Platform</span>
  <span>Built for Neurodegenerative Research · Millhauser Lab / UCSC</span>
</div>
""", unsafe_allow_html=True)
