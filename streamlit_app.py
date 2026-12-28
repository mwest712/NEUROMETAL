import datetime, html, json, math, os, re, base64, requests, torch
import numpy as np
import pandas as pd
import torch.nn as nn
import streamlit as st
import streamlit.components.v1 as components
import py3Dmol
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
[data-testid="stHeader"] { background: rgba(5, 7, 14, 0.72) !important; backdrop-filter: blur(12px); border-bottom: 1px solid rgba(255, 255, 255, 0.06); }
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
.nm-stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); background: rgba(15, 23, 42, 0.45); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 12px; margin-bottom: 14px; overflow: hidden; }
.nm-stat { padding: 14px 18px; border-right: 1px solid rgba(255, 255, 255, 0.07); }
.nm-stat:last-child { border-right: none; }
.nm-stat-val { font-family: 'Space Grotesk', sans-serif; font-size: 1.25rem; font-weight: 600; color: #F8FAFC; }
.nm-stat-lbl { font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; color: #64748B; letter-spacing: 0.06em; text-transform: uppercase; margin-top: 3px; }
.nm-card { background: rgba(13, 18, 32, 0.78); border: 1px solid rgba(255, 255, 255, 0.09); border-radius: 12px; padding: 18px 22px; margin: 12px 0 16px 0; }
.nm-card-title { font-family: 'Space Grotesk', sans-serif; font-size: 1.35rem; font-weight: 600; color: #F8FAFC; margin-bottom: 6px; }
.nm-card-meta { font-family: 'JetBrains Mono', monospace; font-size: 0.80rem; color: #94A3B8; line-height: 1.65; }
.nm-sci-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; margin: 16px 0 22px 0; }
.nm-sci-card { background: rgba(13, 18, 32, 0.78); border: 1px solid rgba(255, 255, 255, 0.09); border-top: 2px solid #38BDF8; border-radius: 12px; padding: 18px 20px; }
.nm-sci-num { font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: #38BDF8; letter-spacing: 0.12em; margin-bottom: 6px; }
.nm-sci-h { font-family: 'Space Grotesk', sans-serif; font-size: 1.12rem; font-weight: 600; color: #F8FAFC; margin-bottom: 8px; }
.nm-sci-p { font-size: 0.90rem; color: #CBD5E1; line-height: 1.6; margin: 0; }
.nm-frontier-box { background: rgba(15, 23, 42, 0.72); border: 1px solid rgba(45, 212, 191, 0.30); border-left: 4px solid #2DD4BF; border-radius: 12px; padding: 18px 22px; margin: 16px 0; }
.nm-dev-box { background: linear-gradient(135deg, rgba(56, 189, 248, 0.08), rgba(45, 212, 191, 0.06)); border: 1px solid rgba(56, 189, 248, 0.30); border-radius: 12px; padding: 18px 22px; margin-top: 24px; text-align: center; }
.stTabs [data-baseweb="tab-list"] { gap: 5px; background: transparent; border-bottom: 1px solid rgba(255, 255, 255, 0.08); padding-bottom: 6px; margin-bottom: 14px; flex-wrap: wrap; }
.stTabs [data-baseweb="tab"] { background: transparent !important; border: 1px solid transparent !important; border-radius: 8px !important; color: #64748B !important; font-family: 'Space Grotesk', sans-serif !important; font-weight: 600 !important; font-size: 0.84rem !important; padding: 7px 10px !important; }
.stTabs [aria-selected="true"] { background: rgba(255, 255, 255, 0.05) !important; border: 1px solid rgba(255, 255, 255, 0.14) !important; color: #F8FAFC !important; }
.stButton > button { background: rgba(255, 255, 255, 0.03) !important; color: #CBD5E1 !important; border: 1px solid rgba(255, 255, 255, 0.10) !important; border-radius: 8px !important; font-family: 'JetBrains Mono', monospace !important; font-size: 0.78rem !important; transition: all 0.18s ease; }
.stButton > button:hover { background: rgba(56, 189, 248, 0.10) !important; border-color: rgba(56, 189, 248, 0.45) !important; color: #F8FAFC !important; }
.nm-seq { font-family: 'JetBrains Mono', monospace; font-size: 0.84rem; line-height: 2.05; word-wrap: break-word; background: #080C17; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 12px; padding: 18px; color: #64748B; }
.nm-legend { display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0; font-family: 'JetBrains Mono', monospace; font-size: 0.73rem; }
.nm-beta { border: 1px solid rgba(245, 158, 11, 0.35); border-left: 4px solid #F59E0B; background: rgba(245, 158, 11, 0.06); padding: 16px 20px; border-radius: 10px; margin-bottom: 16px; }
.nm-footer { margin-top: 38px; padding-top: 14px; border-top: 1px solid rgba(255, 255, 255, 0.07); font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: #475569; display: flex; justify-content: space-between; }
</style>
""", unsafe_allow_html=True)

HEADERS = {"User-Agent": "NEUROMETAL-Platform/5.1"}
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
METAL_HEX = {"Cu": "#F59E0B", "Zn": "#38BDF8", "Fe": "#EF4444", "Mn": "#A855F7", "Mg": "#10B981", "Ca": "#EAB308"}
AA3_MAP = {"H":"HIS","C":"CYS","D":"ASP","E":"GLU","M":"MET","Y":"TYR","N":"ASN","A":"ALA"}
AA1_MAP = {"HIS":"H","CYS":"C","ASP":"D","GLU":"E","MET":"M","TYR":"Y","ASN":"N","ALA":"A","His":"H","Cys":"C","Asp":"D","Glu":"E","Met":"M","Tyr":"Y","Asn":"N","Ala":"A"}

EPR_SILENT_IONS = {"Cu+", "Zn2+", "Mg2+", "Ca2+"}

CANONICAL_FAMILY_MAP = {
    "CDK2": "Canonical Kinase (Mg2+-ATP DFG site)",
    "CDK5": "Canonical Kinase (Mg2+-ATP DFG site)",
    "CDK12": "Canonical Kinase (Mg2+-ATP DFG site)",
    "PINK1": "Canonical Kinase (Mg2+-ATP DFG site)",
    "GSK3B": "Canonical Kinase (Mg2+-ATP DFG site)",
    "AURKB": "Canonical Kinase (Mg2+-ATP DFG site)",
    "BMP2K": "Canonical Kinase + Poly-His IDR",
    "CLK2": "Canonical Kinase + His/Asp N-term IDR",
    "CLK3": "Canonical Kinase + His/Asp N-term IDR",
    "PIKFYVE": "Canonical FYVE Zn-Finger + Lipid Kinase",
    "PI4KB": "Canonical Lipid Kinase (Mg2+/Mn2+)",
    "CAPNS1": "Canonical EF-hand Ca2+ (Calpain)",
    "CALR": "Canonical ER Ca2+ Chaperone (Calreticulin)",
    "CANX": "Canonical ER Ca2+ Chaperone (Calnexin)",
    "PDE9A": "Canonical Phosphodiesterase (Zn2+/Mg2+ catalytic)",
    "UNC13A": "Canonical C1-Domain Zn-Finger",
    "DGKQ": "Canonical C1-Domain Zn-Finger",
    "SHARPIN": "Canonical NZF Zn-Finger",
    "MTMR3": "Canonical FYVE Zn-Finger",
    "JAZF1": "Canonical C2H2 Zn-Finger",
    "PRDM9": "Canonical C2H2 Zn-Finger",
    "HINFP": "Canonical C2H2 Zn-Finger",
    "VEZF1": "Canonical C2H2 Zn-Finger",
    "GLIS3": "Canonical C2H2 Zn-Finger",
    "ZFHX3": "Canonical C2H2 Zn-Finger",
    "PPARG": "Canonical Nuclear Receptor Cys4 Zn-Finger",
    "ESR1": "Canonical Nuclear Receptor Cys4 Zn-Finger",
    "NR3C1": "Canonical Nuclear Receptor Cys4 Zn-Finger",
    "SLC39A4": "Canonical ZIP Zn2+ Transporter (ZIP4)",
    "SLC39A6": "Canonical ZIP Zn2+ Transporter (ZIP6; PrP ancestor)",
    "SLC39A8": "Canonical ZIP Zn2+/Mn2+/Fe2+ Transporter (ZIP8)",
    "SLC39A10": "Canonical ZIP Zn2+ Transporter (ZIP10; PrP ancestor)",
    "SLC39A14": "Canonical ZIP Zn2+/Mn2+/Fe2+ Transporter (ZIP14)",
    "NOX4": "Canonical Bis-Heme Oxidase (Fe-heme)",
    "ELOVL7": "Canonical Di-Iron Elongase (HxxHH box)",
    "FADS2": "Canonical Di-Iron Desaturase (HxxHH box)",
    "SCD": "Canonical Di-Iron Desaturase (HxxHH box)",
    "QPCT": "Canonical Catalytic Zn2+ Glutaminyl Cyclase",
    "ADAM10": "Canonical Zn2+ Metalloprotease",
    "ACE": "Canonical Zn2+ Metalloprotease",
    "NDUFS6": "Canonical Complex I Zn-Subunit",
    "UQCRC1": "Canonical Complex III Metallopeptidase Core",
    "COASY": "Canonical CoA Synthase (Mg2+-ATP)",
    "MCCC1": "Canonical Biotin Carboxylase (Mg2+/Mn2+-ATP)",
    "DLD": "Canonical Dihydrolipoamide Dehydrogenase",
    "ABCA1": "Canonical ABC Transporter (Mg2+-ATP Walker)",
    "ABCA7": "Canonical ABC Transporter (Mg2+-ATP Walker)",
    "SCN8A": "Canonical Voltage-Gated Na+ Channel",
    "SCN4A": "Canonical Voltage-Gated Na+ Channel",
}

GH_REPO_FULL = "mwest712/NEUROMETAL"
CURATION_FILE = "confirmed_curations.json"

def get_secret(key, default=""):
    try: return str(st.secrets.get(key, default))
    except Exception: return default

def normalize_metal_label(raw):
    t = str(raw).strip()
    tl = t.lower()
    if "cu(2+)" in tl or "cu2+" in tl or tl == "cu": return "Cu2+"
    if "cu(+)" in tl or "cu+" in tl: return "Cu+"
    if "zn(2+)" in tl or "zn2+" in tl or tl == "zn": return "Zn2+"
    if "fe(3+)" in tl or "fe3+" in tl: return "Fe3+"
    if "fe(2+)" in tl or "fe2+" in tl: return "Fe2+"
    if tl in ("fe", "iron", "heme"): return "Fe2+/3+"
    if "mn(2+)" in tl or "mn2+" in tl or tl == "mn": return "Mn2+"
    if "mg(2+)" in tl or "mg2+" in tl or tl == "mg": return "Mg2+"
    if "ca(2+)" in tl or "ca2+" in tl or tl == "ca": return "Ca2+"
    return t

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

@st.cache_data(ttl=60)
def load_curations():
    default = {"sites": [], "complexes": [], "pending": [], "auto_pockets": [], "audit_log": []}
    tok = get_secret("GH_TOKEN")
    if tok:
        try:
            r = requests.get(f"https://api.github.com/repos/{GH_REPO_FULL}/contents/{CURATION_FILE}",
                             headers={"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json"}, timeout=8)
            if r.ok:
                data = json.loads(base64.b64decode(r.json()["content"]).decode())
                for k in default: data.setdefault(k, [])
                return data
        except Exception: pass
    if os.path.exists(CURATION_FILE):
        try:
            data = json.load(open(CURATION_FILE))
            for k in default: data.setdefault(k, [])
            return data
        except Exception: pass
    return default

def save_curations_to_github(data, commit_msg="Update confirmed NDD metal curations", actor="System", action="Update"):
    data.setdefault("audit_log", []).append({
        "timestamp_utc": datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        "action": action,
        "actor": actor,
        "summary": commit_msg
    })
    with open(CURATION_FILE, "w") as f: json.dump(data, f, indent=2)
    tok = get_secret("GH_TOKEN")
    if not tok:
        load_curations.clear()
        return False, "Saved locally for this session only. Add GH_TOKEN in Streamlit Secrets to save permanently to GitHub!"
    hdrs = {"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json"}
    url = f"https://api.github.com/repos/{GH_REPO_FULL}/contents/{CURATION_FILE}"
    try:
        r_get = requests.get(url, headers=hdrs, timeout=15)
        payload = {"message": commit_msg, "content": base64.b64encode(json.dumps(data, indent=2).encode()).decode()}
        if r_get.status_code == 200: payload["sha"] = r_get.json()["sha"]
        r_put = requests.put(url, headers=hdrs, json=payload, timeout=20)
        load_curations.clear()
        if r_put.status_code in (200, 201): return True, "Permanently saved to GitHub & logged in Audit Trail!"
        return False, f"GitHub save error ({r_put.status_code}): {r_put.text[:150]}"
    except Exception as ex:
        load_curations.clear()
        return False, f"Network error saving to GitHub: {ex}"

def strip_per_res_ion_tags(res_str):
    return re.sub(r"\((?:Cu|Zn|Fe|Mn|Mg|Ca)\)", "", str(res_str))

@st.cache_data
def load_base_atlas():
    df = pd.read_csv("ndd_atlas_v4_1.csv").drop_duplicates(subset=["UniProt", "Range"]).reset_index(drop=True)
    df.loc[df["Gene"].isin(["SLC6A2", "SLC6A3"]), "Diseases"] = "PD"
    df.loc[df["Gene"] == "SLC6A4", "Diseases"] = "AD,PD"
    df["Coordinating_Residues"] = df["Coordinating_Residues"].apply(strip_per_res_ion_tags)
    def refine_status(row):
        g = str(row["Gene"]).upper()
        if row["Status"] == "Known_Metal_Protein": return "Annotated_UniProt_Training"
        if g in CANONICAL_FAMILY_MAP or g.startswith(("ZNF","ZKSCAN","ZSCAN","ZBTB")): return "Canonical_Metal_Family"
        return "Uncurated_AI_Candidate"
    df["Status"] = df.apply(refine_status, axis=1)
    df["Family_CrossCheck"] = df["Gene"].str.upper().map(CANONICAL_FAMILY_MAP).fillna("No textbook family override")
    return df

device, tokenizer, esm, m1_model, m2_model = load_models()
curations = load_curations()
base_atlas_df = load_base_atlas()

if curations.get("auto_pockets"):
    auto_df = pd.DataFrame(curations["auto_pockets"])
    if "Status" in auto_df.columns:
        auto_df["Status"] = auto_df["Status"].replace({"Unstudied_Target": "Uncurated_AI_Candidate"})
    if "Family_CrossCheck" not in auto_df.columns:
        auto_df["Family_CrossCheck"] = "Auto-synced Open Targets"
    atlas_df = pd.concat([base_atlas_df, auto_df], ignore_index=True).drop_duplicates(subset=["UniProt", "Range"]).reset_index(drop=True)
else:
    atlas_df = base_atlas_df.copy()

confirmed_genes_set = {str(s.get("gene", "")).upper() for s in curations.get("sites", [])}
if confirmed_genes_set:
    atlas_df.loc[atlas_df["Gene"].str.upper().isin(confirmed_genes_set), "Status"] = "Experimentally_Characterized"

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

def parse_ligands_for_3d(ligand_str, seq="", offset=1):
    parsed = []
    for m in re.finditer(r"\b(His|Cys|Asp|Glu|Met|Tyr|Asn|Ala|Phe|Arg|[A-Z])(\d+)", ligand_str):
        aa_tok, num = m.group(1), int(m.group(2))
        aa1 = AA1_MAP.get(aa_tok, aa_tok if len(aa_tok)==1 else "A")
        if not any(x[1] == num for x in parsed): parsed.append((aa1, num))
    if not parsed and seq:
        for i, ch in enumerate(seq):
            if ch in ("H", "C"): parsed.append((ch, i + offset))
            if len(parsed) >= 4: break
    return parsed[:6]

def basis_from_dir(u):
    u = u / np.linalg.norm(u)
    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
    v = np.cross(u, ref); v = v / np.linalg.norm(v)
    return u, v, np.cross(u, v)

def build_generative_complex_pdb(metal_sym, ligands):
    n = len(ligands)
    if n == 0: return "", [], "No ligands"
    if n == 2: dirs, geom_name = [np.array([1,0,0.]), np.array([-1,0,0.])], "Linear (2-Coord)"
    elif n == 3: dirs, geom_name = [np.array([1,0,0.]), np.array([-0.5,0.866,0.]), np.array([-0.5,-0.866,0.])], "Trigonal Planar (3-Coord)"
    elif n == 4 and metal_sym == "Cu": dirs, geom_name = [np.array([1,0,0.]), np.array([0,1,0.]), np.array([-1,0,0.]), np.array([0,-1,0.])], "Square Planar / 4N or 3N1O (Cu2+)"
    elif n == 4:
        s3 = 1.0 / math.sqrt(3.0)
        dirs, geom_name = [np.array([s3,s3,s3]), np.array([s3,-s3,-s3]), np.array([-s3,s3,-s3]), np.array([-s3,-s3,s3])], "Tetrahedral (4-Coord)"
    elif n == 5: dirs, geom_name = [np.array([1,0,0.]), np.array([0,1,0.]), np.array([-1,0,0.]), np.array([0,-1,0.]), np.array([0,0,1.])], "Square Pyramidal (5-Coord)"
    else: dirs, geom_name = [np.array([1,0,0.]), np.array([-1,0,0.]), np.array([0,1,0.]), np.array([0,-1,0.]), np.array([0,0,1.]), np.array([0,0,-1.])], "Octahedral (6-Coord)"
    lines, atom_id, donor_coords = [], 1, []
    def add_atom(aname, res3, chain, rnum, xyz, elem, rec="ATOM  "):
        nonlocal atom_id
        x, y, z = xyz
        lines.append(f"{rec}{atom_id:5d} {aname:<4s} {res3:3s} {chain}{rnum:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 90.00          {elem:>2s}")
        atom_id += 1
    for (aa1, rnum), u_raw in zip(ligands, dirs):
        u, v, w = basis_from_dir(u_raw)
        res3 = AA3_MAP.get(aa1, "ALA")
        p_don = u * (2.28 if aa1 in ("C", "M") else 2.04)
        donor_coords.append((p_don, f"{aa1}{rnum}"))
        if aa1 == "H":
            ne2 = p_don; ce1 = ne2 + 1.32*(0.55*u + 0.83*v); nd1 = ce1 + 1.33*(0.90*u - 0.43*v); cg = nd1 + 1.37*(0.40*u - 0.91*v); cd2 = ne2 + 1.37*(0.65*u - 0.76*v); cb = cg + 1.50*u; ca = cb + 1.52*(0.8*u + 0.6*w)
            for nm, pt, el in [("CA",ca,"C"),("CB",cb,"C"),("CG",cg,"C"),("ND1",nd1,"N"),("CE1",ce1,"C"),("NE2",ne2,"N"),("CD2",cd2,"C")]: add_atom(nm, res3, "A", rnum, pt, el)
        elif aa1 == "C":
            sg = p_don; cb = sg + 1.81*(0.92*u + 0.39*v); ca = cb + 1.52*(0.85*u - 0.52*w)
            for nm, pt, el in [("CA",ca,"C"),("CB",cb,"C"),("SG",sg,"S")]: add_atom(nm, res3, "A", rnum, pt, el)
        elif aa1 in ("D", "E"):
            od1 = p_don; cg = od1 + 1.26*(0.88*u + 0.47*v); od2 = cg + 1.26*(-0.35*u + 0.93*v); cb = cg + 1.52*u; ca = cb + 1.52*(0.85*u + 0.52*w)
            d1, d2, c_at = ("OD1","OD2","CG") if aa1=="D" else ("OE1","OE2","CD")
            for nm, pt, el in [("CA",ca,"C"),("CB",cb,"C"),(c_at,cg,"C"),(d1,od1,"O"),(d2,od2,"O")]: add_atom(nm, res3, "A", rnum, pt, el)
        elif aa1 == "M":
            sd = p_don; ce = sd + 1.80*(0.3*u + 0.95*v); cg = sd + 1.80*(0.85*u - 0.52*v); cb = cg + 1.52*u; ca = cb + 1.52*(0.85*u + 0.52*w)
            for nm, pt, el in [("CA",ca,"C"),("CB",cb,"C"),("CG",cg,"C"),("SD",sd,"S"),("CE",ce,"C")]: add_atom(nm, res3, "A", rnum, pt, el)
        else:
            n_at = p_don; ca = n_at + 1.46*u; c_at = ca + 1.52*(0.7*u + 0.7*v)
            for nm, pt, el in [("N",n_at,"N"),("CA",ca,"C"),("C",c_at,"C")]: add_atom(nm, res3, "A", rnum, pt, el)
    m_elem = metal_sym.upper()
    lines.append(f"HETATM{atom_id:5d} {m_elem:<4s} {m_elem:3s} M 999    {0.0:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 99.00          {m_elem:>2s}")
    return "\n".join(lines), donor_coords, geom_name

@st.cache_data(ttl=3600)
def fetch_alphafold_pdb(acc, is_abeta42=False):
    target_acc = "P05067" if is_abeta42 else acc
    if not target_acc or target_acc == "N/A": return ""
    try:
        ra = requests.get(f"https://alphafold.ebi.ac.uk/api/prediction/{target_acc}", headers=HEADERS, timeout=15)
        if not (ra.ok and ra.json() and ra.json()[0].get("pdbUrl")): return ""
        rp = requests.get(ra.json()[0]["pdbUrl"], headers=HEADERS, timeout=20)
        if not rp.ok: return ""
        if not is_abeta42: return rp.text
        sliced = []
        for line in rp.text.splitlines():
            if line.startswith("ATOM  "):
                try:
                    rn = int(line[22:26].strip())
                    if 672 <= rn <= 713: sliced.append(line[:22] + f"{rn-671:4d}" + line[26:])
                except Exception: pass
        return "\n".join(sliced)
    except Exception: return ""

def render_3d_py3dmol(pdb_str, metal_sym, donor_coords, mode="complex", res_nums=None):
    view = py3Dmol.view(width=820, height=440)
    view.setBackgroundColor("#080C17")
    m_color = METAL_HEX.get(metal_sym, "#F59E0B")
    if mode == "complex":
        view.addModel(pdb_str, "pdb")
        view.setStyle({"chain": "A"}, {"stick": {"colorscheme": "slateCarbon", "radius": 0.22}})
        view.setStyle({"chain": "M"}, {"sphere": {"color": m_color, "radius": 0.85}})
        for pt, lbl in donor_coords:
            view.addCylinder({"start":{"x":0.0,"y":0.0,"z":0.0},"end":{"x":float(pt[0]),"y":float(pt[1]),"z":float(pt[2])},"radius":0.09,"color":m_color,"dashed":True,"fromCap":1,"toCap":1})
            view.addLabel(lbl, {"position":{"x":float(pt[0]*1.9),"y":float(pt[1]*1.9),"z":float(pt[2]*1.9)},"backgroundColor":"#0F172A","backgroundOpacity":0.8,"fontColor":"#F8FAFC","fontSize":12,"borderColor":m_color,"borderThickness":1})
        view.addLabel(metal_sym, {"position":{"x":0.0,"y":1.15,"z":0.0},"backgroundColor":m_color,"fontColor":"#05070E","fontSize":13,"bold":True})
        view.zoomTo()
    else:
        res_nums = res_nums or []
        donor_pts = []
        for line in pdb_str.splitlines():
            if line.startswith("ATOM  "):
                try:
                    rn = int(line[22:26].strip())
                    if rn in res_nums and line[12:16].strip() in ("NE2","ND1","SG","OD1","OE1","SD","OH","CA"):
                        donor_pts.append((rn, line[12:16].strip(), np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])))
                except Exception: pass
        best_pts = {}
        for rn, aname, pt in donor_pts:
            if rn not in best_pts or aname != "CA": best_pts[rn] = pt
        pts_list = list(best_pts.values())
        if pts_list:
            center = np.mean(pts_list[:4], axis=0)
            pdb_with_m = pdb_str + f"\nHETATM99999 {metal_sym:<4s} {metal_sym:3s} M 999    {center[0]:8.3f}{center[1]:8.3f}{center[2]:8.3f}  1.00 99.00          {metal_sym:>2s}"
        else: center, pdb_with_m = None, pdb_str
        view.addModel(pdb_with_m, "pdb")
        view.setStyle({"chain": "A"}, {"cartoon": {"color": "#475569", "opacity": 0.85}})
        if res_nums: view.setStyle({"chain": "A", "resi": res_nums}, {"cartoon": {"color": m_color}, "stick": {"colorscheme": "Jmol", "radius": 0.25}})
        if center is not None:
            view.setStyle({"chain": "M"}, {"sphere": {"color": m_color, "radius": 1.4}})
            for pt in pts_list[:4]:
                view.addCylinder({"start":{"x":float(center[0]),"y":float(center[1]),"z":float(center[2])},"end":{"x":float(pt[0]),"y":float(pt[1]),"z":float(pt[2])},"radius":0.14,"color":m_color,"dashed":True})
            view.zoomTo({"resi": res_nums})
        else: view.zoomTo()
    components.html(view._make_html(), height=455)

# Deduplicated (25 unique sites + 1 curated complex = 26 unique entries!)
# APP strictly carries intact APP E1 CuBD; cleaved Abeta sites live cleanly under ABETA42
BASE_CURATED_EPR_DB = {
    "APP": [
        ("Cu2+/Cu+ (APP E1 CuBD)", "Confirmed (X-ray/EPR/XAS)", "E1 CuBD (147-168)", "His147, His151, Tyr168 + 2 H2O", "5-coord sq.pyramidal; shifts APP processing away from Abeta (select ABETA42 for cleaved peptide sites)"),
    ],
    "ABETA42": [
        ("Cu2+ (Comp. I, pH 6-7)", "Confirmed (EPR/NMR)", "1-14", "Asp1 (NH2, COO-), His6 (Ne), His13 or His14 (Ne) [alt. occupancy]", "3N1O distorted sq.planar; redox-active ROS generator"),
        ("Cu2+ (Comp. II, high pH)", "Confirmed (EPR/NMR)", "2-14", "His6, His13, His14 + Ala2 carbonyl O", "3N1O sq.planar; equilibrates with Comp. I"),
        ("Cu+ (Reduced)", "Confirmed (XAS/NMR)", "13-14", "His13 (Nd), His14 (Nd)", "Linear 2-coordinate bis-His (d10, EPR-silent)"),
        ("Zn2+", "Confirmed (NMR/XAS)", "1-14", "His6, His13, His14 + Asp1/Glu11/Asp7", "Tetrahedral (d10, EPR-silent); drives rapid aggregation"),
    ],
    "MAPT": [
        ("Cu2+ (Tau441 MTBD)", "Confirmed (EPR/NMR)", "R2-R3 (299-330)", "His329, His330, His299 + O ligand", "Axial / sq.planar; accelerates fibril formation"),
        ("Cu+ (Reduced Tau441)", "Confirmed (XAS/NMR)", "R2-R3 (291-330)", "His299, Cys322, Cys291", "Trigonal 3-coordinate (d10, EPR-silent)"),
        ("Zn2+ (Tau441)", "Confirmed (NMR/ITC)", "MTBD + N-term", "His299, His330, Cys322, Asp295 (+ N-term sites)", "Tetrahedral (d10, EPR-silent); mutating Cys291/Cys322 abolishes Zn toxicity"),
    ],
    "SNCA": [
        ("Cu2+ (Non-acetylated, in vitro)", "Confirmed (EPR/NMR)", "N-term (1-50)", "Met1 (NH2), Asp2 (N-, COO-), His50", "2N2O / 3N1O sq.planar; catalyzes ROS & dopamine oxidation"),
        ("Cu2+ (N-acetylated, in vivo)", "Confirmed (EPR/NMR)", "His50 & C-term", "His50 (Val49/His50 amides) + C-term Asp121", "Met1 blocked in vivo; shifts coordination to His50 / C-term"),
        ("Cu+ (Reduced)", "Confirmed (XAS/NMR)", "N-term (1-5)", "Met1, Met5 thioethers", "d10 EPR-silent; redox-inert when membrane-bound"),
        ("Zn2+", "Confirmed (NMR)", "50, 121-135", "Asp121, Asp135, His50", "d10 EPR-silent; accelerates fibrillation"),
    ],
    "PRNP": [
        ("Cu2+ (Octarepeat, High Cu)", "Confirmed (EPR/X-ray)", "Octarepeats (60-91)", "His61/69/77/85 + 2 Gly backbone amides (N-) + Gly-CO", "3N1O sq.planar per octarepeat"),
        ("Cu2+ (Octarepeat, Low Cu)", "Confirmed (EPR)", "Octarepeats (60-91)", "His61, His69, His77, His85 (4x imidazole)", "4N sq.planar; high-affinity redox-silent copper buffer"),
        ("Cu2+ (Non-OR & Cis-Site)", "Confirmed (ESEEM/DEER)", "96, 111 & C-term 177", "His96, His111 + N-term His + C-term His177 (human P04156; His176 in mouse)", "Long-range cis-tether suppresses PrP neurotoxicity"),
        ("Zn2+", "Confirmed (NMR/ITC; Cu2+-competition EPR)", "Octarepeats (60-91)", "His61, His69, His77, His85 imidazoles", "d10 EPR-silent; drives cis-compaction & LRP1 endocytosis"),
    ],
    "SOD1": [
        ("Cu2+/Cu+ (Catalytic)", "Confirmed (X-ray/EPR)", "Active Site", "His46, His48, His63, His120", "Superoxide disproportionation (Cu2+ EPR-active; Cu+ d10)"),
        ("Zn2+ (Structural)", "Confirmed (X-ray/NMR)", "Zn Loop", "His63, His71, His80, Asp83", "Tetrahedral (d10, EPR-silent); loss destabilizes ALS mutants"),
        ("Cu (ALS Mutant Aberrant)", "Confirmed (MS/EPR)", "Dimer Interface", "Exposed Cys111", "Aberrant thiol coordination & disulfide oligomerization"),
    ],
    "HTT": [("Cu2+ / Cu+ (N171/Exon-1)", "Confirmed (TIMS-MS/EPR/XAS)", "N-term (1-171)", "His82, His98 (Cu2+); Met8 + N-term Cys (Cu+)", "Cys stabilizes Cu+ & drives Cu-induced oligomerization")],
    "TARDBP": [("Cu2+ / Zn2+ (RRM1 & RRM2)", "Confirmed (NMR/MS)", "166-175 & RRM2", "His166, Met167, Cys173, Cys175", "Cu2+ drives C173-175 disulfide misfolding; Zn2+ aggregates RRM2")],
    "FUS": [("Zn2+", "Confirmed (NMR)", "RanBP2 ZnF (422-453)", "Cys428, Cys433, Cys444, Cys447", "Tetrahedral Cys4 zinc finger (d10, EPR-silent)")],
    "PRKN": [("Zn2+", "Confirmed (X-ray/NMR)", "RING0/IBR/RING1/2", "Cys150, Cys166, Cys169, Cys182", "8 structural Zn2+ ions (d10); oxidative stress unfolds Parkin")],
    "SLC31A1": [("Cu2+ -> Cu+ (CTR1)", "Confirmed (EPR/XAS/X-ray)", "N-term (1-14) & TM", "Met1, Asp2, His3, His5, His6, Met7", "Reduces & imports Cu+")],
    "MT3": [("Zn2+, Cu+", "Confirmed (NMR/MS/XAS)", "Alpha & Beta domains", "Cys6, Cys8, Cys14, Cys16, Cys20, Cys22", "20 Cys thiolates (d10); swaps Cu safely with Abeta")],
}

CURATED_EPR_DB = {k: list(v) for k, v in BASE_CURATED_EPR_DB.items()}
for s in curations.get("sites", []):
    g = str(s.get("gene", "")).strip().upper()
    if g:
        CURATED_EPR_DB.setdefault(g, []).append((
            normalize_metal_label(s.get("metal", "Metal")),
            f"Confirmed ({s.get('method', 'Lab')}, {s.get('submitted_by', 'Curated')})",
            s.get("region", "Custom"),
            s.get("ligands", ""),
            f"{s.get('mechanism', '')} [Ref: {s.get('reference', 'N/A')}]"
        ))

CURATED_DISEASE_TAGS = {
    "APP":"AD","ABETA42":"AD","MAPT":"AD, FTD","SNCA":"PD, DLB, MSA","PRNP":"Prion, AD","SOD1":"ALS",
    "HTT":"HD","TARDBP":"ALS, FTD","FUS":"ALS, FTD","PRKN":"PD","SLC31A1":"PD","MT3":"AD, PD, HD",
    "NOX4":"AD","ELOVL7":"PD","PIKFYVE":"AD, PD","UNC13A":"ALS","QPCT":"AD, PD","CP":"NBIA, AD, PD",
    "SLC6A3":"PD","SLC6A2":"PD","SLC6A4":"AD, PD"
}
SEQ_CACHE = {"ABETA42": ("Abeta 1-42 Peptide (APP 672-713)", "P05067_Abeta", "DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVVIA")}
DISEASE_MAP = {"All NDDs": None, "Alzheimer's Disease (AD)": {"AD"}, "Parkinson's Disease (PD)": {"PD"}, "ALS / FTD": {"ALS", "FTD"}, "Huntington's Disease (HD)": {"HD"}, "Prion Disease": {"Prion"}, "NBIA": {"NBIA"}}

GENE_TO_DISEASES = {}
for _, row in atlas_df.iterrows():
    g = str(row["Gene"]).strip().upper()
    GENE_TO_DISEASES.setdefault(g, set()).update(t.strip() for t in str(row["Diseases"]).split(",") if t.strip())
for g, dt in CURATED_DISEASE_TAGS.items():
    if g in ("SLC6A2", "SLC6A3", "SLC6A4"): GENE_TO_DISEASES[g] = {x.strip() for x in dt.split(",") if x.strip()}
    else: GENE_TO_DISEASES.setdefault(g, set()).update(x.strip() for x in dt.split(",") if x.strip())
for s in curations.get("sites", []):
    g = str(s.get("gene", "")).strip().upper()
    if g: GENE_TO_DISEASES.setdefault(g, set()).update(x.strip() for x in str(s.get("diseases","")).split(",") if x.strip())
for c in curations.get("complexes", []):
    for gk in ("protein_a", "protein_b"):
        g = str(c.get(gk, "")).strip().upper()
        if g: GENE_TO_DISEASES.setdefault(g, set()).update(x.strip() for x in str(c.get("diseases","")).split(",") if x.strip())
for g in CURATED_EPR_DB:
    GENE_TO_DISEASES.setdefault(g, set())

ALL_GENES = sorted(GENE_TO_DISEASES.keys())
ALL_PROT_PLACEHOLDER = "-- All Proteins (Unlock Diseases) --"

@st.cache_data(ttl=3600)
def fetch_uniprot_full(gene_or_acc):
    sym = (gene_or_acc or "").strip().split()[0].upper()
    if sym in SEQ_CACHE:
        pn, acc, seq = SEQ_CACHE[sym]
        return sym, pn, acc, seq, [], "Extracellular/Secreted (Synaptic Cleft)", [], 0, []
    q = f"accession:{sym}" if (len(sym)==6 and sym[0].isalnum() and any(c.isdigit() for c in sym)) else f"gene_exact:{sym} AND organism_id:9606 AND reviewed:true"
    try:
        r = requests.get("https://rest.uniprot.org/uniprotkb/search", params={"query": q, "format": "json", "size": 1}, headers=HEADERS, timeout=15).json()
        if r.get("results"):
            e = r["results"][0]
            acc = e["primaryAccession"]
            rg = (e.get("genes") or [{}])[0].get("geneName", {}).get("value", sym)
            pn = e.get("proteinDescription", {}).get("recommendedName", {}).get("fullName", {}).get("value", rg)
            seq = e["sequence"]["value"]
            u_sites, disulf, domains = [], [], []
            for f in e.get("features", []):
                ft = f.get("type", "")
                if ft == "Disulfide bond":
                    loc = f.get("location") or {}
                    sv, ev = (loc.get("start") or {}).get("value"), (loc.get("end") or {}).get("value")
                    if isinstance(sv, int): disulf.append(sv - 1)
                    if isinstance(ev, int): disulf.append(ev - 1)
                elif ft in ("Domain", "Zinc finger", "Calcium binding"):
                    d_txt = f.get("description", "") or ft
                    if d_txt and d_txt not in domains: domains.append(d_txt)
                elif ft in ("Binding site", "Metal binding"):
                    lig = (f.get("ligand") or {}).get("name", "") or ""
                    desc = f.get("description", "") or ""
                    if any(t in f"{lig} {desc}".lower() for t in ["copper","cu(","zinc","zn(","iron","fe(","manganese","mn(","magnesium","mg(","calcium","ca(","heme"]):
                        pos = ((f.get("location") or {}).get("start") or {}).get("value")
                        if isinstance(pos, int) and 1 <= pos <= len(seq):
                            aa = seq[pos-1]
                            if aa == "G" or "amide" in desc.lower() or "backbone" in desc.lower():
                                u_sites.append((normalize_metal_label(lig or "Metal"), f"{aa}{pos} (backbone amide N-)"))
                            else:
                                u_sites.append((normalize_metal_label(lig or "Metal"), f"{aa}{pos}"))
            pdb_count = sum(1 for xr in e.get("uniProtKBCrossReferences", []) if xr.get("database") == "PDB")
            locs = [(sl.get("location") or {}).get("value", "") for c in e.get("comments", []) if c.get("commentType")=="SUBCELLULAR LOCATION" for sl in c.get("subcellularLocations", [])]
            comp = ", ".join([x for x in locs if x][:3]) or "Unannotated"
            return rg, pn, acc, seq, u_sites, comp, disulf, pdb_count, domains[:4]
    except Exception:
        pass
    return sym, sym, "N/A", "", [], "Unknown", [], 0, []

@torch.no_grad()
def predict_sequence_probs(seq, disulf_list=None, n_acetylated=False):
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
            if gi in disulf_idx: pm, ion, i_probs = 0.0, "None", [0.0]*6
            else:
                pm = float(p_bin[j]); i_probs = [float(x) for x in p_ion[j]]; ion = METALS[int(np.argmax(p_ion[j]))]
            if gi not in best_pos or pm > best_pos[gi][0]: best_pos[gi] = (pm, aa, ion, i_probs)
        if start + 1000 >= len(seq): break

    has_atcun = (not n_acetylated) and len(seq) >= 3 and seq[2] == "H"
    if has_atcun:
        for k in (0, 1, 2):
            best_pos[k] = (0.99, seq[k], "Cu", [0.99, 0.0, 0.0, 0.0, 0.0, 0.0])
    return best_pos, has_atcun

def render_legend_html():
    pills = [f"<span style='background:{bg}; border:1px solid {bdr}; color:{fg}; padding:2px 9px; border-radius:999px; font-weight:600;'>{m}</span>" for m, (bg, bdr, fg) in ION_STYLE.items()]
    return "<div class='nm-legend'><span style='color:#64748B; padding-top:2px;'>ION KEY</span> " + " ".join(pills) + "</div>"

def render_highlighted_html(seq, best_pos, thresh, offset=1, has_atcun=False):
    parts, flagged = ["<div class='nm-seq'>"], {}
    for i, aa in enumerate(seq):
        pm, _, ion, i_probs = best_pos[i]
        res_num = i + offset
        is_atcun_pos = has_atcun and i in (0, 1, 2)
        if is_atcun_pos or (pm >= thresh and aa in COORD_AAS):
            bg, bdr, fg = ION_STYLE.get(ion, ("rgba(148,163,184,0.15)", "#64748B", "#F8FAFC"))
            tag_lbl = f"{aa}{res_num}:ATCUN-Cu" if is_atcun_pos else f"{aa}{res_num}:{ion}"
            title_lbl = f"{aa}{res_num} · ATCUN 4N Cu2+ (Rule-Matched)" if is_atcun_pos else f"{aa}{res_num} · Bind={100*pm:.1f}% ({ion})"
            parts.append(f"<span title='{title_lbl}' style='background:{bg}; border:1px solid {bdr}; color:{fg}; font-weight:600; padding:1px 5px; margin:0 2px; border-radius:4px;'>{tag_lbl}</span>")
            flagged[i] = (pm, aa, ion, i_probs)
        else:
            parts.append(html.escape(aa))
    parts.append("</div>")
    return "".join(parts), flagged

def cluster_pockets_consistent(flagged, offset=1, has_atcun=False):
    pockets = []
    if has_atcun:
        pockets.append({
            "Range": f"{offset}-{offset+2}",
            "Pred_Metal": "Cu2+ (ATCUN 4N)",
            "Metal_Selectivity": "Cu2+ / Ni2+ (Deterministic Rule)",
            "AI_Confidence (%)": 99.0,
            "Confidence_Tier": "🟢 Rule-Verified (ATCUN)",
            "Ligands_Found": 3,
            "Donor_Geometry": "4N Square Planar (Free N-term NH2 + 2 amide N- + His3) · Femtomolar / Redox-Silent",
            "Coordinating_Residues": f"{flagged[0][1]}{offset} (N-term NH2), {flagged[1][1]}{offset+1} (amide N-), {flagged[2][1]}{offset+2} (amide N- & Nim)"
        })

    non_atcun = {k: v for k, v in flagged.items() if not (has_atcun and k in (0, 1, 2))}
    if not non_atcun: return pockets

    s_pos = sorted(non_atcun.keys())
    clusters, cur = [], [s_pos[0]]
    for p in s_pos[1:]:
        if p - cur[-1] <= 25: cur.append(p)
        else: clusters.append(cur); cur = [p]
    clusters.append(cur)

    for cl in clusters:
        if len(cl) >= 2:
            pocket_ion_vec = np.zeros(len(METALS))
            aas, labs, tot = [], [], 0.0
            for idx in cl:
                pm, aa, _, i_probs = non_atcun[idx]
                pocket_ion_vec += pm * np.array(i_probs)
                tot += pm; aas.append(aa); labs.append(f"{aa}{idx+offset}")
            if pocket_ion_vec.sum() > 0: pocket_ion_vec = pocket_ion_vec / pocket_ion_vec.sum()
            top2_idx = np.argsort(pocket_ion_vec)[::-1][:2]
            sel_str = " · ".join(f"{METALS[k]} ({round(100*pocket_ion_vec[k])}%)" for k in top2_idx if pocket_ion_vec[k] >= 0.10)
            dom_m = normalize_metal_label(METALS[int(top2_idx[0])])
            avg_pct = round(100.0 * tot / len(cl), 1)
            pockets.append({
                "Range": f"{cl[0]+offset}-{cl[-1]+offset}",
                "Pred_Metal": dom_m,
                "Metal_Selectivity": sel_str or dom_m,
                "AI_Confidence (%)": avg_pct,
                "Confidence_Tier": get_tier(avg_pct),
                "Ligands_Found": len(cl),
                "Donor_Geometry": classify_donor_geometry(aas),
                "Coordinating_Residues": ", ".join(labs[:10]) + ("..." if len(labs)>10 else "")
            })
    return pockets

def get_compatible_genes(disease_label):
    codes = DISEASE_MAP.get(disease_label)
    if not codes: return ALL_GENES
    return sorted([g for g in ALL_GENES if codes & GENE_TO_DISEASES.get(g, set())])

def get_compatible_diseases(gene_symbol):
    if not gene_symbol or gene_symbol == ALL_PROT_PLACEHOLDER or gene_symbol.upper() not in GENE_TO_DISEASES:
        return list(DISEASE_MAP.keys())
    g_tags = GENE_TO_DISEASES[gene_symbol.upper()]
    compat = ["All NDDs"]
    for d_lbl, codes in DISEASE_MAP.items():
        if codes and (codes & g_tags): compat.append(d_lbl)
    return compat

def on_disease_change():
    d, p = st.session_state["nm_dis"], st.session_state["nm_prot"]
    compat_p = get_compatible_genes(d)
    if p != ALL_PROT_PLACEHOLDER and p not in compat_p:
        st.session_state["nm_prot"] = compat_p[0] if compat_p else ALL_PROT_PLACEHOLDER

def on_protein_change():
    p, d = st.session_state["nm_prot"], st.session_state["nm_dis"]
    if p == ALL_PROT_PLACEHOLDER: st.session_state["nm_dis"] = "All NDDs"
    elif d not in get_compatible_diseases(p): st.session_state["nm_dis"] = "All NDDs"

def reset_filters():
    st.session_state["nm_dis"] = "All NDDs"
    st.session_state["nm_prot"] = ALL_PROT_PLACEHOLDER
    st.session_state["custom_gene_input"] = ""

n_curated_sites = sum(len(v) for v in CURATED_EPR_DB.values()) + len(curations.get("complexes", []))
n_canonical = int(atlas_df["Status"].isin(["Annotated_UniProt_Training", "Canonical_Metal_Family"]).sum())
n_uncurated_ai = int((atlas_df["Status"] == "Uncurated_AI_Candidate").sum())

st.markdown(f"""
<div class="nm-nav">
  <div class="nm-brand"><span class="nm-mark"></span> {APP_NAME}</div>
  <div class="nm-meta"><span class="nm-live-dot"></span> v5.1 AUDITED · {device.upper()} · UCSC MILLHAUSER LAB</div>
</div>
<div class="nm-hero">
  <div class="nm-eyebrow">Computational Biometal Intelligence</div>
  <div class="nm-headline">Mapping Metal Coordination Across the Neurodegenerative Proteome</div>
  <div class="nm-sub">Separating experimentally characterized EPR/NMR/XAS coordination spheres and canonical metal families from unvalidated AI predictions across Alzheimer's, Parkinson's, ALS, and prion biology.</div>
</div>
<div class="nm-stats">
  <div class="nm-stat"><div class="nm-stat-val">{n_curated_sites}</div><div class="nm-stat-lbl">Experimentally Characterized</div></div>
  <div class="nm-stat"><div class="nm-stat-val">{n_canonical}</div><div class="nm-stat-lbl">Canonical / UniProt Pockets</div></div>
  <div class="nm-stat"><div class="nm-stat-val">{n_uncurated_ai}</div><div class="nm-stat-lbl">AI-Predicted (Uncurated)</div></div>
  <div class="nm-stat"><div class="nm-stat-val">96.0% Detection</div><div class="nm-stat-lbl">Stage 1 Held-Out ROC-AUC</div></div>
</div>
""", unsafe_allow_html=True)

with st.expander("📊 Quick Validation Summary & Limitations (See Tab 07 for Full Methodology)"):
    st.markdown("""
    * **Stage 1 (Metal vs. Non-Binding Detector):** Held-out unseen-protein **ROC-AUC = 0.960** (`96%` ranking accuracy separating true binding vs. non-binding residues).
    * **Stage 2 (6-Metal Classifier F1):** `Zn` 0.826 (n=564), `Ca` 0.780 (n=431), `Mg` 0.514 (n=88), `Mn` 0.479 (n=82), `Fe` 0.143 (n=51), `Cu` (low human PDB test support; supplemented with conserved mammalian sites + deterministic ATCUN rule).
    * **Calibration Note:** Neural confidence `%` reflects **motif familiarity**, not physical $K_d$ or novelty. See **Tab 07 · Methodology & Validation** for full details.
    """)

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "01 · Protein & Disease Lookup",
    "02 · NDD Metallome Explorer",
    "03 · Sequence & Mutant Scanner",
    "04 · Complex Bridge [BETA]",
    "05 · Update & Submit",
    "06 · How Metals Accelerate NDDs",
    "07 · Methodology & Validation"
])

with tab1:
    st.markdown("<span style='font-family:JetBrains Mono,monospace;font-size:0.75rem;color:#64748B;'>FLAGSHIP BENCHMARKS &amp; TARGETS</span>", unsafe_allow_html=True)
    qcols = st.columns(7)
    quick_targets = ["ABETA42", "PRNP", "MAPT", "SNCA", "CLU", "CACNA1A", "GM2A"]
    if "nm_dis" not in st.session_state: st.session_state["nm_dis"] = "Alzheimer's Disease (AD)"
    if "nm_prot" not in st.session_state: st.session_state["nm_prot"] = "ABETA42"
    for qc, qg in zip(qcols, quick_targets):
        if qc.button(qg, use_container_width=True):
            st.session_state["nm_prot"] = qg
            compat_d = get_compatible_diseases(qg)
            if st.session_state["nm_dis"] not in compat_d:
                st.session_state["nm_dis"] = compat_d[1] if len(compat_d) > 1 else "All NDDs"
            st.session_state["custom_gene_input"] = ""

    dis_choices = get_compatible_diseases(st.session_state["nm_prot"])
    if st.session_state["nm_dis"] not in dis_choices: st.session_state["nm_dis"] = "All NDDs"
    prot_choices = [ALL_PROT_PLACEHOLDER] + get_compatible_genes(st.session_state["nm_dis"])
    if st.session_state["nm_prot"] not in prot_choices: st.session_state["nm_prot"] = prot_choices[1] if len(prot_choices) > 1 else ALL_PROT_PLACEHOLDER

    c1, c2, c3 = st.columns([2, 2.2, 0.9])
    with c1: dis_sel = st.selectbox(f"1. Disease ({len(dis_choices)-1} compatible)" if st.session_state["nm_prot"] != ALL_PROT_PLACEHOLDER else "1. Disease (All NDDs)", dis_choices, key="nm_dis", on_change=on_disease_change)
    with c2: prot_sel = st.selectbox(f"2. Protein ({len(prot_choices)-1} compatible)", prot_choices, key="nm_prot", on_change=on_protein_change)
    with c3:
        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        st.button("↺ Reset Both", on_click=reset_filters, use_container_width=True)

    custom_gene = st.text_input("Or query ANY human gene symbol from UniProt:", key="custom_gene_input", placeholder="e.g. CLU, CACNA1A, GM2A, TREM2, APOE, NOX4...")
    target_gene = custom_gene.strip() if custom_gene.strip() else prot_sel

    if target_gene == ALL_PROT_PLACEHOLDER:
        st.info("Pick a **Protein** (from the dropdown or flagship buttons above) or select a **Disease** first to see its compatible proteins.")
    else:
        with st.spinner(f"Querying NEUROMETAL for {target_gene}..."):
            sym, pname, acc, seq, u_sites, comp, disulf, pdb_cnt, domains = fetch_uniprot_full(target_gene)
            if not seq: st.error(f"Could not find human protein `{target_gene}` in UniProt.")
            else:
                dtags = sorted(GENE_TO_DISEASES.get(sym.upper(), set()) | GENE_TO_DISEASES.get(target_gene.upper(), set()))
                d_str = ", ".join(dtags) if dtags else "General / User Query"
                sel_codes = DISEASE_MAP.get(dis_sel)
                if custom_gene.strip() and sel_codes and dtags and not (sel_codes & set(dtags)):
                    st.warning(f"⚠️ Note: `{sym}` is linked to `{d_str}`, which is NOT associated with **{dis_sel}**.")

                rows = []
                has_curated_or = False
                for key in (target_gene.upper(), sym.upper()):
                    if key in CURATED_EPR_DB:
                        for met, ev, reg, ligs, geom in CURATED_EPR_DB[key]:
                            rows.append({"Metal_Ion": met, "Evidence_&_Confidence": ev, "Region": reg, "Coordinating_Residues_&_Donors": ligs, "Geometry_&_Mechanism": geom})
                            if "Octarepeat" in reg: has_curated_or = True
                        break

                if u_sites:
                    by_m = {}
                    for m, pos in u_sites: by_m.setdefault(m, []).append(pos)
                    for m, plist in by_m.items():
                        if sym.upper() == "PRNP" and has_curated_or and m == "Cu2+":
                            continue
                        rows.append({"Metal_Ion": m, "Evidence_&_Confidence": "Confirmed (UniProt/Crystal)", "Region": "UniProt Annotated Site", "Coordinating_Residues_&_Donors": ", ".join(plist), "Geometry_&_Mechanism": "Annotated ligand site in UniProtKB"})

                bp, has_atc = predict_sequence_probs(seq, disulf, n_acetylated=(sym.upper() == "SNCA"))
                seq_html, flagged = render_highlighted_html(seq, bp, 0.65, offset=1, has_atcun=has_atc)
                for pk in cluster_pockets_consistent(flagged, offset=1, has_atcun=has_atc):
                    rows.append({"Metal_Ion": f"{pk['Pred_Metal']} (AI Predicted)", "Evidence_&_Confidence": f"AI: {pk['AI_Confidence (%)']}% {pk['Confidence_Tier']} ({pk['Ligands_Found']} ligands)", "Region": f"Residues {pk['Range']}", "Coordinating_Residues_&_Donors": pk["Coordinating_Residues"], "Geometry_&_Mechanism": f"{pk['Donor_Geometry']} · Selectivity: {pk['Metal_Selectivity']}"})

                if not rows:
                    rows.append({"Metal_Ion": "None Detected", "Evidence_&_Confidence": "No curated sites & no AI pocket >= 65%", "Region": "-", "Coordinating_Residues_&_Donors": "-", "Geometry_&_Mechanism": "Try Tab 03 with lower threshold"})

                norm_metals = []
                for r in rows:
                    if r["Metal_Ion"] == "None Detected": continue
                    base_m = normalize_metal_label(r["Metal_Ion"].split(" (")[0].split("/")[0])
                    if base_m not in norm_metals: norm_metals.append(base_m)
                metals_summary = ", ".join(norm_metals) if norm_metals else "None Detected"
                fam_note = CANONICAL_FAMILY_MAP.get(sym.upper(), ", ".join(domains) if domains else "No canonical metal family override")

                st.markdown(f"""
                <div class="nm-card">
                  <div class="nm-card-title">{html.escape(sym)} <span style="color:#64748B;font-weight:400;">— {html.escape(pname)}</span></div>
                  <div class="nm-card-meta">
                    UniProt: <span style="color:#38BDF8;">{acc}</span> &nbsp;·&nbsp; Length: {len(seq)} aa &nbsp;·&nbsp; PDB Structures: <span style="color:#E2E8F0;">{pdb_cnt}</span> &nbsp;·&nbsp; NDDs: <span style="color:#E2E8F0;">{html.escape(d_str)}</span><br>
                    Compartment: {html.escape(comp)} &nbsp;·&nbsp; Family/Domain Cross-Check: <span style="color:#A78BFA;">{html.escape(fam_note)}</span><br>
                    Metals Identified: <span style="color:#FCD34D;font-weight:600;">{html.escape(metals_summary)}</span>
                  </div>
                </div>
                """, unsafe_allow_html=True)
                if sym.upper() == "APP" and target_gene.upper() != "ABETA42":
                    st.caption("ℹ️ Looking for cleaved Amyloid-β peptide coordination (`Comp. I / II, Cu+, Zn2+`)? Select **`ABETA42`** above—BACE1 cleavage creates the free N-terminal amine on Asp1 required for Component I.")
                st.caption("`AI_Confidence (%)` = average Stage-1 binding probability across all ligands in pocket (uncalibrated; reflects motif familiarity, not physical $K_d$).")
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

                rel_cplx = [c for c in curations.get("complexes", []) if sym.upper() in (str(c.get("protein_a","")).upper(), str(c.get("protein_b","")).upper()) or target_gene.upper() in (str(c.get("protein_a","")).upper(), str(c.get("protein_b","")).upper())]
                if rel_cplx:
                    st.markdown("**Experimentally Characterized Metal-Bridged Complexes Involving This Protein:**")
                    st.dataframe(pd.DataFrame(rel_cplx)[["protein_a","protein_b","metal","shared_ligands","mechanism","method","reference"]], use_container_width=True, hide_index=True)

                st.markdown("**Molecular Sequence Readout** *(hover highlighted ligands for probability)*")
                st.markdown(render_legend_html() + seq_html, unsafe_allow_html=True)

                st.markdown("---")
                st.markdown("### ◆ 3D Generative Metal–Protein Coordination Visualizer")
                valid_sites = [r for r in rows if r["Metal_Ion"] != "None Detected"]
                if valid_sites:
                    site_labels = [f"{r['Metal_Ion']} — {r['Region']} ({r['Coordinating_Residues_&_Donors'][:45]})" for r in valid_sites]
                    vc1, vc2 = st.columns([2, 1])
                    with vc1: sel_idx = st.selectbox("Select Metal Site to Visualize in 3D:", range(len(site_labels)), format_func=lambda i: site_labels[i])
                    with vc2: view_mode = st.radio("3D View Mode:", ["Generative Coordination Complex (Atomistic)", "Full AlphaFold 3D Context"], horizontal=False)
                    chosen = valid_sites[sel_idx]
                    raw_m = chosen["Metal_Ion"].split(" (")[0].replace("2+", "").replace("+", "").replace("3+", "").split("/")[0].strip()
                    metal_sym = raw_m if raw_m in METAL_HEX else "Cu"
                    ligs = parse_ligands_for_3d(chosen["Coordinating_Residues_&_Donors"], seq)
                    if view_mode.startswith("Generative"):
                        if ligs:
                            pdb_gen, d_coords, geom_lbl = build_generative_complex_pdb(metal_sym, ligs)
                            st.caption(f"Interactive 3D **Generative Induced-Fit Model** · Geometry: **{geom_lbl}** · Metal: **{metal_sym}** · Drag to rotate, scroll to zoom.")
                            render_3d_py3dmol(pdb_gen, metal_sym, d_coords, mode="complex")
                        else: st.info("Could not parse residue numbers for 3D complex generation on this site.")
                    else:
                        af_pdb = fetch_alphafold_pdb(acc, is_abeta42=(target_gene.upper() == "ABETA42" or acc == "P05067_Abeta"))
                        if af_pdb:
                            st.caption(f"Interactive **AlphaFold 3D Structure** ({acc}) with predicted **{metal_sym}** site & coordinating side chains highlighted.")
                            render_3d_py3dmol(af_pdb, metal_sym, [], mode="alphafold", res_nums=[n for _, n in ligs])
                        else: st.warning("AlphaFold DB PDB not available for this length/entry—switch to 'Generative Coordination Complex (Atomistic)' above.")

with tab2:
    f1, f2, f3 = st.columns(3)
    with f1: gf = st.text_input("Filter Gene / UniProt")
    with f2: df_dis = st.selectbox("Disease", ["All","AD","PD","ALS","FTD","HD","Prion","NBIA"])
    with f3: df_met = st.selectbox("Predicted Metal", ["All"] + METALS)
    f4, f5, f6 = st.columns(3)
    with f4: cf = st.selectbox("Brain Compartment", ["Synapse / Extracellular / Endosome / ER / Mito Only", "All Compartments"])
    with f5: sf = st.selectbox("Novelty / Curation Status", ["Uncurated_AI_Candidate", "Experimentally_Characterized", "Canonical_Metal_Family", "Annotated_UniProt_Training", "All"])
    with f6: zf = st.checkbox("Hide Skin/Muscle/Canonical ZNF TFs", value=True)
    d = atlas_df.copy()
    if gf.strip(): d = d[d["Gene"].str.upper().str.contains(gf.strip().upper(), na=False) | d["UniProt"].str.upper().str.contains(gf.strip().upper(), na=False)]
    if df_dis != "All": d = d[d["Diseases"].str.contains(df_dis, na=False)]
    if df_met != "All": d = d[d["Pred_Metal"] == df_met]
    if cf != "All Compartments": d = d[d["Compartment"].str.contains("Synapse|Extracellular|Endosome|ER|Mitochondria", na=False)]
    if sf != "All": d = d[d["Status"] == sf]
    if zf: d = d[~d["Gene"].isin(["FLG","HRNR","TTN"]) & ~d["Gene"].str.startswith(("ZNF","ZKSCAN","ZSCAN","ZBTB"))]
    st.caption(f"Showing top {min(150, len(d))} of {len(d)} matching pockets. `Uncurated_AI_Candidate` = not in our curated EPR/NMR set and not flagged as a textbook kinase/EF-hand/C1/PDE/ZIP/heme family (verify literature before claiming novelty).")
    st.dataframe(d[["Gene","UniProt","Status","Family_CrossCheck","Diseases","Compartment","Pred_Metal","AI_Confidence (%)","Confidence_Tier","Ligands_Found","Range","Donor_Geometry","Coordinating_Residues"]].head(150), use_container_width=True, hide_index=True)

with tab3:
    st.markdown("Paste any peptide, truncated fragment (default example: **Aβ4–42**), or pathogenic mutant. Set **Start Residue Offset** so numbering matches literature (e.g., `4` for Aβ4–42).")
    seq_in = st.text_area("Amino Acid Sequence (1-letter code)", value="FRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVVIA", height=105)
    sc1, sc2, sc3 = st.columns(3)
    with sc1: offset_num = st.number_input("Start Residue Number (Offset)", min_value=1, max_value=10000, value=4, step=1)
    with sc2: n_acet = st.checkbox("N-terminally Acetylated? (blocks free NH2 / ATCUN)", value=False)
    with sc3: thr_pct = st.slider("Minimum Per-Residue Confidence (%)", 40, 90, 65, 5)
    if st.button("Run Sequence Scanner", type="primary"):
        clean_s = "".join(c for c in seq_in.upper() if c.isalpha())
        if len(clean_s) < 3: st.warning("Enter at least 3 amino acids.")
        else:
            bp_c, has_atc = predict_sequence_probs(clean_s, n_acetylated=n_acet)
            html_c, fl_c = render_highlighted_html(clean_s, bp_c, thr_pct / 100.0, offset=int(offset_num), has_atcun=has_atc)
            pks = cluster_pockets_consistent(fl_c, offset=int(offset_num), has_atcun=has_atc)
            if has_atc:
                st.success(f"ATCUN Motif Detected ({clean_s[0]}{int(offset_num)}-{clean_s[1]}{int(offset_num)+1}-{clean_s[2]}{int(offset_num)+2}) · Scanned {len(clean_s)} aa · {len(pks)} pocket(s) found.")
            else:
                st.success(f"Scanned {len(clean_s)} aa (offset {int(offset_num)}) · Flagged {len(fl_c)} ligands forming {len(pks)} pocket(s).")
            st.markdown(render_legend_html() + html_c, unsafe_allow_html=True)
            if pks: st.dataframe(pd.DataFrame(pks).sort_values(["AI_Confidence (%)","Ligands_Found"], ascending=False), use_container_width=True, hide_index=True)

with tab4:
    st.markdown("""
    <div class="nm-beta">
      <div style="font-family:'JetBrains Mono',monospace;font-size:0.74rem;color:#F59E0B;font-weight:700;letter-spacing:0.1em;margin-bottom:4px;">EXPERIMENTAL BETA v0.2 · SAME-ION INTERMOLECULAR BRIDGE SCREEN</div>
      <div style="font-size:0.88rem;color:#CBD5E1;line-height:1.5;">Enforces <b>same-metal agreement</b> on both Protein A and Protein B (scoring <code>P_bind × P(selected_ion)</code>) and compares predicted bridge pairs against curated experimental complexes.</div>
    </div>
    """, unsafe_allow_html=True)
    KNOWN_PRIORS = {"PRNP":["ABETA42","APP","LRP1","CLU","MAPT","SNCA","SLC39A6","SLC39A10","GRIN2B"],"APP":["PRNP","CLU","APOE","LRP1","BACE1","TREM2","MAPT","SLC31A1","MT3"],"ABETA42":["PRNP","CLU","APOE","LRP1","TREM2","MAPT","SNCA","MT3","SLC31A1"],"MAPT":["SNCA","APP","PRNP","CLU","BIN1","LRP1"],"SNCA":["MAPT","APP","PRNP","PRKN","LRRK2","ATP13A2","MT3"]}
    for c in curations.get("complexes", []):
        a, b = str(c.get("protein_a","")).upper(), str(c.get("protein_b","")).upper()
        if a and b:
            KNOWN_PRIORS.setdefault(a, [])
            if b not in KNOWN_PRIORS[a]: KNOWN_PRIORS[a].insert(0, b)
            KNOWN_PRIORS.setdefault(b, [])
            if a not in KNOWN_PRIORS[b]: KNOWN_PRIORS[b].insert(0, a)
    c_pa, c_pb, c_pm = st.columns([2, 2, 1])
    with c_pa: pa = st.selectbox("[BETA] Protein A", ALL_GENES, index=ALL_GENES.index("PRNP") if "PRNP" in ALL_GENES else 0)
    priors = KNOWN_PRIORS.get(pa.upper(), ["ABETA42", "APP", "PRNP", "CLU", "MAPT"])
    with c_pb: pb = st.selectbox("[BETA] Protein B (Prioritized)", priors + [g for g in ALL_GENES if g not in priors], index=0)
    with c_pm: bridge_metal = st.selectbox("[BETA] Bridging Ion", ["Cu", "Zn", "Fe", "Mn"], index=0)
    thr_b = st.slider("[BETA] Minimum Binding Confidence (%)", 40, 90, 55, 5)
    if st.button("Run Same-Ion Beta Bridge Screen"):
        rA, rB = fetch_uniprot_full(pa), fetch_uniprot_full(pb)
        if not rA[3] or not rB[3]: st.error("Could not resolve one or both sequences.")
        else:
            matched_cur = [c for c in curations.get("complexes", []) if {pa.upper(), pb.upper()} == {str(c.get("protein_a","")).upper(), str(c.get("protein_b","")).upper()}]
            if matched_cur:
                st.info(f"**Curated Complex Ground Truth Found:** `{matched_cur[0]['shared_ligands']}` ({matched_cur[0]['method']}, Ref: {matched_cur[0]['reference']})")

            m_idx = METALS.index(bridge_metal)
            bpA, _ = predict_sequence_probs(rA[3], rA[6], n_acetylated=(rA[0]=="SNCA"))
            bpB, _ = predict_sequence_probs(rB[3], rB[6], n_acetylated=(rB[0]=="SNCA"))

            def get_ion_specific_hits(seq, bp):
                hits, parts = [], ["<div class='nm-seq'>"]
                bg, bdr, fg = ION_STYLE[bridge_metal]
                for i, aa in enumerate(seq):
                    pm, _, _, i_probs = bp[i]
                    ion_score = pm * i_probs[m_idx]
                    if pm >= (thr_b / 100.0) and aa in COORD_AAS:
                        parts.append(f"<span title='{aa}{i+1} · Bind={100*pm:.0f}%, P({bridge_metal})={100*i_probs[m_idx]:.0f}%' style='background:{bg}; border:1px solid {bdr}; color:{fg}; font-weight:600; padding:1px 5px; margin:0 2px; border-radius:4px;'>{aa}{i+1}</span>")
                        hits.append((i+1, aa, pm, i_probs[m_idx], ion_score))
                    else:
                        parts.append(html.escape(aa))
                parts.append("</div>")
                hits.sort(key=lambda x: x[4], reverse=True)
                return "".join(parts), hits

            hA, hitsA = get_ion_specific_hits(rA[3], bpA)
            hB, hitsB = get_ion_specific_hits(rB[3], bpB)

            pairs = []
            for pA, aA, pmA, ipA, scA in hitsA[:10]:
                for pB, aB, pmB, ipB, scB in hitsB[:10]:
                    pairs.append({
                        f"{rA[0]}_Ligand": f"{aA}{pA} (bind={round(100*pmA)}%, {bridge_metal}={round(100*ipA)}%)",
                        f"{rB[0]}_Ligand": f"{aB}{pB} (bind={round(100*pmB)}%, {bridge_metal}={round(100*ipB)}%)",
                        "Bridging_Ion": bridge_metal,
                        "Pair_Score (%)": round(100.0 * (scA + scB) / 2.0, 1)
                    })
            cA, cB = st.columns(2)
            with cA: st.markdown(f"**{rA[0]} Candidate {bridge_metal} Ligands**"); st.markdown(hA, unsafe_allow_html=True)
            with cB: st.markdown(f"**{rB[0]} Candidate {bridge_metal} Ligands**"); st.markdown(hB, unsafe_allow_html=True)
            if pairs:
                st.markdown("**Ranked Same-Ion Intermolecular Bridge Candidates** *(compare against curated EPR sites above if known)*")
                st.dataframe(pd.DataFrame(pairs).sort_values("Pair_Score (%)", ascending=False).head(25), use_container_width=True, hide_index=True)
            else:
                st.warning(f"No ligand pairs found at >= {thr_b}% binding confidence—try lowering the slider to 45%.")

with tab5:
    st.markdown("### ◆ Living Database: Confirm Predictions & Log New Discoveries")
    st.caption("All Confirmed entries require a published DOI/PMID or lab reference and are recorded in an immutable Audit Log.")
    admin_pin_secret = get_secret("ADMIN_PIN")
    entered_pin = st.text_input("Lab Curator Admin PIN (optional — leave blank to submit to Pending Review)", type="password")
    is_admin = bool(admin_pin_secret and entered_pin == admin_pin_secret)
    if entered_pin and not is_admin: st.error("PIN does not match ADMIN_PIN in Streamlit Secrets.")
    elif is_admin: st.success("🔓 Lab Curator Mode Active — submissions publish directly to GitHub with Audit Log tracking!")

    sub_t1, sub_t2, sub_t3 = st.tabs(["Confirm / Add Protein Metal Site", "Log New Metal-Bridged Complex", "Review Queue, Audit Log & Auto-Sync"])
    with sub_t1:
        with st.form("form_site"):
            sc1, sc2, sc3 = st.columns(3)
            with sc1: s_gene = st.text_input("Protein / Gene Symbol*", placeholder="e.g. CLU, CACNA1A")
            with sc2: s_dis  = st.text_input("Disease(s)*", placeholder="e.g. AD, PD")
            with sc3: s_met  = st.selectbox("Confirmed Metal*", ["Cu2+", "Cu+", "Zn2+", "Fe3+", "Fe2+", "Mn2+", "Mg2+", "Ca2+"])
            sc4, sc5 = st.columns(2)
            with sc4: s_reg = st.text_input("Region / Domain", placeholder="e.g. 205-261 or C-term IDR")
            with sc5: s_lig = st.text_input("Coordinating Residues & Donors*", placeholder="e.g. H205, H213, H217")
            s_mech = st.text_input("Geometry / Mechanism", placeholder="e.g. 3N1O sq.planar; competes with Abeta")
            sc6, sc7, sc8 = st.columns(3)
            with sc6: s_meth = st.selectbox("Experimental Method*", ["Pulsed EPR (ESEEM/DEER)", "CW-EPR", "NMR", "XAS / EXAFS", "X-ray / Cryo-EM", "Native MS", "ITC / UV-Vis", "Other"])
            with sc7: s_ref  = st.text_input("Mandatory DOI / PMID / Lab Ref*", placeholder="e.g. 10.1016/j.jbc.2025...")
            with sc8: s_who  = st.text_input("Researcher / Lab*", placeholder="e.g. Millhauser Lab")
            submit_site = st.form_submit_button("Submit Confirmed Metal Site", type="primary")
        if submit_site:
            if not s_gene.strip() or not s_lig.strip() or not s_ref.strip():
                st.warning("Gene Symbol, Coordinating Residues, and DOI/PMID/Reference are ALL required.")
            elif ("EPR" in s_meth) and (s_met in EPR_SILENT_IONS):
                st.error(f"Bioinorganic Validation Error: `{s_met}` is diamagnetic (d10/d0) and **EPR-silent**! Please select NMR, XAS / EXAFS, X-ray / Cryo-EM, Native MS, or ITC / UV-Vis.")
            else:
                entry = {"type":"site","gene":s_gene.strip().upper(),"diseases":s_dis.strip() or "NDD","metal":s_met,"region":s_reg.strip() or "Curated Site","ligands":s_lig.strip(),"mechanism":s_mech.strip() or "Experimentally confirmed metal binding","method":s_meth,"reference":s_ref.strip(),"submitted_by":s_who.strip() or "Researcher","date":datetime.date.today().isoformat()}
                if is_admin:
                    curations["sites"].append(entry)
                    _, msg = save_curations_to_github(curations, f"Confirm metal site: {entry['gene']} ({entry['metal']})", actor=entry["submitted_by"], action="APPROVE_SITE")
                    st.success(f"Published `{entry['gene']}` ({entry['metal']})! {msg}")
                else:
                    curations["pending"].append(entry)
                    _, msg = save_curations_to_github(curations, f"Pending site submission: {entry['gene']}", actor=entry["submitted_by"], action="SUBMIT_PENDING_SITE")
                    st.info(f"Submitted `{entry['gene']}` to Pending Review Queue! {msg}")

    with sub_t2:
        with st.form("form_complex"):
            cc1, cc2, cc3 = st.columns(3)
            with cc1: c_a = st.text_input("Protein A*", placeholder="e.g. PRNP")
            with cc2: c_b = st.text_input("Protein B*", placeholder="e.g. CLU or ABETA42")
            with cc3: c_m = st.selectbox("Bridging Metal*", ["Cu2+", "Cu+", "Zn2+", "Fe3+", "Fe2+", "Mn2+"])
            c_dis  = st.text_input("Disease(s)", placeholder="e.g. AD, Prion")
            c_ligs = st.text_input("Shared Coordinating Ligands*", placeholder="e.g. PrP His96/111 <-> CLU His205/213")
            c_mech = st.text_input("Mechanism / Effect", placeholder="e.g. Metal-bridged ternary complex")
            cc4, cc5, cc6 = st.columns(3)
            with cc4: c_meth = st.selectbox("Method*", ["Mixed-Isotope ESEEM / DEER", "NMR", "XAS / EXAFS", "Cryo-EM / X-ray", "Native MS / FRET", "Other"])
            with cc5: c_ref  = st.text_input("Mandatory DOI / Reference*", placeholder="e.g. 10.1016/...")
            with cc6: c_who  = st.text_input("Researcher / Lab*", placeholder="e.g. Millhauser Lab")
            submit_cplx = st.form_submit_button("Submit Metal-Bridged Complex", type="primary")
        if submit_cplx:
            if not c_a.strip() or not c_b.strip() or not c_ligs.strip() or not c_ref.strip():
                st.warning("Protein A, Protein B, Shared Ligands, and DOI/Reference are ALL required.")
            elif ("ESEEM" in c_meth or "DEER" in c_meth) and (c_m in EPR_SILENT_IONS):
                st.error(f"Bioinorganic Validation Error: `{c_m}` is diamagnetic (d10/d0) and **EPR-silent**! Choose NMR, XAS, Cryo-EM, or Native MS.")
            else:
                entry = {"type":"complex","protein_a":c_a.strip().upper(),"protein_b":c_b.strip().upper(),"metal":c_m,"diseases":c_dis.strip() or "NDD","shared_ligands":c_ligs.strip(),"mechanism":c_mech.strip() or "Metal-bridged NDD complex","method":c_meth,"reference":c_ref.strip(),"submitted_by":c_who.strip() or "Researcher","date":datetime.date.today().isoformat()}
                if is_admin:
                    curations["complexes"].append(entry)
                    _, msg = save_curations_to_github(curations, f"Confirm complex: {entry['protein_a']}-{entry['metal']}-{entry['protein_b']}", actor=entry["submitted_by"], action="APPROVE_COMPLEX")
                    st.success(f"Published `{entry['protein_a']} – {entry['metal']} – {entry['protein_b']}`! {msg}")
                else:
                    curations["pending"].append(entry)
                    _, msg = save_curations_to_github(curations, f"Pending complex submission: {entry['protein_a']}-{entry['protein_b']}", actor=entry["submitted_by"], action="SUBMIT_PENDING_COMPLEX")
                    st.info("Submitted complex to Pending Review Queue! " + msg)

    with sub_t3:
        st.markdown("#### 1. Pending Community Submissions")
        pending_list = curations.get("pending", [])
        if not pending_list: st.caption("No pending submissions waiting for review.")
        else:
            st.dataframe(pd.DataFrame(pending_list), use_container_width=True, hide_index=True)
            if is_admin:
                idx_sel = st.number_input("Submission row index to review (0-based):", min_value=0, max_value=len(pending_list)-1, step=1)
                ac1, ac2 = st.columns(2)
                if ac1.button("✅ Approve & Publish Selected"):
                    item = pending_list.pop(int(idx_sel))
                    if item.get("type") == "complex": curations["complexes"].append(item)
                    else: curations["sites"].append(item)
                    _, msg = save_curations_to_github(curations, f"Approve pending {item.get('gene', item.get('protein_a'))}", actor="LabAdmin", action="ADMIN_APPROVE")
                    st.success(msg); st.rerun()
                if ac2.button("🗑️ Reject & Delete Selected"):
                    item = pending_list.pop(int(idx_sel))
                    _, msg = save_curations_to_github(curations, f"Reject pending {item.get('gene', item.get('protein_a'))}", actor="LabAdmin", action="ADMIN_REJECT")
                    st.warning("Removed. " + msg); st.rerun()
            else: st.caption("Enter your Lab Curator Admin PIN above to approve or reject pending items.")

        st.markdown("---")
        st.markdown("#### 2. Audit Log (Provenance & Rollback Trail)")
        logs = curations.get("audit_log", [])
        if logs: st.dataframe(pd.DataFrame(logs[::-1]), use_container_width=True, hide_index=True)
        else: st.caption("No audit events logged yet.")

        st.markdown("---")
        st.markdown("#### 3. Auto-Discover Newly Published NDD Genes (Open Targets + UniProt + v4.1 AI)")
        if st.button("🔄 Scan Open Targets for Newly Added NDD Genes"):
            if not is_admin: st.warning("Enter your Lab Curator Admin PIN above to permanently commit newly discovered NDD genes.")
            else:
                with st.spinner("Scanning Open Targets & predicting new NDD metal pockets..."):
                    OT_URL = "https://api.platform.opentargets.org/api/v4/graphql"
                    new_genes = {}
                    for d_name, tag in [("Alzheimer disease","AD"),("Parkinson disease","PD"),("amyotrophic lateral sclerosis","ALS"),("frontotemporal dementia","FTD"),("Huntington disease","HD"),("prion disease","Prion"),("neurodegeneration with brain iron accumulation","NBIA")]:
                        try:
                            hits = requests.post(OT_URL, json={"query":"""query($q:String!){search(queryString:$q,entityNames:["disease"],page:{index:0,size:1}){hits{id}}}""","variables":{"q":d_name}}, timeout=15).json().get("data",{}).get("search",{}).get("hits",[])
                            if not hits: continue
                            rows_ot = (requests.post(OT_URL, json={"query":"""query($id:String!){disease(efoId:$id){associatedTargets(page:{size:200,index:0}){rows{target{approvedSymbol} score}}}}""","variables":{"id":hits[0]["id"]}}, timeout=20).json().get("data",{}).get("disease") or {}).get("associatedTargets",{}).get("rows",[])
                            for row in rows_ot:
                                sym = row["target"]["approvedSymbol"].upper()
                                if row["score"] >= 0.50 and sym not in GENE_TO_DISEASES: new_genes.setdefault(sym, set()).add(tag)
                        except Exception: pass
                    added_pockets = []
                    for sym, dset in list(new_genes.items())[:25]:
                        rg, pn, acc, seq, u_sites, comp, disulf, _, _ = fetch_uniprot_full(sym)
                        if not seq: continue
                        bp, has_atc = predict_sequence_probs(seq, disulf)
                        _, fl = render_highlighted_html(seq, bp, 0.70, offset=1, has_atcun=has_atc)
                        for pk in cluster_pockets_consistent(fl, offset=1, has_atcun=has_atc):
                            if pk["Ligands_Found"] >= 3:
                                added_pockets.append({"Gene":rg,"UniProt":acc,"Status":"Uncurated_AI_Candidate","Family_CrossCheck":"Auto-synced Open Targets","Diseases":",".join(sorted(dset)),"Compartment":comp,"Pred_Metal":pk["Pred_Metal"],"AI_Confidence (%)":pk["AI_Confidence (%)"],"Confidence_Tier":pk["Confidence_Tier"],"Ligands_Found":pk["Ligands_Found"],"Range":pk["Range"],"Donor_Geometry":pk["Donor_Geometry"],"Coordinating_Residues":pk["Coordinating_Residues"]})
                    if added_pockets:
                        curations["auto_pockets"].extend(added_pockets)
                        _, msg = save_curations_to_github(curations, f"Auto-sync {len(added_pockets)} new NDD pockets from Open Targets", actor="LabAdmin", action="AUTO_SYNC")
                        st.success(f"Discovered {len(new_genes)} new NDD gene(s) and added {len(added_pockets)} predicted pocket(s)! {msg}")
                    else: st.info("Database is already up-to-date—no new high-confidence NDD genes (>= 0.50) found outside current atlas.")

with tab6:
    st.markdown("### ◆ How Metals Drive Harmful Protein Complexes & Accelerate Neurodegeneration")
    st.markdown(
        "In a healthy brain, transition metals like **Copper ($Cu^{2+}/Cu^+$)**, **Zinc ($Zn^{2+}$)**, **Iron ($Fe^{2+}/Fe^{3+}$)**, and **Manganese ($Mn^{2+}$)** "
        "are essential cofactors for mitochondrial respiration, neurotransmitter synthesis, and antioxidant defense. "
        "However, many proteins central to Alzheimer's, Parkinson's, ALS, and prion diseases are **intrinsically disordered**—meaning they lack rigid pockets and instead expose flexible Histidine, Cysteine, Aspartate, and Glutamate side chains. "
        "When metal homeostasis or endosomal trafficking breaks down with age or mutation, these metals turn from vital cofactors into **accelerators of toxic protein complexes**."
    )
    st.markdown("""
    <div class="nm-sci-grid">
      <div class="nm-sci-card" style="border-top-color:#F59E0B;">
        <div class="nm-sci-num">MECHANISM 01 // MOLECULAR GLUE</div>
        <div class="nm-sci-h">Intermolecular Cross-Linking &amp; Oligomerization</div>
        <p class="nm-sci-p">
          Because a single <code>Cu2+</code> or <code>Zn2+</code> ion coordinates 4–6 donor atoms, it can bind side chains from <b>two separate protein molecules simultaneously</b> (forming intermolecular <code>His–Metal–His</code> bridges).
          During synaptic firing, micromolar bursts of <code>Zn2+</code> and <code>Cu2+</code> cross-link soluble <b>Aβ</b>, <b>Tau</b>, and <b>α-synuclein</b> monomers—bypassing slow nucleation barriers and rapidly driving toxic soluble oligomers and amyloid fibrils.
        </p>
      </div>
      <div class="nm-sci-card" style="border-top-color:#EF4444;">
        <div class="nm-sci-num">MECHANISM 02 // OXIDATIVE STRESS</div>
        <div class="nm-sci-h">Redox Cycling, ROS Generation &amp; Ferroptosis</div>
        <p class="nm-sci-p">
          Coordination geometry dictates whether a bound metal is safe or destructive. Flexible, distorted sites—such as <b>Aβ Component I</b> (<code>Asp1, His6, His13/14</code> switching to linear <code>Cu+ His13–His14</code>)—allow <code>Cu2+ ↔ Cu+</code> and <code>Fe3+ ↔ Fe2+</code> to redox-cycle continuously with cellular reductants and O<sub>2</sub>.
          This generates destructive <b>reactive oxygen species (ROS)</b>, cross-links dityrosine aggregates, oxidizes neuronal membranes, and triggers iron-dependent <b>ferroptosis</b>.
        </p>
      </div>
      <div class="nm-sci-card" style="border-top-color:#38BDF8;">
        <div class="nm-sci-num">MECHANISM 03 // MISFOLDING SWITCH</div>
        <div class="nm-sci-h">Loss of Protective Folding &amp; Aberrant Sites</div>
        <p class="nm-sci-p">
          Healthy metal coordination can stabilize protective folds—for example, <b>PrP<sup>C</sup></b> coordinates <code>Cu2+</code> in a redox-silent 4N geometry and forms a long-range <i>cis</i>-tether (C-terminal <code>His177</code> in human P04156; <code>His176</code> in mouse) that suppresses neurotoxicity.
          Conversely, disease mutations or oxidative stress strip structural metals (such as ALS-mutant <b>SOD1</b> losing <code>Zn2+</code> and exposing <code>Cys111</code>), exposing hydrophobic cores and triggering aberrant disulfide-linked complexes.
        </p>
      </div>
      <div class="nm-sci-card" style="border-top-color:#A855F7;">
        <div class="nm-sci-num">MECHANISM 04 // TRAFFICKING &amp; pH</div>
        <div class="nm-sci-h">Ternary Receptor Complexes &amp; Endosomal Release</div>
        <p class="nm-sci-p">
          Metals directly regulate protein–protein complexes at the synapse and inside endosomes—such as the <b>PrP<sup>C</sup>–Cu2+–Aβ</b> ternary complex that transports Aβ across the plasma membrane.
          As complexes enter acidifying endosomes and lysosomes (<b>pH 7.4 → 5.5</b>), Histidine residues protonate and release bound metal ions, fueling localized intraneuronal aggregation, lysosomal stress, and cell-to-cell pathology spread.
        </p>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### Protective vs. Pathological Metal Coordination Across NDDs")
    mech_df = pd.DataFrame([
        {"Protein / Complex": "Aβ (1–42) + Cu2+/Cu+ & Zn2+", "Disease": "Alzheimer's (AD)", "Coordination Behavior": "Dynamic 3N1O Cu2+ <-> linear bis-His Cu+; tetrahedral Zn2+", "Pathological Consequence": "Catalytic ROS generation, toxic oligomers, rapid plaque precipitation"},
        {"Protein / Complex": "Aβ (4–42) + Cu2+ (ATCUN)", "Disease": "Alzheimer's (AD)", "Coordination Behavior": "Phe4–Arg5–His6 4N square-planar ATCUN + His13/14 bis-His", "Pathological Consequence": "Femtomolar redox-silent Cu2+ buffering that resists ROS generation"},
        {"Protein / Complex": "PrP^C + Cu2+ (+ Aβ ternary)", "Disease": "Prion / AD", "Coordination Behavior": "Redox-silent 4N octarepeats + C-term His177 (human) cis-tether", "Pathological Consequence": "Buffers Cu safely; bridges Aβ for Cu2+-dependent membrane transport"},
        {"Protein / Complex": "Tau (MTBD R2–R3) + Cu2+/Zn2+", "Disease": "AD / FTD", "Coordination Behavior": "His299, Cys322, His329, His330, Asp295", "Pathological Consequence": "Accelerates paired-helical filament aggregation & Zn-driven neurotoxicity"},
        {"Protein / Complex": "α-Synuclein + Cu2+/Fe2+", "Disease": "Parkinson's (PD)", "Coordination Behavior": "His50 & C-term Asp121 (N-acetylated in vivo)", "Pathological Consequence": "Catalyzes dopamine oxidation, Lewy body formation, and ferroptosis"},
        {"Protein / Complex": "SOD1 (Mutant) + Cu/Zn", "Disease": "ALS", "Coordination Behavior": "Loss of structural Zn2+ exposes Cys111", "Pathological Consequence": "Aberrant Cu coordination & disulfide-crosslinked motor-neuron toxicity"},
    ])
    st.dataframe(mech_df, use_container_width=True, hide_index=True)

    st.markdown("""
    <div class="nm-sci-grid">
      <div class="nm-frontier-box" style="margin:0; border-left-color:#38BDF8; border-color:rgba(56,189,248,0.35);">
        <div class="nm-sci-num" style="color:#38BDF8;">WHY THIS RESEARCH IS CRITICAL</div>
        <div class="nm-sci-h">Precision Therapeutics Require Exact Coordination Maps</div>
        <p class="nm-sci-p">
          Broadly stripping metals from the brain with non-selective chelators causes severe toxicity because healthy enzymes (like SOD1, cytochrome <i>c</i> oxidase, and synaptic zinc signaling) rely on them.
          Studying <b>which exact residues and coordination geometries</b> form harmful complexes reveals why one copper site is neuroprotective while another generates toxic ROS—enabling researchers to design <b>targeted peptidomimetics, coordination-locking ligands, or site-specific blockers</b> that stop disease progression without disturbing healthy metalloproteins.
        </p>
      </div>
      <div class="nm-frontier-box" style="margin:0;">
        <div class="nm-sci-num" style="color:#2DD4BF;">THE UNEXPLORED FRONTIER</div>
        <div class="nm-sci-h">&gt;85% of NDD Metal–Protein Coordination Remains Unmapped</div>
        <p class="nm-sci-p">
          While decades of EPR, NMR, and XAS spectroscopy have mapped ~15–20 famous NDD proteins (Aβ, Tau, α-synuclein, PrP<sup>C</sup>, SOD1), <b>hundreds of genetically and pathologically linked NDD proteins remain virtually unexplored</b> for transition-metal binding.
          Standard structural databases (like PDB/MetalPDB) rely on X-ray crystallography of rigid enzymes and miss <b>intrinsically disordered brain regions</b> and transient intermolecular metal bridges—making AI-guided prediction paired with magnetic resonance spectroscopy essential for uncovering the hidden metallobiology of neurodegeneration.
        </p>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="nm-dev-box">
      <div style="font-family:'JetBrains Mono',monospace; font-size:0.74rem; letter-spacing:0.14em; color:#38BDF8; text-transform:uppercase; margin-bottom:6px;">PLATFORM DEVELOPMENT &amp; ATTRIBUTION</div>
      <div style="font-family:'Space Grotesk',sans-serif; font-size:1.15rem; font-weight:600; color:#F8FAFC;">
        This app / device was developed by Michael West, Chemistry B.S., UCSC Class of 2029
      </div>
    </div>
    """, unsafe_allow_html=True)

# ==============================================================================
# TAB 7: METHODOLOGY, ARCHITECTURE & RIGOROUS VALIDATION
# ==============================================================================
with tab7:
    st.markdown("### ◆ Methodology, Model Architecture & Validation Benchmarks")
    st.markdown(
        "To ensure predictions are scientifically transparent and reproducible—not an opaque black box—this page documents the exact "
        "training datasets, neural architecture, deterministic bioinorganic rules, held-out benchmarks, and known failure modes behind **NEUROMETAL**."
    )

    st.markdown("""
    <div class="nm-sci-grid">
      <div class="nm-sci-card" style="border-top-color:#38BDF8;">
        <div class="nm-sci-num">PIPELINE 01 // DISEASE-STRICT PROTEOME</div>
        <div class="nm-sci-h">Assembling the 665-Gene NDD Universe</div>
        <p class="nm-sci-p">
          Rather than scanning random proteins, NEUROMETAL restricts its atlas to human genes linked to 9 neurodegenerative disorders
          (<b>AD, PD, ALS, FTD, HD, Prion, NBIA, DLB, MSA</b>) via <b>Open Targets</b> (association score ≥ 0.35), the <b>DisProt</b> NDD intrinsically disordered protein dataset, and core brain metal-homeostasis/NBIA loci.
          Each protein is annotated live with <b>UniProt</b> subcellular localization, disulfide bonds, and PDB structure counts.
        </p>
      </div>
      <div class="nm-sci-card" style="border-top-color:#2DD4BF;">
        <div class="nm-sci-num">PIPELINE 02 // TRAINING &amp; HARD NEGATIVES</div>
        <div class="nm-sci-h">Training Without Crystal-Only or Disulfide Bias</div>
        <p class="nm-sci-p">
          <b>Positives:</b> Paginated reviewed human UniProt <code>Binding site</code>/<code>Metal binding</code> annotations (<code>Cu, Zn, Fe, Mn, Mg, Ca</code>), augmented with conserved mammalian (<i>M. musculus</i>) <code>Cu/Fe/Mn</code> sites (deduplicated by gene symbol to prevent leakage) and manually anchored disordered <b>EPR/NMR</b> sites (<code>APP Aβ</code>, <code>MAPT</code>, <code>SNCA</code>, <code>PRNP</code>).<br>
          <b>Hard Negatives:</b> Non-binding <code>H/C/D/E/M/Y/N</code> residues plus 180 human <b>disulfide-bond (S–S)</b> proteins so extracellular cysteines (EGF/granulin repeats) are rejected.
        </p>
      </div>
      <div class="nm-sci-card" style="border-top-color:#A855F7;">
        <div class="nm-sci-num">PIPELINE 03 // 2-STAGE ESM-2 ARCHITECTURE</div>
        <div class="nm-sci-h">Separating Detection from Metal Selectivity</div>
        <p class="nm-sci-p">
          Sequences are embedded using frozen Meta <b>ESM-2</b> (<code>esm2_t12_35M_UR50D</code>, 480-dim per residue), allowing predictions on <b>intrinsically disordered regions</b> without static crystal structures.<br>
          <b>Stage 1 (MetalDetector):</b> Binary MLP (<code>480→192→64→1</code>) predicts general metal coordination.<br>
          <b>Stage 2 (MetalClassifier):</b> 6-class MLP (<code>480→192→96→6</code>) trained solely on positive sites with <b>balanced class resampling</b> across <code>Cu, Zn, Fe, Mn, Mg, Ca</code>.
        </p>
      </div>
      <div class="nm-sci-card" style="border-top-color:#F59E0B;">
        <div class="nm-sci-num">PIPELINE 04 // DETERMINISTIC CHEMISTRY RULES</div>
        <div class="nm-sci-h">Hybrid Physics + Bioinorganic Guardrails</div>
        <p class="nm-sci-p">
          Pure side-chain ML heads miss positional backbone motifs and spectroscopic rules. NEUROMETAL layers deterministic bioinorganic rules on top:<br>
          • <b>Free N-terminal ATCUN Rule:</b> Unblocked <code>Xaa1–Yaa2–His3</code> → deterministic <code>Cu2+/Ni2+</code> 4N square-planar redox-silent motif.<br>
          • <b>Disulfide &amp; Canonical Cross-Check:</b> Masks UniProt S–S bridges and separates canonical kinase/EF-hand/C1/PDE/ZIP/heme domains from uncurated candidates.<br>
          • <b>EPR-Silent Validator:</b> Blocks EPR assignment to diamagnetic <code>d¹⁰/d⁰</code> ions (<code>Cu+, Zn2+, Mg2+, Ca2+</code>).
        </p>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### Quantitative Held-Out Validation Metrics (`GroupShuffleSplit` by Gene Symbol, 80/20)")
    st.caption("Splits were strictly grouped by gene symbol so no sequence homologs or residues from the same protein appeared in both training and evaluation.")
    val_df = pd.DataFrame([
        {"Evaluation Task": "Stage 1: Metal vs. Non-Binding (incl. Disulfide negatives)", "Metric": "ROC-AUC = 0.960", "Held-Out Support": "5,186 residues", "Interpretation": "Strong separation of coordinating vs. non-coordinating residues on unseen proteins"},
        {"Evaluation Task": "Stage 2: Zn2+ Ion Classification", "Metric": "Precision 0.857 | Recall 0.798 | F1 0.826", "Held-Out Support": "564 Zn residues", "Interpretation": "Reliable recovery of Cys/His/Asp/Glu zinc fingers and catalytic Zn sites"},
        {"Evaluation Task": "Stage 2: Ca2+ Ion Classification", "Metric": "Precision 0.897 | Recall 0.689 | F1 0.780", "Held-Out Support": "431 Ca residues", "Interpretation": "Accurately identifies EF-hand and acidic Ca2+ binding sites"},
        {"Evaluation Task": "Stage 2: Mg2+ Ion Classification", "Metric": "Precision 0.505 | Recall 0.523 | F1 0.514", "Held-Out Support": "88 Mg residues", "Interpretation": "Captures kinase DFG/Walker-B pockets, though overlaps Asp/Glu carboxylate chemistry"},
        {"Evaluation Task": "Stage 2: Mn2+ Ion Classification", "Metric": "Precision 0.481 | Recall 0.476 | F1 0.479", "Held-Out Support": "82 Mn residues", "Interpretation": "Moderate precision; chemically overlaps Mg2+/Fe2+ oxygen/histidine donors"},
        {"Evaluation Task": "Stage 2: Fe2+/3+ & Cu+/2+ (Sparse PDB Classes)", "Metric": "Fe F1 0.143 (n=51) | Cu sparse in single human split (n=12)", "Held-Out Support": "63 residues", "Interpretation": "PDB human Cu/Fe annotations are scarce; v4.1 uses balanced oversampling + ATCUN rule; requires EPR/XAS verification"},
        {"Evaluation Task": "Blind Leave-One-Out EPR/NMR Audit (IDPs)", "Metric": "PRNP 4/7 (57%) | MAPT 1/4 (25%) | APP/SNCA rescued by ATCUN/curation", "Held-Out Support": "4 disordered NDD proteins", "Interpretation": "Demonstrates why disordered brain coordination cannot rely on PDB-trained ML alone"},
    ])
    st.dataframe(val_df, use_container_width=True, hide_index=True)

    st.markdown("#### Known Limitations & Responsible Use")
    st.markdown("""
    1. **Confidence Percentages Are Uncalibrated:** Raw neural scores (`70–98%`) measure **similarity to known coordination motifs**, not thermodynamic binding affinity ($K_d$), stoichiometry, or novelty. Canonical kinases, EF-hands, and zinc fingers score highest precisely because they are textbook motifs.
    2. **Sequence-Window Pocket Clustering ($\le 25$ aa):** Grouping residues close in sequence excels on disordered loops and local motifs (e.g., $Aeta$, Tau R2–R3, $PrP^C$ octarepeats, ATCUN), but can miss long-range 3D contacts (>25 aa apart in sequence) on rigid globular proteins—use the **Full AlphaFold 3D Context** mode in Tab 01 to inspect global spatial geometry.
    3. **Static Sequence vs. Dynamic Brain State:** Sequence-based models do not automatically simulate pH shifts (synapse pH 7.4 $	o$ endosome pH 5.5), post-translational modifications (such as Tau hyperphosphorylation or $PrP^C$ glycosylation), or competing metal buffers unless explicitly toggled or validated by spectroscopy.
    4. **Idealized 3D Viewer:** The **Generative Coordination Complex** in Tab 01 builds idealized ~2.0–2.3 Å geometric spheres (`4N` square planar, tetrahedral, octahedral) for visual hypothesis inspection—it is **not** a quantum-mechanical (DFT/QM-MM) or molecular-dynamics energy-minimized structure.
    """)

    st.markdown("""
    <div class="nm-dev-box">
      <div style="font-family:'JetBrains Mono',monospace; font-size:0.74rem; letter-spacing:0.14em; color:#38BDF8; text-transform:uppercase; margin-bottom:6px;">PLATFORM DEVELOPMENT &amp; VALIDATION</div>
      <div style="font-family:'Space Grotesk',sans-serif; font-size:1.15rem; font-weight:600; color:#F8FAFC;">
        This app / device was developed by Michael West, Chemistry B.S., UCSC Class of 2029
      </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
<div class="nm-footer">
  <span>NEUROMETAL // Computational Biometal Platform</span>
  <span>Developed by Michael West (Chemistry B.S., UCSC Class of 2029) · Millhauser Lab</span>
</div>
""", unsafe_allow_html=True)
