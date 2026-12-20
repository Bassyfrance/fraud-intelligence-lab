"""Original enterprise visual system and verified cached assets."""
import streamlit as st
import plotly.graph_objects as go
from app.evidence import load_reports, verified_path
from app.inference import artificial_grid

BLUE = "#62A8FF"
TEAL = "#42D3C4"
ORANGE = "#F7AD62"
GRAY = "#91A4BE"
NAVY = "#E8EEF7"
PANEL = "#111C2C"

@st.cache_data(show_spinner=False)
def reports():
    return load_reports()

@st.cache_resource(show_spinner=False)
def model():
    from src.prediction import FrozenFraudModel
    return FrozenFraudModel()

@st.cache_data(show_spinner=False)
def grid():
    return artificial_grid(model())

def section(title, subtitle=None):
    st.header(title)
    if subtitle:
        st.caption(subtitle)

def chart(fig, height=300):
    fig.update_layout(template="plotly_dark", height=height, margin=dict(l=12,r=16,t=22,b=38),
                      font=dict(family="Arial",size=12,color=NAVY),
                      legend=dict(orientation="h",y=1.10,x=0),
                      paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                      hoverlabel=dict(bgcolor="#192B42",bordercolor="#41546A",font_color=NAVY))
    fig.update_xaxes(gridcolor="#27374B",linecolor="#27374B",zerolinecolor="#35445A",automargin=True)
    fig.update_yaxes(gridcolor="#27374B",linecolor="#27374B",zerolinecolor="#35445A",automargin=True)
    st.plotly_chart(fig,use_container_width=True,theme=None,config={"displayModeBar":False})

def picture(name, caption):
    st.image(str(verified_path(f"figures/{name}.png")),caption=caption,use_container_width=True)

def metrics(items):
    cols=st.columns(len(items))
    for c,(label,value,help_text) in zip(cols,items):
        c.metric(label,value,help=help_text)

def apply_css():
    st.markdown("""<style>
    :root {--fil-panel:#111C2C;--fil-border:#28384C;--fil-muted:#9FB0C5;--fil-accent:#42D3C4;}
    .stApp {background:#0B1220;}
    [data-testid="stHeader"] {background:rgba(11,18,32,.95);}
    [data-testid="stSidebar"] {background:#101B2B;border-right:1px solid #28384C;}
    [data-testid="stSidebarContent"] {padding-top:.25rem;}
    [data-testid="stSidebar"] a {text-decoration:none;}
    [data-testid="stPageLink"] a {border-radius:8px;padding:.56rem .65rem;}
    [data-testid="stPageLink"] a:hover {background:#1A2E41;}
    [data-testid="stPageLink"] a[aria-current="page"] {background:#1A3544;color:#76E6D8!important;border-left:3px solid #42D3C4;}
    .fil-brand {display:flex;align-items:center;gap:12px;margin-bottom:1rem;}
    .fil-mark {display:grid;place-items:center;width:42px;height:42px;border-radius:12px;background:linear-gradient(145deg,#42D3C4,#267B9E);color:#071A23;font-weight:900;font-size:15px;letter-spacing:-.06em;}
    .fil-brand strong {font-size:1rem;line-height:1.25;display:block;}
    .fil-brand small,.fil-muted {color:#9FB0C5;font-size:.78rem;}
    [data-testid="stMainBlockContainer"] {max-width:1600px;padding:3.35rem 2.1rem 2rem;}
    div[data-testid="stVerticalBlock"] {gap:.72rem;}
    div[data-testid="stHorizontalBlock"] {gap:.85rem;}
    h1 {font-size:1.85rem!important;letter-spacing:-.035em!important;padding:0!important;line-height:1.15!important;}
    h2 {font-size:1.2rem!important;letter-spacing:-.015em!important;padding:.1rem 0!important;}
    h3 {font-size:1.04rem!important;letter-spacing:-.01em!important;padding:.05rem 0!important;}
    [data-testid="stMetric"] {background:linear-gradient(150deg,#17263A,#111C2C);border:1px solid #28384C;
        border-top:2px solid #42D3C4;border-radius:12px;padding:13px 15px;min-height:104px;}
    [data-testid="stMetricValue"] {font-weight:700;font-size:1.75rem!important;letter-spacing:-.03em;}
    [data-testid="stMetricLabel"] {color:#A8B8CD;}
    [data-testid="stMetricLabel"] p {font-size:.83rem;}
    [data-testid="stVerticalBlockBorderWrapper"] {background:#111C2C;border-color:#28384C!important;border-radius:12px!important;}
    [data-testid="stForm"] {background:#111C2C;border-color:#28384C;border-radius:12px;}
    [data-testid="stAlert"] {border-radius:9px;}
    [data-testid="stMarkdownContainer"] p {line-height:1.45;}
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color:#B4C4D6 !important;}
    [data-testid="stTabs"] [role="tablist"] {gap:1rem;}
    [data-testid="stTabs"] button {font-size:.85rem;font-weight:600;}
    .demo-banner {display:flex;align-items:center;gap:10px;color:#C0D0E1;background:#132335;
        border:1px solid #293E53;border-radius:8px;padding:8px 13px;font-size:.8rem;}
    .demo-dot {width:7px;height:7px;border:1px solid #7EB5FF;background:#7EB5FF;border-radius:50%;flex-shrink:0;}
    .fil-finding {padding:12px 14px;background:#142238;border:1px solid #2C3D53;border-left:3px solid #F7AD62;border-radius:8px;color:#DCE7F5;font-size:.87rem;line-height:1.45;}
    .fil-finding b {color:#FFD0A0;}
    .fil-row {display:flex;align-items:center;justify-content:space-between;gap:10px;padding:8px 0;border-bottom:1px solid #26354A;font-size:.83rem;}
    .fil-row strong {font-size:.95rem;}
    .fil-progress {height:6px;background:#273A50;border-radius:4px;overflow:hidden;margin:.3rem 0 .65rem;}
    .fil-progress span {display:block;height:100%;background:#42D3C4;}
    .fil-sidebar-label {font-size:.7rem;font-weight:650;color:#91A4BE;letter-spacing:.09em;text-transform:uppercase;margin:1.2rem 0 .25rem;}
    @media(max-width:800px){[data-testid="stMainBlockContainer"]{padding-left:1rem;padding-right:1rem;} h1{font-size:1.5rem!important;}}
    </style>""",unsafe_allow_html=True)
