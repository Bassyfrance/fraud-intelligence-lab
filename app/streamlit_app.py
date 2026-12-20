"""Entry point: streamlit run app/streamlit_app.py from repository root."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
import streamlit as st
from app.ui import apply_css
from app.pages import overview, assessment, evaluation, integrity

st.set_page_config(page_title="Fraud Intelligence Lab",page_icon="🔍",layout="wide",initial_sidebar_state="expanded")
apply_css()
pages=[
    st.Page(overview.render,title="Overview",icon=":material/dashboard:",default=True),
    st.Page(assessment.render,title="Transaction assessment",icon=":material/analytics:",url_path="assessment"),
    st.Page(evaluation.render,title="Model evaluation",icon=":material/monitoring:",url_path="evaluation"),
    st.Page(integrity.render,title="Data audit & limits",icon=":material/fact_check:",url_path="integrity"),
]
page=st.navigation(pages,position="hidden")
with st.sidebar:
    st.markdown('<div class="fil-brand"><span class="fil-mark">FI</span><div><strong>Fraud Intelligence<br>Lab</strong><small>PaySim research portfolio</small></div></div>',unsafe_allow_html=True)
    for p in pages:
        st.page_link(p)
    st.divider()
    st.markdown('<div class="fil-sidebar-label">Model configuration</div>',unsafe_allow_html=True)
    st.markdown("**XGBoost · v1**")
    st.caption("Frozen threshold · 0.989\n\n2 approved predictors")
    st.divider()
    st.markdown("**Basil Nwozaku**")
    st.markdown("[GitHub repository](https://github.com/Bassyfrance/fraud-intelligence-lab)  \n[LinkedIn](https://www.linkedin.com/in/nwozaku-basil-890698251)  \n[Reproducibility guide](https://github.com/Bassyfrance/fraud-intelligence-lab/blob/main/REPRODUCIBILITY.md)")
st.markdown('<div class="demo-banner"><span class="demo-dot"></span>Synthetic PaySim data · Research demonstration · Not a production system</div>',unsafe_allow_html=True)
try:
    page.run()
except RuntimeError as e:
    st.error(f"Unable to display verified evidence or inference: {e}")
    st.stop()
