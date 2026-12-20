import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from app.evidence import type_diagnostics
from app.ui import reports, metrics, chart, picture, BLUE, ORANGE, TEAL

def render():
    r=reports(); a=r["audit_integrity"].iloc[0]
    st.title("Data integrity & limitations")
    st.caption("Evidence-led feature policy, temporal partitioning and failure diagnosis.")
    metrics([("Audited transactions",f"{a.rows:,.0f}","All synthetic types."),
             ("Fraud labels",f"{a.fraud:,.0f}","All original frauds."),
             ("Fraud prevalence",f"{a.fraud_prevalence_pct:.3f}%","Full dataset."),
             ("Modelled population",f"{r['partition_distribution'].total.sum():,}","CASH_OUT and TRANSFER only.")])
    audit,temporal,failure,pairing=st.tabs(["Feature policy","Temporal split","Model limitations","Pairing audit"])
    with audit:
        st.subheader("Balance arithmetic as a leakage risk")
        d=r["balance_diagnostics"]
        fig=go.Figure()
        for label,name,color in [(0,"Legitimate",BLUE),(1,"Fraud",ORANGE)]:
            q=d[d.isFraud.eq(label)]
            fig.add_bar(name=name,x=q.scope,y=q.inconsistency_pct,marker_color=color,
                        text=q.inconsistency_pct.map(lambda x:f"{x:.1f}%"),textposition="auto")
        fig.update_layout(barmode="group");fig.update_yaxes(title="Origin balance inconsistency (%)",range=[0,108])
        chart(fig,340)
        st.write("Strong class association is consistent with simulator-specific balance patterns; it is not proof of causal leakage. All balance fields were excluded.")
        st.dataframe(pd.DataFrame({"Field group":["Transaction type and amount","All balance fields","Account identifiers","Recorded fraud flag","Simulation step / time derivatives","Fraud label"],"Treatment":["Approved predictors","Excluded","Excluded","Excluded","Ordering and splitting only","Target only"]}),hide_index=True,use_container_width=True)
        st.caption("The recorded flag fires on 16 frauds but its full rule is not established. No rule-derived predictor was added.")
    with temporal:
        picture("temporal_profile","Approved aggregate temporal audit: entire synthetic dataset, steps 1–743.")
        st.dataframe(r["partition_distribution"][["partition","step_start","step_end","total","fraud","fraud_rate_pct"]]
                     .style.format({"fraud_rate_pct":"{:.3f}%"}),hide_index=True,use_container_width=True)
        st.write("Traffic follows a daily cycle and legitimate volume falls late in the simulator. Step is used for ordering and chronological splitting, not as a model predictor.")
    with failure:
        d=type_diagnostics(r)
        fig=go.Figure()
        fig.add_bar(name="Detected",x=d.type,y=d.tp,marker_color=TEAL,text=d.tp,textposition="auto")
        fig.add_bar(name="Missed",x=d.type,y=d.fn,marker_color=ORANGE,text=d.fn,textposition="auto")
        fig.update_layout(barmode="stack");fig.update_yaxes(title="Validation frauds")
        chart(fig,320)
        picture("failure_diagnosis","Recall across amount bands; full validation denominators. Empty bands do not imply zero recall.")
        picture("global_shap","Representative validation sample: 20,000 rows, including only 33 frauds.")
        st.warning("No real-bank validation; uncalibrated scores; narrow two-feature model; missed fraud is substantial. The simple rule-only comparator was not included in the frozen baselines.")
    with pairing:
        picture("historical_pairing","Approved train/validation historical amount-matching coverage.")
        d=r["historical_pairing_coverage"]
        q=d[(d.partition=="validation")&(d.isFraud==1)&(d.cohort=="all")&(d.timing=="all_past")]
        st.dataframe(q[["mode","n_cashout","matched","coverage"]].style.format({"coverage":"{:.2%}"}),hide_index=True,use_container_width=True)
        st.write("Account-linked exact-amount pairing was rejected (zero candidates); all six historical amount-only validation fraud matches were exact 10M. Equal amount counts do not establish individual transaction chains.")
        st.caption("Same-step ordering is unknown. Same-step and future matches are prohibited as prospective features; no enhanced model was trained.")
