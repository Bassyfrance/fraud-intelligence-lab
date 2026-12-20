import streamlit as st
import plotly.graph_objects as go
from app.evidence import champion_row, per_100k, type_diagnostics
from app.ui import reports, metrics, chart, BLUE, TEAL, ORANGE, GRAY

def render():
    r=reports()
    test,stress=champion_row(r,"test"),champion_row(r,"stress_test")
    ci=r["ap_confidence_intervals"].query("partition == 'test' and model == 'B4_xgboost'").iloc[0]
    st.title("Fraud intelligence overview")
    st.caption(f"Primary test · {test.n:,.0f} retained transactions · Frozen XGBoost · Type and amount only")
    metrics([("Average precision",f"{test.average_precision:.3f}",f"Approximate 95% hourly bootstrap CI: {ci.ci_lower:.3f}–{ci.ci_upper:.3f}"),
             ("Alert precision",f"{test.precision:.1%}","Fraction of primary-test alerts that were fraudulent."),
             ("Fraud recall",f"{test.recall:.1%}","Fraction of primary-test frauds detected."),
             ("Alert rate",f"{test.alert_rate:.3%}","Fraction of retained primary-test transactions flagged.")])
    st.caption(f"AP 95% CI {ci.ci_lower:.3f}–{ci.ci_upper:.3f}  ·  {test.tp+test.fp:,.0f} alerts  ·  {test.fp:,.0f} false alerts  ·  Frozen threshold 0.989 (rounded)")
    st.markdown(f'<div class="fil-finding"><b>Coverage limitation</b> &nbsp; Detected {test.tp:,.0f} of {test.fraud:,.0f} primary-test frauds; missed {test.fn:,.0f}. High alert precision does not imply broad fraud coverage.</div>',unsafe_allow_html=True)
    a,b,c=st.columns([1,1.35,1])
    with a:
        with st.container(border=True):
            st.subheader("Fraud coverage")
            st.caption("Primary test · actual frauds")
            fig=go.Figure(go.Pie(labels=["Detected","Missed"],values=[test.tp,test.fn],hole=.74,
                     sort=False,marker=dict(colors=[TEAL,ORANGE],line=dict(color="#111C2C",width=3)),
                     textinfo="none",hovertemplate="%{label}: %{value:,} (%{percent})<extra></extra>"))
            fig.add_annotation(text=f"<b>{test.recall:.1%}</b><br>Recall",x=.5,y=.5,showarrow=False,font=dict(size=19,color="#E8EEF7"))
            fig.update_layout(showlegend=False)
            chart(fig,184)
            st.markdown(f'<div class="fil-row"><span>Detected</span><strong style="color:{TEAL}">{test.tp:,.0f}</strong></div><div class="fil-row"><span>Missed</span><strong style="color:{ORANGE}">{test.fn:,.0f}</strong></div>',unsafe_allow_html=True)
    with b:
        with st.container(border=True):
            st.subheader("Alert workload under shift")
            st.caption("Alerts per 100,000 retained transactions")
            values=[per_100k(test),per_100k(stress)]
            fig=go.Figure(go.Bar(x=["Primary test","Stress test"],y=values,marker_color=[BLUE,ORANGE],
                text=[f"{v:.1f}" for v in values],textposition="outside",cliponaxis=False,width=.52))
            fig.update_yaxes(range=[0,max(values)*1.25],rangemode="tozero")
            chart(fig,237)
            st.markdown(f"**{stress.alert_rate/test.alert_rate:.1f}×** alert-rate increase")
            st.caption("Archived periods · same frozen threshold")
    with c:
        with st.container(border=True):
            st.subheader("Detection by type")
            st.caption("Validation · actual frauds")
            for row in type_diagnostics(r).itertuples():
                name=row.type.replace("_"," ")
                st.markdown(f'<div class="fil-row"><span>{name}</span><strong>{row.recall:.1%}</strong></div><div class="fil-progress"><span style="width:{row.recall*100:.4f}%"></span></div><div class="fil-muted">{row.tp:,.0f} detected / {row.fraud:,.0f} frauds</div>',unsafe_allow_html=True)
            st.markdown("---")
            st.caption("No TRANSFER frauds detected in validation.")
            st.caption("CASH_OUT detection is concentrated in large amounts.")
    st.subheader("Evidence and limitations")
    x,y,z=st.columns(3)
    for col,title,body in [
        (x,"Feature exclusions","Balance fields, identifiers, direct time predictors and the recorded flag were excluded."),
        (y,"Frozen evaluation","Five baseline models; validation-selected champion and frozen threshold; test and stress already evaluated."),
        (z,"Pairing audit","Historical exact-amount pairing rejected. No enhanced model fitted.")]:
        with col:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.caption(body)
    st.caption("Results apply to the retained CASH_OUT/TRANSFER population, not all transaction types or real banking data.")
