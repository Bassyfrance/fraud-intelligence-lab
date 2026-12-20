import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from src.prediction import FROZEN_THRESHOLD
from app.evidence import PARTITIONS, MODEL_NAMES, champion_row, per_100k, verified_path
from app.inference import scenario_counts
from app.ui import reports, metrics, chart, BLUE, ORANGE, TEAL, GRAY

def render():
    r=reports()
    st.title("Model evaluation")
    st.caption("Archived chronological results. No new holdout scoring, model selection or threshold adjustment.")
    base,whatif,shift,robust=st.tabs(["Baselines","Decision threshold","Shift analysis","Exact-10M sensitivity"])
    with base:
        partition=st.selectbox("Evaluation partition",list(PARTITIONS),format_func=PARTITIONS.get,key="eval_partition",index=1)
        d=r["baseline_metrics"].query("partition == @partition").copy().sort_values("average_precision")
        d["Classifier"]=d.model.map(MODEL_NAMES)
        fig=go.Figure(go.Bar(x=d.average_precision,y=d.Classifier,orientation="h",text=d.average_precision.map(lambda v:f"{v:.3f}"),
                marker_color=[BLUE if m=="B4_xgboost" else "#9BABB9" for m in d.model],textposition="auto"))
        fig.add_vline(x=float(d.prevalence.iloc[0]),line_dash="dot",line_color=GRAY,annotation_text="No-skill AP")
        fig.update_xaxes(title="Average precision")
        chart(fig,330)
        view=d[["Classifier","average_precision","roc_auc","precision","recall","f1","alert_rate"]].copy()
        st.dataframe(view.style.format({"average_precision":"{:.3f}","roc_auc":"{:.3f}","precision":"{:.1%}","recall":"{:.1%}","f1":"{:.3f}","alert_rate":"{:.3%}"}),
                     hide_index=True,use_container_width=True)
        st.caption("Each model uses its own validation-selected threshold. XGBoost was chosen by validation AP and stays the champion even when another model leads in a later period.")
        c=champion_row(r,partition)
        st.subheader("Frozen XGBoost confusion matrix")
        fig=go.Figure(go.Heatmap(z=[[c.tn,c.fp],[c.fn,c.tp]],x=["No alert","Alert"],y=["Actual legitimate","Actual fraud"],
              text=[[f"{c.tn:,.0f}",f"{c.fp:,.0f}"],[f"{c.fn:,.0f}",f"{c.tp:,.0f}"]],
              texttemplate="%{text}",colorscale=[[0,"#17283D"],[1,"#27679D"]],showscale=False,
              hovertemplate="%{y} · %{x}: %{z:,}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        chart(fig,270)
    with whatif:
        st.subheader("Frozen validation operating point")
        v=champion_row(r,"validation")
        metrics([("Precision",f"{v.precision:.1%}","Observed validation precision."),
                 ("Recall",f"{v.recall:.1%}","Observed validation recall."),
                 ("Alerts / 100k",f"{per_100k(v):.1f}","Observed validation alert workload.")])
        st.caption(f"Validation: {v.n:,.0f} transactions; {v.tp+v.fp:,.0f} alerts. Frozen threshold {FROZEN_THRESHOLD:.3f}.")
        st.subheader("What-if on artificial examples")
        st.info("The public reports contain only the frozen operating-point counts, not a complete validation threshold curve. The slider below uses the published artificial regression fixture, not validation data. It cannot estimate fraud recall, precision or analyst workload.")
        fixture=pd.read_csv(verified_path("tests/synthetic_inference_fixture.csv"))
        threshold=st.slider("Hypothetical score threshold",0.0,1.0,0.989,0.001,format="%.3f")
        count,n=scenario_counts(fixture.model_score,threshold)
        frozen,n=scenario_counts(fixture.model_score,FROZEN_THRESHOLD)
        metrics([("Examples flagged (what-if)",f"{count}/{n}","Artificial input cases only."),
                 ("Examples flagged (frozen)",f"{frozen}/{n}","Exact original threshold.")])
        fig=px.scatter(fixture,x="amount",y="model_score",color="type",color_discrete_map={"CASH_OUT":BLUE,"TRANSFER":ORANGE},
                       labels={"model_score":"Uncalibrated model score","amount":"Artificial amount","type":"Type"})
        fig.add_hline(y=threshold,line_color=ORANGE,annotation_text="What-if",line_dash="dot")
        fig.add_hline(y=FROZEN_THRESHOLD,line_color=GRAY,annotation_text="Frozen",line_dash="dash")
        chart(fig,340)
        st.caption("What-if affects this chart only. No change to the shipped threshold or actual assessment decisions.")
    with shift:
        a,b=champion_row(r,"test"),champion_row(r,"stress_test")
        metrics([("Prevalence shift",f"{b.prevalence/a.prevalence:.1f}×","Stress/test fraud prevalence."),
                 ("Alert rate shift",f"{b.alert_rate/a.alert_rate:.1f}×","Stress/test alert rates."),
                 ("ROC-AUC",f"{a.roc_auc:.3f} → {b.roc_auc:.3f}","Observed ranking metrics, not equivalence proof.")])
        d=pd.DataFrame({"Metric":["Fraud prevalence","Alert rate"],"Primary test":[100*a.prevalence,100*a.alert_rate],"Stress test":[100*b.prevalence,100*b.alert_rate]})
        fig=go.Figure()
        for label,color in [("Primary test",BLUE),("Stress test",ORANGE)]:
            fig.add_bar(name=label,x=d.Metric,y=d[label],marker_color=color,text=d[label].map(lambda x:f"{x:.3f}%"),textposition="auto")
        fig.update_layout(barmode="group");fig.update_yaxes(title="Percent of retained transactions")
        chart(fig,300)
        info=r["ap_confidence_intervals"].set_index("partition")
        rows=[]
        for p,x in [("test",a),("stress_test",b)]:
            ci=info.loc[p]
            rows.append({"Partition":PARTITIONS[p],"AP (95% CI)":f"{x.average_precision:.3f} ({ci.ci_lower:.3f}–{ci.ci_upper:.3f})",
                         "Recall":f"{x.recall:.1%}","Precision":f"{x.precision:.1%}","Alerts / 100k":f"{per_100k(x):.1f}"})
        st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        st.write("AP and precision increase with a substantial prevalence shift, while recall and ROC-AUC are similar in these evaluated periods. Higher AP alone does not prove better discrimination; this analysis neither proves nor rules out concept drift.")
        st.caption("AP intervals are approximate hourly bootstrap intervals (1,000 resamples). Test and stress were already evaluated and profiled, not fresh holdouts.")
    with robust:
        d=r["exact10m_sensitivity"].copy()
        d["Population"]=d.analysis.map({"full_population":"Full","excluding_exact_10M":"Excluding exact 10M"})
        d["Partition"]=d.partition.map(PARTITIONS)
        fig=px.bar(d,x="Partition",y="average_precision",color="Population",barmode="group",
                   color_discrete_sequence=[BLUE,ORANGE],text=d.average_precision.map(lambda x:f"{x:.3f}"),
                   labels={"average_precision":"Average precision"})
        chart(fig,320)
        st.dataframe(d[["Partition","Population","excluded_transactions","excluded_fraud","average_precision","recall","f1"]]
                     .style.format({"average_precision":"{:.3f}","recall":"{:.1%}","f1":"{:.3f}"}),hide_index=True,use_container_width=True)
        st.write("Removing exact-10M transactions reduces AP and recall in both archived evaluations, while ranking signal remains. This is a sensitivity analysis with the same frozen model and threshold, not a causal claim or retraining.")
