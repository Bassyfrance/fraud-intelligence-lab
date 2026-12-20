import math
import hashlib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from src.prediction import FROZEN_THRESHOLD
from app.inference import explain, read_csv_bytes, MAX_AMOUNT
from app.ui import model, grid, chart, metrics, BLUE, TEAL, ORANGE, GRAY

def explanation_view(result):
    st.subheader("Why this score?")
    values=[result["base"],result["type_shap"],result["amount_shap"],result["margin"]]
    threshold_margin=math.log(FROZEN_THRESHOLD/(1-FROZEN_THRESHOLD))
    fig=go.Figure(go.Waterfall(x=["Base margin","Transaction type","Amount","Final margin"],
          measure=["absolute","relative","relative","total"],y=[values[0],values[1],values[2],0],
          text=[f"{v:+.3f}" for v in values],textposition="outside",
          increasing=dict(marker=dict(color=TEAL)),decreasing=dict(marker=dict(color=ORANGE)),
          totals=dict(marker=dict(color=BLUE)),connector=dict(line=dict(color=GRAY))))
    fig.add_hline(y=threshold_margin,line_dash="dash",line_color=GRAY,annotation_text="Frozen threshold (margin)")
    fig.update_yaxes(title="Raw model margin")
    chart(fig,360)
    for name, key in [("Transaction type","type_shap"),("Amount","amount_shap")]:
        v=result[key]
        direction="increased" if v>0 else "decreased" if v<0 else "did not change"
        st.write(f"**{name}:** {direction} the raw model margin ({v:+.3f}).")
    st.caption("Native TreeSHAP, with the two one-hot type contributions summed. Base + contributions ≈ final raw margin; score = logistic transformation of the margin. Not causal evidence or calibrated probability changes.")

def score_curve(result):
    g=grid()
    fig=go.Figure()
    for kind,color in [("CASH_OUT",BLUE),("TRANSFER",ORANGE)]:
        d=g[g.type.eq(kind)]
        fig.add_trace(go.Scatter(x=np.log10(1+d.amount),y=d.model_score,name=kind,mode="lines",
                     line=dict(color=color,shape="hv"),customdata=d.amount,
                     hovertemplate="Amount %{customdata:,.2f}<br>Score %{y:.6f}<extra>%{fullData.name}</extra>"))
    if result is not None:
        fig.add_trace(go.Scatter(x=[np.log10(1+result["amount"])],y=[result["model_score"]],
         name="Your example",mode="markers",marker=dict(size=13,color="#E8EEF7",symbol="diamond"),
         hovertemplate="Score %{y:.6f}<extra>Your example</extra>"))
    fig.add_hline(y=FROZEN_THRESHOLD,line_dash="dash",line_color=GRAY,annotation_text="Frozen threshold")
    ticks=[0,100,1000,10000,100000,1000000,10000000,100000000]
    fig.update_xaxes(title="Artificial amount (log-scaled)",tickvals=np.log10(1+np.array(ticks)),
                     ticktext=["0","100","1K","10K","100K","1M","10M","100M"])
    fig.update_yaxes(title="Model score (uncalibrated)",range=[0,1.04])
    chart(fig,350)
    st.caption("Calculated on a fixed artificial amount grid. Stepped lines approximate the model between sampled points; not observed transactions or empirical fraud rates.")

def render():
    st.title("Transaction assessment")
    st.caption("Artificial examples only. Model scores are not calibrated fraud probabilities.")
    single,batch=st.tabs(["Single assessment","Batch CSV"])
    with single:
        input_col,result_col=st.columns([1,1.6])
        with input_col:
            with st.form("assessment"):
                st.subheader("Transaction input")
                kind=st.selectbox("Transaction type",["CASH_OUT","TRANSFER"])
                amount=st.number_input("Amount (simulation units)",min_value=0.0,max_value=MAX_AMOUNT,value=200000.0,step=1000.0,format="%.2f")
                submitted=st.form_submit_button("Assess transaction",type="primary",use_container_width=True)
            st.caption("Only transaction type and amount enter the frozen model.")
        if submitted:
            st.session_state.pop("assessment_result",None)
            try:
                st.session_state["assessment_result"]=explain(model(),kind,amount)
            except (ValueError,RuntimeError) as e:
                st.error(str(e))
        result=st.session_state.get("assessment_result")
        with result_col:
            with st.container(border=True):
                st.subheader("Assessment result")
                if result is None:
                    st.info("Choose a type and amount to score an artificial transaction.")
                else:
                    st.caption(f"Last assessed example: {result['type']} · amount {result['amount']:,.2f}")
                    metrics([("Model score",f"{result['model_score']:.6f}","Uncalibrated score."),
                             ("Frozen decision","Alert" if result["alert"] else "No alert","Exact frozen threshold used."),
                             ("Threshold",f"{FROZEN_THRESHOLD:.3f}","Rounded display only.")])
                    fig=go.Figure(go.Indicator(mode="gauge",value=result["model_score"],
                        gauge=dict(shape="bullet",axis=dict(range=[0,1],tickvals=[0,.5,1]),
                        bar=dict(color=ORANGE if result["alert"] else BLUE,thickness=.65),
                        bgcolor="#26374D",borderwidth=0,threshold=dict(value=FROZEN_THRESHOLD,
                        line=dict(color="#F7AD62",width=3),thickness=.9))))
                    fig.update_layout(margin=dict(l=15,r=15,t=15,b=35))
                    chart(fig,100)
                    st.caption("Score scale 0–1 (uncalibrated); orange marker = frozen threshold.")
                    if result["alert"]:
                        st.warning("Flagged by research model; not a determination that fraud occurred.")
                    else:
                        st.info("Not flagged by the research model; not evidence that the transaction is legitimate.")
        if result is not None:
            if result["type"]=="TRANSFER":
                st.warning("No TRANSFER frauds were detected in validation (0/244) at this operating point.")
            else:
                st.caption("CASH_OUT validation recall: 81/244 (33.2%). Large amounts drove much of the detected signal, consistent with a simulator artefact.")
        l,r=st.columns(2)
        with l:
            with st.container(border=True):
                if result is not None:
                    explanation_view(result)
                else:
                    st.subheader("Why this score?")
                    st.caption("Run an assessment to see the actual TreeSHAP contributions of transaction type and amount.")
        with r:
            with st.container(border=True):
                st.subheader("Score versus amount")
                score_curve(result)
    with batch:
        st.write("Upload an artificial CSV with exactly two columns: type,amount. Maximum 2,000 rows; 256 KiB; amounts 0–100M.")
        st.warning("Do not upload customer, account or real financial information. Files are processed in the session, not saved by this app.")
        st.download_button("Download example CSV",b"type,amount\nCASH_OUT,100000\nTRANSFER,200000\nCASH_OUT,1500000\n","artificial_examples.csv","text/csv")
        upload=st.file_uploader("Artificial CSV",type=["csv"],key="batch_upload")
        identity=hashlib.sha256(upload.getvalue()).hexdigest() if upload is not None else None
        if identity is None or (st.session_state.get("batch_result") is not None and st.session_state["batch_result"][0]!=identity):
            st.session_state.pop("batch_result",None)
        if upload is not None and st.button("Score batch",type="primary"):
            try:
                frame=read_csv_bytes(upload.getvalue())
                output=model().predict(frame)
                st.session_state["batch_result"]=(identity,output)
            except (ValueError,RuntimeError) as e:
                st.session_state.pop("batch_result",None)
                st.error(str(e))
        stored=st.session_state.get("batch_result")
        if upload is not None and stored is not None and stored[0]==identity:
            output=stored[1]
            st.write(f"Flagged {int(output.alert.sum()):,} of {len(output):,} submitted artificial examples. Not an operational alert-rate estimate.")
            st.dataframe(output,use_container_width=True,hide_index=True)
            st.download_button("Download scored CSV",output.to_csv(index=False).encode("utf-8"),"artificial_scores.csv","text/csv")
        if st.button("Clear assessment results"):
            st.session_state.pop("batch_result",None)
            st.session_state.pop("assessment_result",None)
            st.rerun()
