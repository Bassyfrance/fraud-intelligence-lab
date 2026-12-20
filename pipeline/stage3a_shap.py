"""Historical Stage 3A reproduction: validation-only, native exact TreeSHAP.

Derived from locked Stage 3A notebook cells 3–7. Only reviewed reproduction
inputs are permitted. Generated row-level artifacts and local cases are private.
"""
from pathlib import Path
import hashlib
import json
import platform
import argparse
import numpy as np
import pandas as pd
import sklearn
import joblib
import scipy
from scipy.special import expit, logit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import precision_recall_curve, average_precision_score
from .config import sha256, load, dump, require, EXPECTED_HASH, FILENAME
from .checkpoints import Checkpoints
from . import stage2_development as dev

INPUTS=['type','amount']
SEED=42
GLOBAL_N=20000
TN_N=2000
T=0.9889674782752991
FIGNAMES=['Figure_01_Global_SHAP','Figure_02_Amount_Dependence','Figure_03_Local_Waterfalls','Figure_04_Scores_and_PR','Figure_05_Exact_10M_SHAP','Figure_06_Failure_by_Amount_Type']
FILES={'01_verify':{'verification.json'},'02_validation':{'validation_verified.csv','sampling.json'},'03_treeshap':{'shap_values.csv','shap_audit.json'},'04_diagnostics':{'global_importance.csv','outcome_summary.csv','amount_type_errors.csv','exact10m_summary.csv','local_cases.csv','diagnostic_summary.json'},'05_figures':{f'{n}.{e}' for n in FIGNAMES for e in ['png','pdf','svg']}|{'figure_manifest.json'},'06_summary':{'stage3a_shap_summary.json','stage3a_shap_report.md'}}
NAMES=list(FILES)
DEPS={n:NAMES[max(0,i-1):i] for i,n in enumerate(NAMES)}
LABELS=['0','(0,100]','(100,1K]','(1K,10K]','(10K,100K]','(100K,1M]','(1M,10M)','Exact 10M','>10M']
def get_model():
    require(sha256(MODEL)==FREEZE['models']['B4_xgboost']['model_sha256'],'Model changed.')
    m=joblib.load(MODEL)
    require(list(m.classes_)==[0,1] and list(m.named_steps)==['preprocess','model'],'Unexpected pipeline.')
    require(list(m.feature_names_in_)==INPUTS,'Unexpected inputs.')
    return m

def validation(out):
    verify_binding()
    d=pd.read_csv(S1/'02_export'/'validation.csv',dtype={'type':'string','amount':'float64','isFraud':'int64'},float_precision='round_trip')
    meta=pd.read_csv(S1/'02_export'/'validation_metadata.csv')
    old=pd.read_csv(S2/'B4_xgboost'/'validation_scores.csv',float_precision='round_trip')
    require(d.columns.tolist()==INPUTS+['isFraud'] and (len(d),int(d.isFraud.sum()))==(361181,488),'Validation identity mismatch.')
    require(meta.equals(old[['source_row_id','step']]) and np.array_equal(old.y_true,d.isFraud),'Frozen scores not aligned.')
    m=get_model();score=m.predict_proba(d[INPUTS])[:,1].astype(float)
    np.testing.assert_allclose(score,old.score,rtol=0,atol=1e-12)
    pred=(score>=T).astype(int);require(np.array_equal(pred,old.prediction),'Frozen threshold decisions changed.')
    y=d.isFraud.to_numpy(); outcome=np.select([(y==1)&(pred==1),(y==1)&(pred==0),(y==0)&(pred==1)],['TP','FN','FP'],default='TN')
    require(pd.Series(outcome).value_counts().to_dict()=={'TN':360686,'FN':407,'TP':81,'FP':7},'Validation confusion matrix changed.')
    rng=np.random.default_rng(SEED);global_ix=rng.choice(len(d),GLOBAL_N,replace=False);tn=np.flatnonzero(outcome=='TN');tn_ix=rng.choice(tn,TN_N,replace=False)
    rep=np.zeros(len(d),bool);rep[global_ix]=True;diag=(outcome!='TN');diag[tn_ix]=True;exact=d.amount.eq(1e7).to_numpy()
    require((int(exact.sum()),int(y[exact].sum()))==(2852,12),'10M cohort changed.')
    v=pd.concat([meta,d],axis=1);v=v.assign(score=old.score,prediction=pred,outcome=outcome,representative=rep,diagnostic=diag,exact10m=exact)
    v.to_csv(out/'validation_verified.csv',index=False)
    dump(out/'sampling.json',{'global':int(rep.sum()),'global_frauds':int(y[rep].sum()),'diagnostic':int(diag.sum()),'exact10m':int(exact.sum()),'unique_explained':int((rep|diag|exact).sum()),'full_validation_n':len(v),'all_validation_frauds':int(y.sum()),'predictions_identical':True,'maximum_score_difference':float(np.max(np.abs(score-old.score)))})

def treeshap(out):
    import xgboost
    verify_binding()
    v=pd.read_csv(RUN/'02_validation'/'validation_verified.csv',float_precision='round_trip');s=v.loc[v.representative|v.diagnostic|v.exact10m].copy()
    m=get_model(); pre=m.named_steps['preprocess']; model=m.named_steps['model'];booster=model.get_booster()
    names=list(pre.get_feature_names_out());require(names==['type__type_CASH_OUT','type__type_TRANSFER','amount__amount'],f'Unexpected transformed schema: {names}')
    X=np.asarray(pre.transform(s[INPUTS]),dtype=float);require(X.shape==(len(s),3) and np.isfinite(X).all(),'Invalid transformed input.')
    require(np.array_equal(X[:,0],s.type.eq('CASH_OUT')) and np.array_equal(X[:,1],s.type.eq('TRANSFER')) and np.array_equal(X[:,2],s.amount),'Unexpected transformation.')
    dm=xgboost.DMatrix(X,feature_names=booster.feature_names)
    contrib=np.asarray(booster.predict(dm,pred_contribs=True,approx_contribs=False),dtype=float)
    margin=np.asarray(booster.predict(dm,output_margin=True),dtype=float)
    require(contrib.shape==(len(s),4) and np.isfinite(contrib).all(),'Invalid TreeSHAP shape/values.')
    np.testing.assert_allclose(contrib.sum(axis=1),margin,rtol=1e-5,atol=2e-4)
    np.testing.assert_allclose(expit(margin),s.score,rtol=0,atol=2e-6)
    s=s.assign(shap_cashout=contrib[:,0],shap_transfer=contrib[:,1],shap_amount=contrib[:,2],shap_type=contrib[:,0]+contrib[:,1],base=contrib[:,3],raw_margin=margin)
    np.testing.assert_allclose(s.base+s.shap_type+s.shap_amount,s.raw_margin,rtol=1e-5,atol=2e-4)
    s.to_csv(out/'shap_values.csv',index=False)
    dump(out/'shap_audit.json',{'method':PROTOCOL['method'],'transformed_features':names,'n_explained':len(s),'representative_n':int(s.representative.sum()),'diagnostic_n':int(s.diagnostic.sum()),'exact10m_n':int(s.exact10m.sum()),'all_additivity_checks_passed':True,'max_margin_reconstruction_error':float(np.max(np.abs(contrib.sum(axis=1)-margin))),'max_score_reconstruction_error':float(np.max(np.abs(expit(margin)-s.score))),'base_range':[float(s.base.min()),float(s.base.max())],'margin_threshold':float(logit(T)),'model_sha256':sha256(MODEL),'model_retrained':False,'threshold_changed':False})

def amount_band(a):
    return np.select([a.eq(0),a.le(100),a.le(1e3),a.le(1e4),a.le(1e5),a.le(1e6),a.lt(1e7),a.eq(1e7)],LABELS[:-1],default=LABELS[-1])

def diagnostics(out):
    v=pd.read_csv(RUN/'02_validation'/'validation_verified.csv');s=pd.read_csv(RUN/'03_treeshap'/'shap_values.csv');g=s[s.representative];d=s[s.diagnostic]
    importance=pd.DataFrame([{'feature':c,'mean_abs_shap':float(g[c].abs().mean()),'mean_signed_shap':float(g[c].mean()),'n':len(g),'level':'grouped' if c in ['shap_type','shap_amount'] else 'one_hot'} for c in ['shap_type','shap_amount','shap_cashout','shap_transfer']]);importance.to_csv(out/'global_importance.csv',index=False)
    rows=[];cases=[]
    for o in ['TP','FN','FP','TN']:
        q=v[v.outcome.eq(o)];e=d[d.outcome.eq(o)]; med=q.score.median();choice=e.assign(distance=(e.score-med).abs()).sort_values(['distance','source_row_id']).iloc[0]
        # TN example is nearest to full-outcome median within the sampled TN cohort.
        cases.append(choice.drop(labels=['distance']).to_dict())
        rows.append({'outcome':o,'full_n':len(q),'score_median':float(q.score.median()),'amount_median':float(q.amount.median()),'shap_sample_n':len(e),'median_shap_type':float(e.shap_type.median()),'median_shap_amount':float(e.shap_amount.median())})
    pd.DataFrame(rows).to_csv(out/'outcome_summary.csv',index=False);pd.DataFrame(cases).to_csv(out/'local_cases.csv',index=False)
    v['band']=amount_band(v.amount);rows=[]
    for typ in ['CASH_OUT','TRANSFER']:
        for band in LABELS:
            q=v[(v.type==typ)&(v.band==band)];n=len(q); fraud=int(q.isFraud.sum());tp=int((q.outcome=='TP').sum());fp=int((q.outcome=='FP').sum())
            rows.append({'type':typ,'amount_band':band,'n':n,'fraud':fraud,'tp':tp,'fn':fraud-tp,'fp':fp,'recall':tp/fraud if fraud else np.nan,'precision':tp/(tp+fp) if tp+fp else np.nan})
    pd.DataFrame(rows).to_csv(out/'amount_type_errors.csv',index=False)
    rows=[]
    for typ in ['CASH_OUT','TRANSFER']:
      for y in [0,1]:
        for cohort,mask in [('exact_10M',s.exact10m),('other_amounts_representative',~s.exact10m&s.representative)]:
            q=s[mask&(s.type==typ)&(s.isFraud==y)];rows.append({'type':typ,'isFraud':y,'cohort':cohort,'n':len(q),'median_shap_amount':q.shap_amount.median(),'median_shap_type':q.shap_type.median(),'median_score':q.score.median()})
    pd.DataFrame(rows).to_csv(out/'exact10m_summary.csv',index=False)
    dump(out/'diagnostic_summary.json',{'full_validation_n':len(v),'frauds':int(v.isFraud.sum()),'false_negatives':int((v.outcome=='FN').sum()),'false_negative_rate':float((v.outcome=='FN').sum()/v.isFraud.sum()),'median_local_case_selection':'Nearest full-outcome median score among diagnostic cohort, tie lowest source row id; TN sampled.','global_sample_n':len(g),'diagnostic_sample_n':len(d),'10m_rule':'Descriptive cohort comparison by type and label; non-10M comparator is uniform representative sample; not matched or causal.','no_model_changes':True})

def figures(out):
    v=pd.read_csv(RUN/'02_validation'/'validation_verified.csv');s=pd.read_csv(RUN/'03_treeshap'/'shap_values.csv');g=s[s.representative];d=s[s.diagnostic];cases=pd.read_csv(RUN/'04_diagnostics'/'local_cases.csv');err=pd.read_csv(RUN/'04_diagnostics'/'amount_type_errors.csv');ex=pd.read_csv(RUN/'04_diagnostics'/'exact10m_summary.csv');rng=np.random.default_rng(SEED)
    C={'CASH_OUT':'#0072B2','TRANSFER':'#D55E00','TP':'#009E73','FN':'#D55E00','FP':'#CC79A7','TN':'#626C77'}
    main=f'Frozen XGBoost (type + amount only); validation n = {len(v):,} ({int(v.isFraud.sum()):,} frauds); threshold = {T:.3f}.'
    captions={}
    def save(fig,index,extra):
        k=FIGNAMES[index];caption=main+' '+extra;captions[k]=caption
        fig.text(.5,-.055,caption,ha='center',va='top',fontsize=8,color='#535D69',wrap=False)
        for ext in ['png','pdf','svg']:fig.savefig(out/f'{k}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.18,facecolor='white')
        plt.close(fig)
    def panel(ax,t):ax.set_title(t,loc='left',fontweight='bold',pad=10);ax.set_axisbelow(True)
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','axes.grid':False}):
        # 1 — global grouped importance and representative contribution swarm
        fig,(a,b)=plt.subplots(1,2,figsize=(10.5,4.3),layout='constrained')
        feats=['shap_type','shap_amount'];labels=['Type (grouped)','Amount'];values=[g[c].abs().mean() for c in feats]
        bars=a.barh(labels,values,color=['#0072B2','#009E73']);a.bar_label(bars,fmt='%.3f',padding=3);a.set_xlim(0,max(values)*1.25+1e-8);a.set_xlabel('Mean absolute SHAP (raw margin)');a.grid(axis='x',alpha=.2);panel(a,'A  Global importance')
        show=g.sample(min(5000,len(g)),random_state=SEED)
        for j,c in enumerate(feats):
            if j==0:
                for typ in ['CASH_OUT','TRANSFER']:
                    sub=show[show.type==typ];b.scatter(sub[c],j+rng.uniform(-.15,.15,len(sub)),s=6,alpha=.24,c=C[typ],label=typ,rasterized=True)
            else:
                sc=b.scatter(show[c],j+rng.uniform(-.15,.15,len(show)),c=np.log1p(show.amount),cmap='viridis',s=6,alpha=.35,rasterized=True);fig.colorbar(sc,ax=b,label='log(1 + amount)',shrink=.8)
        b.set_yticks([0,1],labels);b.set_ylim(-.45,1.45);b.axvline(0,color='gray',ls='--',lw=1);b.set_xlabel('SHAP contribution (raw margin)');b.legend(frameon=False,fontsize=8,loc='upper left');panel(b,'B  Contribution distribution')
        fig.suptitle('Global explanations on a representative validation sample',fontweight='bold');save(fig,0,f'Uniform sample n = {len(g):,}; swarm display limited to 5,000.')
        # 2 — dependence with type; use log1p x to retain zeros, honest axis label
        fig,axes=plt.subplots(1,2,figsize=(10.5,4.2),sharey=True,layout='constrained')
        for a,typ in zip(axes,['CASH_OUT','TRANSFER']):
            q=g[g.type==typ];a.scatter(np.log1p(q.amount),q.shap_amount,s=8,alpha=.35,color=C[typ],rasterized=True);a.axhline(0,color='gray',ls='--');a.axvline(np.log1p(1e7),color='#626C77',ls=':',label='Exact 10M');a.set_xlabel('log(1 + transaction amount)');a.set_title(f'{typ} (n={len(q):,})',loc='left',fontweight='bold');a.legend(frameon=False);a.grid(alpha=.15)
        axes[0].set_ylabel('Amount SHAP (raw margin)');fig.suptitle('Transaction amount contribution by transaction type',fontweight='bold');save(fig,1,f'Uniform validation sample n = {len(g):,}.')
        # 3 — grouped waterfalls with stepwise bars in raw margin space
        fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
        bounds=np.concatenate([cases.base.to_numpy(),(cases.base+cases.shap_type).to_numpy(),(cases.base+cases.shap_type+cases.shap_amount).to_numpy(),[logit(T)]])
        span=max(float(bounds.max()-bounds.min()),1.0);lim=(float(bounds.min()-.12*span),float(bounds.max()+.12*span))
        for a,r in zip(axes.ravel(),cases.itertuples()):
            base=float(r.base); vals=[float(r.shap_type),float(r.shap_amount)];end=base
            for j,z in enumerate(vals):
                a.barh(j,z,left=end,color='#009E73' if z>=0 else '#D55E00',height=.5);a.text(end+z/2,j+.33,f'{z:+.2f}',va='bottom',ha='center',fontsize=9);end+=z
            a.scatter(base,-.55,color='#626C77',marker='D',label='Base');a.scatter(end,1.55,color='#0072B2',marker='D',label='Reconstructed margin');a.axvline(logit(T),ls='--',color='gray',label='Frozen margin threshold');a.set_yticks([0,1],['Type','Amount']);a.set_ylim(-.85,1.85);a.set_xlim(*lim);a.set_xlabel('Raw model margin');a.set_title(f'{r.outcome}: {r.type}, amount={r.amount:,.2f}, score={r.score:.3f}',loc='left',fontsize=10,fontweight='bold');a.grid(axis='x',alpha=.18)
        fig.suptitle('Local additive explanations: one pre-specified example per outcome',fontweight='bold');save(fig,2,'Four cases selected by median-score rule; TN sampled; Grey diamond: base; blue diamond: prediction; dashed line: threshold; bars: signed contributions.')
        # 4 — scores by outcome (full validation) and frozen operating point
        fig,(a,b)=plt.subplots(1,2,figsize=(10.8,4.5),layout='constrained')
        for o in ['TN','FP','FN','TP']:
            q=v[v.outcome==o];a.hist(q.score,bins=np.linspace(0,1,51),weights=np.full(len(q),1/len(q)),histtype='step',linewidth=1.6,color=C[o],label=f'{o} (n={len(q):,})')
        a.axvline(T,color='#252525',ls='--',label='Frozen threshold');a.set_xlabel('Model score (not calibrated probability)');a.set_ylabel('Within-outcome fraction per bin');a.yaxis.set_major_formatter(PercentFormatter(1));a.legend(frameon=False,fontsize=8);panel(a,'A  Score distribution by outcome')
        p,r,_=precision_recall_curve(v.isFraud,v.score);ap=average_precision_score(v.isFraud,v.score);tp=int((v.outcome=='TP').sum());fp=int((v.outcome=='FP').sum());fn=int((v.outcome=='FN').sum());b.plot(r,p,color='#0072B2',label=f'Validation AP = {ap:.3f}');b.axhline(v.isFraud.mean(),ls=':',color='gray',label='No-skill prevalence');b.scatter(tp/(tp+fn),tp/(tp+fp),s=65,c='#D55E00',label='Frozen threshold',zorder=3);b.set(xlim=(0,1),ylim=(0,1.04),xlabel='Recall',ylabel='Precision');b.legend(frameon=False,fontsize=8);panel(b,'B  Frozen operating point');fig.suptitle('Validation ranking and threshold diagnostics (no retuning)',fontweight='bold');save(fig,3,'All validation transactions; curve is descriptive, no threshold selection.')
        # 5 — exact 10M vs other amount sampled within type/label groups
        fig,ax=plt.subplots(figsize=(10,4.8),layout='constrained');pairs=[(t,y) for t in ['CASH_OUT','TRANSFER'] for y in [0,1]]
        for i,(typ,y) in enumerate(pairs):
            for offset,co,color,marker in [(-.12,'exact_10M','#D55E00','s'),(.12,'other_amounts_representative','#0072B2','o')]:
                q=ex[(ex.type==typ)&(ex.isFraud==y)&(ex.cohort==co)].iloc[0];
                if q.n:ax.scatter(q.median_shap_amount,i+offset,c=color,marker=marker,s=55,label=co.replace('_',' ') if i==0 else None);ax.annotate(f'n={int(q.n):,}',(q.median_shap_amount,i+offset),xytext=(5,0),textcoords='offset points',fontsize=8,va='center')
                else:ax.text(.02,i+offset,'No observations',transform=ax.get_yaxis_transform(),fontsize=8,color='gray',va='center')
        ax.set_yticks(range(4),[f'{t} | {"fraud" if y else "legitimate"}' for t,y in pairs]);ax.axvline(0,color='gray',ls='--');ax.set_xlabel('Median amount SHAP (raw margin)');ax.margins(x=.2,y=.15);ax.grid(axis='x',alpha=.2);from matplotlib.lines import Line2D
        ax.legend(handles=[Line2D([0],[0],marker='s',linestyle='',color='#D55E00',label='Exact 10M'),Line2D([0],[0],marker='o',linestyle='',color='#0072B2',label='Other amounts (uniform sample)')],frameon=False,loc='best');ax.set_title('Exact-10M contribution diagnostic by type and class',fontweight='bold');save(fig,4,'All exact-10M rows; other amounts sampled, not matched; descriptive association only.')
        # 6 — full-validation recall by type / amount; explicit small group sizes
        fig,axes=plt.subplots(1,2,figsize=(11.5,5.2),sharey=True,layout='constrained')
        for ax,typ in zip(axes,['CASH_OUT','TRANSFER']):
            q=err[err.type==typ].set_index('amount_band').loc[LABELS];yy=np.arange(len(q));ok=q.fraud.gt(0);ax.barh(yy[ok],q.loc[ok,'recall'],color=C[typ]);
            for j,z in enumerate(q.itertuples()):
                if z.fraud:ax.text(z.recall+.02,j,f'{z.tp}/{z.fraud}',va='center',fontsize=8)
                else:ax.text(.02,j,'No frauds',va='center',fontsize=8,color='gray')
            ax.set_yticks(yy,LABELS);ax.set_ylim(len(q)-.5,-.5);ax.set_xlim(0,1.26);ax.set_xticks(np.linspace(0,1,5));ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel('Fraud recall (detected / actual frauds)');ax.set_title(typ,loc='left',fontweight='bold');ax.grid(axis='x',alpha=.18)
        fig.suptitle('Failure diagnosis across transaction amount bands',fontweight='bold');save(fig,5,'Full validation denominators; fractions with small counts are descriptive only.')
    dump(out/'figure_manifest.json',{'captions':captions,'format':{'png':'300 DPI','pdf':'vector axes/text; dense scatter rasterised','svg':'vector axes/text; dense scatter rasterised'},'protocol_sha256':PH,'figure_inputs_sha256':{n:sha256(RUN/n/'_COMPLETE.json') for n in ['02_validation','03_treeshap','04_diagnostics']}})

def summary(out):
    verify_binding()
    result={'protocol':PROTOCOL,'protocol_sha256':PH,'stage2_reproduction_review_sha256':REVIEW_HASH,'sampling':load(RUN/'02_validation'/'sampling.json'),'shap_audit':load(RUN/'03_treeshap'/'shap_audit.json'),'diagnostic_summary':load(RUN/'04_diagnostics'/'diagnostic_summary.json'),'global_importance':json.loads(pd.read_csv(RUN/'04_diagnostics'/'global_importance.csv').to_json(orient='records')),'outcomes':json.loads(pd.read_csv(RUN/'04_diagnostics'/'outcome_summary.csv').to_json(orient='records')),'checkpoints':{n:sha256(RUN/n/'_COMPLETE.json') for n in NAMES[:-1]},'figure_manifest_sha256':sha256(RUN/'05_figures'/'figure_manifest.json'),'status':'Historical SHAP reproduction; independent equivalence comparison pending.','new_feature_training_authorised':False,'known_issues':['Validation champion NaN is metadata only.','Missing rule-based comparator coverage is a methodological limitation.','Stage 2 figures were revised and checkpointed.'],'v2_disclosure':'The test set was previously used for the v1 evaluation; the v2 comparison will be a second, pre-registered look, not independent confirmation.'}
    dump(out/'stage3a_shap_summary.json',result)
    lines=['# Stage 3A — Frozen champion explainability','',result['status'],'','Model: B4_xgboost',f'Frozen threshold: {T:.17g}','Features: type, amount','Partition: validation only','', '## Global importance (representative sample)','', '| Feature | Mean absolute SHAP | N |','|---|---:|---:|']
    for row in result['global_importance']:lines.append(f"| {row['feature']} | {row['mean_abs_shap']:.6f} | {row['n']} |")
    lines+=['','## Model outcome diagnosis','','| Outcome | Full count | Median score | SHAP sample n | Median type SHAP | Median amount SHAP |','|---|---:|---:|---:|---:|---:|']
    for r in result['outcomes']:lines.append(f"| {r['outcome']} | {r['full_n']} | {r['score_median']:.6f} | {r['shap_sample_n']} | {r['median_shap_type']:.6f} | {r['median_shap_amount']:.6f} |")
    lines+=['','## Limitations']+['- '+z for z in PROTOCOL['limits']]+['','## Next gate','', 'Interpret amount/type failure bands and attribution patterns before proposing v2 predictors. No causal conclusions or automatic feature approval.',result['v2_disclosure']]
    (out/'stage3a_shap_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def verify_binding():
    require(sha256(REVIEW)==REVIEW_HASH,'Stage 2 reproduction review changed.')
    require(sha256(EQ)==EQ_HASH,'Development equivalence review changed.')
    require(sha256(S2/'06_freeze'/'freeze.json')==FREEZE_HASH,'Reproduced freeze changed.')
    require(sha256(S1/'02_export'/'_COMPLETE.json')==EXPORT_HASH,'Stage 1 export marker changed.')
    for f in ('validation.csv','validation_metadata.csv'):
        require(sha256(S1/'02_export'/f)==EXPORT_FILES[f],f'Validation input changed: {f}')
    require(sha256(MODEL)==FREEZE['models']['B4_xgboost']['model_sha256'],'Reproduced model changed.')
    require(sha256(S2/'B4_xgboost'/'validation_scores.csv')==SCORE_HASH,'Frozen validation scores changed.')


def main():
    global REVIEW, REVIEW_HASH, EQ, EQ_HASH, FREEZE_HASH, EXPORT_HASH, EXPORT_FILES, SCORE_HASH
    global S1,S2,RUN,MODEL,FREEZE,PROTOCOL,PH
    import xgboost
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--review-sha256',required=True,help='SHA-256 of the signed Stage 2 reproduction review')
    args=p.parse_args()
    data=args.data_dir.resolve(); output=args.output_dir.resolve()
    require(not output.is_relative_to(Path(__file__).resolve().parents[1]) and not output.is_relative_to(data) and not data.is_relative_to(output),'Use private output outside source and raw data.')
    raw=data/FILENAME
    require(sha256(raw)==EXPECTED_HASH,'Raw source identity mismatch.')
    root=output/'paysim_reproduction_v1'/EXPECTED_HASH
    S1=root/'stage1'; S2=root/'stage2_development'; RUN=root/'stage3a_shap'
    REVIEW=root/'stage2_reproduction_review.json'; REVIEW_HASH=args.review_sha256
    require(sha256(REVIEW)==REVIEW_HASH,'Stage 2 signed review fingerprint mismatch.')
    require(load(REVIEW)['status']=='ACCEPTED_WITH_DOCUMENTED_NUMERICAL_EXCEPTION','Stage 2 reproduction review not accepted.')
    EQ=root/'stage2_development_equivalence'/'equivalence_review.json'; EQ_HASH=sha256(EQ)
    eq=load(EQ)
    FREEZE_HASH=sha256(S2/'06_freeze'/'freeze.json')
    require(eq['status']=='PASS' and eq['source_sha256']==EXPECTED_HASH and eq['models_passed']==5 and eq['champion_match'] is True and eq['decision_mismatches']==0 and eq['scores_outside_tolerance']==0 and eq['reproduced_freeze_sha256']==FREEZE_HASH,'Development equivalence not verified.')
    env={'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__,'sklearn':sklearn.__version__,'joblib':joblib.__version__,'xgboost':xgboost.__version__}
    require(env==dev.REFERENCE_ENV,'Frozen modelling environment mismatch.')
    freeze_marker=load(S2/'06_freeze'/'_COMPLETE.json')
    engine=Checkpoints(S2,freeze_marker['context'],dev.FILES,dev.DEPS)
    require(engine.verified('06_freeze'),'Development checkpoint chain invalid.')
    FREEZE=load(S2/'06_freeze'/'freeze.json')
    require(FREEZE['champion']=='B4_xgboost' and FREEZE['models']['B4_xgboost']['threshold']==T,'Champion or threshold mismatch.')
    require(sha256(S1/'04_summary'/'_COMPLETE.json')==freeze_marker['context']['protocol']['stage1_summary_marker_sha256'],'Stage 1 summary changed.')
    summary_marker=load(S1/'04_summary'/'_COMPLETE.json')
    from . import stage1_split
    eng1=Checkpoints(S1,summary_marker['context'],stage1_split.FILES,stage1_split.DEPS)
    # Check the export dependency chain by file hashes, without parsing holdout rows.
    require(eng1.verified('04_summary'),'Stage 1 checkpoint chain invalid.')
    EXPORT_HASH=sha256(S1/'02_export'/'_COMPLETE.json')
    EXPORT_FILES=load(S1/'02_export'/'_COMPLETE.json')['files']
    MODEL=S2/'B4_xgboost'/'model.joblib'
    SCORE_HASH=load(S2/'B4_xgboost'/'_COMPLETE.json')['files']['validation_scores.csv']
    PROTOCOL={'revision':'stage3a_shap_v1_0_reproduction','source_sha256':EXPECTED_HASH,'stage2_reproduction_review_sha256':REVIEW_HASH,'development_equivalence_sha256':EQ_HASH,'model_sha256':sha256(MODEL),'threshold':T,'features':INPUTS,'partition':'validation','steps':[289,336],'method':'Native XGBoost exact TreeSHAP pred_contribs=True, approx_contribs=False; tree-path-dependent reference; raw margin; type contribution is sum of fitted one-hot contributions','global_sample':'Uniform without replacement, seed 42, n=20000','diagnostic_sample':'All TP/FN/FP plus random 2000 TN; include exact-10M cohort separately; union explained once','local_case_rule':'Within each outcome choose observed score nearest group median, ties lowest source_row_id','amount_bins':'0 separately; (0,100], (100,1000], (1000,10000], (10000,100000], (100000,1000000], (1000000,10000000), exact 10000000, greater than 10000000','limits':['No causal claim; model score is not calibrated probability.','Validation reflects model and threshold selection; no generalisation claim.','Diagnostic cohort is not representative.','No holdout parsing or scoring.'],'model_training':False,'threshold_changes':False,'new_features':False}
    PH=hashlib.sha256(json.dumps(PROTOCOL,sort_keys=True).encode()).hexdigest()
    context={'protocol':PROTOCOL,'protocol_sha256':PH,'environment':{**env,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__},'code_sha256':{p.name:sha256(p) for p in [Path(__file__),Path(__file__).with_name('config.py'),Path(__file__).with_name('checkpoints.py')]},'validation_export_sha256':EXPORT_HASH,'freeze_sha256':FREEZE_HASH,'validation_scores_sha256':SCORE_HASH}
    verify_binding()
    E=Checkpoints(RUN,context,FILES,DEPS)
    E.run('01_verify',lambda out:dump(out/'verification.json',context))
    for name,func in [('02_validation',validation),('03_treeshap',treeshap),('04_diagnostics',diagnostics),('05_figures',figures),('06_summary',summary)]:
        E.run(name,func)
    require(all(E.verified(n) for n in NAMES),'Stage 3A checkpoint verification failed.')
    verify_binding()
    require(sha256(raw)==EXPECTED_HASH,'Raw source changed.')
    E.status()
    print('SHAP reproduction complete; independent original-evidence comparison pending.')
    print(pd.read_csv(RUN/'04_diagnostics'/'global_importance.csv').to_string(index=False))
    print(load(RUN/'03_treeshap'/'shap_audit.json'))
    print('No model training, threshold change or holdout scoring.')
    print('All generated files are private. No publication.')

if __name__=='__main__':
    main()
