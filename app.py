"""
Shadow API Detection Dashboard
Run: streamlit run app.py

The dashboard trains a supervised classifier from supervised_dataset.csv.
The notebook merges supervised_call_graphs.json but then drops call_graph, so
this frontend follows the notebook's actual model inputs and does not invent
call-graph features.
"""
from pathlib import Path
import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, cohen_kappa_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, BaggingClassifier,
    GradientBoostingClassifier, AdaBoostClassifier
)

st.set_page_config(
    page_title="Shadow API Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Styling ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #0b1020; color: #e8edf8; }
section[data-testid="stSidebar"] {
    background: #111a2e !important;
    border-right: 1px solid #24314b !important;
}
/* Keep sidebar navigation and uploader readable on the dark background */
section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"],
section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] *,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] *,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] label *,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span {
    color: #f4f7ff !important;
}
section[data-testid="stSidebar"] [role="radiogroup"] label {
    background: #1b2942 !important;
    border: 1px solid #34445f !important;
    border-radius: 9px !important;
    padding: 7px 10px !important;
    margin: 3px 0 !important;
}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #263b5c !important;
}
section[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    color: #f4f7ff !important;
}
section[data-testid="stSidebar"] [data-testid="stFileUploader"] * {
    color: #f4f7ff !important;
}
.block-container { padding-top: 1.7rem; max-width: 1500px; }
h1,h2,h3 { font-family: 'Space Grotesk', sans-serif; color: #f4f7ff; }
.hero { padding: 1.5rem 1.7rem; border: 1px solid #263754; border-radius: 18px;
        background: linear-gradient(115deg,#172746 0%,#142035 55%,#1c2340 100%); margin-bottom: 1.2rem; }
.hero-kicker { color:#69d6c4; font-size:.78rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; }
.hero h1 { font-size:2.1rem; margin:.35rem 0 .25rem; }
.hero p { color:#aab8d0; margin:0; }
.metric-card { background:#131e33; border:1px solid #293955; padding:1rem 1.1rem; border-radius:14px; }
.metric-label { color:#9aabc5; font-size:.78rem; text-transform:uppercase; letter-spacing:.08em; }
.metric-value { color:#f5f7ff; font-family:'Space Grotesk'; font-size:1.7rem; font-weight:700; }
div[data-testid="stMetric"] { background:#131e33; border:1px solid #293955; padding:14px 16px; border-radius:14px; }
div[data-testid="stMetricLabel"] { color:#aab8d0; }
.stButton>button, .stDownloadButton>button { border-radius:10px; font-weight:700; }
div[data-testid="stTabs"] button { color:#c7d2e5; }
.note { color:#9aabc5; font-size:.88rem; }
</style>
""", unsafe_allow_html=True)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = BASE_DIR / "supervised_dataset.csv"
DEFAULT_REMAINING = BASE_DIR / "remaining_behavior_ext.csv"

def load_csv(upload, default_path):
    if upload is not None:
        return pd.read_csv(upload)
    if default_path.exists():
        return pd.read_csv(default_path)
    return None

def clean_features(frame, target):
    """Remove identifiers/index fields and return model-ready source columns."""
    drop_cols = [c for c in frame.columns if c.lower() in {"unnamed: 0", "_id", "id"}]
    if target in drop_cols:
        drop_cols.remove(target)
    X = frame.drop(columns=drop_cols + [target], errors="ignore").copy()
    # Drop complex/list/dict values if present; this model is based on tabular fields.
    for col in X.columns:
        if X[col].apply(lambda v: isinstance(v, (list, dict))).any():
            X = X.drop(columns=[col])
    return X

def make_pipeline(X, model_name):
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    transformers = []
    if numeric:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(("numeric", num_pipe, numeric))
    if categorical:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])
        transformers.append(("categorical", cat_pipe, categorical))
    preprocessor = ColumnTransformer(transformers, remainder="drop")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1),
        "Bagging": BaggingClassifier(n_estimators=50, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=80, max_depth=3, random_state=42),
        "AdaBoost": AdaBoostClassifier(n_estimators=80, random_state=42),
    }
    return Pipeline([("preprocess", preprocessor), ("model", models[model_name])])

def style_chart(fig):
    fig.patch.set_facecolor("#131e33")
    for ax in fig.axes:
        ax.set_facecolor("#131e33")
        ax.tick_params(colors="#c7d2e5")
        ax.xaxis.label.set_color("#c7d2e5")
        ax.yaxis.label.set_color("#c7d2e5")
        ax.title.set_color("#f4f7ff")
        for spine in ax.spines.values():
            spine.set_color("#34445f")
    return fig

# ---------- Sidebar ----------
st.sidebar.markdown("## 🛡️ Shadow API")
st.sidebar.caption("Intelligence & detection workspace")
st.sidebar.markdown("### Navigation")
page = st.sidebar.radio(
    "Workspace",
    ["Overview", "Threat Center", "Model Lab", "Live Prediction", "Batch Scan", "Dataset Explorer"],
)
st.sidebar.divider()
uploaded_data = st.sidebar.file_uploader("Upload supervised dataset (CSV)", type=["csv"])
st.sidebar.caption("If no file is uploaded, the app looks for supervised_dataset.csv beside app.py.")
data = load_csv(uploaded_data, DEFAULT_DATA)

st.markdown("""
<div class="hero">
  <div class="hero-kicker">API security · supervised machine learning</div>
  <h1>Shadow API Intelligence</h1>
  <p>Explore API behaviour, train detection models, and flag records predicted as normal or outlier.</p>
</div>
""", unsafe_allow_html=True)

if data is None:
    st.warning("Upload supervised_dataset.csv in the sidebar, or place it in the same folder as app.py.")
    st.stop()

if "classification" not in data.columns:
    st.error("The uploaded supervised dataset must contain a 'classification' target column.")
    st.stop()

# ---------- Load the saved model (made by the notebook's last cell) ----------
# If shadow_api_model.joblib is next to app.py, the prediction pages work
# straight away. Training in Model Lab still works and replaces it for this session.
MODEL_FILE = BASE_DIR / "shadow_api_model.joblib"

@st.cache_resource
def load_saved_model(path):
    return joblib.load(path)

if "trained_model" not in st.session_state and MODEL_FILE.exists():
    saved = load_saved_model(MODEL_FILE)
    st.session_state["trained_model"] = saved["model"]
    st.session_state["model_features"] = saved["features"]
    st.session_state["model_name"] = saved["model_name"] + " (saved)"

if "trained_model" in st.session_state:
    st.sidebar.success(f"Model ready: {st.session_state['model_name']}")
else:
    st.sidebar.info("No saved model found. Train one in Model Lab.")

# ---------- Overview ----------
if page == "Overview":
    st.subheader("Project overview")
    st.write("This project uses API activity attributes to classify records into the labels supplied by the dataset.")
    total = len(data)
    classes = data["classification"].nunique(dropna=True)
    outlier_count = int((data["classification"].astype(str).str.lower() == "outlier").sum())
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Supervised records", f"{total:,}")
    c2.metric("Input attributes", f"{len(clean_features(data, 'classification').columns)}")
    c3.metric("Target classes", classes)
    c4.metric("Outlier-labelled rows", f"{outlier_count:,}")
    left,right = st.columns([1.15, .85])
    with left:
        st.markdown("### Classification distribution")
        counts = data["classification"].value_counts()
        fig, ax = plt.subplots(figsize=(7,3.6))
        bars=ax.bar(counts.index.astype(str), counts.values)
        ax.set_ylabel("Records")
        ax.set_title("Records by classification")
        ax.grid(axis="y", alpha=.18)
        for bar,val in zip(bars,counts.values):
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height(),f"{val:,}",ha="center",va="bottom",color="#f4f7ff")
        st.pyplot(style_chart(fig), use_container_width=True)
        plt.close(fig)
    with right:
        st.markdown("### Dataset preview")
        st.dataframe(data.head(8), use_container_width=True, hide_index=True)
    st.markdown("### Workflow")
    w1,w2,w3 = st.columns(3)
    w1.info("**1 · Prepare**\n\nUpload or use the supervised CSV. Missing numeric values are median-imputed; categorical values are mode-imputed.")
    w2.info("**2 · Train**\n\nCompare six classifiers with a stratified train/test split.")
    w3.info("**3 · Detect**\n\nPredict one API activity record or upload a batch CSV for scanning.")
    st.caption("Note: the notebook merges call-graph JSON but subsequently drops the call_graph field. The dashboard therefore follows the notebook's tabular feature workflow.")

# ---------- Threat Center ----------
elif page == "Threat Center":
    st.subheader("Threat monitoring & alert triage")
    st.write("Use the trained classifier to screen API activity and prioritize records labelled as outliers. Risk bands below are transparent triage rules, not additional model outputs.")
    if "trained_model" not in st.session_state:
        st.info("Train a classifier in **Model Lab** first, then return here to review threat signals.")
        st.stop()
    model = st.session_state["trained_model"]
    features = st.session_state["model_features"]
    left, right = st.columns([1, 1])
    with left:
        st.markdown("### Scan source")
        threat_file = st.file_uploader("Upload API activity CSV", type=["csv"], key="threat_center_upload")
    with right:
        st.markdown("### Triage thresholds")
        high_threshold = st.slider("High-confidence outlier threshold", 50, 100, 85, 5) / 100
        med_threshold = st.slider("Medium-confidence outlier threshold", 30, 95, 60, 5) / 100
    if threat_file is not None:
        threat_data = pd.read_csv(threat_file)
        missing = [c for c in features if c not in threat_data.columns]
        if missing:
            st.error("Missing required model columns: " + ", ".join(missing))
        else:
            threat_X = threat_data[features].copy()
            predictions = model.predict(threat_X)
            scanned = threat_data.copy()
            scanned["predicted_class"] = predictions
            outlier_mask = pd.Series(predictions, index=scanned.index).astype(str).str.lower().eq("outlier")
            confidence = None
            if hasattr(model, "predict_proba"):
                try:
                    class_names = [str(x).lower() for x in model.classes_]
                    if "outlier" in class_names:
                        outlier_idx = class_names.index("outlier")
                        confidence = model.predict_proba(threat_X)[:, outlier_idx]
                        scanned["outlier_probability"] = confidence
                except Exception:
                    confidence = None
            if confidence is None:
                scanned["risk_level"] = np.where(outlier_mask, "Review", "Low")
                scanned["risk_reason"] = np.where(outlier_mask, "Predicted outlier; model probability unavailable", "Predicted normal")
            else:
                scanned["risk_level"] = np.where(outlier_mask & (confidence >= high_threshold), "High", np.where(outlier_mask & (confidence >= med_threshold), "Medium", np.where(outlier_mask, "Review", "Low")))
                scanned["risk_reason"] = np.where(outlier_mask, "Predicted outlier; confidence-based triage", "Predicted normal")
            high = int((scanned["risk_level"] == "High").sum())
            medium = int((scanned["risk_level"] == "Medium").sum())
            review = int((scanned["risk_level"] == "Review").sum())
            low = int((scanned["risk_level"] == "Low").sum())
            m1,m2,m3,m4 = st.columns(4)
            m1.metric("Records scanned", f"{len(scanned):,}")
            m2.metric("High risk", f"{high:,}")
            m3.metric("Medium risk", f"{medium:,}")
            m4.metric("Review / low", f"{review:,} / {low:,}")
            st.markdown("### Alert queue")
            priority = scanned[scanned["risk_level"].isin(["High", "Medium", "Review"])].copy()
            order = {"High": 0, "Medium": 1, "Review": 2}
            priority["_order"] = priority["risk_level"].map(order)
            sort_cols = ["_order"] + (["outlier_probability"] if "outlier_probability" in priority.columns else [])
            priority = priority.sort_values(sort_cols, ascending=[True] + ([False] if "outlier_probability" in priority.columns else [])).drop(columns="_order")
            if priority.empty:
                st.success("No outlier alerts were generated for this file.")
            else:
                st.dataframe(priority, use_container_width=True, hide_index=True)
            st.download_button("Download triage report", scanned.to_csv(index=False).encode("utf-8"), "shadow_api_threat_report.csv", "text/csv", type="primary")
            st.caption("High/Medium/Review are triage labels derived from the model's outlier prediction and, when available, its outlier probability. Validate alerts with your security process.")
    else:
        st.info("Upload a CSV containing the same feature columns used to train the model. The sample supervised dataset is for training/evaluation; use new activity records here for a meaningful scan.")

# ---------- Model Lab ----------
elif page == "Model Lab":
    st.subheader("Train and compare classifiers")
    st.write("Choose a model and test split. Training runs in this session when you click the button.")
    a,b,c = st.columns([1.2,1,1])
    with a:
        model_name = st.selectbox("Classifier", ["Random Forest","Logistic Regression","Decision Tree","Bagging","Gradient Boosting","AdaBoost"])
    with b:
        test_size = st.slider("Test data (%)", 10, 40, 20, 5)
    with c:
        seed = st.number_input("Random seed", min_value=1, max_value=9999, value=42)
    if st.button("🚀 Train selected model", type="primary", use_container_width=True):
        with st.spinner(f"Training {model_name}..."):
            X = clean_features(data, "classification")
            y = data["classification"].astype(str)
            if y.nunique() < 2:
                st.error("At least two target classes are required.")
            else:
                try:
                    stratify = y if y.value_counts().min() >= 2 else None
                    X_train,X_test,y_train,y_test = train_test_split(
                        X,y,test_size=test_size/100,random_state=int(seed),stratify=stratify
                    )
                    pipe = make_pipeline(X_train, model_name)
                    pipe.fit(X_train,y_train)
                    pred = pipe.predict(X_test)
                    metrics = {
                        "Accuracy": accuracy_score(y_test,pred),
                        "Precision": precision_score(y_test,pred,average="weighted",zero_division=0),
                        "Recall": recall_score(y_test,pred,average="weighted",zero_division=0),
                        "F1 score": f1_score(y_test,pred,average="weighted",zero_division=0),
                    }
                    kappa=cohen_kappa_score(y_test,pred)
                    st.session_state["trained_model"] = pipe
                    st.session_state["model_features"] = X.columns.tolist()
                    st.session_state["model_name"] = model_name
                    st.session_state["class_labels"] = sorted(y.unique().tolist())
                    st.session_state["metrics"] = metrics
                    st.session_state["test_actual"] = y_test
                    st.session_state["test_pred"] = pred
                    st.session_state["kappa"] = kappa
                    st.success(f"{model_name} trained successfully.")
                except Exception as e:
                    st.error(f"Training failed: {e}")
    if "trained_model" in st.session_state and "metrics" not in st.session_state:
        st.info(f"Using the saved model: {st.session_state['model_name']}. Click Train to compare models and see test metrics.")
    if "metrics" in st.session_state:
        st.markdown(f"### Latest result · {st.session_state['model_name']}")
        cols=st.columns(4)
        for col,(label,value) in zip(cols,st.session_state["metrics"].items()):
            col.metric(label,f"{value:.1%}")
        st.metric("Cohen's kappa",f"{st.session_state['kappa']:.3f}")
        y_true=st.session_state["test_actual"]
        y_pred=st.session_state["test_pred"]
        labels=st.session_state["class_labels"]
        cm=confusion_matrix(y_true,y_pred,labels=labels)
        fig,ax=plt.subplots(figsize=(6,4))
        sns.heatmap(cm,annot=True,fmt="d",cmap="crest",xticklabels=labels,yticklabels=labels,ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion matrix")
        st.pyplot(style_chart(fig),use_container_width=False)
        plt.close(fig)
        with st.expander("Classification report"):
            report=classification_report(y_true,y_pred,output_dict=True,zero_division=0)
            st.dataframe(pd.DataFrame(report).transpose().round(3),use_container_width=True)
        fitted_model = st.session_state["trained_model"].named_steps["model"]
        if hasattr(fitted_model, "feature_importances_"):
            try:
                transformed_names = st.session_state["trained_model"].named_steps["preprocess"].get_feature_names_out()
                importance = pd.DataFrame({"Feature": transformed_names, "Importance": fitted_model.feature_importances_}).sort_values("Importance", ascending=False).head(15)
                st.markdown("### Top feature signals")
                fig, ax = plt.subplots(figsize=(8, 4.5))
                ax.barh(importance["Feature"].iloc[::-1], importance["Importance"].iloc[::-1])
                ax.set_xlabel("Model feature importance")
                ax.set_title("Top 15 transformed features")
                st.pyplot(style_chart(fig), use_container_width=True)
                plt.close(fig)
            except Exception:
                st.caption("Feature importance is not available for this fitted pipeline.")
        st.caption("Metrics are calculated on the held-out test split. They are not a guarantee of production security performance.")

# ---------- Live Prediction ----------
elif page == "Live Prediction":
    st.subheader("Predict one API activity record")
    if "trained_model" not in st.session_state:
        st.info("Train a model first in **Model Lab**. The trained model is kept while this app session remains active.")
        st.stop()
    model=st.session_state["trained_model"]
    features=st.session_state["model_features"]
    source_X=clean_features(data,"classification")
    st.caption(f"Model: {st.session_state['model_name']} · Enter values for the {len(features)} model input fields.")
    values={}
    with st.form("single_prediction"):
        columns=st.columns(2)
        for i,col in enumerate(features):
            with columns[i%2]:
                series=source_X[col]
                if pd.api.types.is_numeric_dtype(series):
                    default=float(series.median()) if series.notna().any() else 0.0
                    values[col]=st.number_input(col,value=default,format="%.6f",key=f"single_{col}")
                else:
                    opts=sorted(series.dropna().astype(str).unique().tolist())
                    if len(opts)>0:
                        values[col]=st.selectbox(col,opts,key=f"single_{col}")
                    else:
                        values[col]=st.text_input(col,key=f"single_{col}")
        submitted=st.form_submit_button("🔎 Analyse API activity",type="primary",use_container_width=True)
    if submitted:
        row=pd.DataFrame([values],columns=features)
        prediction=model.predict(row)[0]
        st.markdown("### Prediction")
        if str(prediction).lower()=="outlier":
            st.error(f"⚠️ Predicted class: **{prediction}**")
            st.write("This record is classified as an outlier by the selected supervised model. Review the API activity and validate it with your security process.")
        else:
            st.success(f"✓ Predicted class: **{prediction}**")
        if hasattr(model,"predict_proba"):
            try:
                probs=model.predict_proba(row)[0]
                prob_df=pd.DataFrame({"Class":model.classes_,"Probability":probs}).sort_values("Probability",ascending=False)
                st.dataframe(prob_df.style.format({"Probability":"{:.1%}"}),use_container_width=True,hide_index=True)
            except Exception:
                pass

# ---------- Batch Scan ----------
elif page == "Batch Scan":
    st.subheader("Batch API activity scan")
    if "trained_model" not in st.session_state:
        st.info("Train a model first in **Model Lab**.")
        st.stop()
    batch_file=st.file_uploader("Upload API records CSV",type=["csv"],key="batch_upload")
    st.caption("The batch file must contain the same input columns used during training. Extra columns are ignored.")
    if batch_file is not None:
        batch=pd.read_csv(batch_file)
        features=st.session_state["model_features"]
        missing=[c for c in features if c not in batch.columns]
        if missing:
            st.error("Missing required columns: "+", ".join(missing))
        else:
            batch_X=batch[features].copy()
            model=st.session_state["trained_model"]
            preds=model.predict(batch_X)
            result=batch.copy()
            result["predicted_class"]=preds
            if hasattr(model,"predict_proba"):
                try:
                    probabilities = model.predict_proba(batch_X)
                    result["prediction_confidence"] = probabilities.max(axis=1)
                    class_names = [str(x).lower() for x in model.classes_]
                    if "outlier" in class_names:
                        result["outlier_probability"] = probabilities[:, class_names.index("outlier")]
                        result["risk_level"] = np.where((pd.Series(preds).astype(str).str.lower()=="outlier") & (result["outlier_probability"]>=0.85), "High", np.where((pd.Series(preds).astype(str).str.lower()=="outlier") & (result["outlier_probability"]>=0.60), "Medium", np.where(pd.Series(preds).astype(str).str.lower()=="outlier", "Review", "Low")))
                except Exception:
                    pass
            st.metric("Records scanned",f"{len(result):,}")
            st.metric("Predicted outliers",f"{(pd.Series(preds).astype(str).str.lower()=='outlier').sum():,}")
            st.dataframe(result.head(100),use_container_width=True,hide_index=True)
            csv=result.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download scan results",csv,"shadow_api_scan_results.csv","text/csv",type="primary")

# ---------- Dataset Explorer ----------
elif page == "Dataset Explorer":
    st.subheader("Explore uploaded data")
    tab1,tab2,tab3=st.tabs(["Records","Missing values","Feature relationships"])
    with tab1:
        st.write(f"Showing {len(data):,} records and {len(data.columns)} columns.")
        search=st.text_input("Filter rows (text search)",placeholder="Type a value to filter")
        view=data
        if search:
            mask=view.astype(str).apply(lambda s:s.str.contains(search,case=False,na=False)).any(axis=1)
            view=view[mask]
        st.dataframe(view,use_container_width=True,hide_index=True)
        st.download_button("Download source dataset",data.to_csv(index=False).encode("utf-8"),"supervised_dataset.csv","text/csv")
    with tab2:
        missing=data.isna().sum().rename("Missing values").to_frame()
        missing["Missing %"]=(missing["Missing values"]/len(data)*100).round(2)
        st.dataframe(missing,use_container_width=True)
        fig,ax=plt.subplots(figsize=(8,3))
        ax.bar(missing.index,missing["Missing %"])
        ax.set_ylabel("Missing (%)")
        ax.set_title("Missing values by column")
        ax.tick_params(axis="x",rotation=35)
        st.pyplot(style_chart(fig),use_container_width=True)
        plt.close(fig)
    with tab3:
        numeric=data.select_dtypes(include=np.number).drop(columns=["Unnamed: 0"],errors="ignore")
        if len(numeric.columns)>=2:
            corr=numeric.corr()
            fig,ax=plt.subplots(figsize=(9,6))
            sns.heatmap(corr,cmap="vlag",center=0,annot=True,fmt=".2f",ax=ax)
            ax.set_title("Numeric feature correlation")
            st.pyplot(style_chart(fig),use_container_width=True)
            plt.close(fig)
        else:
            st.info("At least two numeric columns are needed for a correlation heatmap.")

st.sidebar.divider()
st.sidebar.caption("Shadow API Intelligence · Streamlit frontend")
