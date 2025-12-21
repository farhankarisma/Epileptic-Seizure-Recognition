import streamlit as st
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch
import joblib

# Import TensorFlow with fallback for different versions
try:
    import tensorflow as tf
    # Try importing keras from tensorflow first (TF 2.x)
    try:
        from tensorflow import keras
    except (ImportError, AttributeError):
        # Fallback to standalone keras if needed
        import keras
except ImportError as e:
    import sys
    print("TensorFlow is not installed or there's an import error.")
    print(f"Error: {e}")
    print("\nPlease install TensorFlow using:")
    print("pip install tensorflow")
    sys.exit(1)

# -------------------------
# App config
# -------------------------
st.set_page_config(page_title="EEG Seizure Detection", layout="wide")

DATASET_PATH = "Epileptic Seizure Recognition.csv"

# Initialize session state
if "current_step" not in st.session_state:
    st.session_state.current_step = "landing"
if "df" not in st.session_state:
    st.session_state.df = None
if "X_raw" not in st.session_state:
    st.session_state.X_raw = None
if "X_proc" not in st.session_state:
    st.session_state.X_proc = None
if "y_true" not in st.session_state:
    st.session_state.y_true = None
if "prob" not in st.session_state:
    st.session_state.prob = None
if "pred_thr" not in st.session_state:
    st.session_state.pred_thr = None
if "model" not in st.session_state:
    st.session_state.model = None
if "scaler" not in st.session_state:
    st.session_state.scaler = None

# -------------------------
# Utilities
# -------------------------
def drop_unnamed_cols(df: pd.DataFrame) -> pd.DataFrame:
    # Column names can be numeric if the CSV has no header; convert to string safely
    cols = pd.Index([str(c) for c in df.columns])
    return df.loc[:, ~cols.str.startswith("Unnamed")]

def extract_X_y(df: pd.DataFrame, label_col="y", expect_178=True):
    """
    Accepts:
    - dataset format with label col 'y' and many features cols
    - or only features (no label)
    Returns X (float32) and optional y_true (None if absent)
    """
    df = drop_unnamed_cols(df)

    y_true = None
    if label_col in df.columns:
        # Binary: seizure (y==1) else non-seizure
        y_true = (df[label_col].astype(int) == 1).astype(int).values

    feature_cols = [c for c in df.columns if c != label_col]
    X = df[feature_cols].values

    if expect_178:
        if X.shape[1] < 178:
            raise ValueError(f"Need >=178 feature columns. Found: {X.shape[1]}")
        X = X[:, :178]

    return X.astype(np.float32), y_true

def bandpass_filter(X: np.ndarray, fs=173.61, lowcut=0.5, highcut=45.0, order=4) -> np.ndarray:
    """
    Vectorized bandpass over axis=1 (time axis).
    X: (n, 178)
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, X, axis=1).astype(np.float32)

def notch_filter(X: np.ndarray, fs=173.61, notch_hz=50.0, Q=30) -> np.ndarray:
    b, a = iirnotch(notch_hz / (0.5 * fs), Q=Q)
    return filtfilt(b, a, X, axis=1).astype(np.float32)

def preprocess(X: np.ndarray, use_bandpass=True, use_notch=False, fs=173.61) -> np.ndarray:
    Xp = X
    if use_bandpass:
        Xp = bandpass_filter(Xp, fs=fs, lowcut=0.5, highcut=45.0, order=4)
    if use_notch:
        Xp = notch_filter(Xp, fs=fs, notch_hz=50.0, Q=30)
    return Xp

def predict_batch(model, scaler, X: np.ndarray):
    """
    X: (n, 178)
    Pipeline:
      scaler.transform -> (..., None) -> model.predict -> prob
    """
    Xs = scaler.transform(X).astype(np.float32)
    Xr = Xs[..., None]  # (n, 178, 1)
    prob = model.predict(Xr, verbose=0).ravel()
    pred = (prob >= 0.5).astype(int)
    return prob, pred

# -------------------------
# Load model/scaler
# -------------------------
@st.cache_resource
def load_artifacts(model_path: str, scaler_path: str):
    """Load Keras model and scaler with proper error handling"""
    try:
        # Use tf.keras for compatibility
        model = tf.keras.models.load_model(model_path, compile=False)
        scaler = joblib.load(scaler_path)
        return model, scaler
    except Exception as e:
        st.error(f"Error loading artifacts: {str(e)}")
        raise


@st.cache_data
def load_builtin_dataset(path: str):
    df = pd.read_csv(path)
    df = drop_unnamed_cols(df)
    return df

# -------------------------
# Sidebar: model + options (always visible)
# -------------------------
st.sidebar.header("⚙️ Model & Preprocessing")

model_path = st.sidebar.text_input("Keras model path", value="cnn_eeg_seizure.keras")
scaler_path = st.sidebar.text_input("Scaler path (joblib/pkl)", value="scaler_final.pkl")

use_bandpass = st.sidebar.checkbox("Bandpass 0.5–45 Hz", value=True)
use_notch = st.sidebar.checkbox("Notch 50 Hz (optional)", value=False)

fs = st.sidebar.number_input("Sampling rate (Hz)", value=173.61, step=0.01)

threshold = st.sidebar.slider("Decision threshold", min_value=0.05, max_value=0.95, value=0.50, step=0.01)

st.sidebar.divider()
st.sidebar.caption("Tip: Make sure the preprocessing in this app matches what you used during training.")

# -------------------------
# Landing Page
# -------------------------
if st.session_state.current_step == "landing":
    st.title("🧠 EEG Seizure Detection")
    st.markdown("""
    ### AI-Powered Epileptic Seizure Recognition
    
    This app uses a **1D Convolutional Neural Network (CNN)** trained on EEG data to detect seizure patterns.
    
    **Features:**
    - 📊 Upload custom EEG CSV files or sample from built-in dataset
    - 🎛️ Real-time preprocessing (bandpass & notch filtering)
    - 🤖 Deep learning predictions with confidence scores
    - 📈 Performance metrics & visualization
    - ⬇️ Download predictions as CSV
    
    **How it works:**
    1. **Select data** — Upload CSV or sample from our Epileptic Seizure Recognition dataset
    2. **Configure** — Choose preprocessing options (filtering, sampling rate, threshold)
    3. **Predict** — Run inference on EEG signals
    4. **Analyze** — View predictions, metrics, and signal visualizations
    5. **Export** — Download results
    
    ---
    """)
    
    if st.button("🚀 Start Analysis", key="landing_start", use_container_width=True):
        st.session_state.current_step = "data_source"
        st.rerun()

# -------------------------
# Step 1: Choose data source
# -------------------------
if st.session_state.current_step in ["data_source", "preprocess", "predict", "visualize"]:
    st.title("EEG Seizure Detection (Binary) — 1D CNN")
    st.progress(value=0.2, text="Step 1: Data Source")
    st.markdown("### Step 1) Choose data source")
    
    if st.session_state.current_step == "data_source":
        data_source = st.radio("Data source", ["Upload CSV", "Built-in sample"], horizontal=True)

        if data_source == "Upload CSV":
            uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
            if uploaded is not None:
                has_header = st.checkbox("CSV has header row", value=True, help="Uncheck if your file is pure numbers without column names.")
                try:
                    df = pd.read_csv(uploaded, header=0 if has_header else None)
                    if df.empty:
                        st.error("CSV has no rows. If your data has no header, uncheck 'CSV has header row'.")
                    else:
                        st.write("Preview:")
                        st.dataframe(df.head(10), use_container_width=True)
                        if st.button("✅ Confirm & Continue", key="data_confirm_upload", use_container_width=True):
                            st.session_state.df = df
                            st.session_state.current_step = "preprocess"
                            st.rerun()
                except Exception as e:
                    st.error("Could not read CSV.")
                    st.exception(e)
        else:
            st.caption(f"Using built-in dataset: {DATASET_PATH}")
            try:
                df_full = load_builtin_dataset(DATASET_PATH)
            except FileNotFoundError:
                st.error(f"Dataset not found at {DATASET_PATH}.")
                st.stop()
            except Exception as e:
                st.error("Failed to load built-in dataset.")
                st.exception(e)
                st.stop()

            if df_full.empty:
                st.error("Built-in dataset is empty.")
            else:
                st.write("Dataset preview:")
                st.dataframe(df_full.head(10), use_container_width=True)

                if "y" in df_full.columns:
                    labels_available = sorted(pd.unique(df_full["y"]))
                    selected_labels = st.multiselect(
                        "Filter labels (y)", labels_available, default=labels_available,
                        help="Select which labels to sample from. Default uses all."
                    )
                    if selected_labels:
                        df_filtered = df_full[df_full["y"].isin(selected_labels)]
                    else:
                        st.warning("No labels selected; using full dataset.")
                        df_filtered = df_full
                else:
                    st.warning("Column 'y' not found; sampling from full dataset.")
                    df_filtered = df_full

                sample_max = len(df_filtered)
                sample_default = min(200, sample_max)
                sample_n = st.slider("Sample size", min_value=1, max_value=sample_max, value=sample_default, step=1)
                seed = st.number_input("Random seed", value=0, step=1)

                df = df_filtered.sample(n=sample_n, random_state=int(seed)) if sample_n < sample_max else df_filtered.copy()

                st.write(f"Sampled {len(df)} rows from {sample_max} available.")
                st.dataframe(df.head(10), use_container_width=True)
                
                if st.button("✅ Confirm & Continue", key="data_confirm_builtin", use_container_width=True):
                    st.session_state.df = df
                    st.session_state.current_step = "preprocess"
                    st.rerun()
    else:
        st.write(f"✅ Data loaded: {len(st.session_state.df)} rows")
        if st.button("← Back to data source", key="back_to_data"):
            st.session_state.current_step = "data_source"
            st.rerun()

# -------------------------
# Step 2: Parse & Preprocess
# -------------------------
if st.session_state.current_step in ["preprocess", "predict", "visualize"]:
    st.progress(value=0.4, text="Step 2: Preprocess")
    st.markdown("### Step 2) Parse & Preprocess")
    
    if st.session_state.current_step == "preprocess":
        colA, colB = st.columns([1, 1])

        with colA:
            label_col = st.text_input("Label column (optional)", value="y")
            expect_178 = st.checkbox("Force first 178 columns as features", value=True)

        try:
            X_raw, y_true = extract_X_y(st.session_state.df, label_col=label_col, expect_178=expect_178)
        except Exception as e:
            st.error("Failed to extract features.")
            st.exception(e)
            st.stop()

        with colB:
            st.write("Shapes")
            st.code(f"X_raw: {X_raw.shape}\nHas labels: {y_true is not None}")

        # Apply preprocessing
        X_proc = preprocess(X_raw, use_bandpass=use_bandpass, use_notch=use_notch, fs=fs)

        st.success("Preprocessing completed ✅")
        
        # Load model/scaler now
        with st.spinner("Loading model & scaler..."):
            try:
                model, scaler = load_artifacts(model_path, scaler_path)
                st.success("Model & scaler loaded ✅")
            except Exception as e:
                st.error("Failed to load model/scaler.")
                st.exception(e)
                st.stop()
        
        if st.button("✅ Continue to Predictions", key="preprocess_confirm", use_container_width=True):
            st.session_state.X_raw = X_raw
            st.session_state.X_proc = X_proc
            st.session_state.y_true = y_true
            st.session_state.model = model
            st.session_state.scaler = scaler
            st.session_state.current_step = "predict"
            st.rerun()
        
        if st.button("← Back to data source", key="back_to_data_preprocess"):
            st.session_state.current_step = "data_source"
            st.rerun()
    else:
        st.write(f"✅ Features extracted & preprocessed")
        if st.button("← Back", key="back_to_preprocess"):
            st.session_state.current_step = "preprocess"
            st.rerun()

# -------------------------
# Step 3: Predict
# -------------------------
if st.session_state.current_step in ["predict", "visualize"]:
    st.progress(value=0.6, text="Step 3: Predict")
    st.markdown("### Step 3) Predict (Batch)")
    
    if st.session_state.current_step == "predict":
        prob, pred = predict_batch(st.session_state.model, st.session_state.scaler, st.session_state.X_proc)
        # apply custom threshold
        pred_thr = (prob >= threshold).astype(int)

        out = pd.DataFrame({
            "seizure_prob": prob,
            "pred_label_0.5": pred,
            f"pred_label_thr_{threshold:.2f}": pred_thr,
        })

        if st.session_state.y_true is not None:
            out["true_label_bin"] = st.session_state.y_true

        st.dataframe(out.head(30), use_container_width=True)

        # Summary
        st.markdown("### Summary")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Samples", len(out))
        c2.metric("Pred Seizure (thr)", int((pred_thr == 1).sum()))
        c3.metric("Pred Non-seizure (thr)", int((pred_thr == 0).sum()))
        c4.metric("Avg seizure prob", float(np.mean(prob)))

        # Optional: metrics if y_true exists
        if st.session_state.y_true is not None:
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

            acc = accuracy_score(st.session_state.y_true, pred_thr)
            prec = precision_score(st.session_state.y_true, pred_thr, zero_division=0)
            rec = recall_score(st.session_state.y_true, pred_thr, zero_division=0)
            f1 = f1_score(st.session_state.y_true, pred_thr, zero_division=0)
            cm = confusion_matrix(st.session_state.y_true, pred_thr)

            st.markdown("### Metrics (only if labels exist in CSV)")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Accuracy", f"{acc:.4f}")
            m2.metric("Precision", f"{prec:.4f}")
            m3.metric("Recall", f"{rec:.4f}")
            m4.metric("F1", f"{f1:.4f}")

            st.markdown("### Confusion Matrix")
            st.write(cm)
        
        st.session_state.prob = prob
        st.session_state.pred_thr = pred_thr
        
        if st.button("✅ Continue to Visualization & Export", key="predict_confirm", use_container_width=True):
            st.session_state.current_step = "visualize"
            st.rerun()
        
        if st.button("← Back", key="back_to_preprocess_predict"):
            st.session_state.current_step = "preprocess"
            st.rerun()
    else:
        st.write(f"✅ Predictions completed on {len(st.session_state.prob)} samples")
        if st.button("← Back", key="back_to_predict"):
            st.session_state.current_step = "predict"
            st.rerun()

# -------------------------
# Step 4: Visualization & Export
# -------------------------
if st.session_state.current_step == "visualize":
    st.progress(value=0.8, text="Step 4: Visualization & Export")
    st.markdown("### Step 4) Visualize & Export Results")
    
    # Visualization: one sample
    st.markdown("#### Visualize One Sample")
    
    idx = st.number_input("Row index", min_value=0, max_value=int(st.session_state.X_raw.shape[0] - 1), value=0, step=1)

    x0 = st.session_state.X_raw[int(idx)]
    x1 = st.session_state.X_proc[int(idx)]

    chart_df = pd.DataFrame({
        "raw": x0,
        "processed": x1
    })
    st.line_chart(chart_df)

    st.markdown("#### Selected sample prediction")
    st.write({
        "row": int(idx),
        "seizure_prob": float(st.session_state.prob[int(idx)]),
        "pred_label_at_threshold": int(st.session_state.pred_thr[int(idx)]),
        "threshold": float(threshold),
        "true_label_bin": None if st.session_state.y_true is None else int(st.session_state.y_true[int(idx)])
    })

    # Download predictions
    st.markdown("#### Download Results")
    out = pd.DataFrame({
        "seizure_prob": st.session_state.prob,
        "pred_label_0.5": (st.session_state.prob >= 0.5).astype(int),
        f"pred_label_thr_{threshold:.2f}": st.session_state.pred_thr,
    })
    if st.session_state.y_true is not None:
        out["true_label_bin"] = st.session_state.y_true

    csv_bytes = out.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download predictions as CSV",
        data=csv_bytes,
        file_name="eeg_predictions.csv",
        mime="text/csv"
    )
    
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("← Back to Predictions", key="back_to_predict_viz"):
            st.session_state.current_step = "predict"
            st.rerun()
    
    with col2:
        if st.button("🏠 Back to Start", key="back_to_start"):
            st.session_state.current_step = "landing"
            st.session_state.df = None
            st.session_state.X_raw = None
            st.session_state.X_proc = None
            st.session_state.y_true = None
            st.session_state.prob = None
            st.session_state.pred_thr = None
            st.rerun()
    
    with col3:
        if st.button("🔄 New Analysis", key="new_analysis"):
            st.session_state.current_step = "data_source"
            st.session_state.df = None
            st.session_state.X_raw = None
            st.session_state.X_proc = None
            st.session_state.y_true = None
            st.session_state.prob = None
            st.session_state.pred_thr = None
            st.rerun()