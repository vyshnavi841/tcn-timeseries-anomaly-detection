import os
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

# Setup page configuration
st.set_page_config(
    page_title="TCN Anomaly Detector",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium aesthetics
st.markdown("""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Space+Grotesk:wght@400;700&display=swap');
    
    /* Global Styles */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
        letter-spacing: -0.5px;
    }

    /* Gradient Background for Title Card */
    .hero-card {
        background: linear-gradient(135deg, #1f1c2c 0%, #928dab 100%);
        border-radius: 16px;
        padding: 30px;
        margin-bottom: 25px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        border: 1px solid rgba(255, 255, 255, 0.1);
        text-align: center;
    }

    .hero-title {
        color: #ffffff;
        font-size: 2.5rem;
        margin-bottom: 10px;
        font-weight: 800;
        text-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }

    .hero-subtitle {
        color: #e0e0e0;
        font-size: 1.1rem;
        font-weight: 300;
    }

    /* Cards */
    .metric-card {
        background-color: #1e1e30;
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #2d2d44;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
        transition: transform 0.3s ease;
    }
    .metric-card:hover {
        transform: translateY(-5px);
    }
    
    /* Streamlit overrides */
    .stButton>button {
        background: linear-gradient(90deg, #6366f1 0%, #a855f7 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 10px 24px !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4) !important;
        transition: all 0.3s ease !important;
    }
    .stButton>button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.6) !important;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# Data Loading Helpers
# -------------------------------------------------------------

PROCESSED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'processed'))
RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results'))
MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models'))

@st.cache_data
def load_data():
    raw_test = np.load(os.path.join(PROCESSED_DIR, "raw_test.npy"))
    reconstructed_test = np.load(os.path.join(PROCESSED_DIR, "reconstructed_test.npy"))
    
    # Load anomaly scores
    anomaly_scores = pd.read_csv(os.path.join(RESULTS_DIR, "anomaly_scores.csv"))
    
    # Load default thresholds
    thresholds = {'percentile_threshold': 0.1, 'pot_threshold': 0.12}
    thresh_path = os.path.join(MODELS_DIR, "thresholds.json")
    if os.path.exists(thresh_path):
        with open(thresh_path, 'r') as f:
            thresholds = json.load(f)
            
    return raw_test, reconstructed_test, anomaly_scores, thresholds

# Main Application
def main():
    # Hero Title Card
    st.markdown("""
    <div class="hero-card">
        <div class="hero-title">⚡ Time-Series Anomaly Detector</div>
        <div class="hero-subtitle">Temporal Convolutional Network (TCN) Autoencoder & Extreme Value Theory</div>
    </div>
    """, unsafe_allow_html=True)

    # Check if files exist
    if not (os.path.exists(os.path.join(PROCESSED_DIR, "raw_test.npy")) and 
            os.path.exists(os.path.join(RESULTS_DIR, "anomaly_scores.csv"))):
        st.warning("⚠️ Telemetry and evaluation data not found. Please run preprocessing and evaluation scripts first.")
        st.info("You can run these scripts in your terminal:\n`python scripts/preprocess_data.py && python scripts/train.py && python scripts/evaluate.py`")
        return

    # Load data
    raw_test, reconstructed_test, anomaly_scores, thresholds = load_data()
    n_timesteps, n_features = raw_test.shape

    # Sidebar parameters
    st.sidebar.markdown("### ⚙️ Threshold Tuning")
    
    # Threshold slider based on the scores
    max_score = float(anomaly_scores['smoothed_error'].max())
    min_score = float(anomaly_scores['smoothed_error'].min())
    default_thresh = thresholds['pot_threshold']
    
    threshold_slider = st.sidebar.slider(
        "Anomaly Score Threshold",
        min_value=min_score,
        max_value=max_score,
        value=min_score + (max_score - min_score) * 0.25 if default_thresh > max_score else default_thresh,
        format="%.6f"
    )
    
    # Anomaly method selection for reference
    threshold_method = st.sidebar.radio(
        "Calculated Reference Thresholds",
        options=["POT (GPD Fit)", "Percentile (99th)", "Manual Slider"],
        index=0
    )
    
    active_threshold = threshold_slider
    if threshold_method == "POT (GPD Fit)":
        active_threshold = thresholds['pot_threshold']
    elif threshold_method == "Percentile (99th)":
        active_threshold = thresholds['percentile_threshold']
        
    st.sidebar.markdown(f"**Active Threshold**: `{active_threshold:.6f}`")
    
    # Report generation button in sidebar
    st.sidebar.markdown("### 📊 Reporting")
    generate_report_btn = st.sidebar.button("Generate Full Report")

    # Handle report generation
    preselected_event_timestamp = 2200
    if generate_report_btn:
        # Save results/streamlit_report.json
        report_data = {
            "signalData": {
                f"Channel_{c}": raw_test[:, c].tolist() for c in range(min(3, n_features))
            },
            "reconstructionData": {
                f"Channel_{c}": reconstructed_test[:, c].tolist() for c in range(min(3, n_features))
            },
            "anomalyScores": [
                {"timestamp": int(row['timestamp']), "score": float(row['smoothed_error'])} 
                for _, row in anomaly_scores.iterrows()
            ],
            "channelContributions": {
                f"Channel_{c}": float((raw_test[preselected_event_timestamp, c] - reconstructed_test[preselected_event_timestamp, c]) ** 2)
                for c in range(n_features)
            }
        }
        
        report_path = os.path.join(RESULTS_DIR, "streamlit_report.json")
        with open(report_path, 'w') as f:
            json.dump(report_data, f)
            
        st.sidebar.success(f"✅ Report saved to `{report_path}`!")

    # Top stats
    anomalous_indices = anomaly_scores[anomaly_scores['smoothed_error'] > active_threshold]['timestamp'].values
    anomaly_pct = (len(anomalous_indices) / n_timesteps) * 100
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h5 style='margin:0;color:#928dab;'>Total Timesteps</h5>
            <h2 style='margin:5px 0 0 0;color:white;'>{n_timesteps}</h2>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <h5 style='margin:0;color:#928dab;'>Channels</h5>
            <h2 style='margin:5px 0 0 0;color:white;'>{n_features}</h2>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <h5 style='margin:0;color:#ef4444;'>Anomalous Points</h5>
            <h2 style='margin:5px 0 0 0;color:#ef4444;'>{len(anomalous_indices)}</h2>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <h5 style='margin:0;color:#a855f7;'>Anomaly Ratio</h5>
            <h2 style='margin:5px 0 0 0;color:#a855f7;'>{anomaly_pct:.2f}%</h2>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    # Section 1: Signal Explorer & Reconstruction Overlay
    st.markdown("### 🔍 Multi-Channel Signal Explorer & TCN Reconstruction")
    
    # Feature selector
    channel_list = [f"Channel_{i}" for i in range(n_features)]
    selected_channels = st.multiselect(
        "Select Channels to Visualize",
        options=channel_list,
        default=["Channel_0"]
    )
    
    overlay_channel_str = st.selectbox(
        "Select Channel for Original vs Reconstruction Overlay",
        options=channel_list,
        index=0
    )
    overlay_channel = int(overlay_channel_str.split("_")[1])

    # Plot Multi-channel explorer
    if selected_channels:
        fig_explore = go.Figure()
        for ch_str in selected_channels:
            ch_idx = int(ch_str.split("_")[1])
            fig_explore.add_trace(go.Scatter(
                x=np.arange(n_timesteps),
                y=raw_test[:, ch_idx],
                mode='lines',
                name=ch_str
            ))
            
        fig_explore.update_layout(
            template="plotly_dark",
            title="Raw Telemetry Streams",
            xaxis_title="Timestep",
            yaxis_title="Normalized Value",
            height=400,
            margin=dict(l=20, r=20, t=40, b=20),
            hovermode="x unified"
        )
        st.plotly_chart(fig_explore, use_container_width=True)

    # Plot Reconstruction Overlay
    fig_overlay = go.Figure()
    fig_overlay.add_trace(go.Scatter(
        x=np.arange(n_timesteps),
        y=raw_test[:, overlay_channel],
        mode='lines',
        name="Original",
        line=dict(color="#6366f1", width=2)
    ))
    fig_overlay.add_trace(go.Scatter(
        x=np.arange(n_timesteps),
        y=reconstructed_test[:, overlay_channel],
        mode='lines',
        name="TCN Reconstruction",
        line=dict(color="#f43f5e", width=1.5, dash='dash')
    ))
    
    # Highlight threshold anomalies on overlay
    anomaly_y = [raw_test[t, overlay_channel] if t in anomalous_indices else None for t in range(n_timesteps)]
    fig_overlay.add_trace(go.Scatter(
        x=np.arange(n_timesteps),
        y=anomaly_y,
        mode='markers',
        name="Anomaly Detected",
        marker=dict(color="#ef4444", size=5)
    ))

    fig_overlay.update_layout(
        template="plotly_dark",
        title=f"Original vs TCN Reconstruction for {overlay_channel_str}",
        xaxis_title="Timestep",
        yaxis_title="Telemetry Value",
        height=400,
        margin=dict(l=20, r=20, t=40, b=20),
        hovermode="x unified"
    )
    st.plotly_chart(fig_overlay, use_container_width=True)

    # Section 2: Anomaly Score Timeline
    st.markdown("### 📈 Anomaly Score Timeline")
    
    fig_scores = go.Figure()
    fig_scores.add_trace(go.Scatter(
        x=anomaly_scores['timestamp'],
        y=anomaly_scores['smoothed_error'],
        mode='lines',
        name="Smoothed Error (EMA)",
        line=dict(color="#10b981", width=2)
    ))
    fig_scores.add_trace(go.Scatter(
        x=anomaly_scores['timestamp'],
        y=anomaly_scores['raw_error'],
        mode='lines',
        name="Raw Error",
        line=dict(color="#4b5563", width=0.8),
        opacity=0.5
    ))
    # Threshold line
    fig_scores.add_shape(
        type="line",
        x0=0,
        y0=active_threshold,
        x1=n_timesteps - 1,
        y1=active_threshold,
        line=dict(color="#ef4444", width=2, dash="dash"),
        name="Threshold"
    )
    
    fig_scores.update_layout(
        template="plotly_dark",
        title="Reconstruction Error & Threshold",
        xaxis_title="Timestep",
        yaxis_title="MSE Loss",
        height=350,
        margin=dict(l=20, r=20, t=40, b=20),
        hovermode="x unified"
    )
    st.plotly_chart(fig_scores, use_container_width=True)

    # Section 3: Channel Contribution
    st.markdown("### 📊 Channel Contribution to Anomaly")
    
    # Interactive timestamp slider to view error breakdown at any timestep
    selected_timestamp = st.slider(
        "Select Timestep to Analyze Channel Contributions",
        min_value=0,
        max_value=n_timesteps - 1,
        value=preselected_event_timestamp
    )
    
    # Calculate feature contributions at selected timestamp
    errors_at_t = (raw_test[selected_timestamp] - reconstructed_test[selected_timestamp]) ** 2
    
    # Bar chart for contributions
    fig_contrib = go.Figure(go.Bar(
        x=channel_list,
        y=errors_at_t,
        marker_color='#a855f7'
    ))
    
    fig_contrib.update_layout(
        template="plotly_dark",
        title=f"Reconstruction Error Contribution by Channel at Timestep {selected_timestamp}",
        xaxis_title="Channel",
        yaxis_title="Squared Reconstruction Error",
        height=350,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    st.plotly_chart(fig_contrib, use_container_width=True)

if __name__ == "__main__":
    main()
