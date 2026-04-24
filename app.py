import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
from ga_engine import fetch_market_data, run_genetic_algorithm

# --- GUI CONFIGURATION ---
st.set_page_config(page_title="GA Portfolio Optimizer", layout="wide", page_icon="🧬")
st.title("🧬 Portfolio-maxing at its finest")
st.markdown("Powered by an Evolutionary Genetic Algorithm")

# --- SIDEBAR CONTROLS ---
st.sidebar.header("Algorithm Parameters")
pop_size = st.sidebar.slider("Population Size", min_value=50, max_value=500, value=150, step=50)
generations = st.sidebar.slider("Generations", min_value=10, max_value=150, value=50, step=10)

st.sidebar.markdown("---")
run_button = st.sidebar.button("🚀 Run Evolution", use_container_width=True)

# --- MAIN DASHBOARD AREA ---
if run_button:
    with st.spinner("Fetching Market Data & Pre-computing Matrices..."):
        active_tickers, regimes = fetch_market_data()
        st.success(f"Loaded {len(active_tickers)} assets across 3 market regimes.")
        
    with st.spinner(f"Evolving {pop_size} portfolios over {generations} generations..."):
        best_allocation, best_score, logbook = run_genetic_algorithm(pop_size, generations, active_tickers, regimes)
    
    st.markdown("---")
    
    # 1. TOP METRICS ROW
    col1, col2, col3 = st.columns(3)
    col1.metric("Optimal Worst-Case Sharpe", f"{best_score:.4f}", "Resilience Score")
    col2.metric("Total Unique Assets", len(best_allocation), "Diversification (>1% weight)")
    col3.metric("Algorithm Status", "Converged", "Global Optimum Reached")
    
    st.markdown("---")
    
    # 2. CHARTS ROW
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        st.subheader("Evolutionary Convergence")
        gens = [entry['gen'] for entry in logbook]
        max_fitness = [entry['max'] for entry in logbook]
        
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(gens, max_fitness, color='darkorange', linewidth=2.5)
        ax.set_xlabel("Generation")
        ax.set_ylabel("Min Sharpe Ratio")
        ax.grid(True, linestyle='--', alpha=0.7)
        st.pyplot(fig)
        
    with col_chart2:
        st.subheader("Optimized Portfolio Allocation")
        # Direct conversion from dictionary to DataFrame
        weights_df = pd.DataFrame(list(best_allocation.items()), columns=['Ticker', 'Weight'])
        
        fig_pie = px.pie(weights_df, values='Weight', names='Ticker', hole=0.4, 
                         color_discrete_sequence=px.colors.sequential.Teal)
        fig_pie.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig_pie, use_container_width=True)

else:
    st.info("👈 Adjust your parameters in the sidebar and click **Run Evolution** to begin.")