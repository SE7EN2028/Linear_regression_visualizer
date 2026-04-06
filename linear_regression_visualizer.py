import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from matplotlib.patches import Patch
from matplotlib.collections import LineCollection
import pandas as pd
import time
from scipy.stats import linregress
from typing import Tuple, Dict, List

st.set_page_config(
    page_title="Linear Regression Explorer",
    layout="wide",
    initial_sidebar_state="expanded"
)

class LinearRegressionVisualizer:
    def __init__(self):
        self.history_cache = {}
        self.loss_surface_cache = {}
        
    def generate_synthetic_data(self, dataset_type: str, n_samples: int = 50, 
                                 slope: float = 2.0, intercept: float = 1.0,
                                 noise_std: float = 0.0, outlier_pct: float = 0) -> Tuple[np.ndarray, np.ndarray]:
        np.random.seed(42)
        x = np.linspace(0, 10, int(n_samples)).reshape(-1, 1)
        
        noise = np.random.normal(0, noise_std, x.shape) if dataset_type != "Clean Linear" else np.zeros(x.shape)
        y = slope * x + intercept + noise
        
        if dataset_type == "With Outliers" and outlier_pct > 0:
            n_outliers = int(len(y) * outlier_pct / 100)
            outlier_indices = np.random.choice(len(y), n_outliers, replace=False)
            y[outlier_indices] += np.random.uniform(-8, 8, n_outliers).reshape(-1, 1)
        
        return x, y
    
    def compute_mse(self, x: np.ndarray, y: np.ndarray, m: float, b: float) -> float:
        predictions = m * x + b
        return np.mean((y - predictions) ** 2)
    
    def compute_residuals(self, x: np.ndarray, y: np.ndarray, m: float, b: float) -> np.ndarray:
        return y - (m * x + b)
    
    def compute_gradients(self, x: np.ndarray, y: np.ndarray, m: float, b: float) -> Tuple[float, float]:
        predictions = m * x + b
        residuals = y - predictions
        grad_m = -2 * np.mean(x * residuals)
        grad_b = -2 * np.mean(residuals)
        return grad_m, grad_b
    
    def gradient_descent(self, x: np.ndarray, y: np.ndarray, learning_rate: float = 0.01,
                        iterations: int = 50, initial_m: float = 0, initial_b: float = 0) -> Dict:
        m, b = initial_m, initial_b
        history = {
            'slope': [m],
            'intercept': [b],
            'loss': [self.compute_mse(x, y, m, b)],
            'grad_slope': [],
            'grad_intercept': []
        }
        
        for _ in range(iterations):
            grad_m, grad_b = self.compute_gradients(x, y, m, b)
            history['grad_slope'].append(grad_m)
            history['grad_intercept'].append(grad_b)
            
            m -= learning_rate * grad_m
            b -= learning_rate * grad_b
            
            history['slope'].append(m)
            history['intercept'].append(b)
            history['loss'].append(self.compute_mse(x, y, m, b))
        
        return history
    
    def momentum_sgd(self, x: np.ndarray, y: np.ndarray, learning_rate: float = 0.01,
                    iterations: int = 50, momentum: float = 0.9, 
                    initial_m: float = 0, initial_b: float = 0) -> Dict:
        m, b = initial_m, initial_b
        velocity_m, velocity_b = 0, 0
        
        history = {
            'slope': [m],
            'intercept': [b],
            'loss': [self.compute_mse(x, y, m, b)],
            'grad_slope': [],
            'grad_intercept': []
        }
        
        for _ in range(iterations):
            grad_m, grad_b = self.compute_gradients(x, y, m, b)
            history['grad_slope'].append(grad_m)
            history['grad_intercept'].append(grad_b)
            
            velocity_m = momentum * velocity_m - learning_rate * grad_m
            velocity_b = momentum * velocity_b - learning_rate * grad_b
            
            m += velocity_m
            b += velocity_b
            
            history['slope'].append(m)
            history['intercept'].append(b)
            history['loss'].append(self.compute_mse(x, y, m, b))
        
        return history
    
    def create_loss_surface(self, x: np.ndarray, y: np.ndarray, resolution: int = 50) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        slope_range = np.linspace(-2, 5, resolution)
        intercept_range = np.linspace(-5, 10, resolution)
        M, B = np.meshgrid(slope_range, intercept_range)
        Z = np.zeros_like(M)
        
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                Z[i, j] = self.compute_mse(x, y, M[i, j], B[i, j])
        
        return M, B, Z
    
    def compute_r_squared(self, x: np.ndarray, y: np.ndarray, m: float, b: float) -> float:
        predictions = m * x + b
        ss_res = np.sum((y - predictions) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - (ss_res / ss_tot)
    
    def compute_rmse(self, x: np.ndarray, y: np.ndarray, m: float, b: float) -> float:
        return np.sqrt(self.compute_mse(x, y, m, b))

visualizer = LinearRegressionVisualizer()

st.title("Linear Regression Explorer")
st.markdown("Advanced interactive visualization of linear regression optimization and learning dynamics")

with st.sidebar:
    st.header("Configuration")
    
    dataset_choice = st.selectbox(
        "Dataset Type",
        ["Clean Linear", "Noisy Data", "With Outliers", "High Noise"],
        help="Select the type of data distribution"
    )
    
    col1, col2 = st.columns(2)
    with col1:
        slope_init = st.slider("Initial Slope", -5.0, 5.0, 1.0, 0.1)
    with col2:
        intercept_init = st.slider("Initial Intercept", -10.0, 10.0, 0.0, 0.5)
    
    col1, col2 = st.columns(2)
    with col1:
        learning_rate_val = st.slider("Learning Rate", 0.001, 0.1, 0.01, 0.001)
    with col2:
        noise_std_val = st.slider("Noise Std Dev", 0.0, 5.0, 1.0, 0.1)
    
    outlier_pct_val = st.slider("Outlier Percentage", 0, 30, 0, 1)
    
    st.divider()
    
    optimization_method = st.radio(
        "Optimization Algorithm",
        ["Gradient Descent", "Momentum SGD"],
        help="Choose the optimization algorithm"
    )
    
    iterations_count = st.slider("Iterations", 10, 200, 50, 5)
    animation_delay = st.slider("Animation Delay (ms)", 50, 500, 200, 25)
    
    if optimization_method == "Momentum SGD":
        momentum_val = st.slider("Momentum", 0.0, 0.99, 0.9, 0.05)
    
    show_advanced = st.checkbox("Show Advanced Analytics", value=True)

x_train, y_train = visualizer.generate_synthetic_data(
    dataset_choice,
    noise_std=noise_std_val,
    outlier_pct=outlier_pct_val
)

tab_fit, tab_errors, tab_surface, tab_descent, tab_learning, tab_robustness, tab_analytics = st.tabs([
    "Curve Fitting",
    "Error Analysis",
    "Loss Landscape",
    "Optimization",
    "Learning Rate",
    "Robustness",
    "Analytics"
])

with tab_fit:
    col_plot, col_metrics = st.columns([3, 1])
    
    with col_plot:
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.scatter(x_train, y_train, alpha=0.7, s=80, color='steelblue', edgecolors='navy', linewidth=0.5)
        
        x_line = np.linspace(x_train.min(), x_train.max(), 200)
        y_line = slope_init * x_line + intercept_init
        ax.plot(x_line, y_line, 'r-', linewidth=2.5, label=f'y = {slope_init:.3f}x + {intercept_init:.3f}')
        
        ax.set_xlabel("X Variable", fontsize=12, fontweight='bold')
        ax.set_ylabel("Y Variable", fontsize=12, fontweight='bold')
        ax.set_title("Scatter Plot with Fitted Line", fontsize=14, fontweight='bold')
        ax.legend(fontsize=11, loc='upper left')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_facecolor('#f8f9fa')
        st.pyplot(fig, use_container_width=True)
        plt.close()
    
    with col_metrics:
        mse_val = visualizer.compute_mse(x_train, y_train, slope_init, intercept_init)
        rmse_val = visualizer.compute_rmse(x_train, y_train, slope_init, intercept_init)
        r2_val = visualizer.compute_r_squared(x_train, y_train, slope_init, intercept_init)
        
        st.metric("Slope (m)", f"{slope_init:.4f}")
        st.metric("Intercept (b)", f"{intercept_init:.4f}")
        st.metric("MSE", f"{mse_val:.4f}")
        st.metric("RMSE", f"{rmse_val:.4f}")
        st.metric("R² Score", f"{r2_val:.4f}")

with tab_errors:
    col_residuals, col_dist = st.columns(2)
    
    with col_residuals:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.scatter(x_train, y_train, alpha=0.6, s=80, color='steelblue', edgecolors='navy', linewidth=0.5)
        
        x_line = np.linspace(x_train.min(), x_train.max(), 200)
        y_line = slope_init * x_line + intercept_init
        ax.plot(x_line, y_line, 'r-', linewidth=2.5)
        
        residuals = visualizer.compute_residuals(x_train, y_train, slope_init, intercept_init)
        y_pred = slope_init * x_train + intercept_init
        
        colors = plt.cm.RdYlGn_r(np.abs(residuals).flatten() / np.max(np.abs(residuals)))
        
        for i in range(len(x_train)):
            ax.plot([x_train[i], x_train[i]], [y_train[i], y_pred[i]], 
                   color=colors[i], linewidth=1.5, alpha=0.8)
        
        ax.set_xlabel("X Variable", fontsize=12, fontweight='bold')
        ax.set_ylabel("Y Variable", fontsize=12, fontweight='bold')
        ax.set_title("Residuals Visualization", fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_facecolor('#f8f9fa')
        st.pyplot(fig, use_container_width=True)
        plt.close()
    
    with col_dist:
        residuals = visualizer.compute_residuals(x_train, y_train, slope_init, intercept_init)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(residuals, bins=15, color='steelblue', edgecolor='navy', alpha=0.7)
        ax.axvline(0, color='red', linestyle='--', linewidth=2, label='Zero Error')
        ax.set_xlabel("Residual Value", fontsize=12, fontweight='bold')
        ax.set_ylabel("Frequency", fontsize=12, fontweight='bold')
        ax.set_title("Residual Distribution", fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')
        ax.set_facecolor('#f8f9fa')
        st.pyplot(fig, use_container_width=True)
        plt.close()
    
    col_stats1, col_stats2, col_stats3 = st.columns(3)
    with col_stats1:
        st.metric("Mean Error", f"{np.mean(residuals):.4f}")
    with col_stats2:
        st.metric("Std Dev Error", f"{np.std(residuals):.4f}")
    with col_stats3:
        st.metric("Max Absolute Error", f"{np.max(np.abs(residuals)):.4f}")

with tab_surface:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("3D Loss Surface")
        M, B, Z = visualizer.create_loss_surface(x_train, y_train)
        
        fig = go.Figure(data=[go.Surface(
            x=M[0], y=B[:, 0], z=Z,
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Loss (MSE)")
        )])
        
        current_loss = visualizer.compute_mse(x_train, y_train, slope_init, intercept_init)
        fig.add_trace(go.Scatter3d(
            x=[slope_init], y=[intercept_init], z=[current_loss],
            mode='markers',
            marker=dict(size=12, color='red', symbol='diamond'),
            name='Current Position',
            showlegend=True
        ))
        
        fig.update_layout(
            title="Loss Surface: J(m, b)",
            scene=dict(
                xaxis_title="Slope (m)",
                yaxis_title="Intercept (b)",
                zaxis_title="Loss (MSE)",
                camera=dict(eye=dict(x=1.5, y=1.5, z=1.3))
            ),
            height=600
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Contour Plot")
        M, B, Z = visualizer.create_loss_surface(x_train, y_train)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        contour_filled = ax.contourf(M, B, Z, levels=20, cmap='viridis', alpha=0.8)
        contour_lines = ax.contour(M, B, Z, levels=10, colors='white', alpha=0.3, linewidths=0.5)
        ax.clabel(contour_lines, inline=True, fontsize=8)
        
        ax.scatter([slope_init], [intercept_init], color='red', s=300, marker='*', 
                  edgecolors='darkred', linewidth=2, label='Current', zorder=5)
        
        ax.set_xlabel("Slope (m)", fontsize=12, fontweight='bold')
        ax.set_ylabel("Intercept (b)", fontsize=12, fontweight='bold')
        ax.set_title("Loss Landscape (Top View)", fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        
        cbar = plt.colorbar(contour_filled, ax=ax)
        cbar.set_label('Loss (MSE)', fontsize=11, fontweight='bold')
        
        st.pyplot(fig, use_container_width=True)
        plt.close()

with tab_descent:
    col_settings, col_info = st.columns([1, 1])
    
    with col_settings:
        st.write("**Optimization Configuration**")
        st.info(f"Algorithm: {optimization_method}\nIterations: {iterations_count}\nLearning Rate: {learning_rate_val}")
    
    with col_info:
        st.write("**Execution Controls**")
        run_button = st.button("Run Optimization", key="run_opt", use_container_width=True)
    
    if run_button or st.session_state.get('optimization_ran', False):
        st.session_state.optimization_ran = True
        
        if optimization_method == "Gradient Descent":
            history = visualizer.gradient_descent(
                x_train, y_train,
                learning_rate=learning_rate_val,
                iterations=iterations_count,
                initial_m=slope_init,
                initial_b=intercept_init
            )
        else:
            history = visualizer.momentum_sgd(
                x_train, y_train,
                learning_rate=learning_rate_val,
                iterations=iterations_count,
                momentum=momentum_val,
                initial_m=slope_init,
                initial_b=intercept_init
            )
        
        progress_placeholder = st.empty()
        metrics_placeholder = st.empty()
        
        col_contour, col_loss_curve = st.columns(2)
        contour_placeholder = col_contour.empty()
        loss_placeholder = col_loss_curve.empty()
        
        for step in range(len(history['slope'])):
            progress = step / len(history['slope'])
            progress_placeholder.progress(progress)
            
            with contour_placeholder.container():
                fig, ax = plt.subplots(figsize=(8, 6))
                M, B, Z = visualizer.create_loss_surface(x_train, y_train)
                ax.contourf(M, B, Z, levels=20, cmap='viridis', alpha=0.7)
                ax.contour(M, B, Z, levels=10, colors='white', alpha=0.2, linewidths=0.5)
                
                ax.plot(history['slope'][:step+1], history['intercept'][:step+1], 
                       'r.-', linewidth=2, markersize=5, label='Path')
                ax.scatter([history['slope'][0]], [history['intercept'][0]], 
                          color='green', s=200, marker='o', label='Start', zorder=5)
                ax.scatter([history['slope'][step]], [history['intercept'][step]], 
                          color='orange', s=150, marker='o', label='Current', zorder=5)
                
                if step == len(history['slope']) - 1:
                    ax.scatter([history['slope'][-1]], [history['intercept'][-1]], 
                              color='red', s=200, marker='*', label='Final', zorder=5)
                
                ax.set_xlabel("Slope (m)", fontsize=11, fontweight='bold')
                ax.set_ylabel("Intercept (b)", fontsize=11, fontweight='bold')
                ax.set_title(f"Optimization Path (Step {step}/{len(history['slope'])-1})", fontsize=12, fontweight='bold')
                ax.legend(fontsize=9, loc='upper left')
                st.pyplot(fig, use_container_width=True)
                plt.close()
            
            with loss_placeholder.container():
                fig, ax = plt.subplots(figsize=(8, 6))
                ax.plot(history['loss'][:step+1], 'b-', linewidth=2.5, marker='o', markersize=4)
                ax.scatter([step], [history['loss'][step]], color='orange', s=150, zorder=5)
                ax.set_xlabel("Iteration", fontsize=11, fontweight='bold')
                ax.set_ylabel("Loss (MSE)", fontsize=11, fontweight='bold')
                ax.set_title("Convergence Curve", fontsize=12, fontweight='bold')
                ax.grid(True, alpha=0.3, linestyle='--')
                ax.set_facecolor('#f8f9fa')
                st.pyplot(fig, use_container_width=True)
                plt.close()
            
            with metrics_placeholder.container():
                m1, m2, m3 = st.columns(3)
                m1.metric("Slope", f"{history['slope'][step]:.6f}")
                m2.metric("Intercept", f"{history['intercept'][step]:.6f}")
                m3.metric("Loss", f"{history['loss'][step]:.6f}")
            
            time.sleep(animation_delay / 1000.0)
        
        progress_placeholder.empty()
        st.success(f"Converged: m={history['slope'][-1]:.6f}, b={history['intercept'][-1]:.6f}, Final Loss={history['loss'][-1]:.6f}")

with tab_learning:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Learning Rate Comparison")
        learning_rates = [0.001, 0.01, 0.05]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for lr in learning_rates:
            hist = visualizer.gradient_descent(
                x_train, y_train,
                learning_rate=lr,
                iterations=100,
                initial_m=slope_init,
                initial_b=intercept_init
            )
            ax.plot(hist['loss'], linewidth=2.5, marker='o', markersize=3, label=f'α = {lr}')
        
        ax.set_xlabel("Iteration", fontsize=12, fontweight='bold')
        ax.set_ylabel("Loss (MSE)", fontsize=12, fontweight='bold')
        ax.set_title("Convergence Speed vs Learning Rate", fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_facecolor('#f8f9fa')
        st.pyplot(fig, use_container_width=True)
        plt.close()
    
    with col2:
        st.subheader("Learning Rate Effects")
        st.markdown("""
        **Small Learning Rate (0.001)**
        - Stable convergence
        - Very slow progress
        - Safe but inefficient
        
        **Medium Learning Rate (0.01)**
        - Ideal balance
        - Fast convergence
        - Stable trajectory
        
        **Large Learning Rate (0.05)**
        - Fast initial progress
        - May oscillate
        - Risk of divergence
        """)

with tab_robustness:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Clean vs Noisy Fit")
        
        x_clean, y_clean = visualizer.generate_synthetic_data("Clean Linear", noise_std=0.1)
        x_noisy, y_noisy = visualizer.generate_synthetic_data("With Outliers", 
                                                               noise_std=noise_std_val, 
                                                               outlier_pct=outlier_pct_val)
        
        hist_clean = visualizer.gradient_descent(x_clean, y_clean, learning_rate=0.01, iterations=100)
        hist_noisy = visualizer.gradient_descent(x_noisy, y_noisy, learning_rate=0.01, iterations=100)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        ax1.scatter(x_clean, y_clean, alpha=0.6, s=80, color='steelblue', edgecolors='navy', linewidth=0.5)
        x_line = np.linspace(x_clean.min(), x_clean.max(), 100)
        ax1.plot(x_line, hist_clean['slope'][-1] * x_line + hist_clean['intercept'][-1], 
                'r-', linewidth=2.5, label=f'y={hist_clean["slope"][-1]:.2f}x+{hist_clean["intercept"][-1]:.2f}')
        ax1.set_title("Clean Data Fit", fontsize=13, fontweight='bold')
        ax1.set_xlabel("X", fontsize=11, fontweight='bold')
        ax1.set_ylabel("Y", fontsize=11, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.set_facecolor('#f8f9fa')
        
        ax2.scatter(x_noisy, y_noisy, alpha=0.6, s=80, color='steelblue', edgecolors='navy', linewidth=0.5)
        ax2.plot(x_line, hist_noisy['slope'][-1] * x_line + hist_noisy['intercept'][-1], 
                'r-', linewidth=2.5, label=f'y={hist_noisy["slope"][-1]:.2f}x+{hist_noisy["intercept"][-1]:.2f}')
        ax2.set_title("Noisy Data with Outliers Fit", fontsize=13, fontweight='bold')
        ax2.set_xlabel("X", fontsize=11, fontweight='bold')
        ax2.set_ylabel("Y", fontsize=11, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.set_facecolor('#f8f9fa')
        
        st.pyplot(fig, use_container_width=True)
        plt.close()
    
    with col2:
        st.subheader("Impact Analysis")
        
        col_c, col_n = st.columns(2)
        
        with col_c:
            st.write("**Clean Data**")
            st.metric("Slope", f"{hist_clean['slope'][-1]:.4f}")
            st.metric("Intercept", f"{hist_clean['intercept'][-1]:.4f}")
            st.metric("Final Loss", f"{hist_clean['loss'][-1]:.4f}")
        
        with col_n:
            st.write("**With Outliers**")
            st.metric("Slope", f"{hist_noisy['slope'][-1]:.4f}")
            st.metric("Intercept", f"{hist_noisy['intercept'][-1]:.4f}")
            st.metric("Final Loss", f"{hist_noisy['loss'][-1]:.4f}")
        
        slope_change = abs(hist_clean['slope'][-1] - hist_noisy['slope'][-1])
        intercept_change = abs(hist_clean['intercept'][-1] - hist_noisy['intercept'][-1])
        
        st.warning(f"Slope deviation: {slope_change:.4f} | Intercept deviation: {intercept_change:.4f}")

with tab_analytics:
    if show_advanced:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("Model Performance")
            mse = visualizer.compute_mse(x_train, y_train, slope_init, intercept_init)
            rmse = visualizer.compute_rmse(x_train, y_train, slope_init, intercept_init)
            r2 = visualizer.compute_r_squared(x_train, y_train, slope_init, intercept_init)
            
            st.metric("MSE", f"{mse:.6f}")
            st.metric("RMSE", f"{rmse:.6f}")
            st.metric("R² Score", f"{r2:.6f}")
        
        with col2:
            st.subheader("Data Statistics")
            st.metric("Sample Count", len(x_train))
            st.metric("Mean X", f"{np.mean(x_train):.4f}")
            st.metric("Mean Y", f"{np.mean(y_train):.4f}")
            st.metric("Std X", f"{np.std(x_train):.4f}")
            st.metric("Std Y", f"{np.std(y_train):.4f}")
        
        with col3:
            st.subheader("Optimization Details")
            st.metric("Algorithm", optimization_method)
            st.metric("Learning Rate", f"{learning_rate_val:.6f}")
            st.metric("Max Iterations", iterations_count)
            if optimization_method == "Momentum SGD":
                st.metric("Momentum", f"{momentum_val:.4f}")
        
        st.divider()
        
        residuals = visualizer.compute_residuals(x_train, y_train, slope_init, intercept_init)
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.scatter(y_train, residuals, alpha=0.6, s=80, color='steelblue', edgecolors='navy', linewidth=0.5)
            ax.axhline(y=0, color='red', linestyle='--', linewidth=2)
            ax.set_xlabel("Fitted Values", fontsize=12, fontweight='bold')
            ax.set_ylabel("Residuals", fontsize=12, fontweight='bold')
            ax.set_title("Residuals vs Fitted Values", fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.set_facecolor('#f8f9fa')
            st.pyplot(fig, use_container_width=True)
            plt.close()
        
        with col2:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.scatter(x_train, residuals, alpha=0.6, s=80, color='steelblue', edgecolors='navy', linewidth=0.5)
            ax.axhline(y=0, color='red', linestyle='--', linewidth=2)
            ax.set_xlabel("X Values", fontsize=12, fontweight='bold')
            ax.set_ylabel("Residuals", fontsize=12, fontweight='bold')
            ax.set_title("Residuals vs Input", fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.set_facecolor('#f8f9fa')
            st.pyplot(fig, use_container_width=True)
            plt.close()
        
        st.divider()
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
        
        ax1.hist(residuals, bins=15, color='steelblue', edgecolor='navy', alpha=0.7)
        ax1.axvline(0, color='red', linestyle='--', linewidth=2)
        ax1.set_title("Residual Distribution", fontsize=12, fontweight='bold')
        ax1.set_xlabel("Residual", fontsize=11, fontweight='bold')
        ax1.set_ylabel("Frequency", fontsize=11, fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y', linestyle='--')
        
        ax2.plot(y_train, 'b-', linewidth=1.5, alpha=0.7, label='Actual')
        ax2.plot(slope_init * x_train + intercept_init, 'r-', linewidth=1.5, alpha=0.7, label='Predicted')
        ax2.set_title("Actual vs Predicted", fontsize=12, fontweight='bold')
        ax2.set_xlabel("Sample Index", fontsize=11, fontweight='bold')
        ax2.set_ylabel("Value", fontsize=11, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3, linestyle='--')
        
        from scipy.stats import probplot
        probplot(residuals.flatten(), dist="norm", plot=ax3)
        ax3.set_title("Q-Q Plot", fontsize=12, fontweight='bold')
        ax3.grid(True, alpha=0.3, linestyle='--')
        
        cumulative_residuals = np.cumsum(residuals)
        ax4.plot(cumulative_residuals, 'g-', linewidth=2)
        ax4.set_title("Cumulative Residuals", fontsize=12, fontweight='bold')
        ax4.set_xlabel("Sample Index", fontsize=11, fontweight='bold')
        ax4.set_ylabel("Cumulative Error", fontsize=11, fontweight='bold')
        ax4.grid(True, alpha=0.3, linestyle='--')
        
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()
    else:
        st.info("Enable Advanced Analytics in the sidebar to see detailed performance metrics")

st.divider()
st.markdown("""
Linear Regression Explorer - Advanced visualization and optimization learning platform
Featuring gradient descent, momentum optimization, loss surface visualization, and comprehensive analytics
""")