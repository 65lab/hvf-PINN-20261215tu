import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="PINNs 非ニュートン流体デモ", layout="centered")

st.title("🧪 PINNs × 非ニュートン流体デモ")
st.markdown("**高粘度流体（ノズル・配管内流れ）の物理AIシミュレーション**")

# モード切替タブ（スマホでも押しやすいUI）
tab1, tab2 = st.tabs(["① 順問題：壁際までの流れ予測", "② 逆問題：未知の粘度特性を特定"])

# --- 共通：厳密解 ---
def exact_solution(r, n):
    return 1.0 - np.abs(r) ** ((n + 1.0) / n)

# --- 共通：PINNs モデル ---
class PINN(nn.Module):
    def __init__(self, init_n=None):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        # 逆問題モード用：流動性指数 n を学習可能なパラメータとして保持
        if init_n is not None:
            # 制約条件 n > 0.1 を保つため、生パラメータを変換して使う
            self.raw_n = nn.Parameter(torch.tensor([np.log(init_n - 0.1)], dtype=torch.float32))

    def get_n(self):
        return 0.1 + torch.exp(self.raw_n)

    def forward(self, r):
        return (1.0 - r**2) * self.net(r)


# ==========================================
# タブ1：順問題モード（前回ブラッシュアップ版）
# ==========================================
with tab1:
    st.markdown("少ないセンサーデータから、センサーを置けない**壁近傍の急激な速度変化**を予測します。")
    
    col1, col2 = st.columns(2)
    with col1:
        n_index = st.slider("流動性指数 n", 0.3, 1.5, 0.4, 0.1, key="fwd_n")
    with col2:
        num_data = st.slider("センサー計測点数", 3, 10, 4, 1, key="fwd_pts")

    @st.cache_data(show_spinner="PINNsが物理法則とデータを学習中...")
    def train_forward_pinn(n_val, n_data_points):
        torch.manual_seed(42)
        model = PINN()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=250, gamma=0.5)

        # 中央付近にしかセンサーを置けない制約
        r_data_np = np.linspace(-0.45, 0.45, n_data_points)
        np.random.seed(42)
        u_data_np = exact_solution(r_data_np, n_val) + np.random.normal(0, 0.015, size=n_data_points)
        
        r_data = torch.tensor(r_data_np, dtype=torch.float32).view(-1, 1)
        u_data = torch.tensor(u_data_np, dtype=torch.float32).view(-1, 1)

        r_phys_np = np.sin(np.linspace(-np.pi/2, np.pi/2, 200)) * 0.995
        r_phys = torch.tensor(r_phys_np, dtype=torch.float32, requires_grad=True).view(-1, 1)

        target_dudr = -((n_val + 1.0) / n_val) * (torch.abs(r_phys) ** (1.0 / n_val - 1.0)) * r_phys
        target_dudr = target_dudr.detach()

        for epoch in range(600):
            optimizer.zero_grad()
            loss_data = torch.mean((model(r_data) - u_data) ** 2)
            u_phys = model(r_phys)
            du_dr = torch.autograd.grad(u_phys, r_phys, grad_outputs=torch.ones_like(u_phys), create_graph=True)[0]
            loss_phys = torch.mean((du_dr - target_dudr) ** 2)
            loss = loss_data + 0.5 * loss_phys
            loss.backward()
            optimizer.step()
            scheduler.step()

        r_test_np = np.linspace(-1.0, 1.0, 200)
        with torch.no_grad():
            u_pinn_np = model(torch.tensor(r_test_np, dtype=torch.float32).view(-1, 1)).numpy().flatten()

        # 比較用：普通のAI（物理なし多項式回帰）
        poly_coeffs = np.polyfit(r_data_np, u_data_np, deg=2)
        u_naive_np = np.polyval(poly_coeffs, r_test_np)

        return r_test_np, exact_solution(r_test_np, n_val), u_pinn_np, u_naive_np, r_data_np, u_data_np

    r_test, u_exact, u_pinn, u_naive, r_data, u_data = train_forward_pinn(n_index, num_data)

    fig1, ax1 = plt.subplots(figsize=(7, 4.5))
    # センサー設置不可領域（壁近傍）の網掛け
    ax1.axhspan(0.5, 1.0, color="orange", alpha=0.08, label="No-Sensor Zone (Wall)")
    ax1.axhspan(-1.0, -0.5, color="orange", alpha=0.08)

    ax1.plot(u_exact, r_test, label="True Physics (Exact)", color="gray", linestyle="--", linewidth=2)
    ax1.plot(u_naive, r_test, label="Normal Curve Fit (No Physics)", color="#2CA02C", linestyle=":", linewidth=2)
    ax1.plot(u_pinn, r_test, label="PINNs Prediction", color="#FF4B4B", linewidth=2.5)
    ax1.scatter(u_data, r_data, label=f"Sensor Data (n={num_data})", color="#1F77B4", s=70, zorder=5)

    ax1.axhline(1.0, color="black", linewidth=3)
    ax1.axhline(-1.0, color="black", linewidth=3)
    ax1.set_xlim(-0.05, 1.15)
    ax1.set_ylim(-1.1, 1.1)
    ax1.set_xlabel("Flow Velocity u (Normalized)")
    ax1.set_ylabel("Pipe / Nozzle Radius r")
    ax1.set_title(f"Forward Problem: Velocity Profile (n = {n_index})")
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(True, linestyle=":", alpha=0.6)
    st.pyplot(fig1)


# ==========================================
# タブ2：逆問題モード（未知の n をデータから逆算）
# ==========================================
with tab2:
    st.markdown("""
    **【現場の課題】新材料や温度変化で流体の粘度特性（流動性指数 $n$）が分からない！**  
    数点のセンサー計測値と運動方程式から、**未知の物性値 $n$ をリアルタイムに逆推定**します。
    """)

    col_inv1, col_inv2 = st.columns(2)
    with col_inv1:
        true_n = st.slider("正解の流動性指数 n (未知の設定)", 0.3, 1.4, 0.4, 0.1, key="inv_n")
    with col_inv2:
        inv_pts = st.slider("実測センサー点数", 4, 12, 6, 1, key="inv_pts")

    @st.cache_data(show_spinner="PINNsが実測データから未知の物性値 n を逆算中...")
    def train_inverse_pinn(target_n, n_data_points):
        torch.manual_seed(42)
        # 最初は「普通の流体（n=1.0）」と仮定してスタート
        model = PINN(init_n=1.0)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.015)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=400, gamma=0.5)

        # 現場から得られた実測データ（やや広めの範囲に数点）
        r_data_np = np.linspace(-0.75, 0.75, n_data_points)
        np.random.seed(42)
        u_data_np = exact_solution(r_data_np, target_n) + np.random.normal(0, 0.01, size=n_data_points)
        
        r_data = torch.tensor(r_data_np, dtype=torch.float32).view(-1, 1)
        u_data = torch.tensor(u_data_np, dtype=torch.float32).view(-1, 1)

        r_phys_np = np.sin(np.linspace(-np.pi/2, np.pi/2, 150)) * 0.99
        r_phys = torch.tensor(r_phys_np, dtype=torch.float32, requires_grad=True).view(-1, 1)

        n_history = []

        for epoch in range(1000):
            optimizer.zero_grad()
            
            # 現在推定中のパラメータ n を取得
            current_n = model.get_n()
            if epoch % 10 == 0:
                n_history.append(current_n.item())

            # 1. データ損失（実測値と合うか）
            loss_data = torch.mean((model(r_data) - u_data) ** 2)

            # 2. 物理損失（現在の推定 n に基づく運動方程式を満たすか）
            u_phys = model(r_phys)
            du_dr = torch.autograd.grad(u_phys, r_phys, grad_outputs=torch.ones_like(u_phys), create_graph=True)[0]
            target_dudr = -((current_n + 1.0) / current_n) * (torch.abs(r_phys) ** (1.0 / current_n - 1.0)) * r_phys
            loss_phys = torch.mean((du_dr - target_dudr) ** 2)

            loss = loss_data + 0.3 * loss_phys
            loss.backward()
            optimizer.step()
            scheduler.step()

        estimated_n = model.get_n().item()
        r_test_np = np.linspace(-1.0, 1.0, 200)
        with torch.no_grad():
            u_pinn_np = model(torch.tensor(r_test_np, dtype=torch.float32).view(-1, 1)).numpy().flatten()

        return r_test_np, exact_solution(r_test_np, target_n), u_pinn_np, r_data_np, u_data_np, estimated_n, n_history

    r_test_i, u_exact_i, u_pinn_i, r_data_i, u_data_i, est_n, n_hist = train_inverse_pinn(true_n, inv_pts)

    # 推定結果のメトリクス表示（商談で一番盛り上がる数字）
    m1, m2, m3 = st.columns(3)
    m1.metric("初期仮定 (ニュートン流体)", "n = 1.00")
    m2.metric("真の物性値 (正解)", f"n = {true_n:.2f}")
    m3.metric("PINNs 逆推定結果", f"n = {est_n:.3f}", delta=f"誤差 {est_n - true_n:+.3f}")

    # グラフ：左に速度分布フィッティング、右にパラメータ n の収束過程
    fig2, (ax_prof, ax_conv) = plt.subplots(1, 2, figsize=(8.5, 4.0))

    # 左グラフ：速度分布
    ax_prof.plot(u_exact_i, r_test_i, label=f"True (n={true_n:.2f})", color="gray", linestyle="--", linewidth=2)
    ax_prof.plot(u_pinn_i, r_test_i, label=f"PINNs (est n={est_n:.2f})", color="#FF4B4B", linewidth=2.5)
    ax_prof.scatter(u_data_i, r_data_i, label="Measured Data", color="#1F77B4", s=60, zorder=5)
    ax_prof.axhline(1.0, color="black", linewidth=2.5)
    ax_prof.axhline(-1.0, color="black", linewidth=2.5)
    ax_prof.set_xlim(-0.05, 1.15)
    ax_prof.set_ylim(-1.1, 1.1)
    ax_prof.set_xlabel("Flow Velocity u")
    ax_prof.set_ylabel("Pipe Radius r")
    ax_prof.set_title("Fitted Velocity Profile")
    ax_prof.legend(loc="lower right", fontsize=8)
    ax_prof.grid(True, linestyle=":", alpha=0.6)

    # 右グラフ：n の収束過程
    steps = np.arange(len(n_hist)) * 10
    ax_conv.plot(steps, n_hist, color="#FF4B4B", linewidth=2, label="Estimated n")
    ax_conv.axhline(true_n, color="gray", linestyle="--", linewidth=2, label=f"True n ({true_n:.2f})")
    ax_conv.set_xlabel("Training Epochs")
    ax_conv.set_ylabel("Power-law Index n")
    ax_conv.set_title("Parameter Identification Process")
    ax_conv.set_ylim(0.1, 1.6)
    ax_conv.legend(loc="best", fontsize=8)
    ax_conv.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    st.pyplot(fig2)
