import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scipy.integrate import quad, solve_ivp


# ------------------------------------------------------------
# Линейно-квадратичная дифференциальная игра
# x_dot = A x + B u + C v,
# x in R^4, u in R^2, v in R^1
# ------------------------------------------------------------


def ch(x: float) -> float:
    return np.cosh(x)


def sh(x: float) -> float:
    return np.sinh(x)


def build_matrices(lambda1: float, lambda2: float, c1: float, c2: float):
    A = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [lambda1**2, 0.0, 0.0, 0.0],
            [0.0, lambda2**2, 0.0, 0.0],
        ]
    )

    B = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ]
    )

    C = np.array([[0.0], [0.0], [c1], [c2]])
    return A, B, C


def Y_matrix(t: float, theta: float, lambda1: float, lambda2: float) -> np.ndarray:
    """
    Y[theta, t] из условия задачи:
    2x4 матрица, составленная из первых двух строк фундаментальной матрицы X[theta, t].
    """
    tau = theta - t
    return np.array(
        [
            [ch(lambda1 * tau), 0.0, sh(lambda1 * tau) / lambda1, 0.0],
            [0.0, ch(lambda2 * tau), 0.0, sh(lambda2 * tau) / lambda2],
        ]
    )


def n_ij(
    t: float,
    theta: float,
    lambda_i: float,
    lambda_j: float,
    c_i: float,
    c_j: float,
    phi: float,
    psi: float,
    delta_ij: float,
) -> float:
    """
    n_ij(t) = 1/(4 lambda_i lambda_j) * integral_t^theta
              (c_i c_j / psi - delta_ij / phi)
              sh(lambda_i(theta-s)) sh(lambda_j(theta-s)) ds

    Здесь phi(t), psi(t) взяты постоянными: phi(t)=phi, psi(t)=psi.
    """

    def integrand(s):
        return (
            (c_i * c_j / psi - delta_ij / phi)
            * sh(lambda_i * (theta - s))
            * sh(lambda_j * (theta - s))
        )

    value, _ = quad(integrand, t, theta, limit=100)
    return value / (4.0 * lambda_i * lambda_j)


def R_matrix(
    t: float,
    theta: float,
    lambda1: float,
    lambda2: float,
    c1: float,
    c2: float,
    phi: float,
    psi: float,
):
    """
    R(t) = [[1 - 4n11, -4n12], [-4n12, 1 - 4n22]]^{-1}
    """
    n11 = n_ij(t, theta, lambda1, lambda1, c1, c1, phi, psi, 1.0)
    n12 = n_ij(t, theta, lambda1, lambda2, c1, c2, phi, psi, 0.0)
    n22 = n_ij(t, theta, lambda2, lambda2, c2, c2, phi, psi, 1.0)

    M = np.array(
        [
            [1.0 - 4.0 * n11, -4.0 * n12],
            [-4.0 * n12, 1.0 - 4.0 * n22],
        ]
    )

    D = np.linalg.det(M)

    # Чтобы расчёт не падал при почти сингулярной матрице.
    # В математическом отчёте такую ситуацию лучше отдельно анализировать.
    if abs(D) < 1e-10:
        R = np.linalg.pinv(M)
    else:
        R = np.linalg.inv(M)

    return R, D, (n11, n12, n22)


def price_value(
    t: float,
    x: np.ndarray,
    theta: float,
    lambda1: float,
    lambda2: float,
    c1: float,
    c2: float,
    phi: float,
    psi: float,
) -> float:
    Y = Y_matrix(t, theta, lambda1, lambda2)
    R, _, _ = R_matrix(t, theta, lambda1, lambda2, c1, c2, phi, psi)
    z = Y @ x
    return float(z.T @ R @ z)


def optimal_controls(
    t: float,
    x: np.ndarray,
    theta: float,
    lambda1: float,
    lambda2: float,
    c1: float,
    c2: float,
    phi: float,
    psi: float,
):
    """
    Цена V(t,x) = z^T R z, z = Yx.
    grad_x V = 2 Y^T R z.

    Для минимизирующей стороны u:
        u* = - B^T grad(V) / (2 phi)

    Для максимизирующей стороны v:
        v* = C^T grad(V) / (2 psi)

    Если в вашей постановке знаки или смысл сторон заданы иначе,
    достаточно поменять знаки в этих двух формулах.
    """
    Y = Y_matrix(t, theta, lambda1, lambda2)
    R, _, _ = R_matrix(t, theta, lambda1, lambda2, c1, c2, phi, psi)
    z = Y @ x
    grad = 2.0 * Y.T @ R @ z

    u1 = -grad[2] / (2.0 * phi)
    u2 = -grad[3] / (2.0 * phi)
    v = (c1 * grad[2] + c2 * grad[3]) / (2.0 * psi)
    return np.array([u1, u2]), float(v)


def nonoptimal_controls(t: float, theta: float, mode: str, a1: float, a2: float, av: float):
    """
    Несколько простых не оптимальных сценариев для сравнения.
    """
    if mode == "Нулевое управление":
        return np.array([0.0, 0.0]), 0.0

    if mode == "Постоянное управление":
        return np.array([a1, a2]), av

    if mode == "Синусоидальное управление":
        omega = 2.0 * np.pi / max(theta, 1e-8)
        u = np.array([a1 * np.sin(omega * t), a2 * np.cos(omega * t)])
        v = av * np.sin(omega * t)
        return u, float(v)

    return np.array([0.0, 0.0]), 0.0


def choose_controls(
    t: float,
    x: np.ndarray,
    params: dict,
    u_behavior: str,
    v_behavior: str,
    manual_u1: float,
    manual_u2: float,
    manual_v: float,
):
    if u_behavior == "Оптимально":
        u, _ = optimal_controls(t, x, **params)
    else:
        u, _ = nonoptimal_controls(t, params["theta"], u_behavior, manual_u1, manual_u2, manual_v)

    if v_behavior == "Оптимально":
        _, v = optimal_controls(t, x, **params)
    else:
        _, v = nonoptimal_controls(t, params["theta"], v_behavior, manual_u1, manual_u2, manual_v)

    return u, v


def system_rhs(
    t: float,
    x: np.ndarray,
    params: dict,
    u_behavior: str,
    v_behavior: str,
    manual_u1: float,
    manual_u2: float,
    manual_v: float,
):
    A, B, C = build_matrices(params["lambda1"], params["lambda2"], params["c1"], params["c2"])
    u, v = choose_controls(t, x, params, u_behavior, v_behavior, manual_u1, manual_u2, manual_v)
    return A @ x + B @ u + C.flatten() * v


def simulate(
    x0: np.ndarray,
    params: dict,
    u_behavior: str,
    v_behavior: str,
    manual_u1: float,
    manual_u2: float,
    manual_v: float,
    n_points: int,
) -> pd.DataFrame:
    theta = params["theta"]
    t_eval = np.linspace(0.0, theta, n_points)

    sol = solve_ivp(
        fun=lambda t, x: system_rhs(t, x, params, u_behavior, v_behavior, manual_u1, manual_u2, manual_v),
        t_span=(0.0, theta),
        y0=x0,
        t_eval=t_eval,
        method="RK45",
        rtol=1e-7,
        atol=1e-9,
    )

    if not sol.success:
        raise RuntimeError(sol.message)

    rows = []
    quality = 0.0
    previous_t = sol.t[0]

    for k, t in enumerate(sol.t):
        x = sol.y[:, k]
        u, v = choose_controls(t, x, params, u_behavior, v_behavior, manual_u1, manual_u2, manual_v)
        price = price_value(t, x, **params)

        # Показатель качества накапливаем численно:
        # J(t) = integral_0^t [phi * ||u||^2 - psi * v^2] ds.
        density = params["phi"] * float(u.T @ u) - params["psi"] * float(v**2)
        if k > 0:
            quality += density * (t - previous_t)
        previous_t = t

        rows.append(
            {
                "t": t,
                "x1": x[0],
                "x2": x[1],
                "x3": x[2],
                "x4": x[3],
                "u1": u[0],
                "u2": u[1],
                "v": v,
                "V_price": price,
                "J_quality": quality,
            }
        )

    return pd.DataFrame(rows)


def line_chart(df: pd.DataFrame, x_col: str, y_cols: list[str], title: str):
    fig = go.Figure()
    for col in y_cols:
        fig.add_trace(go.Scatter(x=df[x_col], y=df[col], mode="lines", name=col))
    fig.update_layout(
        title=title,
        xaxis_title=x_col,
        yaxis_title="значение",
        height=430,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def phase_portrait(df: pd.DataFrame):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["x1"],
            y=df["x2"],
            mode="lines+markers",
            marker=dict(size=4),
            name="траектория x2(x1)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[df["x1"].iloc[0]],
            y=[df["x2"].iloc[0]],
            mode="markers",
            marker=dict(size=12),
            name="старт",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[df["x1"].iloc[-1]],
            y=[df["x2"].iloc[-1]],
            mode="markers",
            marker=dict(size=12),
            name="финиш",
        )
    )
    fig.update_layout(
        title="Фазовый портрет движения",
        xaxis_title="x1",
        yaxis_title="x2",
        height=500,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


st.set_page_config(page_title="ЛК дифференциальная игра", layout="wide")

st.title("Линейно-квадратичная дифференциальная игра")
st.write(
    "Модель для системы `x_dot = A x + B u + C v`. "
    "Можно задать параметры из условия, начальную позицию и переключить поведение сторон."
)

with st.sidebar:
    st.header("Параметры задачи")

    theta = st.number_input("θ — горизонт времени", min_value=0.1, value=5.0, step=0.1)
    lambda1 = st.number_input("λ₁", value=0.8, step=0.1)
    lambda2 = st.number_input("λ₂", value=1.1, step=0.1)
    c1 = st.number_input("c₁", value=0.6, step=0.1)
    c2 = st.number_input("c₂", value=-0.4, step=0.1)
    phi = st.number_input("φ(t) = φ", min_value=1e-6, value=1.0, step=0.1, format="%.6f")
    psi = st.number_input("ψ(t) = ψ", min_value=1e-6, value=2.0, step=0.1, format="%.6f")

    st.header("Начальная позиция")
    x10 = st.number_input("x₁(0)", value=1.0, step=0.1)
    x20 = st.number_input("x₂(0)", value=-0.7, step=0.1)
    x30 = st.number_input("x₃(0)", value=0.0, step=0.1)
    x40 = st.number_input("x₄(0)", value=0.4, step=0.1)

    st.header("Поведение сторон")
    behavior_options = [
        "Оптимально",
        "Нулевое управление",
        "Постоянное управление",
        "Синусоидальное управление",
    ]
    u_behavior = st.selectbox("Первая сторона: u = (u₁, u₂)", behavior_options, index=0)
    v_behavior = st.selectbox("Вторая сторона: v", behavior_options, index=0)

    st.header("Параметры не оптимального поведения")
    manual_u1 = st.number_input("u₁ вручную / амплитуда", value=0.15, step=0.05)
    manual_u2 = st.number_input("u₂ вручную / амплитуда", value=-0.1, step=0.05)
    manual_v = st.number_input("v вручную / амплитуда", value=0.12, step=0.05)

    n_points = st.slider("Количество точек расчёта", min_value=100, max_value=2000, value=400, step=50)
    run = st.button("Запустить расчёт", type="primary")

lambda1 = lambda1 if abs(lambda1) > 1e-8 else 1e-8
lambda2 = lambda2 if abs(lambda2) > 1e-8 else 1e-8

params = {
    "theta": theta,
    "lambda1": lambda1,
    "lambda2": lambda2,
    "c1": c1,
    "c2": c2,
    "phi": phi,
    "psi": psi,
}
x0 = np.array([x10, x20, x30, x40], dtype=float)

try:
    df = simulate(x0, params, u_behavior, v_behavior, manual_u1, manual_u2, manual_v, n_points)
    R0, D0, ns = R_matrix(0.0, theta, lambda1, lambda2, c1, c2, phi, psi)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Цена V(θ)", f"{df['V_price'].iloc[-1]:.6f}")
    col2.metric("Показатель качества J(θ)", f"{df['J_quality'].iloc[-1]:.6f}")
    col3.metric("D(0)", f"{D0:.6f}")
    col4.metric("x(θ)", np.array2string(df[["x1", "x2", "x3", "x4"]].iloc[-1].values, precision=3))

    if abs(D0) < 1e-6:
        st.warning(
            "D(0) близок к нулю. Матрица R может быть плохо обусловлена, "
            "поэтому результаты нужно интерпретировать осторожно."
        )

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Фазовый портрет",
            "Состояния",
            "Управления",
            "Цена и качество",
            "Таблица данных",
        ]
    )

    with tab1:
        st.plotly_chart(phase_portrait(df), use_container_width=True)

    with tab2:
        st.plotly_chart(line_chart(df, "t", ["x1", "x2", "x3", "x4"], "Координаты состояния"), use_container_width=True)

    with tab3:
        st.plotly_chart(line_chart(df, "t", ["u1", "u2", "v"], "Управления сторон"), use_container_width=True)

    with tab4:
        st.plotly_chart(line_chart(df, "t", ["V_price", "J_quality"], "Цена и показатель качества"), use_container_width=True)

    with tab5:
        st.dataframe(df, use_container_width=True)
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Скачать CSV",
            data=csv,
            file_name="lq_game_simulation.csv",
            mime="text/csv",
        )

    with st.expander("Матрицы A, B, C и R(0)"):
        A, B, C = build_matrices(lambda1, lambda2, c1, c2)
        st.write("A =")
        st.write(A)
        st.write("B =")
        st.write(B)
        st.write("C =")
        st.write(C)
        st.write("R(0) =")
        st.write(R0)
        st.write("n11, n12, n22 =", ns)

except Exception as error:
    st.error(f"Ошибка расчёта: {error}")
