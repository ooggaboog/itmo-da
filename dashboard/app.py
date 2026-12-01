from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
    normalized_mutual_info_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


# ------------------------------------------------------------
# Настройки страницы и оформление
# ------------------------------------------------------------
st.set_page_config(
    page_title="Candy clusters",
    page_icon="🍬",
    layout="wide",
)

PINK = "#E8AFC3"
PINK_DARK = "#B86F8C"
PINK_LIGHT = "#FCEEF3"
LILAC = "#C9B6E4"
PEACH = "#F3C6B3"
MINT = "#B8D8CC"
PALETTE = [PINK_DARK, "#D6A6C8", LILAC, PEACH, MINT, "#A9C6D9", "#E6C98F"]

st.markdown(
    f"""
    <style>
    :root {{
        --pink: {PINK};
        --pink-dark: {PINK_DARK};
        --pink-light: {PINK_LIGHT};
    }}
    .stApp {{ background: linear-gradient(180deg, #FFF8FB 0%, #FFFCFD 48%, #FFFFFF 100%); color: #70465A; }}
    html, body, [class*="css"] {{ font-size: 17px; color: #70465A; }}
    p, li, label, .stMarkdown {{ color: #70465A; font-size: 17px; }}
    [data-testid="stDataFrame"], [data-testid="stTable"] {{
        background: #FFF4F7; border: 1px solid #EED6E0; border-radius: 12px;
    }}
    [data-testid="stDataFrame"] * {{ color: #70465A !important; }}
    [data-testid="stDataFrame"] [role="grid"] {{ background: #FFF4F7 !important; }}
    [data-testid="stDataFrame"] canvas {{ filter: none; }}
    [data-testid="stAlert"] {{ background: #F7EAF0; color: #70465A; border: 1px solid #E8CAD7; }}
    [data-testid="stAlert"] p {{ color: #70465A !important; }}
    div[role="radiogroup"] {{ gap: 12px; }}
    div[role="radiogroup"] label {{
        background: #FFF0F5; border: 1px solid #E8C9D6; border-radius: 14px;
        padding: 12px 20px; color: #70465A !important; font-size: 18px !important; font-weight: 700 !important;
    }}
    div[role="radiogroup"] label:has(input:checked) {{
        background: #EBC6D5; border-color: #B86F8C; color: #60384B !important;
    }}
    /* Верхняя навигация: отдельная мягкая плашка */
    div[data-testid="stTabs"] > div[data-baseweb="tab-list"],
    div[data-testid="stTabs"] [role="tablist"] {{
        gap: 12px !important;
        background: #F7E8EF !important;
        padding: 12px 16px !important;
        border: 1px solid #E8CAD7 !important;
        border-radius: 14px !important;
        box-shadow: 0 3px 12px rgba(112,70,90,0.10);
    }}
    [data-testid="stHeader"] {{ background: rgba(255,255,255,0); }}
    div[data-testid="stTabs"] button[data-baseweb="tab"] {{
        color: #70465A !important;
        font-size: 21px !important;
        font-weight: 750 !important;
        padding: 12px 20px !important;
    }}
    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {{
        color: #60384B !important;
    }}
    /* Верхняя полоса: приглушенный розовый индикатор */
    div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
        background-color: #B86F8C !important;
        height: 4px !important;
    }}
    div[data-testid="stTabs"] [data-baseweb="tab-border"] {{
        background-color: #DCC7D0 !important;
    }}
    /* Внутренние вкладки: обычные пункты над линией, без общей плашки */
    div[data-testid="stTabs"] div[data-testid="stTabs"] > div[data-baseweb="tab-list"],
    div[data-testid="stTabs"] div[data-testid="stTabs"] [role="tablist"] {{
        background: transparent !important;
        border: 0 !important;
        border-radius: 0 !important;
        box-shadow: none !important;
        padding: 0 !important;
        gap: 12px !important;
    }}
    div[data-testid="stTabs"] div[data-testid="stTabs"] button[data-baseweb="tab"] {{
        padding: 8px 10px !important;
        border-radius: 0 !important;
    }}
    div[data-testid="stTabs"] div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {{
        background: transparent !important;
    }}
    div[data-testid="stTabs"] div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
        background-color: #B86F8C !important;
        height: 3px !important;
    }}
    div[data-testid="stTabs"] div[data-testid="stTabs"] [data-baseweb="tab-border"] {{
        background-color: #B9AEB3 !important;
    }}
    input[type="radio"] {{ accent-color: #B86F8C !important; }}
    h1, h2, h3 {{ color: #70465A; }}
    [data-testid="stMetric"] {{
        background: #FFF3F7;
        border: 1px solid #F2D8E2;
        padding: 14px 16px;
        border-radius: 15px;
    }}
    [data-testid="stMetricLabel"] p {{ color: #8A6475; }}
    [data-testid="stMetricValue"] {{ color: #70465A; }}
    [data-testid="stSidebar"] {{ background: #FFF1F5; }}
    .stApp [data-testid="stAlert"] svg {{ color: #95617A !important; }}
    button[kind="primary"] {{ background: #B86F8C !important; }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🍬 Кластеризация потребителей леденцов")
st.markdown(
    "<div style='font-size:22px;font-weight:400;color:#70465A;margin-top:-8px;margin-bottom:18px'>"
    "Интерактивный дашборд: мотивы употребления, сегменты и сравнение алгоритмов</div>",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------
# Данные и подготовка
# ------------------------------------------------------------
@st.cache_data
def load_data():
    path = Path(__file__).with_name("Леденцы.dat")
    return pd.read_csv(path, sep=";")


@st.cache_data
def prepare_data(data):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(data)
    scaled_df = pd.DataFrame(scaled, columns=data.columns, index=data.index)
    pca = PCA(n_components=2)
    coords = pca.fit_transform(scaled)
    return scaled, scaled_df, coords, pca.explained_variance_ratio_


df = load_data()
features = df.columns.tolist()
X, scaled_df, coords, explained = prepare_data(df)
N = len(df)

MOTIVES = {
    "Свежесть дыхания": ["V1", "V2", "V3", "V4"],
    "Сладкое": ["V5", "V6"],
    "Концентрация": ["V7", "V8"],
    "Здоровье": ["V9", "V10", "V11"],
}

MOTIVE_SHORT = {
    "Свежесть дыхания": "Свежесть дыхания",
    "Сладкое": "Сладкое",
    "Концентрация": "Концентрация",
    "Здоровье": "Здоровье",
}

MOTIVE_DESCRIPTIONS = {
    "Свежесть дыхания": "освежение дыхания и полости рта, устранение неприятного вкуса и повышение уверенности",
    "Здоровье": "облегчение боли в горле, избавление от заложенности носа и улучшение самочувствия",
    "Сладкое": "замена других кондитерских изделий и желание съесть что-нибудь сладкое",
    "Концентрация": "помощь в концентрации внимания и возможность ненадолго отвлечься",
}

MOTIVE_RECOMMENDATIONS = {
    "Свежесть дыхания": "Сегмент может быть заинтересован в продуктах с освежающим эффектом, например мятных леденцах.",
    "Здоровье": "Для данного сегмента могут быть привлекательны леденцы с акцентом на свойства, связанные с облегчением симптомов.",
    "Сладкое": "Сегменту могут быть интересны разнообразие вкусов, сладость продукта и позиционирование леденцов как альтернативы другим кондитерским изделиям.",
    "Концентрация": "Для этого сегмента можно рассматривать позиционирование продукта как небольшого ритуала, помогающего переключиться или сосредоточиться.",
}


@st.cache_data
def fit_all_models(data_array):
    Z = linkage(data_array, method="ward", metric="euclidean")
    ward_labels = fcluster(Z, t=4, criterion="maxclust")

    km = KMeans(
        n_clusters=4,
        init="k-means++",
        n_init=50,
        random_state=35,
    )
    km_labels = km.fit_predict(data_array) + 1

    db_raw = DBSCAN(eps=2.0, min_samples=5).fit_predict(data_array)
    db_labels = np.where(db_raw == -1, -1, db_raw + 1)

    return Z, ward_labels, km, km_labels, db_labels


Z, ward_labels, km_model, km_labels, db_labels = fit_all_models(X)
LABELS = {
    "Иерархический Ward": ward_labels,
    "K-means": km_labels,
    "DBSCAN": db_labels,
}


def cluster_name(profile_row):
    means = {
        motive: float(profile_row[cols].mean())
        for motive, cols in MOTIVES.items()
    }
    top = max(means, key=means.get)
    return MOTIVE_SHORT[top]


def get_cluster_profile(data, labels):
    tmp = data.copy()
    tmp["cluster"] = labels
    tmp = tmp[tmp["cluster"] != -1]
    return tmp.groupby("cluster")[features].mean()


def get_cluster_silhouettes(data_array, labels):
    labels = np.asarray(labels)
    mask = labels != -1
    y = labels[mask]
    if len(np.unique(y)) < 2 or len(y) <= len(np.unique(y)):
        return None, None
    vals = silhouette_samples(data_array[mask], y)
    frame = pd.DataFrame({"cluster": y, "silhouette": vals})
    means = frame.groupby("cluster")["silhouette"].mean()
    return vals, means


def silhouette_value(data_array, labels):
    labels = np.asarray(labels)
    mask = labels != -1
    y = labels[mask]
    if len(np.unique(y)) < 2 or len(y) <= len(np.unique(y)):
        return np.nan
    return silhouette_score(data_array[mask], y)


def metric_table(data_array, labels):
    labels = np.asarray(labels)
    mask = labels != -1
    y = labels[mask]
    k = len(np.unique(y))
    if k < 2 or len(y) <= k:
        return np.nan, np.nan, np.nan
    sil = silhouette_score(data_array[mask], y)
    dbi = davies_bouldin_score(data_array[mask], y)
    chi = calinski_harabasz_score(data_array[mask], y)
    return sil, dbi, chi


def pca_plot(data_array, labels, algo, centers=None):
    plot_df = pd.DataFrame(coords, columns=["PC1", "PC2"])
    plot_df["label"] = np.asarray(labels)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    non_noise = plot_df[plot_df["label"] != -1]
    for i, cluster_id in enumerate(sorted(non_noise["label"].unique())):
        part = non_noise[non_noise["label"] == cluster_id]
        ax.scatter(
            part["PC1"], part["PC2"], s=48, # alpha=0.78,
            color=PALETTE[i % len(PALETTE)], label=str(cluster_id),
            edgecolors="white", linewidths=0.35,
        )
    noise = plot_df[plot_df["label"] == -1]
    if not noise.empty:
        ax.scatter(
            noise["PC1"], noise["PC2"], s=42, alpha=0.8,
            color="#9B9B9B", marker="x", label="Шум",
        )
    if centers is not None:
        centers_pca = PCA(n_components=2).fit(X).transform(centers)
        ax.scatter(
            centers_pca[:, 0], centers_pca[:, 1],
            marker="x", s=105, c="#4F4148", alpha=0.82, linewidths=1.1,
            label="Центроиды", zorder=10,
        )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"{algo}: проекция PCA")
    ax.grid(alpha=0.18)
    # Шум последним элементом легенды
    handles, legend_labels = ax.get_legend_handles_labels()
    if "Шум" in legend_labels:
        idx = legend_labels.index("Шум")
        handles.append(handles.pop(idx))
        legend_labels.append(legend_labels.pop(idx))
    ax.legend(handles, legend_labels, title="Кластер", frameon=True)
    fig.tight_layout()
    return fig


def cluster_summary(data, labels, data_array):
    labels = np.asarray(labels)
    sizes = pd.Series(labels).value_counts().sort_index()
    _, sil_means = get_cluster_silhouettes(data_array, labels)
    profile = get_cluster_profile(data, labels)
    rows = []
    for cluster_id, count in sizes.items():
        if cluster_id == -1:
            continue
        row_profile = profile.loc[cluster_id]
        rows.append({
            "Кластер": int(cluster_id),
            "Размер": int(count),
            "Доля, %": count / len(data) * 100,
            "Средний Silhouette": (
                float(sil_means.loc[cluster_id])
                if sil_means is not None and cluster_id in sil_means.index
                else np.nan
            ),
        })
    if -1 in sizes.index:
        rows.append({
            "Кластер": "Шум",
            "Размер": int(sizes.loc[-1]),
            "Доля, %": sizes.loc[-1] / len(data) * 100,
            "Средний Silhouette": np.nan,
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------
# Основные разделы
# ------------------------------------------------------------
section_data, section_clustering, section_compare = st.tabs(
    ["Данные", "Кластеризация", "Сравнение"]
)

# 1. ДАННЫЕ
with section_data:
    st.subheader("Общая характеристика")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Наблюдений", f"{N}")
    m2.metric("Признаков", f"{len(features)}")
    m3.metric("Повторяющихся строк", f"{int(df.duplicated().sum())}")
    m4.metric("Пропусков", f"{int(df.isna().sum().sum())}")

    st.markdown("#### Исходные данные")
    st.dataframe(df.head(5), use_container_width=True)

    # Первый ряд: описательная статистика и средние значения
    data_left, data_right = st.columns(2, gap="large")
    with data_left:
        st.markdown("#### Описательная статистика")
        st.dataframe(df.describe().T.round(2), use_container_width=True)
    with data_right:
        st.markdown("#### Средние значения признаков")
        fig, ax = plt.subplots(figsize=(6, 4.2))
        df.mean().plot(kind="bar", color=PINK, edgecolor=PINK_DARK, ax=ax)
        ax.set_ylabel("Среднее значение")
        ax.set_xlabel("Признак")
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # Стандартизация
    st.markdown("#### Стандартизация Z-score")
    st.write(
        "Чтобы каждая характеристика имела одинаковый вес в расчете расстояния, "
        "каждый признак центрирован и приведен к единичному масштабу. "
        "Для стандартизации используем **StandardScaler**:"
    )
    st.latex(r"z = \frac{x - \mu}{\sigma}")
    st.write(
        "После стандартизации среднее каждого признака равно 0, "
        "а стандартное отклонение 1."
    )


# 2. КЛАСТЕРИЗАЦИЯ
with section_clustering:
    st.markdown("### Алгоритм:")
    algo = st.radio(
        "Метод кластеризации",
        ["Иерархический Ward", "K-means", "DBSCAN"],
        horizontal=True,
        label_visibility="collapsed",
    )
    if algo == "Иерархический Ward":
        labels = ward_labels
        selected_model = None
        param_text = [
            ("Метод объединения", "Ward"),
            ("Метрика расстояния", "Euclidean"),
            ("Число кластеров", "4"),
        ]
        rationale = (
            "Четыре кластера выбраны по скачку расстояния при переходе от 4 к 3, "
            "достаточно высокому Silhouette (0.732), размерам групп и их "
            "содержательной интерпретируемости."
        )
    elif algo == "K-means":
        labels = km_labels
        selected_model = km_model
        param_text = [
            ("Число кластеров", "4"),
            ("Инициализация", "k-means++"),
            ("Число запусков", "50"),
            ("Random state", "35"),
        ]
        rationale = (
            "При K=4 виден локоть на графике Inertia; Silhouette равен 0.732. "
            "При K=6 показатель лишь немного выше (0.733), поэтому выбрана "
            "более простая и интерпретируемая сегментация."
        )
    else:
        labels = db_labels
        selected_model = None
        param_text = [
            ("Радиус окрестности (eps)", "2.0"),
            ("Минимум точек (min_samples)", "5"),
            ("Число кластеров", "4"),
        ]
        rationale = (
            "При eps=2.0 и min_samples=5 выделяются четыре интерпретируемые "
            "группы, а шум составляет 6 наблюдений (1.775%)."
        )

    sub_params, sub_clusters, sub_profiles = st.tabs(
        ["Параметры", "Кластеры", "Профили"]
    )

    with sub_params:
        st.subheader("Выбранные параметры")
        cols = st.columns(len(param_text))
        for col, (label, value) in zip(cols, param_text):
            col.metric(label, value)
        st.markdown(f"<div style='background:#F8EAF0;border-left:4px solid #B86F8C;padding:14px 18px;border-radius:10px;color:#70465A;font-size:17px;margin-bottom:30px'>{rationale}</div>", unsafe_allow_html=True)

        if algo == "Иерархический Ward":
            st.markdown("#### Дендрограмма")
            fig, ax = plt.subplots(figsize=(10, 4.8))
            dendrogram(
                Z, show_leaf_counts=True, no_labels=True,
                color_threshold=0, above_threshold_color=PINK, ax=ax,
            )
            for line in ax.get_lines():
                line.set_color(PINK)
            threshold = (Z[-4, 2] + Z[-3, 2]) / 2
            ax.axhline(threshold, color="#70465A", linestyle="--",
                       linewidth=2, label="Разрез на 4 кластера")
            ax.set_xlabel("Объединяемые группы")
            ax.set_ylabel("Расстояние")
            ax.legend()
            ax.grid(axis="y", alpha=0.18)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.markdown("#### Каменистая осыпь и Silhouette")
            plot_left, plot_right = st.columns(2, gap="large")
            with plot_left:
                dist = Z[:, 2]
                dist_rev = dist[::-1]
                idxs = range(1, len(dist) + 1)
                fig, ax = plt.subplots(figsize=(6, 3.8))
                ax.plot(list(idxs)[:10], dist_rev[:10], marker="o",
                        color=PINK_DARK, linewidth=2)
                ax.set_xlabel("Число кластеров")
                ax.set_ylabel("Расстояние между кластерами")
                ax.set_title("Каменистая осыпь")
                ax.grid(alpha=0.2)
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
            with plot_right:
                ks = list(range(2, 10))
                scores = [
                    silhouette_score(X, fcluster(Z, k, criterion="maxclust"))
                    for k in ks
                ]
                fig, ax = plt.subplots(figsize=(6, 3.8))
                ax.plot(ks, scores, marker="o", color=PINK_DARK, linewidth=2)
                ax.axvline(4, color="#8C789C", linestyle="--", label="Выбрано: 4")
                ax.set_xticks(ks)
                ax.set_xlabel("Число кластеров")
                ax.set_ylabel("Средний Silhouette")
                ax.set_title("Silhouette")
                ax.legend()
                ax.grid(alpha=0.2)
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
            st.dataframe(
                pd.DataFrame({"Кластеров": ks, "Silhouette": scores}).round(3),
                use_container_width=True,
            )

        elif algo == "K-means":
            st.markdown("#### Метод локтя и Silhouette")
            ks_inertia = list(range(1, 11))
            inertias, silhouette_scores = [], []
            for k in ks_inertia:
                model = KMeans(
                    n_clusters=k, init="k-means++", n_init=50, random_state=35
                ).fit(X)
                inertias.append(model.inertia_)
                if k >= 2:
                    silhouette_scores.append(silhouette_score(X, model.labels_))
            left, right = st.columns(2)
            with left:
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.plot(ks_inertia, inertias, marker="o",
                        color=PINK_DARK, linewidth=2)
                ax.axvline(4, color="#8C789C", linestyle="--")
                ax.set_title("Метод локтя (Inertia)")
                ax.set_xlabel("Число кластеров")
                ax.set_ylabel("Inertia")
                ax.grid(alpha=0.2)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            with right:
                ks_sil = list(range(2, 11))
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.plot(ks_sil, silhouette_scores, marker="o",
                        color=PINK_DARK, linewidth=2)
                ax.axvline(4, color="#8C789C", linestyle="--")
                ax.set_title("Silhouette")
                ax.set_xlabel("Число кластеров")
                ax.set_ylabel("Средний Silhouette")
                ax.grid(alpha=0.2)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            st.dataframe(pd.DataFrame({
                "Кластеров": ks_sil,
                "Inertia": inertias[1:],
                "Silhouette": silhouette_scores,
            }).round(3), use_container_width=True)

        else:
            st.markdown("#### k-distance график")
            min_samples_selected = 5
            nn = NearestNeighbors(n_neighbors=min_samples_selected)
            nn.fit(X)
            distances, _ = nn.kneighbors(X)
            kth_distances = np.sort(distances[:, -1])
            fig, ax = plt.subplots(figsize=(9, 3.8))
            ax.plot(np.arange(1, N + 1), kth_distances,
                    color=PINK_DARK, linewidth=1.8)
            ax.axhline(2.0, color="#8C789C", linestyle="--", label="eps = 2.0")
            ax.set_xlabel("Объекты, отсортированные по расстоянию")
            ax.set_ylabel("Расстояние до 5-го соседа")
            ax.legend()
            ax.grid(alpha=0.2)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.markdown(
                "У большого числа объектов расстояние до 5-го соседа равно нулю. "
                "Это связано с повторяющимися профилями (293 дубликата), поэтому "
                "излом на графике выражен слабо."
            )

            st.markdown("#### Сравнение параметров DBSCAN")
            eps_values = [1.2, 1.5, 1.8, 2.0, 2.2, 2.5]
            min_samples_values = [3, 5, 8]
            rows = []
            for ms in min_samples_values:
                for ep in eps_values:
                    raw = DBSCAN(eps=ep, min_samples=ms).fit_predict(X)
                    k = len(set(raw) - {-1})
                    noise_pct = (raw == -1).mean() * 100
                    score = silhouette_value(X, raw)
                    rows.append({
                        "eps": ep,
                        "min_samples": ms,
                        "Кластеров": k,
                        "Шум": int((raw == -1).sum()),
                        "Шум, %": noise_pct,
                        "Silhouette (без шума)": score,
                    })
            db_table = pd.DataFrame(rows)
            st.dataframe(db_table.round(3), use_container_width=True, column_config={"Шум, %": st.column_config.NumberColumn(format="%.1f")})
            st.markdown(
                "Выбрано **eps=2.0** и **min_samples=5**: сохраняются 4 группы, "
                "при этом шум составляет небольшую долю выборки. "
                "При min_samples=8 шумовых объектов больше; eps=2.2 дает "
                "похожую структуру, но выбран более строгий радиус 2.0."
            )

    with sub_clusters:
        st.subheader("Распределение объектов")
        n_clusters = len(set(labels) - {-1})
        noise_count = int((np.asarray(labels) == -1).sum())
        sil = silhouette_value(X, labels)
        c1, c2, c3 = st.columns(3)
        c1.metric("Кластеров", n_clusters)
        c2.metric(
            "Silhouette Score",
            f"{sil:.3f}" if np.isfinite(sil) else "—",
            help=(
                "Для DBSCAN Silhouette рассчитывается только по объектам, "
                "которые не отнесены к шуму."
                if algo == "DBSCAN" else None
            ),
        )
        c3.metric("Шумовые объекты", f"{noise_count} ({noise_count / N:.1%})")

        fig = pca_plot(X, labels, algo, selected_model.cluster_centers_ if selected_model else None)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            f"PC1 объясняет {explained[0]:.1%}, PC2 – {explained[1]:.1%}; "
            f"вместе **{explained.sum():.1%}** дисперсии. PCA используется для "
            "двумерной визуализации, метрики рассчитываются в исходном "
            "пространстве стандартизированных признаков."
        )

        summary = cluster_summary(df, labels, X)
        summary["Средний Silhouette"] = summary["Средний Silhouette"].apply(
            lambda x: f"{x:.3f}" if pd.notna(x) else "—"
        )
        st.markdown("#### Размеры кластеров и средний Silhouette")
        st.dataframe(
            summary,
            use_container_width=True,
            column_config={
                "Доля, %": st.column_config.NumberColumn(format="%.1f"),
                "Средний Silhouette": st.column_config.Column(),
            },
        )
        if algo == "DBSCAN":
            st.caption("Для DBSCAN Silhouette рассчитан по нешумовым объектам.")


    with sub_profiles:
        st.subheader("Содержательная интерпретация кластеров")
        profile = get_cluster_profile(df, labels)
        profile_names = {
            int(cluster_id): cluster_name(profile.loc[cluster_id])
            for cluster_id in profile.index
        }
        sizes = pd.Series(labels).value_counts()
        profile_rows = []
        for cluster_id, row in profile.iterrows():
            name = profile_names[int(cluster_id)]
            motive_cols = MOTIVES[name]
            profile_rows.append({
                "Кластер": int(cluster_id),
                "Название": name,
                "Преобладающие мотивы": ", ".join(motive_cols),
                "Размер": int(sizes.loc[cluster_id]),
                "Доля, %": sizes.loc[cluster_id] / N * 100,
            })
        if -1 in sizes.index:
            profile_rows.append({
                "Кластер": "Шум",
                "Название": "Шумовые наблюдения",
                "Преобладающие мотивы": "—",
                "Размер": int(sizes.loc[-1]),
                "Доля, %": sizes.loc[-1] / N * 100,
            })
        profile_table = pd.DataFrame(profile_rows)
        st.dataframe(
            profile_table,
            use_container_width=True,
            column_config={"Доля, %": st.column_config.NumberColumn(format="%.1f")},
        )

        fig, ax = plt.subplots(figsize=(9, 4.8))
        view = profile.copy()
        view.index = [f"{i} {profile_names[i]}" for i in view.index]
        if algo == "DBSCAN" and np.any(np.asarray(labels) == -1):
            noise_profile = df.loc[np.asarray(labels) == -1, features].mean()
            view.loc["Шум"] = noise_profile
        sns.heatmap(
            view, annot=True, fmt=".2f", cmap="RdPu",
            linewidths=0.4, ax=ax,
        )
        ax.set_title("Средние оценки мотивов по кластерам")
        ax.set_xlabel("Мотив")
        ax.set_ylabel("Кластер")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.markdown("#### Краткая характеристика сегментов")
        for cluster_id, row in profile.iterrows():
            name = cluster_name(row)
            cols = MOTIVES[name]
            strongest = row[cols].mean()
            st.markdown(
                f"**Кластер {cluster_id}: {name.lower()}**  \n"
                f"Выделяются **{', '.join(cols)}**: {MOTIVE_DESCRIPTIONS[name]} "
                f"(среднее по группе мотивов: {strongest:.2f}).  \n"
                f"{MOTIVE_RECOMMENDATIONS[name]}"
            )
        if algo == "DBSCAN":
            st.markdown(
                "**Шумовые наблюдения.** Шумовые наблюдения не образуют отдельного "
                "выраженного сегмента, поскольку не обладают достаточной плотностью "
                "для отнесения к одному из кластеров. При этом для них характерны "
                "относительно высокие оценки мотивов, связанных со здоровьем "
                "(V9-V11), однако остальные мотивы не демонстрируют четкой выраженности."
            )


# 3. СРАВНЕНИЕ
with section_compare:
    st.subheader("Сравнение алгоритмов")
    compare_rows = []
    for name, lab in LABELS.items():
        sil, dbi, chi = metric_table(X, lab)
        non_noise = np.asarray(lab) != -1
        counts = pd.Series(lab[non_noise]).value_counts()
        compare_rows.append({
            "Алгоритм": name,
            "Кластеров": len(counts),
            "Размеры кластеров": ", ".join(str(int(v)) for v in sorted(counts.values)),
            "Шум, %": (1 - non_noise.mean()) * 100,
            "Silhouette*": sil,
            "Davies-Bouldin": dbi,
            "Calinski-Harabasz": round(chi, 2),
        })
    comparison = pd.DataFrame(compare_rows)
    st.dataframe(
        comparison.round(3),
        use_container_width=True,
        column_config={"Шум, %": st.column_config.NumberColumn(format="%.1f")},
    )
    st.caption(
        r"\* Для DBSCAN Silhouette, Davies-Bouldin и Calinski-Harabasz рассчитаны "
        "только по объектам, которые не отнесены к шуму. Поэтому показатели "
        "DBSCAN следует интерпретировать с учетом исключения шумовых наблюдений."
    )

    st.subheader("Сходство разбиений")
    pair_rows = []
    pairs = [
        ("Иерархический Ward", "K-means"),
        ("Иерархический Ward", "DBSCAN"),
        ("K-means", "DBSCAN"),
    ]
    for first, second in pairs:
        la = np.asarray(LABELS[first])
        lb = np.asarray(LABELS[second])
        if "DBSCAN" in (first, second):
            common = (la != -1) & (lb != -1)
            la, lb = la[common], lb[common]
        pair_rows.append({
            "Пара алгоритмов": f"{first} — {second}",
            "ARI": adjusted_rand_score(la, lb),
            "NMI": normalized_mutual_info_score(la, lb),
        })
    st.dataframe(pd.DataFrame(pair_rows).round(3), use_container_width=True)
    st.caption(
        "Для пар с DBSCAN ARI и NMI рассчитаны только на объектах, "
        "которые DBSCAN не отнес к шуму. ARI и NMI не зависят от условной "
        "нумерации кластеров."
    )

    st.subheader("Итог")
    st.write(
        "Все три метода выделяют четыре содержательно интерпретируемые группы. "
        "Ward и K-means дают одинаковый Silhouette (0.732), а DBSCAN – 0.742 "
        "при исключении шести шумовых наблюдений. При выборе итогового решения "
        "важно учитывать не только метрики, но и долю исключенных объектов, "
        "размеры и интерпретируемость кластеров."
    )
