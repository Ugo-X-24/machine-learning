"""
Shop Customer Grouping - single-file project.

Run:   pip install streamlit pandas scikit-learn plotly
       streamlit run shop_customer_grouping.py

Put shop_customers.csv in the same folder (if it is missing, a sample dataset is generated).
You can add, edit and delete customers live, change the grouping settings, or upload your own CSV.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

DATA_FILE = Path(__file__).with_name("shop_customers.csv")
ID_COL = "customer_id"


# ----------------------------- data -----------------------------
def make_sample_data(seed: int = 42) -> pd.DataFrame:
    """Synthetic shop customers: 300 rows drawn from 5 hidden groups."""
    rng = np.random.default_rng(seed)
    # (n, age, income_k, spending, visits/month, basket value, loyalty years) as (mean, sd)
    profiles = [
        (60, (24, 4), (30, 6), (78, 8), (6, 1.5), (38, 8), (1.5, 1)),
        (60, (45, 6), (88, 10), (80, 8), (4, 1.2), (140, 25), (6, 2)),
        (60, (50, 8), (85, 10), (22, 8), (1.5, .8), (55, 15), (4, 2)),
        (60, (30, 6), (28, 6), (25, 8), (1.2, .7), (22, 6), (1, .8)),
        (60, (40, 8), (55, 8), (50, 8), (3, 1), (75, 15), (5, 2.5)),
    ]
    parts = [pd.DataFrame({
        "age": rng.normal(*a, n).clip(18, 75).round(),
        "annual_income_k": rng.normal(*i, n).clip(10, 150).round(1),
        "spending_score": rng.normal(*s, n).clip(1, 100).round(),
        "visits_per_month": rng.normal(*v, n).clip(0, 15).round(1),
        "avg_basket_value": rng.normal(*b, n).clip(5, 300).round(2),
        "loyalty_years": rng.normal(*l, n).clip(0, 15).round(1),
    }) for n, a, i, s, v, b, l in profiles]
    df = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=1).reset_index(drop=True)
    df.insert(0, ID_COL, [f"C{i:04d}" for i in range(1, len(df) + 1)])
    df.insert(2, "gender", rng.choice(["Female", "Male"], len(df)))
    return df


def load_default() -> pd.DataFrame:
    return pd.read_csv(DATA_FILE) if DATA_FILE.exists() else make_sample_data()


def numeric_columns(df):
    return [c for c in df.select_dtypes(include="number").columns if c != ID_COL]


def next_customer_id(df) -> str:
    nums = pd.to_numeric(df[ID_COL].astype(str).str.extract(r"(\d+)$")[0], errors="coerce").dropna()
    return f"C{int(nums.max()) + 1 if len(nums) else 1:04d}"


# ----------------------------- clustering -----------------------------
def prepare(df, features):
    out = df.copy()
    for f in features:
        out[f] = pd.to_numeric(out[f], errors="coerce")
    return out.dropna(subset=features).reset_index(drop=True)


def fit_groups(df, features, k, scale=True, seed=42):
    data = prepare(df, features)
    if len(data) <= k:
        raise ValueError(f"Need more customers ({len(data)}) than groups ({k}).")
    X = data[features].to_numpy(float)
    scaler = StandardScaler().fit(X) if scale else None
    model = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(scaler.transform(X) if scaler else X)
    data["segment"] = model.labels_
    return data, model, scaler


def predict_group(row, features, model, scaler) -> int:
    x = np.array([[float(row[f]) for f in features]])
    return int(model.predict(scaler.transform(x) if scaler else x)[0])


def suggest_k(df, features, scale=True, k_max=10, seed=42):
    data = prepare(df, features)
    X = data[features].to_numpy(float)
    X = StandardScaler().fit_transform(X) if scale else X
    rows = []
    for k in range(2, min(k_max, len(data) - 1) + 1):
        m = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        rows.append({"k": k, "inertia": m.inertia_, "silhouette": silhouette_score(X, m.labels_)})
    return pd.DataFrame(rows)


def profile_groups(seg_df, features):
    g = seg_df.groupby("segment")
    out = g[features].mean().round(2)
    out.insert(0, "customers", g.size())
    out.insert(1, "share_%", (g.size() / len(seg_df) * 100).round(1))
    return out


def name_groups(prof, features) -> dict:
    names, seen = {}, {}
    use_names = {"annual_income_k", "spending_score"} <= set(features)
    for seg, r in prof.iterrows():
        if use_names:
            hi_i = r["annual_income_k"] >= prof["annual_income_k"].median()
            hi_s = r["spending_score"] >= prof["spending_score"].median()
            n = {(1, 1): "Big spenders", (1, 0): "Careful wealthy",
                 (0, 1): "Enthusiastic shoppers", (0, 0): "Budget / occasional"}[(int(hi_i), int(hi_s))]
        else:
            n = f"Group {seg + 1}"
        seen[n] = seen.get(n, 0) + 1
        names[seg] = n if seen[n] == 1 else f"{n} #{seen[n]}"
    return names


def plot_coords(seg_df, features, scale=True):
    X = seg_df[features].to_numpy(float)
    if len(features) == 2:
        return pd.DataFrame({"x": X[:, 0], "y": X[:, 1]}, index=seg_df.index)
    if len(features) == 1:
        return pd.DataFrame({"x": X[:, 0], "y": 0.0}, index=seg_df.index)
    X = StandardScaler().fit_transform(X) if scale else X
    p = PCA(n_components=2).fit_transform(X)
    return pd.DataFrame({"x": p[:, 0], "y": p[:, 1]}, index=seg_df.index)


# ----------------------------- app -----------------------------
def main():
    import plotly.express as px
    import streamlit as st

    st.set_page_config(page_title="Shop Customer Grouping", layout="wide")
    st.title("🛍️ Shop Customer Grouping")
    st.caption("Add, edit or delete customers, tune the settings, and watch the groups update.")

    if "df" not in st.session_state:
        st.session_state.df = load_default()

    with st.sidebar:
        st.header("1 · Data")
        up = st.file_uploader("Upload your own CSV", type="csv")
        if up is not None and st.session_state.get("loaded") != up.name:
            st.session_state.df, st.session_state.loaded = pd.read_csv(up), up.name
        if st.button("Reset to sample dataset"):
            st.session_state.df = load_default()
            st.session_state.pop("loaded", None)
            st.rerun()

    df = st.session_state.df
    if ID_COL not in df.columns:
        df.insert(0, ID_COL, [f"C{i:04d}" for i in range(1, len(df) + 1)])
    num_cols = numeric_columns(df)

    with st.sidebar:
        st.header("2 · Grouping settings")
        default = [c for c in ("annual_income_k", "spending_score") if c in num_cols] or num_cols[:2]
        features = st.multiselect("Features to group by", num_cols, default=default)
        scale = st.checkbox("Standardise features (recommended)", value=True)
        k = st.slider("Number of groups (k)", 2, 10, 5)

    if not features:
        st.warning("Pick at least one feature in the sidebar.")
        st.stop()
    try:
        seg_df, model, scaler = fit_groups(df, features, k, scale)
    except ValueError as e:
        st.error(str(e))
        st.stop()

    prof = profile_groups(seg_df, features)
    names = name_groups(prof, features)
    seg_df["group"] = seg_df["segment"].map(names)
    prof.insert(0, "group", prof.index.map(names))

    t_groups, t_edit, t_add, t_k = st.tabs(["📊 Groups", "✏️ Edit data", "➕ Add customer", "🎯 Choose k"])

    with t_groups:
        plot = seg_df.join(plot_coords(seg_df, features, scale))
        xl, yl = features if len(features) == 2 else ("Component 1", "Component 2")
        st.plotly_chart(px.scatter(plot, x="x", y="y", color="group", labels={"x": xl, "y": yl},
                                   hover_data=[ID_COL] + features, height=520), use_container_width=True)
        st.subheader("Group profiles")
        st.dataframe(prof.set_index("group"), use_container_width=True)
        st.download_button("⬇️ Download customers with groups (CSV)",
                           seg_df.drop(columns="segment").to_csv(index=False), "customers_grouped.csv")

    with t_edit:
        st.write("Edit cells, add rows at the bottom, or select rows and press Delete, then **Apply changes**.")
        with st.form("edit_form"):
            edited = st.data_editor(df, num_rows="dynamic", use_container_width=True)
            if st.form_submit_button("Apply changes"):
                st.session_state.df = edited.reset_index(drop=True)
                st.rerun()
        st.download_button("⬇️ Download current data (CSV)", df.to_csv(index=False), "shop_customers_updated.csv")

    with t_add:
        st.write("Enter one customer, preview their group, then save.")
        with st.form("add_form"):
            cols, new = st.columns(3), {}
            for i, c in enumerate(num_cols):
                new[c] = cols[i % 3].number_input(c, value=float(df[c].median()) if df[c].notna().any() else 0.0)
            for c in [c for c in df.columns if c not in num_cols and c != ID_COL]:
                opts = sorted(df[c].dropna().astype(str).unique())
                new[c] = st.selectbox(c, opts) if 0 < len(opts) <= 15 else st.text_input(c)
            b1, b2 = st.columns(2)
            preview, save = b1.form_submit_button("Preview group"), b2.form_submit_button("Save customer")
        if preview or save:
            st.info(f"This customer belongs to: **{names[predict_group(new, features, model, scaler)]}**")
        if save:
            new[ID_COL] = next_customer_id(df)
            st.session_state.df = pd.concat([df, pd.DataFrame([new])], ignore_index=True)[df.columns]
            st.rerun()

    with t_k:
        st.write("Higher **silhouette** means better-separated groups; look for the 'elbow' in inertia.")
        sk = suggest_k(df, features, scale)
        st.success(f"Best silhouette score at k = {int(sk.loc[sk['silhouette'].idxmax(), 'k'])}")
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.line(sk, x="k", y="inertia", markers=True, title="Elbow (inertia)"), use_container_width=True)
        c2.plotly_chart(px.line(sk, x="k", y="silhouette", markers=True, title="Silhouette"), use_container_width=True)


if __name__ == "__main__":
    main()
