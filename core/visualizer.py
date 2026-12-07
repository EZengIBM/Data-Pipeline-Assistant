"""Interactive data visualizer module for Data Pipeline Assistant.

Provides automated data profiling charts, missing value analytics,
correlation matrices, and a no-code interactive chart studio.
"""

from typing import Optional
import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.express as px
    import plotly.graph_objects as go
    px.defaults.template = "plotly_white"
    px.defaults.color_discrete_sequence = ["#6366f1", "#ec4899", "#0ea5e9", "#f59e0b", "#10b981", "#8b5cf6"]
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False


def render_null_distribution_chart(df: pd.DataFrame):
    """Render a missing value analysis chart showing count and percentage per column."""
    if df is None or df.empty:
        st.info("No data available to analyze missing values.")
        return

    null_counts = df.isnull().sum()
    null_pct = (null_counts / len(df)) * 100
    null_df = pd.DataFrame({
        "Column": null_counts.index,
        "Missing Count": null_counts.values,
        "Missing (%)": null_pct.values.round(2)
    }).sort_values(by="Missing Count", ascending=False)

    dirty_cols = null_df[null_df["Missing Count"] > 0]
    clean_cols_count = len(null_df) - len(dirty_cols)

    st.caption(f"{len(dirty_cols)} of {len(df.columns)} columns have missing values · {int(null_counts.sum()):,} cells · {clean_cols_count} columns fully clean")

    if dirty_cols.empty:
        st.success("No missing values.")
        return

    if PLOTLY_AVAILABLE:
        fig = px.bar(
            dirty_cols,
            x="Column",
            y="Missing (%)",
            text="Missing Count",
            color="Missing (%)",
            color_continuous_scale=["#c7d2fe", "#6366f1", "#be185d"],
            template="plotly_white",
            labels={"Missing (%)": "Missing Rate (%)", "Column": "Column Name"},
            hover_data=["Missing Count", "Missing (%)"]
        )
        fig.update_traces(texttemplate="%{text} rows (%{y:.1f}%)", textposition="outside")
        fig.update_layout(
            height=380,
            margin=dict(l=20, r=20, t=40, b=30),
            xaxis_tickangle=-35,
            yaxis=dict(range=[0, max(100, float(dirty_cols["Missing (%)"].max()) * 1.15)])
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.bar_chart(dirty_cols.set_index("Column")["Missing (%)"])


def render_correlation_heatmap(df: pd.DataFrame):
    """Render a correlation heatmap for numerical features."""
    if df is None or df.empty:
        st.info("No data available for correlation analysis.")
        return

    num_df = df.select_dtypes(include=[np.number, "float", "int", "float64", "int64"])
    if num_df.shape[1] < 2:
        st.info("ℹ️ Correlation heatmap requires at least 2 numerical columns.")
        return

    corr = num_df.corr().round(2)

    if PLOTLY_AVAILABLE:
        fig = px.imshow(
            corr,
            text_auto=True,
            aspect="auto",
            color_continuous_scale=["#be185d", "#f5f3ff", "#4f46e5"],
            zmin=-1,
            zmax=1,
            title="Feature Correlation Matrix (Pearson)",
            labels=dict(color="Correlation")
        )
        fig.update_layout(height=420, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.dataframe(corr, use_container_width=True)


def render_distribution_insights(df: pd.DataFrame):
    """Render automated distribution analysis for numeric and categorical fields."""
    if df is None or df.empty:
        return

    all_cols = list(df.columns)
    num_cols = list(df.select_dtypes(include=[np.number, "float", "int", "float64", "int64"]).columns)
    cat_cols = [c for c in all_cols if c not in num_cols]

    tab_num, tab_cat = st.tabs(["🔢 Numerical Distributions", "🏷️ Categorical Frequencies"])

    with tab_num:
        if not num_cols:
            st.info("No numerical columns found in the dataset.")
        else:
            selected_num = st.selectbox("Select Numerical Feature", num_cols, key="viz_num_dist_col")
            col_d1, col_d2 = st.columns([2, 1])

            with col_d1:
                if PLOTLY_AVAILABLE:
                    fig = px.histogram(
                        df,
                        x=selected_num,
                        marginal="box",
                        title=f"Distribution & Outlier Box Plot: {selected_num}",
                        color_discrete_sequence=["#6366f1"],
                        opacity=0.85
                    )
                    fig.update_layout(height=360, margin=dict(l=20, r=20, t=40, b=20))
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.line_chart(df[selected_num])

            with col_d2:
                st.markdown(f"**Statistical Summary: `{selected_num}`**")
                stats = df[selected_num].describe().to_frame()
                st.dataframe(stats, use_container_width=True)

    with tab_cat:
        if not cat_cols:
            st.info("No categorical columns found in the dataset.")
        else:
            selected_cat = st.selectbox("Select Categorical Feature", cat_cols, key="viz_cat_dist_col")
            top_n = st.slider("Top Categories to Display", 5, 25, 10, key="viz_top_n_slider")

            counts = df[selected_cat].astype(str).value_counts().head(top_n).reset_index()
            counts.columns = [selected_cat, "Frequency"]

            if PLOTLY_AVAILABLE:
                fig = px.bar(
                    counts,
                    x=selected_cat,
                    y="Frequency",
                    color="Frequency",
                    color_continuous_scale=["#e0e7ff", "#4f46e5"],
                    title=f"Top {top_n} Frequencies in '{selected_cat}'"
                )
                fig.update_layout(height=360, margin=dict(l=20, r=20, t=40, b=20), xaxis_tickangle=-30)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.bar_chart(counts.set_index(selected_cat))


def render_interactive_chart_builder(df: pd.DataFrame):
    """No-code interactive chart studio for exploring datasets."""
    if df is None or df.empty:
        st.info("No data available to plot.")
        return


    all_cols = list(df.columns)
    num_cols = list(df.select_dtypes(include=[np.number, "float", "int", "float64", "int64"]).columns)

    # Start on something readable: a count per category when the data has one, rather than an ID against itself
    categorical = [c for c in all_cols if c not in num_cols and 2 <= df[c].nunique(dropna=True) <= 20]
    default_x = all_cols.index(categorical[0]) if categorical else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        chart_type = st.selectbox(
            "Chart Type",
            ["Bar Chart", "Scatter Plot", "Line Chart", "Histogram", "Box Plot", "Pie Chart", "Area Chart"],
            key="viz_studio_chart_type"
        )
    with c2:
        x_col = st.selectbox("X-Axis (Dimension)", all_cols, index=default_x, key="viz_studio_x")
    with c3:
        y_options = ["None (Count)"] + num_cols if chart_type not in ["Histogram", "Pie Chart"] else ["None"]
        y_col = st.selectbox("Y-Axis (Metric)", y_options, index=0 if categorical else (1 if len(y_options) > 1 else 0), key="viz_studio_y")
    with c4:
        color_options = ["None"] + all_cols
        color_col = st.selectbox("Color / Group By", color_options, index=0, key="viz_studio_color")

    color_arg = color_col if color_col != "None" else None
    y_arg = y_col if (y_col not in ["None", "None (Count)"]) else None

    if not PLOTLY_AVAILABLE:
        st.warning("Plotly is required for the full interactive visual studio.")
        return

    try:
        if chart_type == "Scatter Plot":
            if not y_arg:
                st.warning("⚠️ Please select a numerical Y-Axis for a Scatter Plot.")
                return
            fig = px.scatter(
                df,
                x=x_col,
                y=y_arg,
                color=color_arg,
                title=f"Scatter Plot: {x_col} vs {y_arg}",
                hover_data=all_cols[:5],
                opacity=0.8
            )

        elif chart_type == "Bar Chart":
            if y_arg:
                # Grouped / aggregated bar chart
                fig = px.bar(
                    df,
                    x=x_col,
                    y=y_arg,
                    color=color_arg,
                    title=f"Bar Chart: {y_arg} by {x_col}",
                    barmode="group"
                )
            else:
                counts = df[x_col].astype(str).value_counts().head(20).reset_index()
                counts.columns = [x_col, "Count"]
                fig = px.bar(
                    counts,
                    x=x_col,
                    y="Count",
                    color=x_col if color_arg else None,
                    title=f"Frequency Count of {x_col}"
                )

        elif chart_type == "Line Chart":
            if not y_arg:
                st.warning("⚠️ Please select a numerical Y-Axis for a Line Chart.")
                return
            fig = px.line(
                df,
                x=x_col,
                y=y_arg,
                color=color_arg,
                markers=True,
                title=f"Trend Line: {y_arg} over {x_col}"
            )

        elif chart_type == "Histogram":
            fig = px.histogram(
                df,
                x=x_col,
                color=color_arg,
                marginal="box",
                title=f"Histogram of {x_col}",
                barmode="overlay",
                opacity=0.75
            )

        elif chart_type == "Box Plot":
            fig = px.box(
                df,
                x=x_col if x_col != y_arg else None,
                y=y_arg or x_col,
                color=color_arg,
                title=f"Box Plot: {y_arg or x_col}"
            )

        elif chart_type == "Pie Chart":
            counts = df[x_col].astype(str).value_counts().head(10).reset_index()
            counts.columns = [x_col, "Count"]
            fig = px.pie(
                counts,
                names=x_col,
                values="Count",
                title=f"Distribution Share: Top 10 `{x_col}`",
                hole=0.3
            )

        elif chart_type == "Area Chart":
            if not y_arg:
                st.warning("⚠️ Please select a numerical Y-Axis for an Area Chart.")
                return
            fig = px.area(
                df,
                x=x_col,
                y=y_arg,
                color=color_arg,
                title=f"Area Chart: {y_arg} by {x_col}"
            )

        fig.update_layout(height=480, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.error(f"Could not render visual: {e}")
