import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sqlite3
from io import BytesIO


st.set_page_config(page_title="Unified Cleaning + Analytics", layout="wide")
st.title("📊 Unified Data Cleaning and Student Analytics")


def assign_grade(avg):
    if avg == 0:
        return "Missing Mark"
    if avg >= 80:
        return "Distinction"
    if avg >= 60:
        return "Proficient"
    if avg >= 40:
        return "Pass"
    return "Fail"


def detect_subject_columns(df):
    ignored = {"id", "name", "admission", "index", "age", "gender", "class", "grade", "rank"}
    subject_cols = []
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            if any(token in col.lower() for token in ignored):
                continue
            subject_cols.append(col)
    return subject_cols


def calculate_change_report(before_df, after_df):
    rows_before = len(before_df)
    rows_after = len(after_df)
    missing_before = int(before_df.isnull().sum().sum())
    missing_after = int(after_df.isnull().sum().sum())
    duplicates_before = int(before_df.duplicated().sum())
    duplicates_after = int(after_df.duplicated().sum())

    common_cols = [col for col in before_df.columns if col in after_df.columns]
    aligned_before = before_df[common_cols].astype(str).reset_index(drop=True)
    aligned_after = after_df[common_cols].astype(str).reset_index(drop=True)

    min_len = min(len(aligned_before), len(aligned_after))
    aligned_before = aligned_before.head(min_len).fillna("__NA__")
    aligned_after = aligned_after.head(min_len).fillna("__NA__")

    changed_cells = int((aligned_before != aligned_after).sum().sum())
    return {
        "rows_removed": rows_before - rows_after,
        "missing_fixed": missing_before - missing_after,
        "duplicates_removed": duplicates_before - duplicates_after,
        "changed_cells": changed_cells,
    }


def apply_standard_cleaning(input_df, options, protected_columns):
    cleaned = input_df.copy()

    if options.get("remove_dups"):
        cleaned = cleaned.drop_duplicates()

    if options.get("remove_dups_id") and len(cleaned.columns) > 0:
        cleaned = cleaned.drop_duplicates(subset=[cleaned.columns[0]])

    if options.get("drop_missing_admission") and "admission" in cleaned.columns:
        cleaned = cleaned.dropna(subset=["admission"])
        cleaned = cleaned.drop_duplicates(subset=["admission"])

    if options.get("fix_invalid"):
        num_cols = cleaned.select_dtypes(include=np.number).columns
        for col in num_cols:
            if col not in protected_columns:
                cleaned[col] = cleaned[col].apply(
                    lambda x: x if pd.isna(x) or (0 <= x <= 100) else np.nan
                )

    if options.get("fill_missing"):
        num_cols = cleaned.select_dtypes(include=np.number).columns
        cat_cols = cleaned.select_dtypes(include="object").columns
        for col in num_cols:
            if col not in protected_columns:
                cleaned[col] = cleaned[col].fillna(cleaned[col].mean())
        for col in cat_cols:
            if col in protected_columns:
                continue
            if not cleaned[col].mode().empty:
                cleaned[col] = cleaned[col].fillna(cleaned[col].mode()[0])
            else:
                cleaned[col] = cleaned[col].fillna("Unknown")

    if options.get("clean_text"):
        for col in cleaned.select_dtypes(include="object").columns:
            if col not in protected_columns:
                cleaned[col] = cleaned[col].astype(str).str.strip().str.title()

    if options.get("fix_dates"):
        for col in cleaned.columns:
            if "date" in col.lower():
                cleaned[col] = pd.to_datetime(cleaned[col], errors="coerce")
                cleaned[col] = cleaned[col].ffill().dt.strftime("%Y-%m-%d")

    if options.get("round_numeric"):
        decimal_places = int(options.get("decimal_places", 1))
        num_cols = cleaned.select_dtypes(include=np.number).columns
        for col in num_cols:
            if col not in protected_columns:
                cleaned[col] = cleaned[col].round(decimal_places)

    return cleaned


def read_uploaded_file(uploaded_file):
    if uploaded_file.name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if uploaded_file.name.endswith(".xlsx"):
        return pd.read_excel(uploaded_file)
    if uploaded_file.name.endswith(".json"):
        return pd.read_json(uploaded_file)
    raise ValueError("Unsupported file type")


if "raw_df" not in st.session_state:
    st.session_state.raw_df = None
if "cleaned_df" not in st.session_state:
    st.session_state.cleaned_df = None


conn = sqlite3.connect("students.db", check_same_thread=False)
cursor = conn.cursor()
cursor.execute(
    """
    CREATE TABLE IF NOT EXISTS student_data (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        dataset_name TEXT,
        data TEXT
    )
    """
)
conn.commit()

tab1, tab2, tab3 = st.tabs(["🧹 Clean Data", "📊 Analytics Dashboard", "🗂 Database"])

with tab1:
    st.subheader("Upload and Clean Dataset")
    uploaded_file = st.file_uploader("Upload CSV / Excel / JSON", type=["csv", "xlsx", "json"])

    if uploaded_file is not None:
        try:
            st.session_state.raw_df = read_uploaded_file(uploaded_file)
            st.session_state.cleaned_df = None
            st.success("File loaded. Set cleaning options below.")
        except Exception as exc:
            st.error(f"File error: {exc}")

    if st.session_state.raw_df is None:
        st.info("Upload a dataset to start cleaning and analysis.")
    else:
        raw_df = st.session_state.raw_df
        st.write("Raw data preview")
        st.dataframe(raw_df, use_container_width=True)

        protected_cols = ["admission"]
        remove_dups = st.checkbox("Remove All Duplicates")
        remove_dups_id = st.checkbox("Remove Duplicates by First Column")
        fix_invalid = st.checkbox("Fix Invalid Numeric Values (0-100)")
        fill_missing = st.checkbox("Fill Missing Values (Mean/Mode)")
        clean_text = st.checkbox("Clean Text Columns")
        fix_dates = st.checkbox("Fix Date Columns")
        drop_missing_admission = st.checkbox("Drop rows where Admission is missing")
        round_numeric = st.checkbox("Round Numeric Columns")
        decimal_places = st.number_input(
            "Decimal places", min_value=0, max_value=6, value=1, step=1, disabled=not round_numeric
        )

        clean_options = {
            "remove_dups": remove_dups,
            "remove_dups_id": remove_dups_id,
            "fix_invalid": fix_invalid,
            "fill_missing": fill_missing,
            "clean_text": clean_text,
            "fix_dates": fix_dates,
            "drop_missing_admission": drop_missing_admission,
            "round_numeric": round_numeric,
            "decimal_places": int(decimal_places),
        }

        cleaned_df = apply_standard_cleaning(raw_df, clean_options, protected_cols)
        st.session_state.cleaned_df = cleaned_df

        st.write("Cleaned data preview")
        st.dataframe(cleaned_df, use_container_width=True)

        report = calculate_change_report(raw_df, cleaned_df)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows Removed", report["rows_removed"])
        c2.metric("Missing Fixed", report["missing_fixed"])
        c3.metric("Duplicates Removed", report["duplicates_removed"])
        c4.metric("Changed Cells", report["changed_cells"])

        st.download_button(
            "Download Cleaned CSV",
            cleaned_df.to_csv(index=False).encode("utf-8"),
            "cleaned_data.csv",
            "text/csv",
        )

with tab2:
    st.subheader("Students Performance Dashboard")
    source_df = st.session_state.cleaned_df if st.session_state.cleaned_df is not None else st.session_state.raw_df

    if source_df is None:
        st.info("Upload data in the Clean Data tab first.")
    else:
        subject_cols = detect_subject_columns(source_df)
        if not subject_cols:
            st.error("No subject columns detected for analytics.")
        else:
            df_processed = source_df.copy()
            df_processed["Average"] = df_processed[subject_cols].mean(axis=1)
            df_processed["Grade"] = df_processed["Average"].apply(assign_grade)
            df_processed["Rank"] = df_processed["Average"].rank(ascending=False, method="dense")

            filter_option = st.selectbox(
                "Filter", ["All", "In Order", "Failing", "Missing", "Top 3"]
            )
            if filter_option == "In Order":
                df_view = df_processed.sort_values(by="Average", ascending=False)
            elif filter_option == "Failing":
                df_view = df_processed[df_processed["Average"] < 40]
            elif filter_option == "Missing":
                df_view = df_processed[df_processed["Average"] == 0]
            elif filter_option == "Top 3":
                df_view = df_processed.nlargest(3, "Average")
            else:
                df_view = df_processed

            search = st.text_input("Search Student")
            if search:
                df_view = df_view[
                    df_view.astype(str).apply(lambda x: x.str.contains(search, case=False)).any(axis=1)
                ]

            st.dataframe(df_view, use_container_width=True)
            pass_rate = (df_processed["Average"] >= 40).mean() * 100
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Avg", f"{df_processed['Average'].mean():.2f}")
            col2.metric("Top", f"{df_processed['Average'].max():.2f}")
            col3.metric("Low", f"{df_processed['Average'].min():.2f}")
            col4.metric("Pass %", f"{pass_rate:.1f}%")

            fig, ax = plt.subplots()
            ax.bar(df_processed.index.astype(str), df_processed["Average"])
            ax.set_ylabel("Average")
            ax.set_xlabel("Student Index")
            st.pyplot(fig)
            plt.close(fig)

            subject_avg = df_processed[subject_cols].mean()
            top_student = df_processed.loc[df_processed["Average"].idxmax()]
            lowest_student = df_processed.loc[df_processed["Average"].idxmin()]
            failing_students = int((df_processed["Average"] < 40).sum())

            st.markdown(
                f"""
                **Class Overview**
                - Total Students: {len(df_processed)}
                - Class Average: {df_processed["Average"].mean():.2f}
                - Pass Rate: {pass_rate:.1f}%
                - Top Student: {top_student.get("Name", "N/A")} ({top_student["Average"]:.2f})
                - Lowest Student: {lowest_student.get("Name", "N/A")} ({lowest_student["Average"]:.2f})
                - Failing Students: {failing_students}
                - Best Subject: {subject_avg.idxmax()}
                - Weakest Subject: {subject_avg.idxmin()}
                """
            )

            dataset_name = st.text_input("Dataset Name", key="dataset_name_save")
            if st.button("Save to Database"):
                if dataset_name.strip():
                    payload = df_processed.to_json(orient="records")
                    cursor.execute(
                        "INSERT INTO student_data (dataset_name, data) VALUES (?, ?)",
                        (dataset_name.strip(), payload),
                    )
                    conn.commit()
                    st.success("Saved!")
                else:
                    st.warning("Enter dataset name")

            output = BytesIO()
            with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
                source_df.to_excel(writer, index=False, sheet_name="cleaned_or_raw")
                df_processed.to_excel(writer, index=False, sheet_name="analytics")
            output.seek(0)
            st.download_button("Download Excel Report", data=output, file_name="report.xlsx")

with tab3:
    st.subheader("Saved Datasets")
    cursor.execute("SELECT id, dataset_name FROM student_data ORDER BY id DESC")
    records = cursor.fetchall()

    if not records:
        st.info("No datasets saved yet.")
    else:
        options = {f"{name} (ID {record_id})": record_id for record_id, name in records}
        selected = st.selectbox("Select Dataset", list(options.keys()))
        selected_id = options[selected]

        cursor.execute("SELECT data FROM student_data WHERE id=?", (selected_id,))
        result = cursor.fetchone()
        df_db = pd.DataFrame()
        if result:
            try:
                df_db = pd.read_json(result[0], orient="records")
                st.dataframe(df_db, use_container_width=True)
            except Exception as exc:
                st.error(f"Load error: {exc}")

        col1, col2 = st.columns(2)
        col1.metric("Rows", df_db.shape[0])
        col2.metric("Columns", df_db.shape[1])

        d1, d2 = st.columns(2)
        with d1:
            if st.button("Delete Dataset"):
                cursor.execute("DELETE FROM student_data WHERE id=?", (selected_id,))
                conn.commit()
                st.success("Deleted")
                st.rerun()
        with d2:
            st.download_button(
                "Download CSV",
                df_db.to_csv(index=False),
                file_name=f"{selected}.csv",
            )