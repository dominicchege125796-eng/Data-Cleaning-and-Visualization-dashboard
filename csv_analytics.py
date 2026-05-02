import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import os
import zipfile
from io import BytesIO
import plotly.express as px



st.set_page_config(page_title="Smart Data Cleaning Dashboard", layout="wide")

st.title("Smart Data Cleaning Dashboard")

NULL_LIKE_VALUES = [
    "",
    " ",
    "na",
    "n/a",
    "null",
    "none",
    "nil",
    "nan",
    "missing",
    "unknown",
    "?",
    "-",
    "--",
]

KEY_COLUMN_ALIASES = {
    "admission": {"admission"},
    "name": {"name", "studentname", "full name", "fullname"},
    "id": {"id", "studentid", "student id"},
    "registration_number": {
        "registration number",
        "registration_number",
        "registrationnumber",
        "reg no",
        "reg_no",
        "regno",
    },
}


def normalize_col_name(col_name):
    return "".join(ch for ch in str(col_name).lower().strip() if ch.isalnum())


def get_matching_key_columns(columns):
    normalized_to_original = {normalize_col_name(c): c for c in columns}
    matched = []
    for alias_values in KEY_COLUMN_ALIASES.values():
        for alias in alias_values:
            normalized_alias = normalize_col_name(alias)
            if normalized_alias in normalized_to_original:
                matched.append(normalized_to_original[normalized_alias])
                break
    return matched


def duplicate_mask_by_key_columns(df, key_columns):
    if not key_columns:
        return pd.Series(False, index=df.index)
    dup_mask = pd.Series(False, index=df.index)
    for col in key_columns:
        dup_mask = dup_mask | (df[col].notna() & df.duplicated(subset=[col], keep=False))
    return dup_mask


def safe_series_mode(series):
    mode_values = series.dropna().mode()
    return mode_values.iloc[0] if not mode_values.empty else None


def load_csv_flexible(uploaded_file):
    read_attempts = [
        {"sep": None, "engine": "python", "encoding": "utf-8-sig"},
        {"sep": ",", "engine": "python", "encoding": "utf-8-sig"},
        {"sep": ";", "engine": "python", "encoding": "utf-8-sig"},
        {"sep": "\t", "engine": "python", "encoding": "utf-8-sig"},
        {"sep": None, "engine": "python", "encoding": "latin1"},
    ]
    last_error = None
    for args in read_attempts:
        uploaded_file.seek(0)
        try:
            return pd.read_csv(
                uploaded_file,
                keep_default_na=True,
                na_values=NULL_LIKE_VALUES,
                **args,
            )
        except Exception as exc:
            last_error = exc
    raise ValueError(f"Could not parse CSV. Last error: {last_error}")


def normalize_nulls(df):
    normalized = df.copy()
    for col in normalized.columns:
        if pd.api.types.is_object_dtype(normalized[col]) or pd.api.types.is_string_dtype(
            normalized[col]
        ):
            normalized[col] = normalized[col].replace(r"^\s*$", np.nan, regex=True)
            normalized[col] = normalized[col].replace(NULL_LIKE_VALUES, np.nan)
    return normalized


def detect_subject_mark_columns(df):
    """Heuristic detection of subject/marks columns from numeric columns."""
    numeric_cols = list(df.select_dtypes(include=np.number).columns)
    excluded_tokens = {
        "id",
        "admission",
        "registration",
        "phone",
        "mobile",
        "contact",
        "year",
        "age",
        "zip",
        "postal",
    }
    subject_cols = []
    for col in numeric_cols:
        col_norm = normalize_col_name(col)
        if any(token in col_norm for token in excluded_tokens):
            continue
        subject_cols.append(col)
    return subject_cols


def get_name_like_column(df):
    """Pick a likely display name column for student-level charts."""
    candidates = ["name", "studentname", "full name", "fullname"]
    normalized_to_original = {normalize_col_name(c): c for c in df.columns}
    for c in candidates:
        if normalize_col_name(c) in normalized_to_original:
            return normalized_to_original[normalize_col_name(c)]
    return None


def calculate_change_report(before_df, after_df):
    """Build an easy-to-read before/after cleaning report."""
    rows_before = len(before_df)
    rows_after = len(after_df)
    rows_removed = rows_before - rows_after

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

    per_col_changes = []
    total_changed_cells = 0

    for col in common_cols:
        changed = int((aligned_before[col] != aligned_after[col]).sum())
        total_changed_cells += changed
        per_col_changes.append({"Column": col, "Changed Cells": changed})

    changes_df = pd.DataFrame(per_col_changes).sort_values(
        by="Changed Cells", ascending=False
    )

    return {
        "rows_before": rows_before,
        "rows_after": rows_after,
        "rows_removed": rows_removed,
        "missing_before": missing_before,
        "missing_after": missing_after,
        "duplicates_before": duplicates_before,
        "duplicates_after": duplicates_after,
        "total_changed_cells": total_changed_cells,
        "column_changes": changes_df,
    }


def apply_standard_cleaning(input_df, options, protected_columns):
    """Apply the main cleaning pipeline and return cleaned DataFrame."""
    cleaned = input_df.copy()

    if options.get("remove_dups"):
        cleaned = cleaned.drop_duplicates()

    key_columns = get_matching_key_columns(cleaned.columns)
    if options.get("remove_dups_id") and key_columns:
        cleaned = cleaned.drop_duplicates(subset=key_columns)

    admission_cols = [c for c in cleaned.columns if c.lower() == "admission"]
    if options.get("drop_missing_admission") and admission_cols:
        admission_col = admission_cols[0]
        cleaned = cleaned.dropna(subset=[admission_col])
        cleaned = cleaned.drop_duplicates(subset=[admission_col])

    if options.get("fix_invalid"):
        num_cols = cleaned.select_dtypes(include=np.number).columns
        for col in num_cols:
            if col.lower() not in protected_columns:
                cleaned[col] = cleaned[col].apply(
                    lambda x: x if pd.isna(x) or (0 <= x <= 100) else np.nan
                )

    if options.get("fill_missing"):
        num_cols = cleaned.select_dtypes(include=np.number).columns
        cat_cols = cleaned.select_dtypes(include=["object", "string"]).columns

        for col in num_cols:
            if col.lower() in protected_columns:
                continue
            if cleaned[col].notna().any():
                cleaned[col] = cleaned[col].fillna(cleaned[col].mean())

        for col in cat_cols:
            if col.lower() in protected_columns:
                continue
            mode_val = safe_series_mode(cleaned[col])
            if mode_val is None:
                cleaned[col] = cleaned[col].fillna("Unknown")
            else:
                cleaned[col] = cleaned[col].fillna(mode_val)

    if options.get("clean_text"):
        for col in cleaned.select_dtypes(include=["object", "string"]).columns:
            if col.lower() in protected_columns:
                continue
            cleaned[col] = cleaned[col].map(
                lambda x: x.strip().title() if isinstance(x, str) else x
            )

    if options.get("fix_dates"):
        for col in cleaned.columns:
            if "date" in col.lower():
                cleaned[col] = pd.to_datetime(cleaned[col], errors="coerce")
                cleaned[col] = cleaned[col].ffill()
                cleaned[col] = cleaned[col].dt.strftime("%Y-%m-%d")

    if options.get("round_numeric"):
        decimal_places = int(options.get("decimal_places", 1))
        num_cols = cleaned.select_dtypes(include=np.number).columns
        for col in num_cols:
            if col.lower() not in protected_columns:
                cleaned[col] = cleaned[col].round(decimal_places)

    return cleaned

# ---------------- SESSION STATE ----------------
if "page" not in st.session_state:
    st.session_state.page = "home"

if "df" not in st.session_state:
    st.session_state.df = None

if "cleaned_df" not in st.session_state:
    st.session_state.cleaned_df = None

if "source_file_name" not in st.session_state:
    st.session_state.source_file_name = "cleaned_data.csv"

if "cleaned_file_name" not in st.session_state:
    st.session_state.cleaned_file_name = "cleaned_data.csv"

if "last_upload_token" not in st.session_state:
    st.session_state.last_upload_token = None

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    current_upload_token = f"{uploaded_file.name}:{uploaded_file.size}"
    if current_upload_token != st.session_state.last_upload_token:
        try:
            loaded_df = load_csv_flexible(uploaded_file)
            loaded_df = normalize_nulls(loaded_df)
            st.session_state.df = loaded_df
            st.session_state.cleaned_df = None
            st.session_state.source_file_name = uploaded_file.name
            base_name = os.path.splitext(uploaded_file.name)[0]
            st.session_state.cleaned_file_name = f"{base_name}_cleaned.csv"
            st.session_state.last_upload_token = current_upload_token
        except Exception as exc:
            st.error(f"Unable to read this CSV format: {exc}")
            st.stop()


df = st.session_state.df

# ---------------- EMPTY STATE ----------------
if df is None:
    st.info(" Upload a CSV file to begin")

    st.subheader("What this app does")
    st.write("""
    - Detects missing values
    - Finds zero values
    - Identifies duplicates
    - Cleans messy datasets automatically
    """)

    sample_data = {
        "Name": ["John", " Mary ", None],
        "Math": [80, 0, 120],
        "Date": ["2024-01-10", "10/02/2024", None]
    }

    st.subheader("Example Dataset")
    st.dataframe(pd.DataFrame(sample_data))

    st.stop()

# ---------------- PROTECTED COLUMNS ----------------
protected_cols = {"admission"}

# ---------------- PAGE: DASHBOARD ----------------
if st.session_state.page == "home":

    st.subheader("Raw Data")
    st.dataframe(df, use_container_width=True)

    st.divider()

    # ---------------- SUMMARY ----------------
    st.subheader("Data Quality Summary")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Missing", df.isnull().sum().sum())
    col2.metric("Zeros", (df.select_dtypes(include=np.number) == 0).sum().sum())
    col3.metric("Duplicates", df.duplicated().sum())
    col4.metric("Columns", df.shape[1])

    st.divider()
    st.subheader("Modern Marks Analytics")
    subject_candidates = detect_subject_mark_columns(df)

    if subject_candidates:
        selected_subject_cols = st.multiselect(
            "Subject columns to visualize",
            options=subject_candidates,
            default=subject_candidates,
            key="subject_columns_selector",
        )
        pass_mark = st.slider(
            "Pass mark",
            min_value=0,
            max_value=100,
            value=40,
            step=1,
            key="pass_mark_slider",
        )

        if selected_subject_cols:
            marks_long = df[selected_subject_cols].melt(
                var_name="Subject",
                value_name="Marks",
            )
            marks_long = marks_long.dropna(subset=["Marks"])

            if not marks_long.empty:
                subject_stats = (
                    marks_long.groupby("Subject", as_index=False)["Marks"]
                    .agg(["mean", "count"])
                    .reset_index()
                    .rename(columns={"mean": "Average Marks", "count": "Samples"})
                )

                avg_chart = (
                    alt.Chart(subject_stats)
                    .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                    .encode(
                        x=alt.X("Subject:N", sort="-y"),
                        y=alt.Y("Average Marks:Q", scale=alt.Scale(domain=[0, 100])),
                        color=alt.condition(
                            alt.datum["Average Marks"] >= pass_mark,
                            alt.value("#22c55e"),
                            alt.value("#ef4444"),
                        ),
                        tooltip=[
                            alt.Tooltip("Subject:N"),
                            alt.Tooltip("Average Marks:Q", format=".2f"),
                            alt.Tooltip("Samples:Q"),
                        ],
                    )
                    .properties(height=320, title="Subject-wise Average Marks")
                )

                pass_line_df = pd.DataFrame({"Pass Mark": [pass_mark]})
                pass_line = (
                    alt.Chart(pass_line_df)
                    .mark_rule(color="#f59e0b", strokeDash=[5, 4], size=2)
                    .encode(y="Pass Mark:Q")
                )
                st.altair_chart(avg_chart + pass_line, use_container_width=True)

                dist_chart = (
                    alt.Chart(marks_long)
                    .mark_boxplot(extent="min-max")
                    .encode(
                        x=alt.X("Subject:N"),
                        y=alt.Y("Marks:Q", scale=alt.Scale(domain=[0, 100])),
                        color=alt.Color("Subject:N", legend=None),
                        tooltip=[
                            alt.Tooltip("Subject:N"),
                            alt.Tooltip("Marks:Q", format=".2f"),
                        ],
                    )
                    .properties(height=320, title="Marks Distribution by Subject")
                )
                st.altair_chart(dist_chart, use_container_width=True)

                name_col = get_name_like_column(df)
                if name_col:
                    student_totals = df[[name_col] + selected_subject_cols].copy()
                    student_totals["Total Marks"] = student_totals[
                        selected_subject_cols
                    ].sum(axis=1, skipna=True)
                    student_totals["Average Marks"] = student_totals[
                        selected_subject_cols
                    ].mean(axis=1, skipna=True)
                    student_totals = student_totals.dropna(subset=[name_col])
                    top_students = student_totals.nlargest(10, "Average Marks")

                    if not top_students.empty:
                        top_chart = (
                            alt.Chart(top_students)
                            .mark_bar(cornerRadiusEnd=6)
                            .encode(
                                x=alt.X("Average Marks:Q", scale=alt.Scale(domain=[0, 100])),
                                y=alt.Y(f"{name_col}:N", sort="-x"),
                                color=alt.condition(
                                    alt.datum["Average Marks"] >= pass_mark,
                                    alt.value("#2563eb"),
                                    alt.value("#f97316"),
                                ),
                                tooltip=[
                                    alt.Tooltip(f"{name_col}:N", title="Student"),
                                    alt.Tooltip("Average Marks:Q", format=".2f"),
                                    alt.Tooltip("Total Marks:Q", format=".2f"),
                                ],
                            )
                            .properties(height=320, title="Top 10 Students by Average Marks")
                        )
                        st.altair_chart(top_chart, use_container_width=True)
            else:
                st.info("Selected subject columns are empty after removing nulls.")
        else:
            st.info("Select at least one subject column to render marks analytics.")
    else:
        st.info(
            "No subject-like numeric columns were detected for marks analytics. "
            "Upload a CSV with subject score columns (e.g., Math, English, Science)."
        )

    st.divider()

    # ---------------- MISSING VALUES ----------------
    st.subheader("Missing Values")
    missing = df.isnull().sum()
    missing = missing[missing > 0]

    if not missing.empty:
        st.dataframe(missing.reset_index().rename(columns={"index": "Column", 0: "Missing Count"}))
    else:
        st.success("No missing values ")

    # ---------------- ZERO VALUES ----------------
    st.subheader("Zero Values")
    numeric_df = df.select_dtypes(include=np.number)
    zero_counts = (numeric_df == 0).sum()
    zero_counts = zero_counts[zero_counts > 0]

    if not zero_counts.empty:
        st.dataframe(zero_counts.reset_index().rename(columns={"index": "Column", 0: "Zero Count"}))
    else:
        st.success("No zero values ")

    # ---------------- DUPLICATES ----------------
    st.subheader(" Duplicate Rows")
    key_columns = get_matching_key_columns(df.columns)
    key_dup_mask = duplicate_mask_by_key_columns(df, key_columns)
    key_dup_count = int(key_dup_mask.sum())

    if key_columns:
        if key_dup_count > 0:
            shown_keys = ", ".join(key_columns)
            st.warning(
                f"{key_dup_count} rows found with duplicate values in key columns: {shown_keys}"
            )
            st.dataframe(df[key_dup_mask], use_container_width=True)
        else:
            shown_keys = ", ".join(key_columns)
            st.success(f"No key-based duplicates found in: {shown_keys}")
    else:
        dup_count = int(df.duplicated().sum())
        if dup_count > 0:
            st.warning(f"{dup_count} duplicate rows found (full-row match)")
            st.dataframe(df[df.duplicated(keep=False)], use_container_width=True)
        else:
            st.success("No duplicates found")

    st.divider()

    if st.button(" Go to Cleaning Panel"):
        st.session_state.page = "clean"
        st.rerun()

# ---------------- PAGE: CLEANING ----------------
elif st.session_state.page == "clean":

    st.subheader("Smart Data Cleaning Panel")

    cleaned_df = st.session_state.df.copy()

    st.write("### 🔧 Select cleaning operations")

    cleaning_option_keys = [
        "opt_remove_dups",
        "opt_remove_dups_id",
        "opt_fix_invalid",
        "opt_fill_missing",
        "opt_clean_text",
        "opt_fix_dates",
        "opt_drop_missing_admission",
        "opt_round_numeric",
    ]
    for key in cleaning_option_keys:
        if key not in st.session_state:
            st.session_state[key] = False
    if "select_all_cleaning_options" not in st.session_state:
        st.session_state.select_all_cleaning_options = False
    if "prev_select_all_cleaning_options" not in st.session_state:
        st.session_state.prev_select_all_cleaning_options = False

    select_all_ops = st.checkbox(
        "Select all cleaning options",
        key="select_all_cleaning_options",
    )

    if (
        select_all_ops
        and not st.session_state.prev_select_all_cleaning_options
    ):
        for key in cleaning_option_keys:
            st.session_state[key] = True
    elif (
        not select_all_ops
        and st.session_state.prev_select_all_cleaning_options
    ):
        for key in cleaning_option_keys:
            st.session_state[key] = False
    st.session_state.prev_select_all_cleaning_options = select_all_ops

    remove_dups = st.checkbox("Remove All Duplicates", key="opt_remove_dups")
    remove_dups_id = st.checkbox(
        "Remove Duplicates by Key Columns", key="opt_remove_dups_id"
    )
    fix_invalid = st.checkbox(
        "Fix Invalid Numeric Values (0–100)", key="opt_fix_invalid"
    )
    fill_missing = st.checkbox(
        "Fill Missing Values (Mean for numeric, Mode for text)", key="opt_fill_missing"
    )
    clean_text = st.checkbox("Clean Text Columns", key="opt_clean_text")
    fix_dates = st.checkbox("Fix Date Columns Automatically", key="opt_fix_dates")
    drop_missing_admission = st.checkbox(
        "Drop rows where Admission is missing", key="opt_drop_missing_admission"
    )
    round_numeric = st.checkbox("Round Numeric Columns", key="opt_round_numeric")
    decimal_places = st.number_input(
        "Decimal Places",
        min_value=0,
        max_value=6,
        value=1,
        step=1,
        disabled=not round_numeric,
    )

    st.divider()

    # ---------------- CLEANING PIPELINE ----------------
    cleaning_options = {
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

    cleaned_df = apply_standard_cleaning(cleaned_df, cleaning_options, protected_cols)

    st.divider()

    # ---------------- PER-COLUMN CONTROLS ----------------
    st.subheader("Per-Column Cleaning Controls")
    st.caption("Apply custom rules to specific columns.")

    selected_columns = st.multiselect(
        "Choose columns to configure",
        options=list(cleaned_df.columns),
        default=[],
    )

    for col in selected_columns:
        with st.expander(f"Settings: {col}", expanded=False):
            col_lower = col.lower()

            if pd.api.types.is_numeric_dtype(cleaned_df[col]):
                st.markdown("Numeric options")
                clip_values = st.checkbox(f"Clip values for {col}", key=f"clip_{col}")
                if clip_values:
                    c1, c2 = st.columns(2)
                    min_val = c1.number_input(
                        f"Min for {col}",
                        value=float(cleaned_df[col].min(skipna=True))
                        if cleaned_df[col].notna().any()
                        else 0.0,
                        key=f"min_{col}",
                    )
                    max_val = c2.number_input(
                        f"Max for {col}",
                        value=float(cleaned_df[col].max(skipna=True))
                        if cleaned_df[col].notna().any()
                        else 100.0,
                        key=f"max_{col}",
                    )
                    cleaned_df[col] = cleaned_df[col].clip(lower=min_val, upper=max_val)

                numeric_fill = st.selectbox(
                    f"Missing strategy for {col}",
                    ["None", "Mean", "Median", "Zero"],
                    key=f"num_fill_{col}",
                )
                if numeric_fill == "Mean":
                    cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].mean())
                elif numeric_fill == "Median":
                    cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].median())
                elif numeric_fill == "Zero":
                    cleaned_df[col] = cleaned_df[col].fillna(0)
            else:
                st.markdown("Text options")
                trim_spaces = st.checkbox(f"Trim spaces in {col}", key=f"trim_{col}")
                to_title = st.checkbox(f"Title case {col}", key=f"title_{col}")
                to_lower = st.checkbox(f"Lowercase {col}", key=f"lower_{col}")

                if trim_spaces:
                    cleaned_df[col] = cleaned_df[col].map(
                        lambda x: x.strip() if isinstance(x, str) else x
                    )
                if to_title:
                    cleaned_df[col] = cleaned_df[col].map(
                        lambda x: x.title() if isinstance(x, str) else x
                    )
                if to_lower:
                    cleaned_df[col] = cleaned_df[col].map(
                        lambda x: x.lower() if isinstance(x, str) else x
                    )

                text_fill = st.selectbox(
                    f"Missing strategy for {col}",
                    ["None", "Mode", "Unknown"],
                    key=f"text_fill_{col}",
                )
                if col_lower not in protected_cols:
                    if text_fill == "Mode" and not cleaned_df[col].mode().empty:
                        mode_val = safe_series_mode(cleaned_df[col])
                        if mode_val is not None:
                            cleaned_df[col] = cleaned_df[col].fillna(mode_val)
                    elif text_fill == "Unknown":
                        cleaned_df[col] = cleaned_df[col].fillna("Unknown")

    st.divider()

    # ---------------- SUMMARY ----------------
    st.subheader("Remaining Issues")

    col1, col2, col3 = st.columns(3)

    col1.metric("Missing", cleaned_df.isnull().sum().sum())
    col2.metric("Zeros", (cleaned_df.select_dtypes(include=np.number) == 0).sum().sum())
    col3.metric("Duplicates", cleaned_df.duplicated().sum())

    st.divider()

    # ---------------- OUTPUT ----------------
    st.subheader("Cleaned Data Preview")
    st.dataframe(cleaned_df, use_container_width=True)

    st.session_state.cleaned_df = cleaned_df
    st.divider()

    if st.button("Open Final Analysis Dashboard"):
        st.session_state.cleaned_df = cleaned_df.copy()
        st.session_state.page = "analysis"
        st.rerun()

    # ---------------- BEFORE/AFTER REPORT ----------------
    st.divider()
    st.subheader("Before vs After Cleaning Report")
    report = calculate_change_report(st.session_state.df, cleaned_df)

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Rows Removed", report["rows_removed"])
    r2.metric("Missing Fixed", report["missing_before"] - report["missing_after"])
    r3.metric(
        "Duplicates Removed", report["duplicates_before"] - report["duplicates_after"]
    )
    r4.metric("Changed Cells", report["total_changed_cells"])

    changed_cols_df = report["column_changes"]
    changed_cols_df = changed_cols_df[changed_cols_df["Changed Cells"] > 0]
    if changed_cols_df.empty:
        st.info("No cell-level changes detected yet.")
    else:
        st.dataframe(changed_cols_df, use_container_width=True)

    csv = cleaned_df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇ Download Cleaned CSV", csv, "cleaned_data.csv", "text/csv")

    # ---------------- SAVE TO PC PATH ----------------
    st.subheader("Save Cleaned CSV to PC Folder")
    save_dir = st.text_input(
        "Folder path (example: C:/Users/Dominic/Desktop/cleaned_files)",
        value="",
    )
    save_file_name = st.text_input("File name", value="cleaned_data.csv")

    if st.button("Save to PC"):
        if not save_dir.strip():
            st.warning("Enter a folder path first.")
        elif not os.path.isdir(save_dir):
            st.error("That folder path does not exist.")
        else:
            final_name = save_file_name.strip() or "cleaned_data.csv"
            if not final_name.lower().endswith(".csv"):
                final_name += ".csv"
            save_path = os.path.join(save_dir, final_name)
            try:
                cleaned_df.to_csv(save_path, index=False)
                st.success(f"Saved successfully to: {save_path}")
            except Exception as exc:
                st.error(f"Failed to save file: {exc}")

    # ---------------- BATCH CLEAN ----------------
    st.divider()
    st.subheader("Batch Clean Multiple CSV Files")
    st.caption("Use the same standard cleaning options above for all uploaded files.")

    batch_files = st.file_uploader(
        "Upload multiple CSV files",
        type=["csv"],
        accept_multiple_files=True,
        key="batch_csv_uploader",
    )

    if batch_files:
        cleaned_outputs = []
        batch_summary = []

        for up_file in batch_files:
            try:
                source_df = load_csv_flexible(up_file)
                source_df = normalize_nulls(source_df)
                result_df = apply_standard_cleaning(
                    source_df, cleaning_options, protected_cols
                )
                cleaned_outputs.append((up_file.name, result_df))

                batch_summary.append(
                    {
                        "File": up_file.name,
                        "Rows Before": len(source_df),
                        "Rows After": len(result_df),
                        "Rows Removed": len(source_df) - len(result_df),
                        "Missing Before": int(source_df.isnull().sum().sum()),
                        "Missing After": int(result_df.isnull().sum().sum()),
                    }
                )
            except Exception as exc:
                batch_summary.append(
                    {
                        "File": up_file.name,
                        "Rows Before": "Error",
                        "Rows After": "Error",
                        "Rows Removed": "Error",
                        "Missing Before": "Error",
                        "Missing After": str(exc),
                    }
                )

        st.markdown("**Batch Cleaning Summary**")
        st.dataframe(pd.DataFrame(batch_summary), use_container_width=True)

        if cleaned_outputs:
            zip_buffer = BytesIO()
            with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                for original_name, out_df in cleaned_outputs:
                    base_name = os.path.splitext(original_name)[0]
                    out_name = f"{base_name}_cleaned.csv"
                    zf.writestr(out_name, out_df.to_csv(index=False))
            zip_buffer.seek(0)

            st.download_button(
                "⬇ Download All Cleaned Files (ZIP)",
                data=zip_buffer,
                file_name="cleaned_batch_files.zip",
                mime="application/zip",
            )

            batch_save_dir = st.text_input(
                "Optional folder path to save all cleaned files",
                value="",
                key="batch_save_dir",
            )
            if st.button("Save Batch Files to PC", key="save_batch_to_pc"):
                if not batch_save_dir.strip():
                    st.warning("Enter a folder path first.")
                elif not os.path.isdir(batch_save_dir):
                    st.error("That folder path does not exist.")
                else:
                    save_errors = []
                    for original_name, out_df in cleaned_outputs:
                        base_name = os.path.splitext(original_name)[0]
                        out_path = os.path.join(batch_save_dir, f"{base_name}_cleaned.csv")
                        try:
                            out_df.to_csv(out_path, index=False)
                        except Exception as exc:
                            save_errors.append(f"{original_name}: {exc}")

                    if save_errors:
                        st.error("Some files failed to save:")
                        for err in save_errors:
                            st.write(f"- {err}")
                    else:
                        st.success(f"Saved {len(cleaned_outputs)} cleaned files successfully.")

    if st.button("⬅ Back to Dashboard"):
        st.session_state.page = "home"
        st.rerun()

# ---------------- PAGE: FINAL ANALYSIS ----------------
elif st.session_state.page == "analysis":
    st.subheader("Final Analysis Dashboard (Cleaned Data)")

    final_df = st.session_state.cleaned_df
    if final_df is None:
        st.warning("No cleaned dataset found yet. Run cleaning first.")
        if st.button("Go to Cleaning Panel"):
            st.session_state.page = "clean"
            st.rerun()
        st.stop()

    st.caption("This dashboard uses the latest cleaned dataset.")
    final_download_name = st.session_state.cleaned_file_name or "cleaned_data.csv"
    final_csv_bytes = final_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇ Download Final Cleaned CSV",
        data=final_csv_bytes,
        file_name=final_download_name,
        mime="text/csv",
    )
    st.dataframe(final_df, use_container_width=True)

    st.divider()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows", len(final_df))
    c2.metric("Columns", final_df.shape[1])
    c3.metric("Missing", int(final_df.isnull().sum().sum()))
    c4.metric("Zeros", int((final_df.select_dtypes(include=np.number) == 0).sum().sum()))
    c5.metric("Duplicates", int(final_df.duplicated().sum()))

    st.divider()
    st.subheader("Modern Marks Analytics (Cleaned)")
    subject_candidates = detect_subject_mark_columns(final_df)

    if subject_candidates:
        selected_subject_cols = st.multiselect(
            "Subject columns to visualize",
            options=subject_candidates,
            default=subject_candidates,
            key="final_subject_columns_selector",
        )
        pass_mark = st.slider(
            "Pass mark",
            min_value=0,
            max_value=100,
            value=40,
            step=1,
            key="final_pass_mark_slider",
        )

        if selected_subject_cols:
            marks_long = final_df[selected_subject_cols].melt(
                var_name="Subject",
                value_name="Marks",
            ).dropna(subset=["Marks"])

            if not marks_long.empty:
                subject_stats = (
                    marks_long.groupby("Subject", as_index=False)["Marks"]
                    .agg(["mean", "count"])
                    .reset_index()
                    .rename(columns={"mean": "Average Marks", "count": "Samples"})
                )

                avg_chart = (
                    alt.Chart(subject_stats)
                    .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                    .encode(
                        x=alt.X("Subject:N", sort="-y"),
                        y=alt.Y("Average Marks:Q", scale=alt.Scale(domain=[0, 100])),
                        color=alt.condition(
                            alt.datum["Average Marks"] >= pass_mark,
                            alt.value("#22c55e"),
                            alt.value("#ef4444"),
                        ),
                        tooltip=[
                            alt.Tooltip("Subject:N"),
                            alt.Tooltip("Average Marks:Q", format=".2f"),
                            alt.Tooltip("Samples:Q"),
                        ],
                    )
                    .properties(height=320, title="Subject-wise Average Marks")
                )
                pass_line_df = pd.DataFrame({"Pass Mark": [pass_mark]})
                pass_line = (
                    alt.Chart(pass_line_df)
                    .mark_rule(color="#f59e0b", strokeDash=[5, 4], size=2)
                    .encode(y="Pass Mark:Q")
                )
                st.altair_chart(avg_chart + pass_line, use_container_width=True)

                dist_chart = (
                    alt.Chart(marks_long)
                    .mark_boxplot(extent="min-max")
                    .encode(
                        x=alt.X("Subject:N"),
                        y=alt.Y("Marks:Q", scale=alt.Scale(domain=[0, 100])),
                        color=alt.Color("Subject:N", legend=None),
                    )
                    .properties(height=320, title="Marks Distribution by Subject")
                )
                st.altair_chart(dist_chart, use_container_width=True)

                name_col = get_name_like_column(final_df)
                if name_col:
                    student_totals = final_df[[name_col] + selected_subject_cols].copy()
                    student_totals["Total Marks"] = student_totals[selected_subject_cols].sum(
                        axis=1, skipna=True
                    )
                    student_totals["Average Marks"] = student_totals[selected_subject_cols].mean(
                        axis=1, skipna=True
                    )
                    student_totals = student_totals.dropna(subset=[name_col])
                    top_students = student_totals.nlargest(10, "Average Marks")

                    if not top_students.empty:
                        top_chart = (
                            alt.Chart(top_students)
                            .mark_bar(cornerRadiusEnd=6)
                            .encode(
                                x=alt.X("Average Marks:Q", scale=alt.Scale(domain=[0, 100])),
                                y=alt.Y(f"{name_col}:N", sort="-x"),
                                color=alt.condition(
                                    alt.datum["Average Marks"] >= pass_mark,
                                    alt.value("#2563eb"),
                                    alt.value("#f97316"),
                                ),
                                tooltip=[
                                    alt.Tooltip(f"{name_col}:N", title="Student"),
                                    alt.Tooltip("Average Marks:Q", format=".2f"),
                                    alt.Tooltip("Total Marks:Q", format=".2f"),
                                ],
                            )
                            .properties(height=320, title="Top 10 Students by Average Marks")
                        )
                        st.altair_chart(top_chart, use_container_width=True)
            else:
                st.info("Selected subject columns are empty after removing nulls.")
        else:
            st.info("Select at least one subject column to render marks analytics.")
    else:
        st.info("No subject-like numeric columns were detected for marks analytics.")

    st.divider()
    b1, b2 = st.columns(2)
    if b1.button("⬅ Back to Cleaning Panel"):
        st.session_state.page = "clean"
        st.rerun()
    if b2.button("🏠 Back to Dashboard"):
        st.session_state.page = "home"
        st.rerun()
