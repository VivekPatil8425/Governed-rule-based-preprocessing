"""
Streamlit UI for the governed preprocessing framework (AutoPreOps-style demo).
Run from this folder: streamlit run app.py
"""

from __future__ import annotations

import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from framework import PreprocessingFramework, FrameworkResult
from core.decision_layer import Decision

RULES_DIR = ROOT / "governance" / "rules"
ACTIVE_RULE_FILES = ["outliers_rules.yaml", "imputation_rules.yaml"]


def load_table(source: str, uploaded) -> pd.DataFrame | None:
    if uploaded is None:
        st.info("Upload a CSV file.")
        return None
    return pd.read_csv(uploaded)


def profile_table(profile) -> pd.DataFrame:
    rows = []
    for name, cp in profile.column_profiles.items():
        d = cp.to_dict()
        d["column"] = name
        rows.append(d)
    return pd.DataFrame(rows)


def decisions_summary_table(decisions: list[Decision]) -> pd.DataFrame:
    """Compact table for Layer 3; use expanders below for full why-provenance text."""
    rows = []
    for d in decisions:
        rows.append(
            {
                "rule_id": d.rule_match.rule.rule_id,
                "column": d.rule_match.column,
                "stage": d.rule_match.rule.stage,
                "action": d.rule_match.rule.action.type,
                "status": d.status.value,
                "match_confidence": round(float(d.confidence), 4),
                "rule_library_confidence": round(float(d.rule_library_confidence), 4),
                "alternatives_summary": d.alternatives_summary(),
            }
        )
    return pd.DataFrame(rows)


def render_decision_expanders(decisions: list[Decision]) -> None:
    st.subheader("Why-provenance (full narrative)")
    for d in decisions:
        label = (
            f"{d.rule_match.rule.rule_id} → {d.rule_match.rule.action.type} "
            f"on `{d.rule_match.column}` ({d.status.value})"
        )
        with st.expander(label):
            st.markdown(d.why_provenance)
            if d.alternatives_considered:
                st.markdown("**Alternatives (structured)**")
                st.json({"alternatives_considered": d.alternatives_considered})


def render_audit_trail_ui(audit: pd.DataFrame) -> None:
    st.caption(
        "Each executed step repeats the decision narrative so the audit trail stands alone "
        "(useful for compliance exports)."
    )
    preferred = [
        "rule_id",
        "column",
        "action_type",
        "affected_rows",
        "rule_statistical_rationale",
        "policy_justification",
        "alternatives_summary",
    ]
    slim_cols = [c for c in preferred if c in audit.columns]
    if slim_cols:
        st.dataframe(audit[slim_cols], use_container_width=True, height=280)
    st.subheader("Step-by-step provenance (full text)")
    if audit.empty or "why_provenance" not in audit.columns:
        return
    for _, row in audit.iterrows():
        rid = row.get("rule_id", "")
        col = row.get("column", "")
        with st.expander(f"{rid} on `{col}` — {row.get('action_type', '')}"):
            st.markdown(str(row.get("why_provenance", "")))
    with st.expander("Raw audit rows (includes stats dicts)"):
        st.dataframe(audit, use_container_width=True, height=360)


def validation_issues_table(result: FrameworkResult) -> pd.DataFrame:
    vr = result.validation_result
    rows = []
    for issue in vr.issues:
        rows.append(
            {
                "severity": issue.severity.value,
                "category": issue.category,
                "column": issue.column,
                "message": issue.message,
                "details": json.dumps(issue.details, default=str) if issue.details else "",
            }
        )
    return pd.DataFrame(rows)


def render_validation_tab(result: FrameworkResult, domain: str) -> None:
    """Layer 5: status-first layout, help in expander, filterable issues, exports."""
    vr = result.validation_result
    crit = int(vr.summary.get("critical", 0))
    warn = int(vr.summary.get("warning", 0))
    info_n = int(vr.summary.get("info", 0))

    st.markdown("### Layer 5 — Validation")
    st.caption(
        "Runs **after** transforms on your **governed** columns only. "
        "Does not apply rules again — it checks quality and stability of the result."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Critical", crit, help="These fail validation when > 0")
    m2.metric("Warnings", warn, help="Review recommended; run can still pass")
    m3.metric("Info", info_n, help="Informational only")
    m4.metric("Domain (ranges)", domain, help="Healthcare/finance named column ranges use this")

    issues_df = validation_issues_table(result)
    if issues_df.empty:
        st.success("**Validation passed** — no issue rows for the columns that were checked.")
        return

    if vr.passed:
        st.success(
            "**Passed** — no critical issues. Use filters below to review warnings and info."
        )
    else:
        st.error(
            "**Failed** — one or more **critical** issues (e.g. infinite values). "
            "Filter by **critical** to see them first."
        )

    with st.expander("What is being checked? (plain English)", expanded=False):
        st.markdown(
            """
| Category (typical) | Meaning |
|--------------------|---------|
| `range_violation` | Value outside domain min/max (only for preset column names + domain). |
| `missing_values` | Some cells are still null after transforms. |
| `infinite_values` | Non-finite numbers (critical). |
| `constant_column` | Only one unique value (warning). |
| `distribution_shift` | KS test suggests before/after distributions differ strongly (expected after heavy edits). |
| `correlation_change` | Pairwise correlation vs original changed beyond the threshold. |

1. **Named range rules** apply only when **Domain** is healthcare/finance **and** the column name matches
   (e.g. `age`, `glucose`, `amount`). **General** + salary columns → usually no range rules.
2. **Data quality** runs on every validated column.
3. **Stability checks** compare numeric columns to the **uploaded** data (KS + correlation).

**Pass rule:** `critical == 0`. Warnings and info do not fail the run.
            """
        )

    st.subheader("Issues")
    f1, f2 = st.columns([1, 2])
    with f1:
        severity_filter = st.selectbox(
            "Show severity",
            options=["all", "critical", "warning", "info"],
            index=0,
            key="validation_severity_filter",
        )
    with f2:
        cat_opts = ["all"] + sorted(issues_df["category"].dropna().unique().tolist())
        category_filter = st.selectbox(
            "Show category",
            options=cat_opts,
            index=0,
            key="validation_category_filter",
        )

    view = issues_df
    if severity_filter != "all":
        view = view[view["severity"] == severity_filter]
    if category_filter != "all":
        view = view[view["category"] == category_filter]

    if view.empty:
        st.warning("No issues match the current filters. Try **all** for severity or category.")
    else:
        h = min(420, 72 + 28 * len(view))
        st.dataframe(view, use_container_width=True, height=h)

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Download all issues (CSV)",
            data=issues_df.to_csv(index=False).encode("utf-8"),
            file_name="validation_issues.csv",
            mime="text/csv",
            key="download_validation_csv",
        )
    with dl2:
        issues_payload = [
            {
                "severity": i.severity.value,
                "category": i.category,
                "column": i.column,
                "message": i.message,
                "details": i.details,
            }
            for i in vr.issues
        ]
        st.download_button(
            "Download all issues (JSON)",
            data=json.dumps(issues_payload, indent=2, default=str).encode("utf-8"),
            file_name="validation_issues.json",
            mime="application/json",
            key="download_validation_json",
        )


def run_pipeline(
    data: pd.DataFrame,
    domain: str,
    auto_approve: bool,
    columns: list[str] | None,
    context: dict,
) -> tuple[FrameworkResult | None, str, dict | None]:
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            fw = PreprocessingFramework(
                rule_library_path=str(RULES_DIR),
                rule_files=ACTIVE_RULE_FILES,
                domain=domain,
                auto_approve=auto_approve,
            )
            result = fw.process(
                data=data,
                context=context,
                validate_output=True,
                columns=columns,
            )
            provenance_report = fw.provenance.get_audit_report()
        return result, buf.getvalue(), provenance_report
    except Exception as e:
        return None, buf.getvalue() + f"\n\nError: {e!r}", None


def main():
    st.set_page_config(
        page_title="Governed preprocessing",
        page_icon="📋",
        layout="wide",
    )
    st.title("Governed, rule-based preprocessing")
    st.caption(
        "Five layers: profiling → rule matching → decisions → execution → validation, "
        "with YAML rules and decision provenance (research prototype)."
    )

    with st.sidebar:
        st.header("Settings")
        domain = st.selectbox("Domain policy", ["general", "healthcare", "finance"], index=0)
        auto_approve = st.toggle("Auto-approve flagged decisions", value=True)
        st.divider()
        data_source = "Upload CSV"
        uploaded = st.file_uploader("CSV file", type=["csv"])

    df = load_table(data_source, uploaded)
    if df is None:
        return

    st.subheader("Input data")
    st.dataframe(df.head(20), use_container_width=True)
    st.caption(f"{len(df):,} rows × {len(df.columns)} columns")

    default_skip = {"applicant_id"} & set(df.columns)
    default_process = [c for c in df.columns if c not in default_skip]

    with st.sidebar:
        st.divider()
        process_cols = st.multiselect(
            "Columns to govern (preprocessing)",
            options=list(df.columns),
            default=default_process,
        )
        target_var = st.selectbox(
            "Target column (for target encoding, optional)",
            options=["— none —"] + list(df.columns),
            index=0,
        )
        groupby_col = st.selectbox(
            "Groupby column (conditional median, optional)",
            options=["— none —"] + list(df.columns),
            index=0,
        )

    col_subset = process_cols if process_cols else None
    ctx = {}
    if target_var != "— none —":
        ctx["target_variable"] = target_var
    if groupby_col != "— none —":
        ctx["groupby_column"] = groupby_col

    if st.button("Run governed pipeline", type="primary"):
        with st.spinner("Running profiling, rule matching, decisions, transforms, validation…"):
            result, log, prov = run_pipeline(
                df,
                domain=domain,
                auto_approve=auto_approve,
                columns=col_subset,
                context=ctx,
            )

        with st.expander("Engine log (stdout)"):
            st.code(log or "", language="text")

        if result is None:
            st.error("Pipeline failed. See log above.")
            return

        st.session_state["last_result"] = result
        st.session_state["last_provenance"] = prov

        tab1, tab2, tab3, tab4, tab5 = st.tabs(
            ["Profile", "Decisions", "Output", "Audit trail", "Validation"]
        )

        with tab1:
            st.markdown("**Layer 1 — Data profiling**")
            st.dataframe(profile_table(result.profile), use_container_width=True)

        with tab2:
            st.markdown("**Layer 3 — Decisions (glass-box provenance)**")
            st.caption(
                "Summary columns show *what* was chosen; expanders explain *why* using the YAML rule library, "
                "domain policy, match confidence, and any competing rules for the same column/stage."
            )
            st.dataframe(
                decisions_summary_table(result.decisions),
                use_container_width=True,
                height=min(120 + 28 * len(result.decisions), 400),
            )
            prov_json = json.dumps(
                [d.to_dict() for d in result.decisions],
                indent=2,
                default=str,
            )
            st.download_button(
                "Download decisions JSON (includes alternatives_considered)",
                data=prov_json.encode("utf-8"),
                file_name="decision_provenance.json",
                mime="application/json",
            )
            render_decision_expanders(result.decisions)

        with tab3:
            st.markdown("**Layer 4 — Transformed dataset**")
            st.dataframe(result.transformed_data.head(30), use_container_width=True)
            csv_bytes = result.transformed_data.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download transformed CSV",
                data=csv_bytes,
                file_name="transformed_data.csv",
                mime="text/csv",
            )

        with tab4:
            st.markdown("**Transformation audit trail (execution + why)**")
            render_audit_trail_ui(result.audit_trail)
            audit_json = result.audit_trail.to_json(orient="records", indent=2, default_handler=str)
            st.download_button(
                "Download audit trail JSON",
                data=audit_json.encode("utf-8"),
                file_name="audit_trail.json",
                mime="application/json",
            )
            if prov:
                st.markdown("**Pipeline provenance (fingerprints & stages)**")
                st.json(prov)

        with tab5:
            render_validation_tab(result, domain)

        st.success("Pipeline complete.")


if __name__ == "__main__":
    main()
