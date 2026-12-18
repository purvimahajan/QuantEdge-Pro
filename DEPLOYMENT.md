# Deploy QuantEdge v4.1.3 to the existing Streamlit Community Cloud app

Extract the update archive. In the existing GitHub repository, upload its contents
(not the archive itself) to the repository root in one commit on the deployed branch.
Keep the .streamlit/config.toml path; do not place it at the root. The app.py,
qe_market.py and requirements.txt files must be together in the repository root.

You can instead copy these contents into your existing GitHub Desktop clone,
commit and push. Preserve existing .git metadata and any local data.

No database files, credentials or Streamlit secrets are included in this update.
Do not upload secrets or overwrite your existing databases.

Streamlit Community Cloud automatically detects repository updates, including
changes to requirements.txt. Wait for the app to rebuild at the existing URL.
If necessary, use Manage app > Reboot app. Confirm the new QUANT EDGE masthead,
left-aligned sidebar navigation and contract assumptions on the hosted app.
Look for v4.1.3 in the sidebar footer. External provider availability may differ
between your laptop and Streamlit Cloud.
