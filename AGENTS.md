# AI Agent Instructions

This repository is a small pose-estimation / data-exploration project with Jupyter notebooks and a dataset folder.

## Key files
- `*.ipynb` — notebook files for analysis and experimentation
- `pose-simple.ipynb` — main analysis notebook
- `noise.ipynb` — additional notebook for analysis
- `kernel-metadata.json` — notebook kernel metadata
- `fly-bubble-20201204/` — dataset and annotation files

## Recommended agent behavior
- Keep answers short and focused.
- Prefer small, incremental changes over broad refactors.
- Make suggestions less overwhelming by offering one clear next step at a time rather than a long list of options.
- When multiple paths are possible, keep the recommendation brief and use a short shortlist or a single best option instead of overwhelming the user.
- Keep explanations concise and avoid unnecessary detail unless the user explicitly asks for more depth.
- Do not modify dataset files or annotation JSON unless explicitly asked.
- When working with the notebook, avoid changing large notebook outputs and preserve cell structure.
- Ask for clarification if a task could impact data, notebook format, or environment setup.

## When no explicit guidance exists
- Use the notebook and dataset folder as the source of truth.
- Do not add new project-wide tools or complicated scaffolding without approval.
