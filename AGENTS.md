# AGENTS.md

This repository ships one agent skill: `plugin/segforall-nnunet/skills/segforall-nnunet/SKILL.md` (also installable as the Claude Code plugin `segforall-nnunet`) (plan, build and supervise an nnU-Net segmentation training on Google Colab; bilingual EN/PT).

When the user wants to train a segmentation model, plan a training from a dataset, or troubleshoot a running or failed nnU-Net/Colab run, read that file first and follow its phases in order. It is plain Markdown with no tool-specific syntax; the commands it names run with the plugin's `scripts/` folder on `PYTHONPATH`, e.g. `PYTHONPATH=plugin/segforall-nnunet/scripts python3 -m v4_common.inspect_dataset` (`python -m v4_common.inspect_dataset`, `python -m v4_common.diagnose_log`, `python -m v4_common.calibrar_early_stop`).

You orchestrate; the human decides. Never fabricate, adjust or hide results.
