# Claude Code project notes

@AGENTS.md

- The `image-studio` skill lives in `.claude/skills/image-studio/` (synced from `skills/`).
- The MCP server is configured in `.mcp.json` (`image-studio serve`); run `image-studio doctor` if tools
  are missing.
- For image requests: ask clarifying questions if the request is generic → plan (≥10 steps) →
  `search_patterns`/knowledge → web + image research (including real images of the whole concept; measure
  their look) → `learn_pattern` → write and run `pipelines/<slug>.py` (paint it yourself; no AI image generators) →
  composite licensed photos with `image_studio.compose` for photoreal requests → open every preview and
  compare it with the real references → fix → export → report → `save_pattern` / `save_knowledge`.
