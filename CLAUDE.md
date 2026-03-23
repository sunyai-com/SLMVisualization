# CLAUDE.md

Guidance for Claude Code when working with the data visualization DS-STAR implementation.

## Overview

This is a data visualization extension of the DS-STAR framework (paper: [DS-STAR: A State-of-the-Art Versatile Data Science Agent](https://arxiv.org/pdf/2509.21825)).

The system analyzes datasets and generates visualizations automatically, with agents collaborating iteratively through multiple AI models from different providers (Gemini, OpenAI, Anthropic, Claude, Ollama).

## Development Commands

### Environment Setup
```bash
# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies (using pip)
pip install -r requirements.txt

# Or using uv (if available)
uv sync
```

### Running the Pipeline

**New visualization run:**
```bash
python dsstar2.py --data-files file1.xlsx file2.csv --query "Create a visualization showing sales by department"
```

**Resume an interrupted run:**
```bash
python dsstar2.py --resume <run_id>
```

**Interactive mode:**
```bash
python dsstar2.py --interactive --data-files ... --query "..."
```

**Edit and re-execute:**
```bash
python dsstar2.py --edit-last --resume <run_id>
```

### Configuration

**API Keys**: Create a `.env` file with API keys for the providers you want to use:
```bash
# .env file (at least one key required)
GEMINI_KEY='your-gemini-api-key'
OPENAI_KEY='your-openai-api-key'
ANTHROPIC_KEY='your-anthropic-api-key'
# Ollama runs locally (no key needed)
```

**Test your setup:**
```bash
python test_multimodel.py
```
This validates all configured providers and API keys.


## Architecture

The visualization pipeline executes iteratively with agents using different AI models:

1. **Analyzer** - Generates code to load and describe dataset
2. **Planner** - Creates plan steps for visualization approach
3. **Coder** - Generates Python code to create visualization
4. **Verifier** - Checks if visualization properly answers question (vision model)
5. **Router** - Decides whether to refine or complete
6. **Debugger** - Auto-fixes code execution errors
7. **Finalyzer** - Formats and saves final output

Each agent uses its own configured AI model provider. Prompts are defined in `prompt.yaml`.

### Pipeline Execution

- Code runs in isolated subprocess with timeout (default: 60s)
- Results stored in `runs/<run_id>/steps/` with metadata
- Verifier uses vision models to validate visualization PNG output
- Auto-debug loop continues until code succeeds (if `auto_debug=True`)
- Resume capability via `pipeline_state.json` tracking completed steps

### Output Structure

```
runs/
└── <run_id>/
    ├── steps/
    │   ├── 000_analyzer_*/
    │   ├── 001_planner_*/
    │   └── ...
    ├── exec_env/        # Temporary code execution scripts
    ├── logs/            # Pipeline and execution logs
    ├── final_output/    # Visualization artifacts
    └── pipeline_state.json
```

## Configuration Options (config.yaml)

**Required Configuration:**
- `model_id` (dict, **REQUIRED**): Maps each of the 7 agents to a provider
  - Required keys: Analyzer, Planner, Coder, Verifier, Router, Debugger, Finalyzer
  - Values: "gemini", "openai", "anthropic", or "ollama"
  - Example: `Analyzer: gemini`

- `model_name` (dict, **REQUIRED**): Maps each provider to a specific model
  - Keys: Provider names used in `model_id`
  - Values: Model identifiers (e.g., "gemini-2.5-flash", "gpt-4-turbo")
  - Example: `gemini: "gemini-2.5-flash"`

**Optional Configuration:**
- `run_id` (string): Specific run identifier (defaults to timestamp + UUID)
- `max_refinement_rounds` (int): Maximum plan refinement iterations (default: 5)
- `interactive` (bool): Pause for user input between steps (default: false)
- `auto_debug` (bool): Enable automatic debugging (default: true)
- `execution_timeout` (int): Subprocess timeout in seconds (default: 60)
- `preserve_artifacts` (bool): Save all step artifacts (default: true)
- `runs_dir` (string): Directory for run outputs (default: "runs")
- `data_dir` (string): Directory for data files (default: "data")

**Example Configuration:**
```yaml
# config.yaml
model_id:
  Analyzer: gemini
  Planner: openai
  Coder: anthropic
  Verifier: gemini
  Router: gemini
  Debugger: openai
  Finalyzer: gemini

model_name:
  gemini: "gemini-2.5-flash"
  openai: "gpt-4-turbo"
  anthropic: "claude-3-5-sonnet-20241022"

max_refinement_rounds: 3
interactive: false
preserve_artifacts: true
```

**See also**: `config.multimodel.example.yaml` for more configuration examples and `MULTIMODEL.md` for detailed multi-model setup guide.

## Dependencies

**Core Dependencies** (see requirements.txt):
- `google-generativeai`: Gemini API client
- `PyYAML`: Configuration and prompt management
- `pydantic`: Data validation (minimal usage)
- `python-dotenv`: Load environment variables from .env file
- Standard library: subprocess, pathlib, json, dataclasses, re, uuid

**Optional Provider Dependencies** (install as needed):
- `openai`: OpenAI API client (for GPT models)
- `anthropic`: Anthropic API client (for Claude models)
- `ollama`: Ollama client (for local models)

**Installing Provider Dependencies:**
```bash
# For OpenAI support
pip install openai

# For Anthropic support
pip install anthropic

# For Ollama support (also need Ollama installed locally)
pip install ollama
```

## Testing

**Validate configuration:**
```bash
python test_multimodel.py
```

**Test end-to-end visualization:**
```bash
python dsstar2.py --data-files data/test.csv --query "Create a visualization showing the data" --max-rounds 1
```

## Common Workflows

### Debugging a Failed Run
When a pipeline run fails:

1. Check the logs:
```bash
cat runs/<run_id>/logs/pipeline.log     # Structured pipeline events
cat runs/<run_id>/logs/execution.log    # Code execution output
```

2. Review the step artifacts:
```bash
ls runs/<run_id>/steps/                 # List all steps
cat runs/<run_id>/steps/XXX_*/prompt.md # See prompts sent
cat runs/<run_id>/steps/XXX_*/code.py   # See generated code
cat runs/<run_id>/steps/XXX_*/result.txt # See execution results
```

3. Resume with edits:
```bash
# Edit the last generated code
python dsstar2.py --edit-last --resume <run_id>

# Or resume from where it failed
python dsstar2.py --resume <run_id>
```

### Optimizing for Cost
To minimize API costs:

1. Use cheaper models for simple agents (see MULTIMODEL.md for cost comparison)
2. Use Ollama (local, free) for development
3. Reduce `max_refinement_rounds` (default: 5)
4. Set `execution_timeout` lower to fail fast (default: 60s)

Example cost-optimized config:
```yaml
model_id:
  Analyzer: ollama      # Free local
  Planner: gemini       # Cheap cloud
  Coder: gemini         # Cheap cloud
  Verifier: ollama      # Free local
  Router: ollama        # Free local
  Debugger: gemini      # Cheap cloud
  Finalyzer: ollama     # Free local

model_name:
  gemini: "gemini-2.5-flash"
  ollama: "codellama"
```

## Project Files Overview

- **dsstar2.py**: Main visualization pipeline implementation
- **prompt.yaml**: Agent prompt templates for analysis and visualization
- **config.yaml**: Model and pipeline configuration
- **test_multimodel.py**: Provider validation script
- **requirements.txt**: Python dependencies
- **CLAUDE.md**: This file
- **README.md**: Project documentation

## Important Notes

1. **Config validation**: Both `model_id` and `model_name` dictionaries are required and must be complete
2. **API keys**: Use .env file, never hardcode - load from environment variables
3. **Resume capability**: Pipeline state saved after each step - safe to interrupt and resume
4. **Code execution**: Runs in subprocess with timeout - failures are caught and debugged
5. **Visualization verification**: Verifier uses vision models to validate PNG output
6. **Artifacts**: All outputs preserved in `runs/<run_id>/` for reproducibility

## Troubleshooting

**"model_id and model_name must be defined in config.yaml"**
- Ensure both dictionaries exist in config.yaml
- See config.multimodel.example.yaml for template

**"Missing agent definitions in model_id"**
- All 7 agents must be defined: Analyzer, Planner, Coder, Verifier, Router, Debugger, Finalyzer

**"Missing model definitions for providers"**
- Every provider used in model_id must have an entry in model_name
- Example: If using `Analyzer: gemini`, must have `gemini: "gemini-2.5-flash"` in model_name

**"API key not found in environment"**
- Check .env file has correct key name (GEMINI_KEY, OPENAI_KEY, ANTHROPIC_KEY)
- Ensure .env file is in project root
- Try: `source .env` or restart terminal

**Import errors for provider SDKs**
- Install missing provider: `pip install openai anthropic ollama`
- Or use uv: `uv sync`
