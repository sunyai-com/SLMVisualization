# DS-STAR: Data Science Multi-Agent Framework

DSvisualization (Data Science - Structured Thought and Action) is a Python-based multi-agent framework for automating data science tasks with **advanced visualization capabilities** and **vision-based quality verification**.

## Key Features

### Core Capabilities
- **Multi-Model Support**: Use different AI providers for different agents (Gemini, OpenAI, Anthropic, Ollama)
- **Agentic Workflow**: 7 specialized AI agents collaborate to solve data science problems
- **Reproducibility**: Complete auditability with all steps, prompts, and results saved
- **Interactive & Resume-able**: Pause, resume, and edit code during execution

### Visualization Pipeline
- **Automatic Chart Generation**: AI selects and creates appropriate visualizations
- **Publication Quality**: chart outputs with professional styling
- **Iterative Refinement**: automatic improvement iterations
- **Vision-Based Verification**: AI visually inspects generated charts for quality

### Vision Enhancement
- **AI That Sees**: VLM inspect actual PNG outputs
- **Quality Control**: Detects overlapping labels, poor colors, rendering bugs, and aesthetic issues
- **Multi-Provider Vision**: Support various LLM and VLM models

## Quick Start

### Installation

```bash
# Clone repository
git clone <repository-url>
cd dsvisualization

# Set up virtual environment
uv sync

### Configuration

Create a `.env` file with API keys:

```bash
# .env
GEMINI_KEY='your-gemini-api-key'
OPENAI_KEY='your-openai-api-key'
ANTHROPIC_KEY='your-anthropic-api-key'
```

Create `config.yaml` for model configuration:

```yaml
# Multi-model configuration
model_id:
  Analyzer: gemini
  Planner: openai
  Coder: anthropic
  Verifier: openai          # Vision-capable for visualization
  Router: gemini
  Debugger: openai
  Finalyzer: gemini

model_name:
  gemini: "gemini-2.5-flash"
  openai: "gpt-4o"          # Vision-capable
  anthropic: "claude-3-5-sonnet-20241022"

max_refinement_rounds: 5
mode: "visualization"        # Enable visualization mode
```

### Basic Usage

#### Data Analysis and Visualization Generation
```bash
uv run dsstar.py --data-files sales.csv --query "Create a bar chart showing sales by region"
```

#### With Vision Verification
```python
from dsstar2 import DSConfig, DSStarLangGraph
import yaml

# Load vision-enabled config
with open("config.yaml") as f:
    config = DSConfig(**yaml.safe_load(f))

agent = DSStarLangGraph(config)

# Generate visualization with AI visual inspection
result = agent.run(
    query="Create a professional bar chart showing sales by region",
    data_files=["sales_data.csv"]
)

print(f"Visualization: runs/{result['run_id']}/visualizations/latest.png")
```

## How It Works

### The 7-Agent Pipeline

1. **Analyzer**: Examines data structure and generates summaries
2. **Planner**: Creates step-by-step plan to answer the query
3. **Coder**: Generates Python code to execute the plan
4. **Verifier**: Checks if results are sufficient (with optional vision inspection)
5. **Router**: Decides next action (refine, add step, or finalize)
6. **Debugger**: Automatically fixes code execution errors
7. **Finalyzer**: Formats final output in specified format

### Workflow

```
Data Files → Analyzer → Planner → Coder → Execute Code
                            ↑         ↓
                          Router ← Verifier (with Vision)
                                      ↓
                                 Finalyzer → Results
```

### Vision Verification
1. Code generates visualization PNG
2. Verifier receives both code AND actual image
3. AI visually inspects for:
   - Readable labels (no overlaps)
   - Appropriate colors
   - Correct scale and aspect ratio
   - No rendering artifacts
   - Professional quality
4. Router triggers refinement if issues detected

```
Code looks correct AND image looks professional → Pass
Otherwise → Router requests specific fixes
```

## Usage Examples

### Example 1: Sales Analysis with Visualization

```python
from dsstar2 import DSConfig, DSStarLangGraph
import yaml

config = DSConfig(**yaml.safe_load(open("config.yaml")))
agent = DSStarLangGraph(config)

result = agent.run(
    query="Analyze sales trends and create a line chart",
    data_files=["monthly_sales.csv"]
)

print(f"Output: runs/{result['run_id']}/visualizations/latest.png")
```

### Example 2: Multi-File Analysis

```bash
uv run dsstar.py --data-files products.csv regions.csv \
  --query "Create a grouped bar chart comparing products across regions"
```

### Example 3: Resume Interrupted Run

```bash
uv run dsstar.py --resume run_20231215_abc123
```

### Example 4: Edit Code During Run

```bash
uv run dsstar.py --edit-last --resume run_20231215_abc123
```

## Configuration Options

### Required Settings

```yaml
model_id:
  # All 7 agents must be assigned
  Analyzer: gemini
  Planner: openai
  Coder: anthropic
  Verifier: openai
  Router: gemini
  Debugger: openai
  Finalyzer: gemini

model_name:
  # Each provider must have a model specified
  gemini: "gemini-2.5-flash"
  openai: "gpt-4o"
  anthropic: "claude-3-5-sonnet-20241022"
  ollama: "codellama"  # For local models
```

### Optional Settings

```yaml
run_id: "custom_run_id"           # Specific run identifier
max_refinement_rounds: 5          # Max iterations
interactive: false                # Pause between steps
auto_debug: true                  # Auto-fix errors
execution_timeout: 60             # Code execution timeout (seconds)
preserve_artifacts: true          # Save all steps
mode: "visualization"             # Enable visualization mode
```

### Vision-Capable Models

| Provider | Model | Vision Support | Cost |
|----------|-------|----------------|------|
| OpenAI | gpt-4o | Yes | $$$ |
| OpenAI | gpt-4o-mini | Yes | $$ |
| Anthropic | claude-3-5-sonnet-20241022 | Yes | $$$ |
| Google | gemini-1.5-flash | Yes | $ |
| Google | gemini-2.5-flash | No | $ |

## Output Structure

```
runs/{run_id}/
├── steps/
│   ├── 000_analyzer_*/
│   │   ├── prompt.md
│   │   ├── code.py
│   │   ├── result.txt
│   │   └── metadata.json
│   ├── 001_planner_*/
│   └── ...
├── exec_env/                   # Temporary execution scripts
├── logs/
│   ├── pipeline.log
│   └── execution.log
├── final_output/
│   ├── result.json
|   └── visualization.png
└── pipeline_state.json         # For resume
```

## Vision Verification Details

### What Vision Detects

| Issue | Code-Based | Vision-Based |
|-------|------------|--------------|
| Overlapping text | ❌ | ✅ |
| Poor color choices | ❌ | ✅ |
| Unreadable fonts | ❌ | ✅ |
| Rendering bugs | ❌ | ✅ |
| Bad layout | ❌ | ✅ |
| Legend positioning | ❌ | ✅ |
| Overall aesthetics | ❌ | ✅ |

### Cost per Visualization (3 refinement rounds)

| Model | Without Vision | With Vision | Increase |
|-------|----------------|-------------|----------|
| gpt-4o-mini | $0.0005 | $0.0015 | 3x |
| gpt-4o | $0.0075 | $0.0225 | 3x |
| claude-3-5-sonnet | $0.009 | $0.027 | 3x |
| gemini-1.5-flash | $0.00024 | $0.00072 | 3x |

**Recommendations:**
- Development: Use `gemini-1.5-flash` (~$0.0007 per viz)
- Production: Use `gpt-4o` or `claude-3-5-sonnet` (~$0.02-0.03 per viz)

## Troubleshooting

### "Missing agent definitions in model_id"
All 7 agents must be defined: Analyzer, Planner, Coder, Verifier, Router, Debugger, Finalyzer

### "API key not found in environment"
- Check `.env` file has correct key name (GEMINI_KEY, OPENAI_KEY, ANTHROPIC_KEY)
- Ensure `.env` file is in project root

### "Model doesn't support vision"
Use a vision-capable model:
```yaml
model_name:
  openai: "gpt-5-nano"  # ✅ Has vision
  # Not: "gpt-3.5-turbo"  # ❌ No vision
```

## Testing

### Test flow
```bash
uv run test_langgraph.py
```

### Validate Configuration
```bash
uv run test_dsstar2.py
```

### Test Visualization Pipeline
```bash
uv run test_visualization.py
```

## Project Files
- `dsstar2.py` - LangGraph-based implementation with vision support
- `config.yaml` - User model and pipeline configuration
- `prompt.yaml` - Agent prompt templates
- `pyproject.toml` - Python dependencies
- `CLAUDE.md` - Detailed documentation for Claude Code

## futher features:
- implement _create_fallback_file in agent of dsstar2.py .
- implement localLLM (OLLAMA_HOST=http://localhost:11434 uv run test_visualization.p)
- implement summarizer after all files are analysied
- use liteLLM to simpiler implementation.
- use multi LLM expert for each step.
- fix verifier and data+query, compare the number of steps to finish the task. 
- Web visualization conversion (D3.js/Plotly) and Interactive web UI for real-time refinement.
