#!/usr/bin/env python3
"""
DS-STAR v2: LangGraph-based Multi-Agent Data Science Framework
Implements the same functionality as dsstar.py using LangGraph for better orchestration.
"""

import os
import json
import subprocess
import re
import uuid
from typing import List, Dict, Tuple, Optional, Any, Literal
from pathlib import Path
import sys
import yaml
from dataclasses import dataclass, asdict
from datetime import datetime
import dotenv
import google.generativeai as genai
import sqlite3

# LangGraph imports
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
from typing_extensions import TypedDict

# Import CSV analyzer
sys.path.insert(0, str(Path(__file__).parent / "tools"))
from csv_analyzer import analyze_csv

dotenv.load_dotenv()

# =============================================================================
# CONFIGURATION & STORAGE
# =============================================================================

@dataclass
class DSConfig:
    """Centralized configuration for the entire pipeline."""
    run_id: str = None
    max_refinement_rounds: int = 5
    model_provider: Dict[str, str] = None  # Maps agent name to "provider:model_name" (e.g., {"Analyzer": "ollama:qwen3-vl:8b"})
    interactive: bool = False
    auto_debug: bool = True
    execution_timeout: int = 60
    preserve_artifacts: bool = True
    runs_dir: str = "runs"
    data_dir: str = "data"
    code_library_dir: str = "code_library"
    prompt_file: str = "prompt.yaml"  # Prompt file to use (e.g., "prompt_visualization.yaml")
    mode: str = "analysis"  # Mode: "analysis" or "visualization"
    lang: str = "en"  # Language for LLM responses (e.g., "en", "zh", "ja", "fr", "es")

    def __post_init__(self):
        if self.run_id is None:
            self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{uuid.uuid4().hex[:6]}"

        # Ensure run_id is unique by appending incrementing number if directory exists
        base_run_id = self.run_id
        counter = 1
        while Path(self.runs_dir).joinpath(self.run_id).exists():
            self.run_id = f"{base_run_id}{counter}"
            counter += 1

        # Validate model configuration
        self._validate_model_config()

    def _validate_model_config(self):
        """Validate that model configuration is complete and consistent."""
        # Check model_provider is present
        if self.model_provider is None:
            raise ValueError(
                "model_provider must be defined in config.yaml. "
                "Format: agent_name: provider:model_name (e.g., 'ollama:qwen3-vl:8b'). "
                "See config.yaml for examples."
            )

        # Required agent roles
        required_agents = ["Analyzer", "Planner", "Coder", "Verifier", "Router", "Debugger", "Finalyzer"]

        # Check all required agents are defined
        missing_agents = [agent for agent in required_agents if agent not in self.model_provider]
        if missing_agents:
            raise ValueError(
                f"Missing agent definitions in model_provider: {', '.join(missing_agents)}. "
                f"Required agents: {', '.join(required_agents)}"
            )

        # Validate and normalize each agent's model spec to "provider:model_name" format
        normalized_provider = {}
        for agent, spec in self.model_provider.items():
            if ':' in spec:
                # Already in "provider:model_name" format
                normalized_provider[agent] = spec
            else:
                # Infer provider from model name
                spec_lower = spec.lower()
                if 'gemini' in spec_lower or 'flash' in spec_lower:
                    provider = 'gemini'
                elif 'gpt' in spec_lower or 'codex' in spec_lower:
                    provider = 'openai'
                elif 'claude' in spec_lower:
                    provider = 'anthropic'
                elif 'ollama' in spec_lower:
                    provider = 'ollama'
                elif 'qwen' in spec_lower:
                    provider = 'ollama'
                else:
                    raise ValueError(
                        f"Unable to infer provider for {agent}: '{spec}'. "
                        f"Use format 'provider:model_name' (e.g., 'openai:gpt-4-turbo')"
                    )
                normalized_provider[agent] = f"{provider}:{spec}"

        self.model_provider = normalized_provider


class ArtifactStorage:
    """Persistently stores every step of the pipeline for reproducibility."""

    def __init__(self, config: DSConfig):
        self.config = config
        self.run_dir = Path(config.runs_dir) / config.run_id
        self.query = None
        self.data_files = None
        self._setup_directories()

    def _setup_directories(self):
        """Create directory structure for this run."""
        dirs = [
            self.run_dir,
            self.run_dir / "steps",
            self.run_dir / "data_cache",
            self.run_dir / "logs",
            self.run_dir / "final_output"
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)

    def save_step(self, step_id: str, step_type: str, prompt: str,
                  code: Optional[str], result: str, metadata: Dict[str, Any],
                  viz_path: Optional[Path] = None, is_viz_reference: bool = False):
        """Save all artifacts for a single pipeline step."""
        step_dir = self.run_dir / "steps" / f"{step_id}"
        step_dir.mkdir(exist_ok=True)

        # Save prompt
        (step_dir / "prompt.md").write_text(prompt, encoding='utf-8')

        # Save generated code
        if code:
            (step_dir / "code.py").write_text(code, encoding='utf-8')

        # Save execution result
        (step_dir / "result.txt").write_text(result, encoding='utf-8')

        # Save visualization if provided
        if viz_path and viz_path.exists():
            import shutil

            if is_viz_reference:
                # For references, DON'T copy - just record the reference in metadata
                metadata["has_visualization"] = False  # No viz in this folder
                metadata["visualization_reference"] = True

                # Record the source path
                try:
                    # Try to make it relative to run_dir
                    rel_path = viz_path.relative_to(self.run_dir)
                    metadata["visualization_source"] = str(rel_path)
                except ValueError:
                    # Use absolute path if can't make relative
                    metadata["visualization_source"] = str(viz_path)
            else:
                # For generated visualizations, copy to step folder
                viz_dest = step_dir / "visualization.png"
                shutil.copy2(viz_path, viz_dest)
                metadata["has_visualization"] = True
                metadata["visualization_generated"] = True

                # For finalyzer, also copy to final_output
                if "finalyzer" in step_type:
                    final_viz = self.run_dir / "final_output" / "visualization.png"
                    final_viz.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(viz_path, final_viz)

        # Save metadata
        metadata.update({
            "timestamp": datetime.now().isoformat(),
            "step_type": step_type,
            "step_id": step_id
        })
        with open(step_dir / "metadata.json", "w", encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

    def get_step(self, step_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a previous step's artifacts."""
        step_dirs = list(self.run_dir.glob(f"steps/{step_id}_*"))
        if not step_dirs:
            return None

        step_dir = step_dirs[0]
        return {
            "prompt": (step_dir / "prompt.md").read_text(encoding='utf-8'),
            "code": (step_dir / "code.py").read_text(encoding='utf-8')
                   if (step_dir / "code.py").exists() else None,
            "result": (step_dir / "result.txt").read_text(encoding='utf-8'),
            "metadata": json.loads((step_dir / "metadata.json").read_text())
        }

    def list_steps(self) -> List[Dict[str, Any]]:
        """List all steps in chronological order."""
        steps = []
        for step_path in sorted(self.run_dir.glob("steps/*")):
            with open(step_path / "metadata.json") as f:
                metadata = json.load(f)
                steps.append(metadata)
        return steps

    def get_current_state(self) -> Dict[str, Any]:
        """Load the pipeline state."""
        state_file = self.run_dir / "pipeline_state.json"
        if state_file.exists():
            return json.loads(state_file.read_text())
        return {"current_step": 0, "completed_steps": [], "plan": [], "data_descriptions": {}}

    def save_state(self, state: Dict[str, Any]):
        """Save the pipeline state."""
        state_file = self.run_dir / "pipeline_state.json"
        state_file.write_text(json.dumps(state, indent=2, ensure_ascii=False))

    def save_config(self):
        """Save configuration parameters to param.txt for reproducibility."""
        param_file = self.run_dir / "param.txt"

        # Format configuration as human-readable text
        config_text = "=" * 80 + "\n"
        config_text += "DS-STAR Session Configuration Parameters\n"
        config_text += "=" * 80 + "\n"
        config_text += f"Timestamp: {datetime.now().isoformat()}\n"
        config_text += f"Run ID: {self.config.run_id}\n\n"

        config_text += "Query and Dataset Information:\n"
        config_text += "-" * 80 + "\n"
        if self.query:
            config_text += f"Query: {self.query}\n"
        if self.data_files:
            config_text += f"Data Files: {', '.join(self.data_files)}\n"
        config_text += "\n"

        config_text += "Pipeline Configuration:\n"
        config_text += "-" * 80 + "\n"
        config_text += f"Max Refinement Rounds: {self.config.max_refinement_rounds}\n"
        config_text += f"Interactive Mode: {self.config.interactive}\n"
        config_text += f"Auto Debug: {self.config.auto_debug}\n"
        config_text += f"Execution Timeout (seconds): {self.config.execution_timeout}\n"
        config_text += f"Preserve Artifacts: {self.config.preserve_artifacts}\n"
        config_text += f"Mode: {self.config.mode}\n"
        config_text += f"Language: {self.config.lang}\n\n"

        config_text += "Model Configuration:\n"
        config_text += "-" * 80 + "\n"
        if self.config.model_provider:
            for agent, spec in self.config.model_provider.items():
                config_text += f"{agent:15} {spec}\n"
        config_text += "\n"

        config_text += "Directory Configuration:\n"
        config_text += "-" * 80 + "\n"
        config_text += f"Runs Directory: {self.config.runs_dir}\n"
        config_text += f"Data Directory: {self.config.data_dir}\n"
        config_text += f"Code Library Directory: {self.config.code_library_dir}\n"
        config_text += f"Prompt File: {self.config.prompt_file}\n"

        param_file.write_text(config_text, encoding='utf-8')


class ModelProvider:
    """Abstraction layer for a single LLM provider instance."""

    def __init__(self, provider_name: str, model_name: str):
        """Initialize a specific provider with a specific model.

        Args:
            provider_name: Provider type (gemini, openai, anthropic, ollama)
            model_name: Specific model to use (e.g., "gemini-2.5-flash")
        """
        self.provider_name = provider_name
        self.model_name = model_name
        self.client = None
        self._initialize_provider()

    def _initialize_provider(self):
        """Initialize the specific provider."""
        if self.provider_name == "gemini":
            self._init_gemini()
        elif self.provider_name == "openai":
            self._init_openai()
        elif self.provider_name == "anthropic":
            self._init_anthropic()
        elif self.provider_name == "ollama":
            self._init_ollama()
        elif self.provider_name == "lmstudio":
            self._init_lmstudio()
        else:
            raise ValueError(f"Unsupported provider: {self.provider_name}")

    def _init_gemini(self):
        """Initialize Gemini provider."""
        api_key = os.getenv("GEMINI_KEY") or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_KEY not found in environment")
        genai.configure(api_key=api_key)
        self.client = genai.GenerativeModel(self.model_name)

    def _init_openai(self):
        """Initialize OpenAI provider."""
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package not installed. Run: pip install openai")

        api_key = os.getenv("OPENAI_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_KEY not found in environment")

        self.client = OpenAI(api_key=api_key)

    def _init_anthropic(self):
        """Initialize Anthropic provider."""
        try:
            import anthropic
        except ImportError:
            raise ImportError("anthropic package not installed. Run: pip install anthropic")

        api_key = os.getenv("ANTHROPIC_KEY") or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_KEY not found in environment")

        self.client = anthropic.Anthropic(api_key=api_key)

    def _init_ollama(self):
        """Initialize Ollama provider."""
        try:
            import ollama
        except ImportError:
            raise ImportError("ollama package not installed. Run: pip install ollama")

        # Use fixed localhost host for simplicity
        self.client = ollama.Client(host="http://localhost:11434")

    def _init_lmstudio(self):
        """Initialize LM Studio provider (OpenAI-compatible API)."""
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package not installed. Run: pip install openai")

        # LM Studio uses OpenAI-compatible API on localhost:1234
        # No API key required for local LM Studio server
        self.client = OpenAI(
            base_url="http://localhost:1234/v1",
            api_key="lm-studio"  # LM Studio doesn't require a real API key
        )

    def supports_vision(self) -> bool:
        """Check if this model supports vision/image inputs."""
        vision_models = {
            "gpt-5-nano", "gpt-4o-mini", 
            "claude-3-haiku-20240307",
            "gemini-3.1-flash-lite-preview",
            "qwen3-vl:8b"
        }
        return self.model_name in vision_models

    def call_model(self, prompt: str) -> str:
        """Call this provider's model with the given prompt."""
        if self.provider_name == "gemini":
            return self._call_gemini(prompt)
        elif self.provider_name == "openai":
            return self._call_openai(prompt)
        elif self.provider_name == "anthropic":
            return self._call_anthropic(prompt)
        elif self.provider_name == "ollama":
            return self._call_ollama(prompt)
        elif self.provider_name == "lmstudio":
            return self._call_lmstudio(prompt)
        else:
            raise ValueError(f"Unknown provider: {self.provider_name}")

    def call_model_with_image(self, prompt: str, image_path: Path) -> str:
        """Call this provider's model with both text prompt and image.

        Args:
            prompt: Text prompt
            image_path: Path to image file (PNG, JPG, etc.)

        Returns:
            Model's text response
        """
        # Handle case where image_path is None
        if image_path is None:
            print("Warning: No visualization path provided. Falling back to text-only analysis.")
            return self.call_model(prompt)

        if not self.supports_vision():
            print(f"Warning: Model {self.model_name} doesn't support vision. Falling back to text-only.")
            return self.call_model(prompt)

        if self.provider_name == "gemini":
            return self._call_gemini_vision(prompt, image_path)
        elif self.provider_name == "openai":
            return self._call_openai_vision(prompt, image_path)
        elif self.provider_name == "anthropic":
            return self._call_anthropic_vision(prompt, image_path)
        elif self.provider_name == "ollama":
            return self._call_ollama_vision(prompt, image_path)
        elif self.provider_name == "lmstudio":
            return self._call_lmstudio_vision(prompt, image_path)
        else:
            # Fallback for providers without vision support
            return self.call_model(prompt)

    def _call_gemini(self, prompt: str) -> str:
        """Call Gemini API."""
        response = self.client.generate_content(prompt)
        return response.text

    def _call_openai(self, prompt: str) -> str:
        """Call OpenAI API (supports both Chat Completions and Responses API)."""
        # Check if this is a Responses API model (gpt-5.x or similar)
        if "gpt-5" in self.model_name.lower() or "responses" in self.model_name.lower():
            # Use Responses API for newer models
            try:
                response = self.client.responses.create(
                    model=self.model_name,
                    instructions="You are a helpful assistant.",
                    input=prompt,
                )
                return response.output_text
            except Exception as e:
                # Fallback to Chat Completions if Responses API fails
                print(f"[Warn] Responses API failed ({e}), falling back to Chat Completions")
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=1.0,
                )
                return response.choices[0].message.content
        else:
            # Use Chat Completions API for standard models
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=1.0,
            )
            return response.choices[0].message.content

    def _call_anthropic(self, prompt: str) -> str:
        """Call Anthropic API."""
        message = self.client.messages.create(
            model=self.model_name,
            max_tokens=4096,
            messages=[{"role": "user", "content": prompt}]
        )
        return message.content[0].text

    def _call_ollama(self, prompt: str) -> str:
        """Call Ollama API."""
        response = self.client.chat(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}]
        )
        return response['message']['content']

    def _call_lmstudio(self, prompt: str) -> str:
        """Call LM Studio API (OpenAI-compatible)."""
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7
        )
        return response.choices[0].message.content

    # =========================================================================
    # VISION-CAPABLE MODEL METHODS
    # =========================================================================

    def _call_openai_vision(self, prompt: str, image_path: Path) -> str:
        """Call OpenAI vision model with image."""
        import base64

        # Ensure path is absolute and exists
        image_path = Path(image_path).resolve()
        if not image_path.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")

        # Read and encode image
        with open(image_path, "rb") as image_file:
            image_data = base64.b64encode(image_file.read()).decode('utf-8')

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_data}"
                        }
                    }
                ]
            }],
            #max_tokens=4096 # max_completion_tokens=4096 is valid parameter here for nano models
        )
        return response.choices[0].message.content

    def _call_anthropic_vision(self, prompt: str, image_path: Path) -> str:
        """Call Anthropic Claude vision model with image."""
        import base64

        # Ensure path is absolute and exists
        image_path = Path(image_path).resolve()
        if not image_path.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")

        # Read and encode image
        with open(image_path, "rb") as image_file:
            image_data = base64.b64encode(image_file.read()).decode('utf-8')

        # Determine media type
        suffix = image_path.suffix.lower()
        media_type = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".gif": "image/gif",
            ".webp": "image/webp"
        }.get(suffix, "image/png")

        message = self.client.messages.create(
            model=self.model_name,
            max_tokens=4096,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": image_data
                        }
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }]
        )
        return message.content[0].text

    def _call_gemini_vision(self, prompt: str, image_path: Path) -> str:
        """Call Gemini vision model with image."""
        from PIL import Image

        # Ensure path is absolute and exists
        image_path = Path(image_path).resolve()
        if not image_path.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")

        # Load image
        image = Image.open(image_path)

        # Generate content with both text and image
        response = self.client.generate_content([prompt, image])
        return response.text

    def _call_ollama_vision(self, prompt: str, image_path: Path) -> str:
        """Call Ollama vision model with image."""
        import base64

        # Ensure path is absolute and exists
        image_path = Path(image_path).resolve()
        if not image_path.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")

        # Read and encode image
        with open(image_path, "rb") as image_file:
            image_data = base64.b64encode(image_file.read()).decode('utf-8')

        response = self.client.chat(
            model=self.model_name,
            messages=[{
                "role": "user",
                "content": prompt,
                "images": [image_data]
            }]
        )
        return response['message']['content']

    def _call_lmstudio_vision(self, prompt: str, image_path: Path) -> str:
        """Call LM Studio vision model with image (OpenAI-compatible API)."""
        import base64

        # Ensure path is absolute and exists
        image_path = Path(image_path).resolve()
        if not image_path.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")

        # Read and encode image
        with open(image_path, "rb") as image_file:
            image_data = base64.b64encode(image_file.read()).decode('utf-8')

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_data}"
                        }
                    }
                ]
            }],
            temperature=0.7
        )
        return response.choices[0].message.content


# =============================================================================
# STATE DEFINITION
# =============================================================================

class DSStarState(TypedDict):
    """State that flows through the LangGraph workflow."""
    # Input
    query: str
    data_files: List[str]

    # Configuration
    config: Dict[str, Any]
    run_id: str

    # Data Analysis Phase
    data_descriptions: Dict[str, str]
    absolute_data_files: List[str]

    # Planning & Execution Phase
    plan: List[str]
    code: Optional[str]
    execution_result: Optional[str]
    execution_error: Optional[str]

    # Verification & Routing
    verification: Optional[str]
    routing_decision: Optional[str]
    iterations: int

    # Finalization
    final_output: Optional[str]

    # Visualization tracking (for visualization mode)
    latest_viz_path: Optional[str]

    # Metadata
    current_phase: str
    completed: bool


# =============================================================================
# LANGGRAPH AGENT NODES
# =============================================================================

class DSStarLangGraph:
    """LangGraph-based DS-STAR implementation."""

    def __init__(self, config: DSConfig):
        self.config = config
        self.storage = ArtifactStorage(config)
        # Configuration will be saved in run() method after query and data_files are known

        # Initialize ModelProviders for each agent
        self.analyzer_model = self._create_model_provider("Analyzer")
        self.compressor_model = self._create_model_provider("Analyzer")  # Use same as Analyzer for compression
        self.planner_model = self._create_model_provider("Planner")
        self.coder_model = self._create_model_provider("Coder")
        self.verifier_model = self._create_model_provider("Verifier")
        self.router_model = self._create_model_provider("Router")
        self.debugger_model = self._create_model_provider("Debugger")
        self.finalyzer_model = self._create_model_provider("Finalyzer")

        # Load prompts from configurable file
        prompt_file = config.prompt_file if hasattr(config, 'prompt_file') else "prompt.yaml"
        with open(prompt_file, "r") as f:
            self.prompts = yaml.safe_load(f)

        # Setup execution environment
        self.exec_dir = Path(config.runs_dir) / config.run_id / "exec_env"
        self.exec_dir.mkdir(parents=True, exist_ok=True)

        # Build the graph
        self.app = self._build_graph()

    def _create_model_provider(self, agent_name: str) -> ModelProvider:
        """Create a ModelProvider instance for a specific agent."""
        spec = self.config.model_provider[agent_name]  # e.g., "ollama:qwen3-vl:8b"
        provider_name, model_name = spec.split(":", 1)  # Split on first colon only
        return ModelProvider(provider_name, model_name)

    def _get_viz_path(self, state: DSStarState) -> Optional[Path]:
        """Get latest visualization path as Path object if it exists."""
        viz_str = state.get("latest_viz_path")
        if viz_str:
            # Ensure path is absolute and resolved
            viz_path = Path(viz_str).resolve()
            return viz_path if viz_path.exists() else None
        return None

    def _add_language_instruction(self, prompt: str) -> str:
        """Add language instruction to the prompt based on config.lang."""
        if not self.config.lang or self.config.lang.lower() == "en":
            return prompt

        # Language instruction mapping
        lang_instructions = {
            "zh": "请用中文回答。",
            "ja": "日本語で答えてください。",
            "fr": "Veuillez répondre en français.",
            "es": "Por favor, responda en español.",
            "de": "Bitte antworte auf Deutsch.",
            "pt": "Por favor, responda em português.",
            "ko": "한국어로 답변해주세요.",
            "ru": "Пожалуйста, ответьте на русском языке.",
            "it": "Per favore, rispondi in italiano.",
            "nl": "Antwoord alstublieft in het Nederlands.",
        }

        lang_code = self.config.lang.lower()
        instruction = lang_instructions.get(lang_code)

        if instruction:
            return f"{prompt}\n\n{instruction}"
        else:
            # For unsupported languages, add a generic instruction
            return f"{prompt}\n\nPlease respond in {self.config.lang}."

    # =========================================================================
    # AGENT NODE FUNCTIONS
    # =========================================================================

    def analyze_data_node(self, state: DSStarState) -> DSStarState:
        """Analyzer agent: Load and describe data files."""
        print(f"\n{'='*60}")
        print(f"PHASE: DATA ANALYSIS")
        print(f"{'='*60}")

        data_descriptions = {}
        absolute_data_files = []
        analysis_errors = []

        for filename in state["data_files"]:
            print(f"Analyzing {filename}...")

            # Get absolute path
            abs_path = str(Path(self.config.data_dir).joinpath(filename).resolve())
            absolute_data_files.append(abs_path)

            is_error = False
            error_message = None

            # Check if file is a CSV - use CSV analyzer tool
            if abs_path.lower().endswith('.csv'):
                print(f"  Using CSV analyzer tool for {filename}...")
                try:
                    # Capture output from CSV analyzer
                    import io
                    from contextlib import redirect_stdout

                    output_buffer = io.StringIO()
                    with redirect_stdout(output_buffer):
                        print(f"[DEBUG] Starting analyze_csv for {abs_path}", file=sys.stderr)
                        analyze_csv(abs_path)
                        print(f"[DEBUG] Finished analyze_csv", file=sys.stderr)

                    exec_result = output_buffer.getvalue()
                    code = None # No code generated for CSV analysis, using tool
                    prompt = f"Analyzing result for TABLE data from CSV file: {abs_path}"
                    print(f"  ✓ CSV analysis complete ({len(exec_result)} chars)")

                except Exception as e:
                    is_error = True
                    error_message = f"Error analyzing {filename} with CSV tool: {e}"
                    print(f"  Error: {error_message}")
                    import traceback
                    print(f"[DEBUG] Traceback: {traceback.format_exc()}", file=sys.stderr)
                    exec_result = error_message
                    code = None
                    prompt = f"CSV analyzer error for: {abs_path}"
            elif abs_path.lower().endswith('.txt'):
                # TXT files: directly read content without LLM
                print(f"  Load TXT file for {filename}...")
                try:
                    with open(abs_path, 'r', encoding='utf-8') as f:
                        txt_content = f.read()

                    # Store the entire file content
                    exec_result = txt_content
                    code = None
                    prompt = f"TXT file content read from: {abs_path}"

                    print(f"  ✓ TXT file read successfully ({len(txt_content)} chars)")

                except UnicodeDecodeError:
                    is_error = True
                    error_message = f"Error: File {filename} is not valid UTF-8 text"
                    print(f"  Error: {error_message}")
                    exec_result = error_message
                    code = None
                    prompt = f"Error reading TXT file: {abs_path}"
                except Exception as e:
                    is_error = True
                    error_message = f"Error reading {filename}: {e}"
                    print(f"  Error: {error_message}")
                    exec_result = error_message
                    code = None
                    prompt = f"Error reading TXT file: {abs_path}"
            else:
                # Non-CSV, Non-TXT files: use LLM-based analysis
                print(f"  Using LLM-based analysis for {filename}...")
                try:
                    prompt = self.prompts["analyzer"].format(filename=abs_path)
                    prompt = self._add_language_instruction(prompt)
                    response = self.analyzer_model.call_model(prompt)
                    code = self._extract_code_block(response)

                    # Execute analysis code
                    exec_result, error, viz_path = self._execute_code(code, [abs_path])

                    if error:
                        is_error = True
                        error_message = f"Error analyzing {filename}: {error}"
                        print(f"  Error: {error_message}")
                        exec_result = error_message
                except Exception as e:
                    is_error = True
                    error_message = f"Error analyzing {filename}: {str(e)}"
                    print(f"  Error: {error_message}")
                    exec_result = error_message
                    code = None
                    prompt = f"Error during analysis: {abs_path}"

            data_descriptions[abs_path] = exec_result

            # Save artifact
            self._save_step_artifact(
                f"analyzer_{Path(filename).stem}",
                prompt, code, exec_result, {"filename": filename, "is_error": is_error}
            )

            # Track errors
            if is_error:
                analysis_errors.append(error_message)

        # Compress data descriptions to save storage and improve prompt efficiency
        if data_descriptions and not analysis_errors:
            print("Compressing data descriptions...")
            try:
                # Format analysis results for compression
                data_files_result = "\n\n".join([
                    f"File: {filename}\n{description}"
                    for filename, description in data_descriptions.items()
                ])

                # Call compressor agent
                prompt = self.prompts["compresser"].format(data_files=data_files_result)
                prompt = self._add_language_instruction(prompt)

                compressed_result = self.compressor_model.call_model(prompt)

                # Store compressed descriptions
                data_descriptions_compressed = {
                    filename: f"{compressed_result}"
                    for filename in data_descriptions.keys()
                }

                # Save compression artifact
                self._save_step_artifact(
                    "compressor",
                    prompt,
                    None,
                    compressed_result,
                    {"original_files": len(data_descriptions), "compression_complete": True}
                )

                # Use compressed descriptions for downstream tasks
                data_descriptions = data_descriptions_compressed
                print(f"  ✓ Compressed {len(data_descriptions)} data descriptions")

            except Exception as e:
                print(f"  ⚠ Compression failed: {e}. Continuing with uncompressed descriptions...")
                # Continue with uncompressed descriptions if compression fails

        # If any analysis errors occurred, exit with error state
        if analysis_errors:
            error_summary = "\n".join([f"  - {err}" for err in analysis_errors])
            final_error_message = f"ANALYSIS FAILED:\n{error_summary}"

            print(f"\n{'='*60}")
            print(f"ANALYSIS ERROR - EXITING PIPELINE")
            print(f"{'='*60}")
            print(final_error_message)

            # Save error state artifact
            self._save_step_artifact(
                "analyzer_error",
                "Data analysis phase encountered errors",
                None,
                final_error_message,
                {"analysis_errors": analysis_errors, "phase": "analysis_error"}
            )

            # Return error state that will terminate the pipeline
            return {
                **state,
                "data_descriptions": data_descriptions,
                "absolute_data_files": absolute_data_files,
                "current_phase": "error",
                "execution_error": final_error_message,
                "completed": True  # Mark as completed to skip remaining phases
            }

        return {
            **state,
            "data_descriptions": data_descriptions,
            "absolute_data_files": absolute_data_files,
            "current_phase": "planning"
        }

    def planner_init_node(self, state: DSStarState) -> DSStarState:
        """Planner agent: Create initial analysis plan."""
        print(f"\n{'='*60}")
        print(f"PHASE: INITIAL PLANNING")
        print(f"{'='*60}")

        data_desc_str = "\n".join([f"File: {k}\n{v}" for k, v in state["data_descriptions"].items()])

        # Initial planning
        print("Creating initial plan...")
        prompt = self.prompts["planner_init"].format(
            query=state["query"],
            summaries=data_desc_str
        )
        prompt = self._add_language_instruction(prompt)

        response = self.planner_model.call_model(prompt)
        new_step = response.strip()

        # Save artifact
        self._save_step_artifact("planner_init", prompt, None, new_step, {
            "query": state["query"],
            "plan_length": 0
        })

        return {
            **state,
            "plan": [new_step],
            "current_phase": "coding"
        }

    def planner_node(self, state: DSStarState) -> DSStarState:
        """Planner agent: Extend analysis plan with next step."""
        print(f"\n{'='*60}")
        print(f"PHASE: NEXT STEP PLANNING")
        print(f"{'='*60}")

        data_desc_str = "\n".join([f"File: {k}\n{v}" for k, v in state["data_descriptions"].items()])

        # Next step planning
        print(f"Planning next step (current: {len(state['plan'])} steps)...")
        plan_str = "\n".join(f"{i+1}. {step}" for i, step in enumerate(state["plan"]))
        prompt = self.prompts["planner_next"].format(
            query=state["query"],
            summaries=data_desc_str,
            previous_plans=plan_str,
            result=state.get("execution_result", ""),
            #current_plan=state["plan"][-1] if state["plan"] else "",
            verifier_decision=state.get("verification", ""),
            routing_decision=state.get("routing_decision", "")
        )
        prompt = self._add_language_instruction(prompt)

        response = self.planner_model.call_model(prompt)
        
        new_step = response.strip()

        # Save artifact
        self._save_step_artifact("planner_next", prompt, None, new_step, {
            "query": state["query"],
            "plan_length": len(state.get("plan", []))
        })

        # Add to plan
        current_plan = state.get("plan", [])
        updated_plan = current_plan + [new_step]

        return {
            **state,
            "plan": updated_plan,
            "current_phase": "coding"
        }

    def coder_node(self, state: DSStarState) -> DSStarState:
        """Coder agent: Generate Python code from plan."""
        print(f"\n{'='*60}")
        print(f"PHASE: CODE GENERATION")
        print(f"{'='*60}")

        data_desc_str = "\n".join([f"File: {k}\n{v}" for k, v in state["data_descriptions"].items()])
        plan_str = "\n".join(f"{i+1}. {step}" for i, step in enumerate(state["plan"]))

        if not state.get("code"):
            # Initial code generation
            print("Generating initial code...")
            prompt = self.prompts["coder_init"].format(
                summaries=data_desc_str,
                plan=plan_str
            )
        else:
            # Extend existing code
            print("Extending code for next step...")
            prompt = self.prompts["coder_next"].format(
                summaries=data_desc_str,
                base_code=state["code"],
                plan=plan_str,
                current_plan=state["plan"][-1],
                verifier_decision=state.get("verification", ""),
                routing_decision=state.get("routing_decision", "")
            )

        prompt = self._add_language_instruction(prompt)
        response = self.coder_model.call_model(prompt)
        code = self._extract_code_block(response)

        # Execute code
        exec_result, error, viz_path = self._execute_code(code, state["absolute_data_files"], step_type="coder")

        # Save artifact (new visualization generated, not a reference)
        self._save_step_artifact("coder", prompt, code, exec_result or error or "", {
            "plan_length": len(state["plan"]),
            "has_error": error is not None
        }, viz_path=viz_path, is_viz_reference=False)

        # Update latest_viz_path in state if visualization was generated
        new_state = {
            **state,
            "code": code,
            "execution_result": exec_result,
            "execution_error": error,
            "current_phase": "debugging" if error else "verification"
        }

        # Track the saved visualization path in state
        if viz_path:
            # Compute the path where visualization will be saved in the step folder
            coder_steps = sorted(self.storage.run_dir.glob("steps/*_coder"), reverse=True)
            if coder_steps:
                saved_viz_path = (coder_steps[0] / "visualization.png").resolve()
                new_state["latest_viz_path"] = str(saved_viz_path)
                print(f"  ✓ Visualization will be saved to: {saved_viz_path}")
        else:
            new_state["execution_error"] = (new_state.get("execution_error") or "") + "\nNo visualization generated."

        return new_state

    def debugger_node(self, state: DSStarState) -> DSStarState:
        """Debugger agent: Fix code execution errors."""
        print(f"\n{'='*60}")
        print(f"PHASE: DEBUGGING")
        print(f"{'='*60}")

        if not state.get("execution_error"):
            # No error, skip debugging
            return state

        print(f"Debugging error: {state['execution_error'][:100]}...")

        data_desc_str = "\n".join([f"File: {k}\n{v}" for k, v in state["data_descriptions"].items()])
        filenames = ", ".join(state["absolute_data_files"])

        prompt = self.prompts["debugger"].format(
            summaries=data_desc_str,
            code=state["code"],
            bug=state["execution_error"],
            filenames=filenames
        )
        prompt = self._add_language_instruction(prompt)

        response = self.debugger_model.call_model(prompt)
        fixed_code = self._extract_code_block(response)

        # Re-execute fixed code
        exec_result, error, viz_path = self._execute_code(fixed_code, state["absolute_data_files"], step_type="debugger")

        # Save artifact (new visualization generated during debugging, not a reference)
        self._save_step_artifact("debugger", prompt, fixed_code, exec_result or error or "", {
            "original_error": state["execution_error"],
            "fixed": error is None
        }, viz_path=viz_path, is_viz_reference=False)

        # Update latest_viz_path in state if visualization was generated
        new_state = {
            **state,
            "code": fixed_code,
            "execution_result": exec_result,
            "execution_error": error,
            "current_phase": "verification" if not error else "debugging"
        }

        # Track the saved visualization path in state
        if viz_path:
            # Compute the path where visualization will be saved in the step folder
            debugger_steps = sorted(self.storage.run_dir.glob("steps/*_debugger"), reverse=True)
            if debugger_steps:
                saved_viz_path = (debugger_steps[0] / "visualization.png").resolve()
                new_state["latest_viz_path"] = str(saved_viz_path)
                print(f"  ✓ Visualization will be saved to: {saved_viz_path}")
        else:
            error_msg = "No visualization generated."
            new_state["execution_error"] = (new_state["execution_error"] + "\n" + error_msg) if new_state["execution_error"] else error_msg

        return new_state

    def verifier_node(self, state: DSStarState) -> DSStarState:
        """Verifier agent: Check if results answer the query."""
        print(f"\n{'='*60}")
        print(f"PHASE: VERIFICATION")
        print(f"{'='*60}")

        # Vision is MANDATORY - this is a visualization framework
        if not self.verifier_model.supports_vision():
            raise ValueError(
                f"Verifier requires a vision-capable model. "
                f"Current model '{self.verifier_model.model_name}' does not support vision. "
                f"Please use a vision-capable model (e.g., gpt-4o, claude-3-5-sonnet, gemini-1.5-pro)."
            )

        # Find the most recent visualization from step folders
        step_dirs = sorted(self.storage.run_dir.glob("steps/*_coder"), reverse=True)
        if not step_dirs:
            step_dirs = sorted(self.storage.run_dir.glob("steps/*_debugger"), reverse=True)

        # Always use vision prompt (this is a visualization framework)
        prompt = self.prompts["verifier"].format(
            visualization_result=state.get("execution_result", ""),
            query=state["query"],
        )
        prompt = self._add_language_instruction(prompt)

        latest_viz_path = self._get_viz_path(state)

        response = self.verifier_model.call_model_with_image(prompt, latest_viz_path)
        
        verification = response.strip()

        print(f"Verification result: {verification}")

        self._save_step_artifact("verifier", prompt, None, verification, {
            "query": state["query"],
        }, viz_path=latest_viz_path, is_viz_reference=True)

        return {
            **state,
            "verification": verification,
            "current_phase": "routing" if verification != "Yes" else "finalization"
        }

    def router_node(self, state: DSStarState) -> DSStarState:
        """Router agent: Decide next action (add step or truncate plan)."""
        print(f"\n{'='*60}")
        print(f"PHASE: ROUTING")
        print(f"{'='*60}")

        plans_str = "\n".join(f"{i+1}. {step}" for i, step in enumerate(state["plan"]))
        data_desc_str = "\n".join([f"File: {k}\n{v}" for k, v in state["data_descriptions"].items()])

        prompt = self.prompts["router"].format(  #no code for router
            query=state["query"],
            summaries=data_desc_str,
            plans=plans_str,
            result=state.get("execution_result", ""),
            #current_plan=state["plan"][-1] if state["plan"] else "",
            verifier_decision=state.get("verification", "")
        )
        prompt = self._add_language_instruction(prompt)

        response = self.router_model.call_model(prompt)

        routing_decision = response.strip()

        print(f"Routing decision: {routing_decision}")

        # Save artifact
        self._save_step_artifact("router", prompt, None, routing_decision, {
            "plan_length": len(state["plan"])
        })

        # Handle plan truncation if needed
        if routing_decision.startswith("Step"):
            try:
                m = re.search(r'\bStep\s*(\d+)', routing_decision)
                step_num = int(m.group(1))
                truncated_plan = state["plan"][:step_num]
                print(f"Truncating plan to step {step_num}")
                return {
                    **state,
                    "plan": truncated_plan,
                    "routing_decision": routing_decision,
                    "iterations": state.get("iterations", 0) + 1,
                    "current_phase": "planning"
                }
            except:
                print("Could not parse truncation, treating as Add Step")

        return { # the default is to add a new step to the plan and continue planning
            **state,
            "routing_decision": routing_decision,
            "iterations": state.get("iterations", 0) + 1,
            "current_phase": "planning"
        }

    def finalyzer_node(self, state: DSStarState) -> DSStarState:
        """Finalyzer agent: Copy results to final output folder or handle errors."""
        print(f"\n{'='*60}")
        print(f"PHASE: FINALIZATION")
        print(f"{'='*60}")

        # Create final output directory
        final_output_dir = self.storage.run_dir / "final_output"
        final_output_dir.mkdir(exist_ok=True)

        # Check if this is an error state
        is_error = state.get("current_phase") == "error" or state.get("execution_error")

        if is_error:
            # Handle error case
            error_message = state.get("execution_error", "Unknown error occurred")
            print(f"Error during pipeline execution:\n{error_message}")

            # Create error result JSON
            final_result = json.dumps({
                "query": state["query"],
                "status": "error",
                "error_message": error_message,
                "phase": state.get("current_phase", "unknown"),
                "data_descriptions": state.get("data_descriptions", {})
            }, indent=2, ensure_ascii=False)

            # Save error output JSON
            output_file = final_output_dir / "result.json"
            final_result = final_result.replace('\\n', '\n')
            output_file.write_text(final_result)
            print(f"  ✓ Error saved to: {output_file}")

            # Save artifact for error state
            self._save_step_artifact(
                "finalyzer_error",
                f"Finalization (Error): {state['query']}",
                None,
                error_message,
                {"query": state["query"], "status": "error"}
            )

            print(f"\n✗ Pipeline completed with error")

            return {
                **state,
                "final_output": final_result,
                "completed": True,
                "current_phase": "completed"
            }

        # Success case - Copy the latest visualization to final_output
        print("Copying results to final output folder...")

        latest_viz_path = self._get_viz_path(state)
        if latest_viz_path and latest_viz_path.exists():
            import shutil
            final_viz = final_output_dir / "visualization.png"
            shutil.copy2(latest_viz_path, final_viz)
            print(f"  ✓ Copied visualization to: {final_viz}")

        # Create a simple JSON result with the execution result
        final_result = json.dumps({
            "query": state["query"],
            "execution_result": state.get("execution_result", ""),
            "plan": state.get("plan", []),
            "status": "completed",
            "visualization": str(final_output_dir / "visualization.png")
        }, indent=2, ensure_ascii=False)

        # Save final output JSON
        output_file = final_output_dir / "result.json"

        #replace "\n" in final_result with actual return characters
        final_result = final_result.replace('\\n', '\n')
        output_file.write_text(final_result)
        print(f"  ✓ Saved result to: {output_file}")

        # Save artifact (reference to existing visualization, no new execution)
        self._save_step_artifact(
            "finalyzer",
            f"Finalization: Copying results for query: {state['query']}",
            None,  # No code generated
            final_result,
            {"query": state["query"], "status": "completed"},
            viz_path=latest_viz_path,
            is_viz_reference=True
        )

        print(f"\n✓ Finalization complete!")

        return {
            **state,
            "final_output": final_result,
            "completed": True,
            "current_phase": "completed"
        }

    # =========================================================================
    # CONDITIONAL EDGE FUNCTIONS
    # =========================================================================

    def should_debug(self, state: DSStarState) -> Literal["debug", "verify"]:
        """Decide whether to debug or verify."""
        if state.get("execution_error") and self.config.auto_debug:
            return "debug"
        return "verify"

    def check_verification(self, state: DSStarState) -> Literal["finalize", "route"]:
        """Check verification result."""
        if state.get("verification").startswith("Yes"):
            return "finalize"
        return "route"

    def check_iterations(self, state: DSStarState) -> Literal["plan", "finalize"]:
        """Check if max iterations reached."""
        if state.get("iterations", 0) >= self.config.max_refinement_rounds:
            print(f"\nMax refinement rounds ({self.config.max_refinement_rounds}) reached")
            return "finalize"
        return "plan"

    def continue_debugging(self, state: DSStarState) -> Literal["debug", "verify"]:
        """Check if debugging should continue."""
        if state.get("execution_error") and self.config.auto_debug:
            return "debug"
        return "verify"

    def check_analysis_phase(self, state: DSStarState) -> Literal["plan_init", "finalize"]:
        """Check if analysis phase completed successfully or had errors."""
        if state.get("current_phase") == "error":
            return "finalize"  # Skip to finalization with error
        return "plan_init"

    # =========================================================================
    # GRAPH CONSTRUCTION
    # =========================================================================

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow."""
        workflow = StateGraph(DSStarState)

        # Add nodes
        workflow.add_node("analyze", self.analyze_data_node)
        workflow.add_node("plan_init", self.planner_init_node)
        workflow.add_node("plan", self.planner_node)
        workflow.add_node("code", self.coder_node)
        workflow.add_node("debug", self.debugger_node)
        workflow.add_node("verify", self.verifier_node)
        workflow.add_node("route", self.router_node)
        workflow.add_node("finalize", self.finalyzer_node)

        # Define workflow edges
        workflow.set_entry_point("analyze")

        # Conditional: Analyze -> Plan Init or Finalize (if error)
        workflow.add_conditional_edges(
            "analyze",
            self.check_analysis_phase,
            {
                "plan_init": "plan_init",
                "finalize": "finalize"
            }
        )

        workflow.add_edge("plan_init", "code")
        workflow.add_edge("plan", "code")

        # Conditional: Code -> Debug or Verify
        workflow.add_conditional_edges(
            "code",
            self.should_debug,
            {
                "debug": "debug",
                "verify": "verify"
            }
        )

        # Conditional: Debug -> Debug again or Verify
        workflow.add_conditional_edges(
            "debug",
            self.continue_debugging,
            {
                "debug": "debug",
                "verify": "verify"
            }
        )

        # Conditional: Verify -> Finalize or Route
        workflow.add_conditional_edges(
            "verify",
            self.check_verification,
            {
                "finalize": "finalize",
                "route": "route"
            }
        )

        # Conditional: Route -> Plan again or Finalize
        workflow.add_conditional_edges(
            "route",
            self.check_iterations,
            {
                "plan": "plan",
                "finalize": "finalize"
            }
        )

        # Finalize ends the workflow
        workflow.add_edge("finalize", END)

        # Compile with checkpointing for resume capability
        # Using SqliteSaver for persistent checkpointing
        db_path = self.storage.run_dir / "checkpoints.db"
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        checkpointer = SqliteSaver(conn)

        return workflow.compile(checkpointer=checkpointer)

    # =========================================================================
    # UTILITY METHODS
    # =========================================================================

    def _extract_code_block(self, response: str) -> str:
        """Extract Python code from markdown blocks."""
        code_blocks = re.findall(r'```(?:python)?\n(.*?)\n```', response, re.DOTALL)
        return code_blocks[0] if code_blocks else response.strip()

    def _execute_code(self, code_script: str, data_files: Optional[List[str]] = None,
                     step_type: Optional[str] = None) -> Tuple[str, Optional[str], Optional[Path]]:
        """Execute code in isolated environment.

        Returns:
            Tuple of (stdout, error, viz_path) where viz_path is the path to any generated PNG file.
        """
        # Validate data files
        if data_files:
            missing = []
            for f in data_files:
                p = Path(f)
                if p.is_absolute():
                    if not p.exists():
                        missing.append(f)
                else:
                    if not (Path(self.config.data_dir) / f).exists():
                        missing.append(f)
            if missing:
                return "", f"Missing data files: {missing}", None

        # Write to persistent location
        exec_id = uuid.uuid4().hex[:8]
        exec_path = self.exec_dir / f"exec_{exec_id}.py"
        exec_path.write_text(code_script, encoding='utf-8')

        try:
            # Ensure exec_path is absolute to avoid duplication when cwd is set
            exec_path_abs = exec_path.resolve()

            result = subprocess.run(
                [sys.executable, str(exec_path_abs)],
                capture_output=True,
                text=True,
                timeout=self.config.execution_timeout,
                cwd=self.exec_dir
            )

            viz_path = None

            if result.returncode == 0:
                # Always look for generated PNG file (this is a visualization framework)
                import glob
                import os

                # Direct path check - visualization.png should be in exec_dir
                viz_path = self.exec_dir / "visualization.png"
                if viz_path.exists():
                    print(f"  ✓ Found visualization: {viz_path.name}")
                    return result.stdout, None, viz_path

                # Fallback: check for any PNG file in exec_dir
                original_cwd = os.getcwd()
                try:
                    os.chdir(self.exec_dir)
                    png_files = glob.glob("*.png")

                    if png_files:
                        # Use the first PNG found (if not visualization.png)
                        viz_path = (self.exec_dir / png_files[0]).resolve()
                        print(f"  ✓ Found visualization: {viz_path.name}")
                        return result.stdout, None, viz_path
                    else:
                        print(f"  ℹ️  No PNG file found in exec_env after execution.")
                        return result.stdout, None, None
                finally:
                    os.chdir(original_cwd)
            else:
                return "", result.stderr or "Unknown execution error", None

        except subprocess.TimeoutExpired:
            return "", f"Timeout after {self.config.execution_timeout}s", None
        except Exception as e:
            return "", f"Execution error: {str(e)}", None

    def _save_step_artifact(self, step_type: str, prompt: str, code: Optional[str],
                           result: str, metadata: Dict[str, Any], viz_path: Optional[Path] = None,
                           is_viz_reference: bool = False):
        """Save step artifacts to storage."""
        if not self.config.preserve_artifacts:
            return

        step_count = len(list(self.storage.run_dir.glob("steps/*")))
        step_id = f"{step_count:03d}_{step_type}"

        self.storage.save_step(
            step_id=step_id,
            step_type=step_type,
            prompt=prompt,
            code=code,
            result=result,
            metadata=metadata,
            viz_path=viz_path,
            is_viz_reference=is_viz_reference
        )

    def run(self, query: str, data_files: List[str],
            thread_id: Optional[str] = None) -> Dict[str, Any]:
        """Run the pipeline."""
        # Ensure data directory exists
        Path(self.config.data_dir).mkdir(exist_ok=True)

        # Store query and data_files in storage, then save configuration
        self.storage.query = query
        self.storage.data_files = data_files
        self.storage.save_config()

        # Initialize state
        initial_state = DSStarState(
            query=query,
            data_files=data_files,
            config=asdict(self.config),
            run_id=self.config.run_id,
            data_descriptions={},
            absolute_data_files=[],
            plan=[],
            code=None,
            execution_result=None,
            execution_error=None,
            verification=None,
            routing_decision=None,
            iterations=0,
            final_output=None,
            latest_viz_path=None,
            current_phase="analysis",
            completed=False
        )

        # Run the graph
        thread_config = {"configurable": {"thread_id": thread_id or self.config.run_id},
                         "recursion_limit": 50}

        print(f"\n{'='*60}")
        print(f"DS-STAR v2 (LangGraph) - Run ID: {self.config.run_id}")
        print(f"{'='*60}")
        print(f"Query: {query}")
        print(f"Data files: {data_files}")

        # Execute workflow
        final_state = None
        for state in self.app.stream(initial_state, thread_config):
            final_state = state
            if self.config.interactive:
                input("\nPress Enter to continue...")

        # Extract final state from last node output
        if final_state:
            # Get the last node's output (it's a dict with node name as key)
            last_node_output = list(final_state.values())[0]

            return {
                "run_id": self.config.run_id,
                "final_result": last_node_output.get("final_output"),
                "output_file": str(self.storage.run_dir / "final_output" / "result.json"),
                "total_steps": len(list(self.storage.run_dir.glob("steps/*"))),
                "iterations": last_node_output.get("iterations", 0)
            }

        return {
            "run_id": self.config.run_id,
            "error": "Pipeline did not complete"
        }


# =============================================================================
# CLI & USAGE
# =============================================================================

def main():
    """CLI interface for dsstar2."""
    import argparse

    # Load config from file
    try:
        with open("config.yaml", 'r') as f:
            config_defaults = yaml.safe_load(f) or {}
    except FileNotFoundError:
        config_defaults = {}

    parser = argparse.ArgumentParser(description="DS-STAR v2 (LangGraph) Data Science Agent")
    parser.add_argument("--data-files", nargs="+", help="Data files to analyze", required=True)
    parser.add_argument("--query", type=str, help="Analysis query", required=True)
    parser.add_argument("--resume", type=str, help="Resume from thread ID")
    parser.add_argument("--interactive", action="store_true", help="Pause between steps")
    parser.add_argument("--max-rounds", type=int, help="Max refinement rounds")
    parser.add_argument("--run-id", type=str, help="Specific run ID")
    parser.add_argument("--lang", type=str, help="Language for LLM responses (en, zh, ja, fr, es, etc.)")

    args = parser.parse_args()

    # Combine config sources
    config_params = {
        'run_id': args.run_id or args.resume or config_defaults.get('run_id'),
        'interactive': args.interactive or config_defaults.get('interactive', False),
        'max_refinement_rounds': args.max_rounds or config_defaults.get('max_refinement_rounds', 5),
        'model_provider': config_defaults.get('model_provider'),
        'preserve_artifacts': config_defaults.get('preserve_artifacts', True),
        'auto_debug': config_defaults.get('auto_debug', True),
        'execution_timeout': config_defaults.get('execution_timeout', 60),
        'lang': args.lang or config_defaults.get('lang', 'en')
    }

    # Filter out None values
    config_params = {k: v for k, v in config_params.items() if v is not None}

    config = DSConfig(**config_params)

    # Create and run agent
    agent = DSStarLangGraph(config)
    result = agent.run(args.query, args.data_files, thread_id=args.resume)

    # Print results
    print(f"\n{'='*60}")
    print(f"RUN COMPLETED: {result['run_id']}")
    print(f"OUTPUT: {result.get('output_file', 'N/A')}")
    if result.get('final_result'):
        print(f"FINAL RESULT:\n{result['final_result']}")
    print(f"ITERATIONS: {result.get('iterations', 0)}")
    print(f"TOTAL STEPS: {result.get('total_steps', 0)}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
