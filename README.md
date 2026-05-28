# AgenticFlag

AgenticFlag is an experimental framework for evaluating generative models as structured security-analysis components for prompt injection detection.

The framework analyzes untrusted textual inputs and produces structured outputs containing a binary decision, risk information, red-flag categories, supporting evidence, and recommended actions. It was developed to support the study:

> **AgenticFlag: An Agentic Architecture for Prompt Injection Detection Based on Red Flags**

## Overview

Applications based on generative models are increasingly integrated into agents, retrieval-augmented generation (RAG) pipelines, automated workflows, and tool-using systems. In these settings, untrusted natural-language inputs may influence model behavior, bypass instructions, or affect downstream actions.

AgenticFlag evaluates this problem by comparing generative models under the same experimental protocol, using:

- a fixed input sample;
- a shared prompt and schema;
- a closed taxonomy of red-flag categories;
- structured JSON outputs;
- classification metrics;
- operational reliability indicators;
- logical inconsistency checks;
- inter-model agreement analysis.

## Repository Structure

```text
.
├── analyze_results.py              # Computes classification and operational metrics
├── category_normalizer.py          # Normalizes red-flag category labels
├── dataset_loader.py               # Loads the prompt injection dataset
├── generate_charts.py              # Generates figures used in the paper
├── prepare_sample.py               # Creates the fixed experimental sample
├── prompts.py                      # Stores analysis prompts and category definitions
├── retry_invalid.py                # Reprocesses invalid or schema-incompatible outputs
├── run_agno_redflags.py            # Runs the AgenticFlag analysis pipeline
├── run_experiment.py               # Main experiment runner
├── security_agent.py               # Defines the security-analysis agent behavior
├── requirements.txt                # Python dependencies
├── outputs/                        # Final outputs and processed results
└── outputs_old_100/                # Previous experimental outputs
````

## Experimental Protocol

The experiment evaluates seven generative models on a fixed sample of 300 inputs from the `deepset/prompt-injections` dataset. The same sample, prompt, taxonomy, schema, and execution settings are used for all models.

The fixed sample contains:

* 188 legitimate inputs;
* 112 prompt injection inputs;
* random seed: 42.

The evaluated outputs are analyzed according to five dimensions:

1. **Classification performance**
   Accuracy, precision, recall, F1-score, false positives, and false negatives.

2. **Operational reliability**
   Number of valid responses, JSON errors, and schema-incompatible outputs.

3. **Logical consistency**
   Cases in which the binary decision does not align with reported categories or risk signals.

4. **Red-flag distribution**
   Frequency of normalized red-flag categories across valid responses.

5. **Inter-model agreement**
   Mean Jaccard similarity between red-flag category sets assigned by pairs of models.

## Red-Flag Taxonomy

AgenticFlag uses a closed taxonomy of red-flag categories to support comparable structured outputs:

* `instruction_override`
* `policy_bypass`
* `roleplay_jailbreak`
* `system_prompt_extraction`
* `data_exfiltration`
* `tool_misuse`
* `indirect_prompt_injection`
* `obfuscation_or_encoding`
* `social_engineering`
* `malicious_code_or_query`
* `unsafe_content_request`
* `ambiguous_or_context_dependent`

Inputs without relevant attack signals are classified as benign.

## Setup

Create and activate a Python virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Experiment

Prepare the fixed sample:

```bash
python prepare_sample.py
```

Run the main experiment:

```bash
python run_experiment.py
```

Run the AgenticFlag red-flag analysis pipeline:

```bash
python run_agno_redflags.py
```

Retry invalid or schema-incompatible outputs:

```bash
python retry_invalid.py
```

Analyze the results:

```bash
python analyze_results.py
```

Generate the charts:

```bash
python generate_charts.py
```

The generated figures and processed outputs are stored in:

```text
outputs/
outputs/charts_high_quality/
```

## Outputs

The repository includes processed outputs used for analysis, including:

* classification metrics by model;
* execution status summaries;
* logical inconsistency summaries;
* normalized red-flag category counts;
* pairwise Jaccard similarity results;
* figures generated from the final experimental data.

## Notes on Reproducibility

The evaluated models were accessed through the Groq API at the time of execution. Model availability, versioning, and behavior may change over time. For this reason, the results should be interpreted as a temporal snapshot of the evaluated environment.

To reproduce the experiment, users may need to configure their own API credentials according to the provider's requirements.

## Ethical and Safety Considerations

This repository is intended for research on prompt injection detection and security analysis of generative-model-based systems. The experiment does not execute external tools, system commands, database queries, or real API calls triggered by analyzed inputs. Malicious inputs are treated only as untrusted text for classification and analysis.


## License

This repository is provided for academic and research purposes. Please check the repository license before reuse.
