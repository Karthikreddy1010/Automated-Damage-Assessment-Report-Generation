<<<<<<< HEAD
# Disaster Damage Report Generator 🏚️

A locally deployed AI system that generates structured, insurance-style disaster damage reports
using a small open-weight language model (Qwen3-4B) running entirely on your laptop via Ollama.
**No cloud APIs are used.**

---

## Project Structure

```
disaster_report/
 ├── main.py           # CLI entry point
 ├── app.py            # Streamlit web interface
 ├── model.py          # Ollama LLM interaction layer
 ├── prompt.py         # System + user prompt templates
 ├── utils.py          # Validation, parsing, file I/O helpers
 ├── evaluate.py       # Evaluation script (runs all test cases)
 ├── test_cases.json   # 4 representative evaluation inputs
 ├── requirements.txt  # Python dependencies
 └── README.md         # This file
=======
# 📌 DisasterAI: Automated Damage Assessment & Report Generation

An **offline, multimodal AI system** that generates structured, insurance-style disaster damage reports using satellite imagery and structured inputs, powered by a locally deployed LLM (Qwen via Ollama).

**No cloud APIs. Fully local. Privacy-preserving.**

---

## 🚀 Key Features

### 🧠 Local LLM (Qwen2.5–3B via Ollama)

* Runs entirely on CPU (~4GB RAM)
* No GPU required

### 🛰️ Multimodal Input Support

* Structured field inputs
* Satellite / aerial image analysis (xView2 + OpenCV / segmentation models)

### 📄 Structured Insurance-Style Reports

* Fixed 6-section format
* Consistent and professional output

### ⚡ Fully Offline System

* No API calls
* Low latency
* Privacy-preserving

---

## 🏗️ System Architecture

```
Input (Form / Image)
        ↓
Vision Module (OpenCV / Segmentation)
        ↓
Prompt Engineering Layer
        ↓
Local LLM (Qwen via Ollama)
        ↓
Structured 6-Section Report
>>>>>>> b3ccf206711cfc403f1f92582531b9d294f8b93e
```

---

<<<<<<< HEAD
## 1. Prerequisites

- Python 3.10 or higher
- ~4 GB free disk space (for the model weights)
- ~3–4 GB RAM (model runs on CPU; 8 GB total recommended)
- No GPU required

---

## 2. Install Ollama

Ollama is the local inference runtime. Install it from [https://ollama.com/download](https://ollama.com/download):

**macOS / Linux:**
=======
## 📂 Project Structure

```
.
├── app.py                # Streamlit UI
├── main.py               # CLI pipeline
├── image_pipeline.py     # Image → report pipeline
├── xview2_pipeline.py    # xView2 dataset pipeline
├── model.py              # Ollama LLM interface
├── prompt.py             # Prompt templates
├── vision.py             # CV damage analysis
├── evaluate.py           # Evaluation script
├── utils.py              # Validation + parsing
├── test_cases.json       # Sample test inputs
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

### 1. Install Ollama

>>>>>>> b3ccf206711cfc403f1f92582531b9d294f8b93e
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

<<<<<<< HEAD
**Windows:** Download the installer from the Ollama website.

Verify installation:
```bash
ollama --version
```

---

## 3. Pull the Model

```bash
ollama pull qwen3:4b
```

This downloads ~2 GB of quantized weights. Run once; the model is cached locally.

To verify the model is available:
```bash
ollama list
```

---

## 4. Start the Ollama Server

Open a terminal and keep it running:
=======
### 2. Pull Model

```bash
ollama pull qwen2.5:3b
```

### 3. Start Server

>>>>>>> b3ccf206711cfc403f1f92582531b9d294f8b93e
```bash
ollama serve
```

<<<<<<< HEAD
You should see: `Listening on 127.0.0.1:11434`

---

## 5. Install Python Dependencies
=======
### 4. Install Dependencies
>>>>>>> b3ccf206711cfc403f1f92582531b9d294f8b93e

```bash
pip install -r requirements.txt
```

---

<<<<<<< HEAD
## 6. Run the Application

### Option A — Streamlit Web App (recommended for demo)
=======
## ▶️ Usage

### 🔹 Web App (Recommended)
>>>>>>> b3ccf206711cfc403f1f92582531b9d294f8b93e

```bash
streamlit run app.py
```

<<<<<<< HEAD
Open your browser at `http://localhost:8501`. Fill in the damage fields and click **Generate Report**.

### Option B — Command Line

```bash
# Run with the built-in demo case
python main.py

# Run with your own input JSON
python main.py --input my_case.json

# Save the output report to the /reports folder
python main.py --save

# List available Ollama models
python main.py --list-models
```

**Example `my_case.json`:**
```json
{
  "disaster_type": "Tornado",
  "location": "Moore, Oklahoma",
  "building_type": "Residential (Single-family)",
  "damage_level": "Catastrophic",
  "affected_area": "90%",
  "structural_damage": "Roof completely removed, exterior walls partially standing, interior destroyed",
  "surrounding_damage": "Entire neighborhood damaged, debris field extends 500m, utilities down"
}
=======
### 🔹 CLI

```bash
python main.py
python main.py --input case.json --save
>>>>>>> b3ccf206711cfc403f1f92582531b9d294f8b93e
```

---

<<<<<<< HEAD
## 7. Run Evaluation
=======
## 🖼️ Image-Based Pipeline

```bash
python image_pipeline.py --image damage.jpg --save
```

* Extracts:

  * Damage severity
  * Affected area
* Feeds into LLM for report generation

---

## 🧪 Evaluation
>>>>>>> b3ccf206711cfc403f1f92582531b9d294f8b93e

```bash
python evaluate.py
```

<<<<<<< HEAD
Runs all 4 test cases in `test_cases.json` and prints a summary table with latency, extracted
severity, re-occupancy status, and section completeness. Results are also saved to `eval_results.json`.

```bash
# Also save each generated report to eval_reports/
python evaluate.py --save-outputs
```

---

## 8. Output Format

Every generated report contains exactly six sections:

```
DISASTER DAMAGE ASSESSMENT REPORT
===================================
1. SUMMARY
2. DAMAGE SEVERITY ASSESSMENT
3. STRUCTURAL IMPACT ANALYSIS
4. RISK EVALUATION
5. RECOMMENDED ACTIONS
6. CONFIDENCE LEVEL
```

---

## 9. Hardware Requirements

| Component | Minimum         | Recommended     |
|-----------|-----------------|-----------------|
| RAM       | 6 GB            | 8–16 GB         |
| Storage   | 4 GB free       | 8 GB free       |
| CPU       | Any modern x86  | 4+ core         |
| GPU       | Not required    | Optional (CUDA) |

Typical generation time: **20–60 seconds on CPU** (faster with GPU).

---

## 10. Model Notes

We use `qwen3:4b` — a 4-billion parameter, quantized open-weight model from Alibaba's Qwen3 family.
It runs entirely in CPU RAM, produces coherent structured text, and fits comfortably on a laptop
with ~6–8 GB RAM at 4-bit quantization (Q4_K_M).

If you have more RAM and want higher quality, you can try:
```bash
ollama pull qwen3:8b
python main.py --model qwen3:8b
```

---

## 11. Adaptation Method

This project uses **prompt engineering** as its primary adaptation strategy:
- A detailed system prompt defines the LLM's persona (licensed damage assessor) and enforces a fixed six-section output schema.
- A structured user prompt template converts raw input fields into a natural-language description.
- Temperature is set to 0.3 (low) to maximize output consistency and reduce hallucination.

No fine-tuning or LoRA is required — the base model's language capabilities are sufficient when
given precise, well-structured instructions.

---

## 12. Limitations

- The model has no real vision capability; damage descriptions must be provided as text.
- Generated reports should be treated as **drafts** — always reviewed by a qualified assessor.
- Output quality varies slightly across runs due to language model stochasticity.
- Very long or ambiguous inputs may produce truncated outputs on low-RAM machines.
=======
**Outputs:**

* Latency
* Severity extraction
* Re-occupancy status
* Section completeness

---

## 📄 Output Format

Every report strictly follows:

1. Summary
2. Damage Severity Assessment
3. Structural Impact Analysis
4. Risk Evaluation
5. Recommended Actions
6. Confidence Level

---

## 🧠 Design Decisions

### Why Local LLM?

* Cloud APIs → latency + privacy issues
* Local → faster, cheaper, offline

### Why Prompt Engineering (not fine-tuning)?

* No dataset required
* Faster iteration
* Works well for structured tasks

### Why Qwen2.5–3B?

* Fits in ~4GB RAM
* Runs on CPU
* Good structured output quality

---

## ⚠️ Limitations

* Not a replacement for certified structural engineers
* Vision accuracy depends on image quality
* No real-time satellite integration

---

## 🔮 Future Work

* Real-time satellite feeds
* RAG with FEMA / insurance datasets
* Fine-tuned domain model
* Improved segmentation models

---

>>>>>>> b3ccf206711cfc403f1f92582531b9d294f8b93e
