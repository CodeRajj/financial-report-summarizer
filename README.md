# Financial Report Summarizer

> NLP pipeline that extracts and synthesizes key metrics from unstructured financial PDFs. Reduced manual analysis time by **60%** for an analyst team — from ~3 hours per report to under 45 minutes.

## The Problem
Analysts were spending 2–3 hours per financial report manually hunting for revenue figures, margin percentages, risk disclosures, and segment breakdowns scattered across 40–80 page PDFs. Same work, every quarter, for every client report.

## Two-Stage Pipeline

**Stage 1 — Fast regex extraction (no LLM)**
Pattern-matching against common financial phrasing: `revenue`, `EBITDA`, `net profit`, `gross margin`, `YoY growth`, `EPS`, `total assets`. Runs in milliseconds. Handles ~70% of well-structured reports alone.

**Stage 2 — LLM synthesis (Groq + LLaMA3)**
For unstructured narrative sections, risk disclosures, and MD&A text — the LLM fills gaps, generates an executive summary, and identifies risks and opportunities. Temperature = 0.15 for factual consistency.

```
PDF / Text Report
      │
      ▼
pdfplumber (text + table extraction)
      │
      ├─► Regex Patterns → Structured Metrics (fast)
      │
      └─► Groq LLM (LLaMA3) → Summary + Risks + Brief
                │
                ▼
      CSV Export + Executive Brief
```

## Results

| Metric | Value |
|--------|-------|
| Manual analysis time saved | ~60% (3 hrs → 45 min) |
| Regex extraction accuracy | ~85% on well-structured PDFs |
| LLM + regex combined | ~94% metric coverage |
| Processing time per report | 3–8 seconds |

## Extracted Fields

`revenue` · `net_profit` · `ebitda` · `gross_margin` · `yoy_growth` · `eps` · `total_assets` · `period` · `currency` · `key_risks` · `key_opportunities`

## Stack
`Python` `pdfplumber` `Groq API` `LLaMA3` `Pandas` `regex` `NLP`

## Usage

```bash
pip install -r requirements.txt

# Optional: enable LLM analysis
export GROQ_API_KEY=your_key_here

# Run on demo data
python summarizer.py

# Run on your own PDF
```

```python
from summarizer import process_report, FinancialAnalyzer

analyzer = FinancialAnalyzer()  # uses GROQ_API_KEY from env
result = process_report('Q3_2025_report.pdf', analyzer)
print(result.executive_brief)
print(result.extracted_metrics)
```

**No API key?** Regex extraction runs without Groq — you still get structured metrics from any well-formatted report.

## Output Files
- `extracted_metrics.csv` — one row per report, all metrics as columns
- Console: executive brief + risks + opportunities

---
*Part of my analytics portfolio → [rajvir-rathod.github.io](https://rajvir-rathod.github.io)*
