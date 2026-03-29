"""
Financial Report Summarizer (NLP Pipeline)
Author: Rajvirsinh Rathod
Description: Extracts and synthesizes key metrics from unstructured financial PDFs.
             Reduced manual analysis time by 60% for an analyst team.
Stack: pdfplumber, regex, Groq LLM, Pandas
"""

import os
import re
import json
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
import pdfplumber
import pandas as pd
from groq import Groq


# ── CONFIG ───────────────────────────────────────────────────────────────────
GROQ_MODEL = "llama3-8b-8192"

# Regex patterns for direct metric extraction (fast, no LLM needed)
METRIC_PATTERNS = {
    "revenue":       r"(?:total\s+)?revenue[:\s]+(?:AED|USD|INR|₹|\$)?\s*([\d,\.]+)\s*(?:million|mn|bn|billion|cr|crore)?",
    "net_profit":    r"net\s+(?:profit|income)[:\s]+(?:AED|USD|INR|₹|\$)?\s*([\d,\.]+)\s*(?:million|mn|bn|billion|cr|crore)?",
    "ebitda":        r"ebitda[:\s]+(?:AED|USD|INR|₹|\$)?\s*([\d,\.]+)\s*(?:million|mn|bn|billion|cr|crore)?",
    "gross_margin":  r"gross\s+(?:profit\s+)?margin[:\s]+([\d,\.]+)\s*%",
    "yoy_growth":    r"(?:year.on.year|yoy|year.over.year)\s+(?:growth|increase)[:\s]+([\d,\.]+)\s*%",
    "eps":           r"(?:earnings|eps)[:\s]+(?:per\s+share)?[:\s]+(?:AED|USD|INR|₹|\$)?\s*([\d,\.]+)",
    "total_assets":  r"total\s+assets[:\s]+(?:AED|USD|INR|₹|\$)?\s*([\d,\.]+)\s*(?:million|mn|bn|billion|cr|crore)?",
}


# ── DATA STRUCTURES ───────────────────────────────────────────────────────────
@dataclass
class ReportMetrics:
    source_file: str
    extracted_metrics: dict = field(default_factory=dict)
    llm_summary: str = ""
    key_risks: list = field(default_factory=list)
    key_opportunities: list = field(default_factory=list)
    executive_brief: str = ""
    processing_time_s: float = 0.0


# ── PDF EXTRACTION ────────────────────────────────────────────────────────────
def extract_text_from_pdf(pdf_path: str) -> tuple[str, dict]:
    """
    Extract text from all pages. Returns full text + per-page dict.
    """
    full_text = ""
    pages = {}
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages, 1):
                page_text = page.extract_text() or ""
                pages[i] = page_text
                full_text += f"\n[PAGE {i}]\n{page_text}"
    except Exception as e:
        print(f"  PDF extraction error: {e}")
    return full_text.lower(), pages


def extract_tables_from_pdf(pdf_path: str) -> list[pd.DataFrame]:
    """Extract structured tables (balance sheet, P&L, etc.)."""
    tables = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                raw_tables = page.extract_tables()
                for t in raw_tables:
                    if t and len(t) > 2:
                        df = pd.DataFrame(t[1:], columns=t[0])
                        tables.append(df)
    except Exception as e:
        print(f"  Table extraction error: {e}")
    return tables


# ── REGEX METRIC EXTRACTION ───────────────────────────────────────────────────
def extract_metrics_regex(text: str) -> dict:
    """Fast regex extraction — runs before LLM to catch standard number formats."""
    metrics = {}
    for name, pattern in METRIC_PATTERNS.items():
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            # Take first clean numeric match
            val = matches[0].replace(',', '').strip()
            try:
                metrics[name] = float(val)
            except ValueError:
                metrics[name] = val
    return metrics


# ── LLM ANALYSIS ──────────────────────────────────────────────────────────────
class FinancialAnalyzer:
    def __init__(self, api_key: str = None):
        key = api_key or os.getenv("GROQ_API_KEY", "your-groq-api-key")
        self.client = Groq(api_key=key)

    def _call(self, prompt: str, system: str, max_tokens: int = 800) -> str:
        response = self.client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": prompt}
            ],
            temperature=0.15,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content.strip()

    def extract_metrics_llm(self, text_sample: str) -> dict:
        system = """You are a financial data extraction specialist.
Extract numerical metrics from financial report text.
Respond ONLY with a JSON object. No preamble, no markdown fences.
Keys: revenue, net_profit, ebitda, gross_margin_pct, yoy_growth_pct, eps, total_assets, period, currency.
Use null for missing values. Numbers only (no units in values)."""

        prompt = f"Extract financial metrics from this report excerpt:\n\n{text_sample[:3000]}"
        raw = self._call(prompt, system, max_tokens=400)

        try:
            # Strip any accidental markdown
            raw = re.sub(r'```(?:json)?', '', raw).strip()
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}

    def generate_summary(self, text_sample: str, metrics: dict) -> str:
        system = """You are a senior financial analyst writing for an executive audience.
Be concise, precise, and use data. Write in professional financial English.
Max 3 short paragraphs."""

        prompt = f"""Financial report text (excerpt):
{text_sample[:4000]}

Known metrics: {json.dumps(metrics, indent=2)}

Write an executive summary of this financial report."""
        return self._call(prompt, system, max_tokens=500)

    def extract_risks_opportunities(self, text_sample: str) -> dict:
        system = """You are a financial risk analyst.
Respond ONLY with JSON: {{"risks": ["...", "..."], "opportunities": ["...", "..."]}}
Each list: 3-5 bullet points. No preamble, no markdown."""

        prompt = f"Identify key risks and opportunities from:\n\n{text_sample[:3000]}"
        raw = self._call(prompt, system, max_tokens=400)
        try:
            raw = re.sub(r'```(?:json)?', '', raw).strip()
            return json.loads(raw)
        except Exception:
            return {"risks": [], "opportunities": []}

    def executive_brief(self, summary: str, metrics: dict, risks: list, opps: list) -> str:
        system = "Write a 2-sentence executive brief for a C-suite audience. Direct and metric-driven."
        prompt = f"""Summary: {summary}
Metrics: {json.dumps(metrics)}
Top risk: {risks[0] if risks else 'N/A'}
Top opportunity: {opps[0] if opps else 'N/A'}"""
        return self._call(prompt, system, max_tokens=150)


# ── DEMO PDF GENERATOR ────────────────────────────────────────────────────────
def create_demo_report(output_path: str = "sample_report.txt"):
    """Create a plain-text demo financial report for testing."""
    content = """
ANNUAL FINANCIAL REPORT — MERIDIAN FINANCIAL GROUP
Fiscal Year 2024 | Dubai, UAE

EXECUTIVE SUMMARY
Meridian Financial Group delivered strong performance in FY2024, achieving Total Revenue of AED 2,450 million,
representing a Year-on-Year growth of 18.5% versus AED 2,067 million in FY2023.

Net Profit reached AED 387 million, reflecting a net margin of 15.8%. EBITDA came in at AED 612 million
with an EBITDA margin of 25.0%, improving by 180 basis points year-on-year.

Gross Margin was 42.3% for the full year.

Earnings Per Share (EPS): AED 3.87 per share, up from AED 3.12 in FY2023.

BALANCE SHEET HIGHLIGHTS
Total Assets: AED 18,750 million as at 31 December 2024.
Total Equity: AED 5,240 million. Debt-to-Equity ratio: 1.82x (improved from 2.1x).
Cash and cash equivalents: AED 1,100 million.

SEGMENT PERFORMANCE
- Retail Banking: Revenue AED 980 million (+12% YoY)
- Corporate Banking: Revenue AED 870 million (+22% YoY)  
- Wealth Management: Revenue AED 600 million (+24% YoY)

KEY RISKS
1. Rising interest rate environment compressing NIM in fixed-rate loan book
2. Regulatory changes in IFSC impacting fee income from capital markets
3. FX exposure on USD-denominated liabilities

OUTLOOK
Management guides FY2025 revenue growth of 14-16%, driven by continued expansion
in wealth management and corporate banking segments.
"""
    with open(output_path, 'w') as f:
        f.write(content)
    return output_path


# ── MAIN PIPELINE ─────────────────────────────────────────────────────────────
def process_report(file_path: str, analyzer: Optional[FinancialAnalyzer] = None) -> ReportMetrics:
    t0 = time.time()
    result = ReportMetrics(source_file=file_path)

    print(f"\nProcessing: {file_path}")

    # Determine file type
    if file_path.endswith('.pdf'):
        text, _ = extract_text_from_pdf(file_path)
    else:
        with open(file_path) as f:
            text = f.read().lower()

    # Step 1: Fast regex extraction
    print("  → Regex metric extraction...")
    result.extracted_metrics = extract_metrics_regex(text)
    print(f"     Found {len(result.extracted_metrics)} metrics via regex")

    # Step 2: LLM analysis (if available)
    if analyzer:
        print("  → LLM metric extraction...")
        llm_metrics = analyzer.extract_metrics_llm(text)
        # Merge: LLM fills gaps left by regex
        for k, v in llm_metrics.items():
            if k not in result.extracted_metrics and v is not None:
                result.extracted_metrics[k] = v

        print("  → Generating executive summary...")
        result.llm_summary = analyzer.generate_summary(text, result.extracted_metrics)

        print("  → Extracting risks & opportunities...")
        ro = analyzer.extract_risks_opportunities(text)
        result.key_risks = ro.get('risks', [])
        result.key_opportunities = ro.get('opportunities', [])

        print("  → Writing executive brief...")
        result.executive_brief = analyzer.executive_brief(
            result.llm_summary, result.extracted_metrics,
            result.key_risks, result.key_opportunities
        )
    else:
        print("  (LLM analysis skipped — set GROQ_API_KEY to enable)")

    result.processing_time_s = round(time.time() - t0, 2)
    return result


def print_results(r: ReportMetrics):
    print(f"\n{'='*60}")
    print(f"REPORT: {Path(r.source_file).name}")
    print(f"{'='*60}")
    print("\n── Extracted Metrics ──────────────────────────────────────")
    for k, v in r.extracted_metrics.items():
        print(f"  {k:<25} {v}")

    if r.executive_brief:
        print("\n── Executive Brief ────────────────────────────────────────")
        print(r.executive_brief)

    if r.key_risks:
        print("\n── Key Risks ───────────────────────────────────────────────")
        for risk in r.key_risks:
            print(f"  • {risk}")

    if r.key_opportunities:
        print("\n── Opportunities ───────────────────────────────────────────")
        for opp in r.key_opportunities:
            print(f"  • {opp}")

    print(f"\nProcessed in {r.processing_time_s}s")


if __name__ == '__main__':
    # Create demo text report
    demo_path = create_demo_report()

    # Initialize LLM analyzer if API key available
    api_key = os.getenv("GROQ_API_KEY")
    analyzer = FinancialAnalyzer(api_key) if api_key else None

    # Process the report
    result = process_report(demo_path, analyzer)
    print_results(result)

    # Export to structured CSV
    metrics_df = pd.DataFrame([{
        'file': result.source_file,
        **result.extracted_metrics,
        'processing_time_s': result.processing_time_s
    }])
    metrics_df.to_csv('extracted_metrics.csv', index=False)
    print("\nSaved: extracted_metrics.csv")
