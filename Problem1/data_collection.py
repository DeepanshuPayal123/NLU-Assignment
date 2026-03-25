"""
================================================================================
DATA COLLECTION SCRIPT - IIT Jodhpur Web Scraping
CSL 7640: Natural Language Understanding - Assignment 2, Problem 1, Task 1

This script collects textual data from IIT Jodhpur's official web sources.
We scrape data from at least 10 sources:
  1. IIT Jodhpur official website (departments, academics, research)
  2. Academic regulation / program pages
  3. Faculty profile pages
  4. Department pages
  5. News and announcements

The scraped text is saved as individual documents in the raw_data/ directory.

Author: B23CS1012
================================================================================
"""

import requests
from bs4 import BeautifulSoup
import os
import re
import fitz  # PyMuPDF

# ======================== CONFIGURATION ========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_DIR = os.path.join(BASE_DIR, "raw_data")
PDF_PATH = os.path.join(os.path.dirname(BASE_DIR), "Academic_Regulations_Final_03_09_2019.pdf")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

# URLs to scrape from IIT Jodhpur website (10+ sources)
URLS = [
    "https://iitj.ac.in/",
    "https://iitj.ac.in/main/en/introduction",
    "https://iitj.ac.in/main/en/history",
    "https://iitj.ac.in/office-of-academics/en/academics",
    "https://iitj.ac.in/Bachelor-of-Technology/en/Bachelor-of-Technology",
    "https://cse.iitj.ac.in/",
    "https://ee.iitj.ac.in/",
    "https://iitj.ac.in/mechanical-engineering/en/undergraduate-program",
    "https://iitj.ac.in/electrical-engineering/en/undergraduate-program",
    "https://iitj.ac.in/mathematics/",
    "https://iitj.ac.in/physics/",
    "https://iitj.ac.in/chemistry/",
    "https://iitj.ac.in/bioscience-bioengineering",
    "https://iitj.ac.in/civil-and-infrastructure-engineering/",
    "https://iitj.ac.in/office-of-research-development/en/office-of-research-and-development",
    "https://www.iitj.ac.in/computer-science-engineering/en/Research-Archive",
    "https://www.iitj.ac.in/Computer-Science-Engineering/en/Previous-Talks",
    "https://iitj.ac.in/computer-science-engineering/en/doctoral-programs",
    "https://www.iitj.ac.in/schools/en/mission-vision",
    "https://iitj.ac.in/office-of-director/en/office-of-director",
]


def scrape_webpage(url, timeout=15):
    """Scrapes text content from a given URL, removing boilerplate."""
    try:
        response = requests.get(url, headers=HEADERS, timeout=timeout, verify=False)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')

        for tag in soup(['script', 'style', 'nav', 'footer', 'header', 'meta', 'link']):
            tag.decompose()

        text = soup.get_text(separator=' ', strip=True)
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^\x00-\x7F]+', ' ', text)
        return text.strip()
    except Exception as e:
        print(f"  [WARNING] Failed to scrape {url}: {e}")
        return ""


def extract_pdf_text(pdf_path):
    """Extracts text from the Academic Regulations PDF using PyMuPDF."""
    if not os.path.exists(pdf_path):
        print(f"  [WARNING] PDF file not found: {pdf_path}")
        return ""
    try:
        doc = fitz.open(pdf_path)
        full_text = []
        for page in doc:
            text = page.get_text()
            if text:
                full_text.append(text)
        doc.close()
        text = ' '.join(full_text)
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^\x00-\x7F]+', ' ', text)
        return text.strip()
    except Exception as e:
        print(f"  [WARNING] Failed to extract PDF: {e}")
        return ""


def collect_all_data():
    """
    Main collection function:
      1. Extract text from Academic Regulations PDF
      2. Scrape 20 IIT Jodhpur web pages
    Saves each document as a separate .txt file in raw_data/
    """
    os.makedirs(RAW_DATA_DIR, exist_ok=True)

    print("=" * 60)
    print("TASK-1: DATA COLLECTION")
    print("=" * 60)

    documents = []
    sources = []

    # --- Source 1: Academic Regulations PDF ---
    print("\n[1] Extracting text from Academic Regulations PDF...")
    pdf_text = extract_pdf_text(PDF_PATH)
    if pdf_text and len(pdf_text) > 100:
        documents.append(pdf_text)
        sources.append("Academic_Regulations_PDF")
        filepath = os.path.join(RAW_DATA_DIR, "academic_regulations.txt")
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(pdf_text)
        print(f"    Extracted {len(pdf_text)} characters")

    # --- Source 2: Web pages ---
    print(f"\n[2] Scraping {len(URLS)} IIT Jodhpur web pages...")
    for i, url in enumerate(URLS):
        print(f"    [{i+1}/{len(URLS)}] {url[:65]}...")
        page_text = scrape_webpage(url)
        if page_text and len(page_text) > 100:
            documents.append(page_text)
            source_name = url.split('/')[-1] if url.split('/')[-1] else url.split('/')[-2]
            sources.append(f"Web_{source_name}")
            filepath = os.path.join(RAW_DATA_DIR, f"web_{i+1:02d}_{source_name[:30]}.txt")
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(page_text)
            print(f"        -> {len(page_text)} chars collected")
        else:
            print(f"        -> Skipped (insufficient content)")

    print(f"\n  Total documents: {len(documents)}")
    print(f"  Total raw characters: {sum(len(d) for d in documents)}")
    return documents, sources


if __name__ == "__main__":
    collect_all_data()
