"""
Standalone script to scrape Cook County ordinance main page using Playwright.
Saves the extracted content to main_page_content.txt
"""

from playwright.sync_api import sync_playwright
from bs4 import BeautifulSoup
import sys
import time


def scrape_main_page(url, output_filename='main_page_content.txt'):
    """
    Scrape the main page using Playwright with proper JavaScript rendering.
    
    Args:
        url (str): The URL to scrape
        output_filename (str): Output text file name
    """
    
    try:
        print(f"Starting browser and fetching: {url}")
        
        with sync_playwright() as playwright:
            # Launch chromium browser
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            
            # Navigate to URL
            print("Loading page...")
            page.goto(url, wait_until='networkidle', timeout=30000)
            
            # Wait for dynamic content
            print("Waiting for content to render...")
            time.sleep(3)
            
            # Get page content
            html_content = page.content()
            browser.close()
            
            print(f"Page loaded | HTML size: {len(html_content):,} bytes")
            
            # Parse with BeautifulSoup
            soup = BeautifulSoup(html_content, 'html.parser')
            
            # Remove unwanted elements
            for elem in soup(['script', 'style', 'noscript', 'link', 'meta']):
                elem.decompose()
            
            # Extract all visible text
            all_text = soup.get_text(separator='\n', strip=True)
            
            # Clean and deduplicate lines
            lines = []
            seen = set()
            for line in all_text.split('\n'):
                line = line.strip()
                if line and len(line) > 2 and line not in seen:
                    lines.append(line)
                    seen.add(line)
            
            cleaned_text = '\n'.join(lines)
            
            # Save to file
            with open(output_filename, 'w', encoding='utf-8') as f:
                f.write(cleaned_text)
            
            print(f"[OK] Saved to '{output_filename}'")
            print(f"     Content: {len(cleaned_text):,} characters | {len(lines)} lines")
            
            return True
            
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        return False


if __name__ == '__main__':
    url = 'https://library.municode.com/il/cook_county/codes/code_of_ordinances?nodeId=COORCOCOIL'
    success = scrape_main_page(url)
    sys.exit(0 if success else 1)
