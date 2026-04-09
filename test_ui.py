# test_ui.py
import pytest
from playwright.sync_api import Page

def test_homepage_loads_and_take_screenshot(page: Page):
    # 1. Navigate to your local Flask app
    # (Make sure your Flask app is running at port 5001!)
    page.goto("http://127.0.0.1:5001")
    
    # 2. Assert the page title has 'ClinicalAI' or whatever your title is
    # assert "ClinicalAI" in page.title()
    
    # 3. Take a screenshot of the homepage and save it
    page.screenshot(path="homepage_screenshot.png")
    
    print("Screenshot saved as homepage_screenshot.png!")
