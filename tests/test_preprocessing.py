"""
test_preprocessing.py — Unit tests for text preprocessing functions.
"""

import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from preprocessing import clean_text


class TestCleanText:

    def test_lowercases_text(self):
        result = clean_text("Hello World", remove_stopwords=False, lemmatize=False)
        assert result == result.lower()

    def test_removes_urls(self):
        result = clean_text("Visit https://example.com for more",
                            remove_stopwords=False, lemmatize=False)
        assert "http" not in result
        assert "example" not in result

    def test_removes_punctuation(self):
        result = clean_text("Hello, world! How are you?",
                            remove_stopwords=False, lemmatize=False)
        assert "," not in result
        assert "!" not in result
        assert "?" not in result

    def test_removes_numbers(self):
        result = clean_text("There are 42 items in 2024",
                            remove_stopwords=False, lemmatize=False)
        assert "42" not in result
        assert "2024" not in result

    def test_removes_stopwords(self):
        result = clean_text("the cat sat on the mat", remove_stopwords=True,
                            lemmatize=False)
        assert "the" not in result.split()
        assert "on" not in result.split()

    def test_returns_string(self):
        result = clean_text("Some news article text here")
        assert isinstance(result, str)

    def test_empty_string(self):
        result = clean_text("")
        assert result == ""

    def test_preserves_content_words(self):
        result = clean_text("Apple announces new iPhone", remove_stopwords=True,
                            lemmatize=False)
        assert "apple" in result
        assert "iphone" in result
