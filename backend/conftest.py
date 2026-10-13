"""
conftest.py — pytest configuration for Echora backend tests.
Adds the backend directory to sys.path so modules are importable.
"""
import sys
import os

# Add backend directory to path
sys.path.insert(0, os.path.dirname(__file__))
