"""Reporting: load a finished run's outputs and turn them into tables and figures.

Everything here reads saved outputs only (`results.Results`); nothing is
fitted or simulated. The pipeline's figure and summary steps and the
walkthrough notebook (``notebooks/``) call the same functions, so the
notebook is a presentation layer with no logic of its own.
"""
