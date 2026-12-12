#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Checklist entry point: reproduce Tables 2-6 in one command.

Thin wrapper around ``analysis/reproduce_all_tables.py`` so that the path named
in the submission checklist (``scripts/reproduce_all_tables.py``) exists while
the implementation stays next to the figure script in ``analysis/``.

Usage:
    python scripts/reproduce_all_tables.py
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TARGET = os.path.join(ROOT, "analysis", "reproduce_all_tables.py")

if not os.path.exists(TARGET):
    sys.exit("missing %s" % TARGET)

runpy.run_path(TARGET, run_name="__main__")
