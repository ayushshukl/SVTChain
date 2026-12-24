#!/usr/bin/env python3
from __future__ import annotations
from _bootstrap import ROOT
from objective3.tsg_extension.reporting import generate_report
paths=generate_report(); print(" ".join(f"{k}={v}" for k,v in paths.items()))
