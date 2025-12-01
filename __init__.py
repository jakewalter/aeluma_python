#!/usr/bin/env python3
# -*- coding: utf-8 -*-

name = 'aeluma_python'
try:
	# Some environments import the package during pytest collection; the
	# old code assumed a submodule `aeluma_python.aeluma_python` exists.
	# Be defensive: only import submodule if available so tests don't fail
	# during collection in minimal environments.
	from .aeluma_python import *
except Exception:
	# Ignore import errors here - the package is intentionally lightweight
	# for this repository and tests import specific modules directly.
	pass