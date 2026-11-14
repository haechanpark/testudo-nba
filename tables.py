"""One alignment rule for every table in the app.

Streamlit right-aligns numbers and left-aligns text, so mixed tables look ragged.
install() wraps st.dataframe and st.data_editor so every column is left-aligned
unless a call sets its own alignment.
"""

from __future__ import annotations

import functools

import streamlit as st

ALIGN = "left"


def _columns(data) -> list:
    if hasattr(data, "columns"):
        return list(data.columns)
    inner = getattr(data, "data", None)          # pandas Styler
    return list(getattr(inner, "columns", []))


def _aligned(data, column_config):
    cfg = dict(column_config or {})
    for col in _columns(data):
        key = str(col)
        if key in cfg and cfg[key] is None:      # hidden column
            continue
        value = cfg.get(key)
        value = {"label": value} if isinstance(value, str) else dict(value or {})
        if not value.get("alignment"):
            value["alignment"] = ALIGN
        cfg[key] = value
    return cfg


def _wrap(fn):
    if getattr(fn, "_aligned", False):
        return fn

    @functools.wraps(fn)
    def wrapped(data=None, *args, column_config=None, **kwargs):
        return fn(data, *args, column_config=_aligned(data, column_config), **kwargs)

    wrapped._aligned = True
    return wrapped


def install():
    st.dataframe = _wrap(st.dataframe)
    st.data_editor = _wrap(st.data_editor)
