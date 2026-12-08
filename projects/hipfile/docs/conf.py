# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

# Configuration file for the Sphinx documentation builder.
#
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# pylint: disable=invalid-name

"""
Configuration for hipFile documentation
"""

import re

# Single source of truth for the version is the library's CMakeLists.txt.
with open("../CMakeLists.txt", encoding="utf-8") as f:
    _cmake = f.read()


def _cmake_version_part(part):
    match = re.search(rf"set\(HIPFILE_LIBRARY_{part}\s+(\d+)\)", _cmake)
    if not match:
        raise ValueError(f"HIPFILE_LIBRARY_{part} not found in CMakeLists.txt")
    return match.group(1)


version_number = (
    f"{_cmake_version_part('MAJOR')}."
    f"{_cmake_version_part('MINOR')}."
    f"{_cmake_version_part('PATCH')}"
)

project = "hipFile"
author = "Advanced Micro Devices, Inc."
# pylint: disable=redefined-builtin
copyright = "2024-2026, Advanced Micro Devices, Inc."
# pylint: enable=redefined-builtin
version = version_number
release = version_number
html_title = f"hipFile {version_number} documentation"

extensions = [
    "rocm_docs",
    "sphinxcontrib.mermaid",
    "breathe",
]

# breathe renders the doxygen XML referenced by the reference/api-*.rst pages
breathe_projects = {"hipfile": "doxygen/xml"}
breathe_default_project = "hipfile"

# let the C/C++ domain ignore the export macro so `HIPFILE_API int foo(void)` parses cleanly
c_id_attributes = ["HIPFILE_API"]
cpp_id_attributes = ["HIPFILE_API"]

exclude_patterns = ["_build", "_diffs", "Thumbs.db", ".DS_Store"]

# Theme-related settings
html_theme = "rocm_docs_theme"
html_theme_options = {
    "flavor": "rocm",
    "repository_url": "https://github.com/ROCm/rocm-systems",
    "path_to_docs": "projects/hipfile/docs",
    "use_repository_button": True,
    "use_issues_button": True,
    "use_download_button": True,
}

external_toc_path = "sphinx/_toc.yml"
external_projects_current_project = "hipfile"
# rocm_docs points intersphinx at every ROCm project's inventory by default,
# and some of those inventories don't exist, which Sphinx warns about. Load
# only the ones the documentation links to.
external_projects = ["rocm"]
# Generate llms.txt and llms-full.txt
rocm_docs_generate_llms = True
