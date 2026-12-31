# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

include_guard(GLOBAL)

#-----------------------------------------------------------------------------
# Option to build the hipFile API documentation
#-----------------------------------------------------------------------------
option(HIPFILE_BUILD_DOCS "Build hipFile API docs (requires Doxygen)" OFF)

if(HIPFILE_BUILD_DOCS)
    find_package(Doxygen REQUIRED)

    # LaTeX and make are optional. With them, the target also builds a PDF.
    find_package(LATEX COMPONENTS PDFLATEX MAKEINDEX)
    find_program(HIPFILE_MAKE_EXECUTABLE NAMES make gmake)

    # Set the path to the documentation
    set(HIPFILE_DOC_PATH "${CMAKE_CURRENT_BINARY_DIR}/docs")

    # Set the Doxyfile install location
    set(HIPFILE_DOXYFILE "${HIPFILE_DOC_PATH}/Doxyfile")

    # Create the Doxyfile from the input file
    configure_file("docs/doxygen/Doxyfile.in" "${HIPFILE_DOXYFILE}" @ONLY)

    set(HIPFILE_DOC_COMMANDS COMMAND "${DOXYGEN_EXECUTABLE}" "${HIPFILE_DOXYFILE}")

    if(LATEX_FOUND AND HIPFILE_MAKE_EXECUTABLE)
        # Doxygen writes a Makefile that runs LaTeX as many times as it needs
        # to. Batch mode keeps LaTeX from stopping to prompt on an error, and
        # from printing its progress; the log is in latex/refman.log.
        list(APPEND HIPFILE_DOC_COMMANDS
            COMMAND "${HIPFILE_MAKE_EXECUTABLE}" -s -C "${HIPFILE_DOC_PATH}/latex"
                "LATEX_CMD=${PDFLATEX_COMPILER} -interaction=batchmode -halt-on-error"
                "MKIDX_CMD=${MAKEINDEX_COMPILER} -q"
        )
        set(HIPFILE_DOC_COMMENT "Generating hipFile API documentation (HTML, XML, LaTeX, and PDF)")
        message(STATUS "hipFile documentation: HTML, XML, LaTeX, and PDF")
    else()
        set(HIPFILE_DOC_COMMENT "Generating hipFile API documentation (HTML, XML, and LaTeX)")
        message(STATUS "hipFile documentation: HTML, XML, and LaTeX "
            "(PDF needs pdflatex, makeindex, and make)")
    endif()

    # Configure the documentation build
    add_custom_target("hipfile-doc"
        ${HIPFILE_DOC_COMMANDS}
        WORKING_DIRECTORY "${HIPFILE_ROOT_PATH}/docs/doxygen"
        COMMENT "${HIPFILE_DOC_COMMENT}"
        VERBATIM
    )

endif()
