# CMakeRCCLDEVInformation.cmake
# Compile and link rules for the RCCLDEV custom language.

# Tell CMake how to format -D, -I, -isystem flags for this language.
set(CMAKE_INCLUDE_FLAG_RCCLDEV "-I")
set(CMAKE_INCLUDE_SYSTEM_FLAG_RCCLDEV "-isystem")

# Compile rule: source.cpp -> object.o (+ side-effect .resources.json)
# CMake substitutes <DEFINES>, <INCLUDES>, <FLAGS> from the target.
set(CMAKE_RCCLDEV_COMPILE_OBJECT
  "<CMAKE_RCCLDEV_COMPILER> --compile <DEFINES> <INCLUDES> <FLAGS> -o <OBJECT> <SOURCE>")

# Header dependencies: CMake does not scan custom languages, so the driver
# writes a depfile (see -MMD in tools/rccl-device-compile).
# <DEP_TARGET>/<DEP_FILE> are only expanded from CMake 3.20; on older versions
# they would reach the build system literally (e.g. build.ninja) and break every
# device compile, so header dependency tracking is skipped there.
if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.20")
  set(CMAKE_DEPFILE_FLAGS_RCCLDEV "-MMD -MT <DEP_TARGET> -MF <DEP_FILE>")
  set(CMAKE_RCCLDEV_DEPFILE_FORMAT gcc)
  set(CMAKE_RCCLDEV_DEPENDS_USE_COMPILER TRUE)
else()
  message(WARNING "RCCLDEV: CMake ${CMAKE_VERSION} is older than 3.20; header "
    "dependency tracking is disabled for device objects, so editing a header "
    "will not recompile them. Use CMake >= 3.20 for correct incremental builds.")
endif()

# Link rule: objects -> shared module (device.elf)
# <LINK_FLAGS> carries target_link_options (e.g. --dispatcher=..., --arch=...).
# <OBJECTS> is the list of compiled object files.
set(CMAKE_RCCLDEV_CREATE_SHARED_MODULE
  "<CMAKE_RCCLDEV_COMPILER> --link <LINK_FLAGS> -o <TARGET> <OBJECTS>")

# Also support SHARED library creation (same rule)
set(CMAKE_RCCLDEV_CREATE_SHARED_LIBRARY
  "<CMAKE_RCCLDEV_COMPILER> --link <LINK_FLAGS> -o <TARGET> <OBJECTS>")

set(CMAKE_RCCLDEV_OUTPUT_EXTENSION ".o")
set(CMAKE_RCCLDEV_OUTPUT_EXTENSION_REPLACE 1)

# Source file extensions handled by this language
set(CMAKE_RCCLDEV_SOURCE_FILE_EXTENSIONS "rccldev.cpp")

# Linker preference (lower = preferred less for mixed-language linking)
set(CMAKE_RCCLDEV_LINKER_PREFERENCE 10)

# Inform cmake that RCCLDEV objects are ELF
set(CMAKE_RCCLDEV_IMPLICIT_LINK_LIBRARIES "")
set(CMAKE_RCCLDEV_IMPLICIT_LINK_DIRECTORIES "")
