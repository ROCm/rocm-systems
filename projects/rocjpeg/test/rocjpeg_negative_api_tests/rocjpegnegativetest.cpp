/*
Copyright (c) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

#include "rocjpeg_api_negative_tests.h"

#include <cstdlib>
#include <cstring>

int main(int argc, char **argv) {
    // TestInaccessibleDestinationDecode starts this executable again with these arguments to run its decodes in a
    // child process.
    if (argc == 5 && std::strcmp(argv[1], RocJpegApiNegativeTests::kInaccessibleDestinationChildArg) == 0) {
        return RocJpegApiNegativeTests::RunInaccessibleDestinationChild(std::atoi(argv[2]), std::atoi(argv[3]), std::atol(argv[4]));
    }
    RocJpegApiNegativeTests rocjpeg_negative_test;
    if (rocjpeg_negative_test.RunTests()) {
        std::cout << "Test Failed!" << std::endl;
        return EXIT_FAILURE;
    }
    std::cout << "Test Passed!" << std::endl;
    return EXIT_SUCCESS;
}