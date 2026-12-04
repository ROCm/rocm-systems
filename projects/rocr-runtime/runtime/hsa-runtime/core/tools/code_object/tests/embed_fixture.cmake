file(
    WRITE "${OUTPUT}"
    ".section .rodata\n"
    ".balign 8\n"
    ".global rocr_embedded_hsaco_start\n"
    "rocr_embedded_hsaco_start:\n"
    ".incbin \"${INPUT}\"\n"
    ".global rocr_embedded_hsaco_end\n"
    "rocr_embedded_hsaco_end:\n"
    ".section .note.GNU-stack,\"\",@progbits\n"
)
