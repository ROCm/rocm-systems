/* Copyright Advanced Micro Devices, Inc. SPDX-License-Identifier: MIT */

/* Links the folded amd_smi_addc archive from C, the way libamd_smi uses it: the version matches
 * SOURCE, and a buffer that is no CPER record is rejected with an error, not a crash. */

#include <addc/lib_c.h>

#include <stdio.h>
#include <string.h>

#define ADDC_EXPECTED_VERSION "3.6.0"

int main(void)
{
    const char* version = addc_version();
    if (version == NULL || strcmp(version, ADDC_EXPECTED_VERSION) != 0) {
        fprintf(stderr, "addc_version() = %s, expected %s\n", version ? version : "(null)", ADDC_EXPECTED_VERSION);
        return 1;
    }

    addc_context_t* ctx = addc_context_create();
    if (ctx == NULL) {
        fprintf(stderr, "addc_context_create() failed\n");
        return 1;
    }
    const uint8_t not_a_cper[16] = {'N', 'O', 'T', ' ', 'C', 'P', 'E', 'R'};
    char json[256];
    size_t json_size = sizeof(json);
    addc_error_info_t error;
    memset(&error, 0, sizeof(error));
    error.struct_size = sizeof(error);
    addc_status_t status = addc_cper_decode_json_ex(
        ctx, not_a_cper, sizeof(not_a_cper), NULL, json, &json_size, &error);
    addc_context_destroy(ctx);
    if (status == ADDC_STATUS_SUCCESS) {
        fprintf(stderr, "a 16-byte non-CPER buffer decoded successfully\n");
        return 1;
    }
    printf("addc %s: non-CPER buffer rejected: %s (%s: %s)\n", version, addc_status_string(status),
           error.source, error.message);
    return 0;
}
