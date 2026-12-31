/*
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

#ifndef UALOE_CB_H
#define UALOE_CB_H

#include <stdint.h>

#include "ualoe_lib.h"

void ualoe_cb_fini(ualoe_handle_t handle);
int ualoe_cb_init(ualoe_handle_t handle, int dev_id, ualoe_handle_t cdev_fd,
                  ualoe_event_callback_t cb, void* user_ctx);

/* Call _begin before the SET so the completion cannot be missed, then _wait,
 * then _end.
 */
struct ualoe_scaleup_waiter;
int ualoe_cb_scaleup_wait_begin(int dev_id, uint16_t cmd_code, struct ualoe_scaleup_waiter** out);
int ualoe_cb_scaleup_wait(struct ualoe_scaleup_waiter* w, int timeout_ms, uint16_t* fw_rc);
void ualoe_cb_scaleup_wait_end(struct ualoe_scaleup_waiter* w);

#endif /* UALOE_CB_H */
