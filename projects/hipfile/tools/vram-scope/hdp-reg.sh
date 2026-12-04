#!/usr/bin/env bash
# hdp-reg.sh read NAME | write NAME HEXVALUE : one HDP 7.0 register of the GPU at 0000:10:00.0,
# through the driver's debugfs. Writing these on a live GPU can hang it; a reboot recovers.
declare -A REG=([OUTSTANDING_REQ]=0xd1 [HOST_PATH_CNTL]=0xd2 [MISC_CNTL]=0xd3 [MEM_POWER_CTRL]=0xd4 [CLK_CNTL]=0xd5
                [MMHUB_CNTL]=0xd6 [XDP_BUSY_STS]=0xd7 [XDP_HST_CFG]=0x12f [XDP_FLUSH_ARMED_STS]=0x13c)
f=/sys/kernel/debug/dri/0000:10:00.0/amdgpu_regs
o=$((0xF20 + ${REG[$2]}))
if [ "$1" = read ]; then
    sudo dd if=$f bs=4 skip=$o count=1 2> /dev/null | od -An -tx4 | tr -d ' '
else
    v=$((16#${3#0x}))
    printf '%b' "$(printf '\\x%02x\\x%02x\\x%02x\\x%02x' $((v & 255)) $((v >> 8 & 255)) $((v >> 16 & 255)) $((v >> 24 & 255)))" |
        sudo dd of=$f bs=4 seek=$o count=1 conv=notrunc 2> /dev/null
fi
