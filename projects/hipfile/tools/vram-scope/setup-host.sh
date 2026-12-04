#!/usr/bin/env bash
# setup-host.sh: puts snoc-think back in the state the tests need after a reboot.
# The MTR drive (0000:81:00.0) is DRAM backed and loses its contents on an unsafe reboot, so it is
# formatted again if it has no ext4. Gives it 4 poll queues, mounts it at /mnt/mtr, and swaps the
# stock amdgpu for the patched build (ais_hipri parameter, off by default).
set -e
bdf=0000:81:00.0
mountpoint -q /mnt/mtr && sudo umount /mnt/mtr
echo 4 | sudo tee /sys/module/nvme/parameters/poll_queues > /dev/null
echo $bdf | sudo tee /sys/bus/pci/drivers/nvme/unbind > /dev/null
sleep 1
echo $bdf | sudo tee /sys/bus/pci/drivers/nvme/bind > /dev/null
sleep 3
ctrl=$(ls /sys/bus/pci/devices/$bdf/nvme/)
[ "$(sudo blkid -o value -s TYPE "/dev/${ctrl}n1")" = ext4 ] || sudo mkfs.ext4 -q -F "/dev/${ctrl}n1"
sudo mkdir -p /mnt/mtr
sudo mount "/dev/${ctrl}n1" /mnt/mtr
sudo mkdir -p /mnt/mtr/vs
sudo chown "$USER" /mnt/mtr/vs
if [ ! -e /sys/module/amdgpu/parameters/ais_hipri ]; then
    sudo modprobe -r amdgpu
    for m in $(modprobe --show-depends amdgpu | grep -v amdgpu.ko | sed 's/^insmod \([^ ]*\).*/\1/'); do
        sudo insmod "$m" 2> /dev/null || true
    done
    sudo insmod ~/vramscope/poll-mod/amdgpu.ko
    sleep 6
fi
echo "$ctrl: $(sudo dmesg | grep "$ctrl: .*queues" | tail -1 | sed 's/.*: //'); ais_hipri $(cat /sys/module/amdgpu/parameters/ais_hipri); $(df -h /mnt/mtr | tail -1)"
