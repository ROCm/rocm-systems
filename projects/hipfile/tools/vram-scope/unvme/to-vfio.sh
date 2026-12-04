#!/usr/bin/env bash
# to-vfio.sh vfio|nvme : hand the MTR drive (0000:81:00.0) to vfio-pci, or back to the kernel NVMe driver.
dev=0000:81:00.0
sys=/sys/bus/pci/devices/$dev
case $1 in
vfio)
    mountpoint -q /mnt/mtr && sudo umount /mnt/mtr
    sudo modprobe vfio-pci
    [ -e $sys/driver ] && echo $dev | sudo tee $sys/driver/unbind > /dev/null
    echo vfio-pci | sudo tee $sys/driver_override > /dev/null
    echo $dev | sudo tee /sys/bus/pci/drivers_probe > /dev/null ;;
nvme)
    [ -e $sys/driver ] && echo $dev | sudo tee $sys/driver/unbind > /dev/null
    echo | sudo tee $sys/driver_override > /dev/null
    echo $dev | sudo tee /sys/bus/pci/drivers_probe > /dev/null ;;
esac
echo "$dev driver: $(basename "$(readlink $sys/driver)") group: $(basename "$(readlink $sys/iommu_group)")"
