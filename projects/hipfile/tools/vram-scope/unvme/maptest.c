// maptest: can the VFIO type1 container map another device's BAR for the drive's DMA?
#include <fcntl.h>
#include <linux/vfio.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

int
main(int argc, char **argv)
{
    const char *group_path = argv[1], *bdf = argv[2], *bar_path = argv[3];
    uint64_t    bar_phys = strtoull(argv[4], NULL, 0), offset = strtoull(argv[5], NULL, 0), size = 2 << 20;
    int         container = open("/dev/vfio/vfio", O_RDWR), group = open(group_path, O_RDWR);
    if (container < 0 || group < 0) {
        perror("open");
        return 1;
    }
    if (ioctl(group, VFIO_GROUP_SET_CONTAINER, &container)) {
        perror("set container");
        return 1;
    }
    if (ioctl(container, VFIO_SET_IOMMU, VFIO_TYPE1v2_IOMMU)) {
        perror("set iommu");
        return 1;
    }
    int device = ioctl(group, VFIO_GROUP_GET_DEVICE_FD, bdf);
    if (device < 0) {
        perror("device fd");
        return 1;
    }
    int bar = open(bar_path, O_RDWR);
    if (bar < 0) {
        perror("bar");
        return 1;
    }
    void *va = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, bar, offset);
    if (va == MAP_FAILED) {
        perror("mmap bar");
        return 1;
    }
    printf("first word of the BAR mapping: %08x\n", *(volatile uint32_t *)va);
    struct vfio_iommu_type1_dma_map map = {.argsz = sizeof(map),
                                           .flags = VFIO_DMA_MAP_FLAG_READ | VFIO_DMA_MAP_FLAG_WRITE,
                                           .vaddr = (uintptr_t)va,
                                           .iova  = bar_phys + offset,
                                           .size  = size};
    if (ioctl(container, VFIO_IOMMU_MAP_DMA, &map)) {
        perror("map BAR for DMA");
        return 1;
    }
    printf("mapped %s +0x%llx at IOVA 0x%llx\n", bar_path, (unsigned long long)offset,
           (unsigned long long)map.iova);
    return 0;
}
