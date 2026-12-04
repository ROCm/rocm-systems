// hdp-poll PCI SECONDS [DWORD_OFFSET [LOG.csv]] : the CPU reads one GPU register in a tight loop
// through the register BAR (resource5) and prints how often each value was seen. The default register
// is HDP_OUTSTANDING_REQ of HDP 7.0 (0xF20 + 0xd1): writes in flight in bits 0-7, reads in bits 8-15.
// With LOG.csv, every change of value is written with the CLOCK_MONOTONIC times just before and just
// after the read that saw it, the clock vram-scope's --ios and --events files use. SIGINT ends it early.
#include <fcntl.h>
#include <inttypes.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

static int64_t now_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000LL + t.tv_nsec;
}

static double now(void)
{
    return (double)now_ns() * 1e-9;
}

static volatile sig_atomic_t stop;

static void on_signal(int sig)
{
    (void)sig;
    stop = 1;
}

struct change {
    int64_t before;
    int64_t after;
    uint32_t value;
};

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: hdp-poll PCI SECONDS [DWORD_OFFSET [LOG.csv]]\n");
        return 1;
    }
    double seconds = strtod(argv[2], NULL);
    uint64_t dword = argc > 3 ? strtoull(argv[3], NULL, 0) : 0xF20 + 0xd1;
    char path[128];
    snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/resource5", argv[1]);
    int fd = open(path, O_RDONLY | O_SYNC);
    if (fd < 0) {
        perror(path);
        return 1;
    }
    size_t offset = dword * 4;
    size_t page = offset & ~(size_t)0xfff;
    void *map = mmap(NULL, 0x1000, PROT_READ, MAP_SHARED, fd, (off_t)page);
    if (map == MAP_FAILED) {
        perror("mmap");
        return 1;
    }
    volatile uint32_t *reg = (volatile uint32_t *)((char *)map + (offset - page));

    enum { DISTINCT = 4096 };
    static uint32_t values[DISTINCT];
    static uint64_t counts[DISTINCT];
    size_t distinct = 0;
    uint64_t reads = 0, other = 0, changes = 0;
    enum { LOG_CAPACITY = 16 << 20 };
    struct change *log = argc > 4 ? malloc(sizeof(struct change) * LOG_CAPACITY) : NULL;
    size_t logged = 0;
    uint32_t last = *reg;
    int64_t before = now_ns();
    double start = now(), end = start;
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    while (!stop && end - start < seconds) {
        for (int i = 0; i < 1000; i++) {
            uint32_t v = *reg;
            reads++;
            if (log) {
                int64_t after = now_ns();
                if (v != last && logged < LOG_CAPACITY)
                    log[logged++] = (struct change){before, after, v};
                before = after;
            }
            changes += v != last;
            last = v;
            size_t k = 0;
            while (k < distinct && values[k] != v)
                k++;
            if (k == distinct) {
                if (distinct == DISTINCT) {
                    other++;
                    continue;
                }
                values[distinct++] = v;
            }
            counts[k]++;
        }
        end = now();
    }
    printf("%" PRIu64 " reads of dword 0x%" PRIx64 " in %.2f s (%.0f ns each), %" PRIu64 " changes, %zu distinct values\n",
           reads, dword, end - start, (end - start) * 1e9 / (double)reads, changes, distinct);
    for (size_t k = 0; k < distinct; k++)
        printf("  0x%08" PRIx32 "  %" PRIu64 "\n", values[k], counts[k]);
    if (other)
        printf("  others  %" PRIu64 "\n", other);
    if (log) {
        FILE *file = fopen(argv[4], "w");
        if (!file) {
            perror(argv[4]);
            return 1;
        }
        fprintf(file, "before_ns,after_ns,value\n");
        for (size_t i = 0; i < logged; i++)
            fprintf(file, "%" PRId64 ",%" PRId64 ",0x%08" PRIx32 "\n", log[i].before, log[i].after, log[i].value);
        fclose(file);
    }
    return 0;
}
