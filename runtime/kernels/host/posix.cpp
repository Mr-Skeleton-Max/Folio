// The same bounded page transaction as the Ascend runner, using a worker
// thread for POSIX I/O instead of Linux-only AIO on the portable backends.
#include <cerrno>
#include <cstdint>
#include <unistd.h>
extern "C" int scatter_io(unsigned long, int fd, uint8_t* base, const int64_t* pages,
                          const int64_t* slots, int n, int write_pages) {
    for (int j = 0; j < n; ++j) {
        auto p = base + (slots ? slots[j] : j) * 4096;
        off_t offset = pages[j] * 4096;
        ssize_t rc;
        do {
            rc = write_pages ? pwrite(fd,p,4096,offset) : pread(fd,p,4096,offset);
        } while (rc == -1 && errno == EINTR);
        if (rc != 4096) return rc < 0 ? -errno : -EIO;
    }
    return 0;
}
