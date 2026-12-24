#define _GNU_SOURCE
#include <linux/aio_abi.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <errno.h>
#include <stdint.h>

// The caller owns one context per store. Only one tile uses it at a time.
enum { DEPTH = 256, BYTES = 4096 };
int start_io(aio_context_t *ctx) {
    *ctx = 0;
    return syscall(__NR_io_setup, DEPTH, ctx) == 0 ? 0 : -errno;
}

int scatter_io(aio_context_t ctx, int fd, uint8_t *base, const int64_t *pages,
               const int64_t *slots, int n, int write_pages) {
    struct iocb cb[DEPTH] = {0};
    struct iocb *list[DEPTH];
    struct io_event events[DEPTH];
    for (int a=0; a<n; ) {
        int count=n-a < DEPTH ? n-a : DEPTH;
        for (int i=0; i<count; ++i) {
            int j=a+i;
            cb[i].aio_lio_opcode=write_pages ? IOCB_CMD_PWRITE : IOCB_CMD_PREAD;
            cb[i].aio_fildes=fd;
            cb[i].aio_buf=(uintptr_t)(base+BYTES*(slots ? slots[j] : j));
            cb[i].aio_nbytes=BYTES;
            cb[i].aio_offset=BYTES*pages[j];
            list[i]=&cb[i];
        }
        int sent=syscall(__NR_io_submit,ctx,count,list);
        if (sent<0 && errno==EINTR) continue;
        if (sent<=0) return sent ? -errno : -EIO;
        for (int i=0; i<sent; ) {
            int k=syscall(__NR_io_getevents,ctx,sent-i,sent-i,events+i,NULL);
            if (k<0 && errno==EINTR) continue;
            if (k<=0) return k ? -errno : -EIO;
            i+=k;
        }
        for (int i=0; i<sent; ++i)
            if (events[i].res!=BYTES) return -EIO;
        a+=sent;
    }
    return 0;
}

int finish_io(aio_context_t ctx) {
    return syscall(__NR_io_destroy, ctx) == 0 ? 0 : -errno;
}
