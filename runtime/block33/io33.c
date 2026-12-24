// Linux AIO. One group of independent non-overlapping reads OR writes.
#ifndef IO_SIZE
#define IO_SIZE 4096
#endif
#define _GNU_SOURCE
#include <linux/aio_abi.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <errno.h>
#include <stdint.h>
#include <stddef.h>

int create_io(aio_context_t *ctx) {
    *ctx = 0;
    return syscall(__NR_io_setup, 64, ctx) == 0 ? 0 : -errno;
}
int close_io(aio_context_t ctx) {
    return syscall(__NR_io_destroy,ctx) == 0 ? 0 : -errno;
}
int transfer_group(aio_context_t ctx, int fd, void *out, const int64_t *offsets,
               int n, int write_pages) {
    const int bytes = IO_SIZE;
    if (n < 1 || n > 64) return -EINVAL;
    struct iocb cb[64] = {0};
    struct iocb *list[64];
    struct io_event events[64];
    for(int i=0;i<n;i++){
        cb[i].aio_lio_opcode=write_pages ? IOCB_CMD_PWRITE : IOCB_CMD_PREAD;
        cb[i].aio_fildes=fd;
        cb[i].aio_buf=(uint64_t)(uintptr_t)((char*)out+bytes*i);
        cb[i].aio_nbytes=bytes;
        cb[i].aio_offset=offsets[i];
        list[i]=&cb[i];
    }
    for (int a=0; a<n;) {
        int count=n-a;
        int s=syscall(__NR_io_submit,ctx,count,list+a);
        if(s<0 && errno==EINTR) continue;
        if(s<=0) return s==0?-EIO:-errno;
        for (int i=0; i<s;) {
            int k=syscall(__NR_io_getevents,ctx,s-i,s-i,events+i,NULL);
            if(k<0 && errno==EINTR) continue;
            if(k<=0) return k==0?-EIO:-errno;
            i+=k;
        }
        for(int i=0;i<s;i++) if(events[i].res!=bytes) return -EIO;
        a+=s;
    }
    return 0;
}
