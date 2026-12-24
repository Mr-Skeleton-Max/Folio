#include "codec.h"
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <unistd.h>
#include <linux/aio_abi.h>
extern "C" int scatter_io(aio_context_t,int,uint8_t*,const int64_t*,const int64_t*,int,int);
constexpr int UNIT=KV+1024,MAX=512*64;
// One extent holds four KV rows, then the four indexing records whose
// selected KV page is this extent. Position zero is the left padding record.
extern "C" int append71(int fd,int64_t t,int n,uint8_t *stage,const uint8_t *kv,const uint8_t*ring){
    if(t%4||n%4||n>512||!n)return -EINVAL;
    for(int j=0;j<n;j+=4){
        uint8_t* b=stage+(j/4)*UNIT;

        for(int z=0;z<4;z++){
            int64_t anchor=t+j+z-1;
            auto dest=b+KV+z*256;
            if(!pack_row(b+z*STRIDE,dest+240,kv+(j+z)*1024))return -ERANGE;
            if(anchor<0){memset(dest,0,240);continue;}
            auto record=ring+(anchor&2047)*256;
            if(*reinterpret_cast<const int32_t*>(record)!=anchor+1)return -EPROTO;
            memcpy(dest,record+8,240);
        }
    }
    int bytes=(n/4)*UNIT;
    ssize_t rc=pwrite(fd,stage,bytes,t/4*UNIT);
    return rc==bytes?0:(rc<0?-errno:-EIO);
}
// All I/O addresses are finalized before the first submission. The kernel
// queue has depth 256, so large batches are drained in independent waves.
extern "C" int load71(aio_context_t ctx,int fd,int64_t t,int n,const int32_t*ids,
     const uint8_t*ring,int64_t*pages,uint8_t*cache,uint8_t*records){
    if(n<1||n>512||t<0)return -EINVAL;
    int count=0;
    for(int i=0;i<n*64;i++){
        int p=ids[i];
        if(!p)continue;
        if(p<0||p>t+i/64-65)return -EPROTO;
        if(p/4<t/4)pages[count++]=p/4;
    }
    std::sort(pages,pages+count);
    count=std::unique(pages,pages+count)-pages;
    int rc=scatter_io(ctx,fd,cache,pages,nullptr,count,0);
    if(rc)return rc;
    for(int i=0;i<64*n;i++){
        auto dst=records+i*256;
        int p=ids[i];
        if(!p){memset(dst,0,256);continue;}
        const uint8_t*src;
        if(p/4<t/4){
            int slot=std::lower_bound(pages,pages+count,p/4)-pages;
            src=cache+slot*UNIT+KV+(p%4)*256;
            int64_t anchor_id=p;
            memcpy(dst,&anchor_id,8);
            memcpy(dst+8,src,240);
            memset(dst+248,0,8);
            continue;
        }else src=ring+((p-1)&2047)*256;
        if(*reinterpret_cast<const int32_t*>(src)!=p)return -EBADMSG;
        memcpy(dst,src,256);
    }
    return count;
}
// No file descriptors in the post-score operation. All selected KV must
// already be in the batch staging area or in the unfinished current tile.
extern "C" int finish71(int64_t t,int n,const int64_t *ids,const int64_t *pages,
    int count,const uint8_t *cache,const uint8_t *current,uint8_t *out){
    if(n<1||n>512||count<0||count>MAX)return -EINVAL;
    for(int i=0;i<n*4;i++){
        auto dst=out+4096*i;
        if(ids[i]<0){memset(dst,0,4096);continue;}
        if(ids[i]>t+i/4-66)return -EPROTO;
        int64_t p=(ids[i]+1)/4;
        if(p<t/4){
            auto z=std::lower_bound(pages,pages+count,p);
            if(z==pages+count||*z!=p)return -EBADMSG;
            unpack_page(dst,cache+(z-pages)*UNIT);
        }else{
            if(!current||t%4||p-t/4>=n/4)return -EBADMSG;
            memcpy(dst,current+(p-t/4)*4096,4096);
        }
    }
    return 0;
}
