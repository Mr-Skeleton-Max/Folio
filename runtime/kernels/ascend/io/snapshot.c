#include <stdint.h>
#include <string.h>

// All page numbers refer to the dense, tile-local working set. The cursor
// remains 1..16 after the first publication, including across wraparound.
void snapshot(uint8_t *data, uint8_t *cursor, const int64_t *write_ix,
              const uint8_t *record, const int64_t *read_ix, uint8_t *rows,
              int n, int delay) {
    for(int q=0;q<n;q++){
        if(q>=delay){
            for(int h=0;h<2;h++){
                int64_t p=*write_ix++;
                int slot=cursor[p]&15;
                memcpy(data+p*4096+slot*256,record,256);
                cursor[p]=slot+1;
            }
            record+=256;
        }
        if(rows){
            for(int h=0;h<4;h++,rows+=4096)
                memcpy(rows,data+(*read_ix++)*4096,4096);
        }
    }
}
