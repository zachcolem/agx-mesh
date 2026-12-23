#include <agx-runtime/runtime.h>
#include <stdio.h>

int main(void)
{
    if (ba_open(0, 1) || ba_open(1, 0) || ba_open(1, 65537)) {
        fputs("ba_open accepted an invalid size\n", stderr);
        return 1;
    }
#ifdef BA_AGX3
    if (ba_open(1, (1u << BA_SLOT_BITS) + 1)) {
        fputs("ba_open accepted too many AGX3 slots\n", stderr);
        return 1;
    }
#endif
    ba_close(NULL);
    return 0;
}
