#include <agx-runtime/runtime.h>
#include <agx-runtime/abi.h>
#include <agx-runtime/layout.h>

#ifdef __cplusplus
#define CHECK static_assert
#else
#define CHECK _Static_assert
#endif

CHECK(sizeof(struct ba_args) == 208, "argument layout");
CHECK(offsetof(struct ba_extended_slot, push_va) == 208, "extension follows legacy arguments");
CHECK(sizeof(struct ba_extended_slot) <= 256, "argument slot overflow");
CHECK(BA_EXTRA_VA + 65536 * sizeof(struct ba_extra) <= BA_SCRATCH_VA, "binding arena overflow");
CHECK(BA_PROGRAM_VA > BA_TEXT_VA, "program VA");
#ifdef BA_G16
CHECK(BA_MAGIC == 0x1600ab01u, "g16s magic");
CHECK(sizeof(struct ba_kernel) == 1232, "g16s kernel layout");
#elif defined(BA_G15S)
CHECK(BA_MAGIC == 0x1500ab01u, "g15s magic");
CHECK(sizeof(struct ba_kernel) == 1248, "g15s kernel layout");
CHECK(offsetof(struct ba_kernel, hal200_prefix) == 1232, "G15S alternate launch");
#elif defined(BA_G14X)
CHECK(BA_MAGIC == 0x1400ab01u, "g14x magic");
CHECK(sizeof(struct ba_kernel) == 156, "g14x kernel layout");
#else
CHECK(BA_MAGIC == 0x1300ab01u, "g13s magic");
CHECK(sizeof(struct ba_kernel) == 156, "g13s kernel layout");
#endif
