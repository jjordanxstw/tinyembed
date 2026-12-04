#include "tinyembed/tinyembed.h"

const char *te_version(void) {
    return TINYEMBED_VERSION_STRING;
}

const char *te_status_string(te_status status) {
    switch (status) {
    case TE_OK:
        return "success";
    case TE_ERR_INVALID_ARGUMENT:
        return "invalid argument";
    case TE_ERR_OUT_OF_MEMORY:
        return "out of memory";
    case TE_ERR_IO:
        return "file could not be opened, read or mapped";
    case TE_ERR_BAD_MAGIC:
        return "not a tinyembed model file (bad magic)";
    case TE_ERR_UNSUPPORTED_VERSION:
        return "unsupported file format version";
    case TE_ERR_TRUNCATED:
        return "file is truncated";
    case TE_ERR_BAD_HEADER:
        return "invalid header";
    case TE_ERR_OUT_OF_BOUNDS:
        return "offset or size out of bounds";
    case TE_ERR_MISALIGNED:
        return "misaligned offset";
    case TE_ERR_OVERLAP:
        return "overlapping regions";
    case TE_ERR_BAD_TENSOR:
        return "malformed tensor table entry";
    case TE_ERR_BAD_MODEL:
        return "inconsistent model settings, tensors or vocabulary";
    case TE_ERR_UNSUPPORTED:
        return "unsupported feature";
    case TE_ERR_NOT_FOUND:
        return "not found";
    }
    return "unknown status";
}
