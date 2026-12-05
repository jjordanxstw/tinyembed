#include "tinyembed/tinyembed.h"

const char *te_version(void) {
    return TINYEMBED_VERSION_STRING;
}

uint32_t te_version_number(void) {
    return (uint32_t)TINYEMBED_VERSION_NUMBER;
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
    case TE_ERR_BUFFER_TOO_SMALL:
        return "output buffer too small";
    case TE_ERR_THREAD:
        return "a thread could not be started";
    }
    return "unknown status";
}

const char *te_dtype_name(te_dtype dtype) {
    switch (dtype) {
    case TE_DTYPE_F32:
        return "f32";
    case TE_DTYPE_F16:
        return "f16";
    case TE_DTYPE_I32:
        return "i32";
    case TE_DTYPE_I8:
        return "i8";
    case TE_DTYPE_U8:
        return "u8";
    }
    return "unknown";
}

size_t te_dtype_size(te_dtype dtype) {
    switch (dtype) {
    case TE_DTYPE_F32:
    case TE_DTYPE_I32:
        return 4;
    case TE_DTYPE_F16:
        return 2;
    case TE_DTYPE_I8:
    case TE_DTYPE_U8:
        return 1;
    }
    return 0;
}
