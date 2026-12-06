#include <vip_lite.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

typedef struct {
    vip_network network;
    vip_buffer buffer[2];
    vip_buffer_create_params_t params[2];
    int initialized, prepared;
} Runner;

static char error[256];
const char *floor_npu_error(void) { return error; }

#define CHECK(call) do { \
    int status = (call); \
    if (status != VIP_SUCCESS) { \
        snprintf(error, sizeof(error), "%s: %d", #call, status); \
        goto failed; \
    } \
} while (0)

static double milliseconds(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return now.tv_sec * 1000.0 + now.tv_nsec * 1e-6;
}

void floor_npu_close(Runner *runner) {
    if (!runner) return;
    if (runner->prepared) vip_finish_network(runner->network);
    if (runner->network) vip_destroy_network(runner->network);
    for (int i = 0; i < 2; ++i)
        if (runner->buffer[i]) vip_destroy_buffer(runner->buffer[i]);
    if (runner->initialized) vip_destroy();
    free(runner);
}

Runner *floor_npu_open(const char *path) {
    Runner *runner = calloc(1, sizeof(*runner));
    if (!runner) {
        strcpy(error, "Allocation failed");
        return NULL;
    }
    CHECK(vip_init());
    runner->initialized = 1;
    CHECK(vip_create_network((void *)path, 0, VIP_CREATE_NETWORK_FROM_FILE, &runner->network));
    vip_uint32_t inputs, outputs;
    CHECK(vip_query_network(runner->network, VIP_NETWORK_PROP_INPUT_COUNT, &inputs));
    CHECK(vip_query_network(runner->network, VIP_NETWORK_PROP_OUTPUT_COUNT, &outputs));
    if (inputs != 1 || outputs != 1) {
        strcpy(error, "Expected one model input and one output");
        goto failed;
    }
    for (int i = 0; i < 2; ++i) {
        vip_buffer_create_params_t *params = &runner->params[i];
        params->memory_type = VIP_BUFFER_MEMORY_TYPE_DEFAULT;
#define QUERY(property, target) CHECK(i == 0 ? vip_query_input(runner->network, 0, property, target) \
                                             : vip_query_output(runner->network, 0, property, target))
        QUERY(VIP_BUFFER_PROP_DATA_FORMAT, &params->data_format);
        QUERY(VIP_BUFFER_PROP_NUM_OF_DIMENSION, &params->num_of_dims);
        QUERY(VIP_BUFFER_PROP_SIZES_OF_DIMENSION, params->sizes);
        QUERY(VIP_BUFFER_PROP_QUANT_FORMAT, &params->quant_format);
        int valid_channels = i == 0 ? (params->sizes[2] == 1 || params->sizes[2] == 3)
                                    : params->sizes[2] == 2;
        if (params->num_of_dims != 4 || params->sizes[0] != 384 || params->sizes[1] != 224 ||
            !valid_channels || params->sizes[3] != 1) {
            strcpy(error, "Unexpected model tensor shape");
            goto failed;
        }
        if (params->data_format == VIP_BUFFER_FORMAT_INT16 &&
            params->quant_format == VIP_BUFFER_QUANTIZE_DYNAMIC_FIXED_POINT) {
            QUERY(VIP_BUFFER_PROP_FIXED_POINT_POS, &params->quant_data.dfp.fixed_point_pos);
        } else if (params->data_format == VIP_BUFFER_FORMAT_UINT8 &&
                   params->quant_format == VIP_BUFFER_QUANTIZE_TF_ASYMM) {
            QUERY(VIP_BUFFER_PROP_TF_SCALE, &params->quant_data.affine.scale);
            QUERY(VIP_BUFFER_PROP_TF_ZERO_POINT, &params->quant_data.affine.zeroPoint);
        } else {
            strcpy(error, "Unexpected tensor format or quantization");
            goto failed;
        }
#undef QUERY
        CHECK(vip_create_buffer(params, sizeof(*params), &runner->buffer[i]));
    }
    CHECK(vip_prepare_network(runner->network));
    runner->prepared = 1;
    CHECK(vip_set_input(runner->network, 0, runner->buffer[0]));
    CHECK(vip_set_output(runner->network, 0, runner->buffer[1]));
    return runner;
failed:
    floor_npu_close(runner);
    return NULL;
}

int floor_npu_metadata(Runner *runner, int port, float *scale, int *zero) {
    const vip_buffer_create_params_t *params = &runner->params[port];
    if (params->data_format == VIP_BUFFER_FORMAT_INT16) {
        *scale = ldexpf(1.0f, -params->quant_data.dfp.fixed_point_pos);
        *zero = 0;
        return 16;
    }
    *scale = params->quant_data.affine.scale;
    *zero = params->quant_data.affine.zeroPoint;
    return 8;
}

static int run_network(Runner *runner, const void *input, size_t supplied_bytes, void *output,
                       double *npu_ms, double *transfer_ms) {
    size_t input_bytes = runner->params[0].sizes[2] * 224 * 384;
    size_t output_bytes = 2 * 224 * 384;
    if (runner->params[0].data_format == VIP_BUFFER_FORMAT_INT16) input_bytes *= sizeof(int16_t);
    if (runner->params[1].data_format == VIP_BUFFER_FORMAT_INT16) output_bytes *= sizeof(int16_t);
    if (supplied_bytes != input_bytes) {
        strcpy(error, "Input byte count differs from the model tensor");
        return -1;
    }
    double upload_start = transfer_ms ? milliseconds() : 0;
    void *mapped = vip_map_buffer(runner->buffer[0]);
    if (!mapped) {
        strcpy(error, "Input buffer map failed");
        return -1;
    }
    memcpy(mapped, input, input_bytes);
    vip_unmap_buffer(runner->buffer[0]);
    CHECK(vip_flush_buffer(runner->buffer[0], VIP_BUFFER_OPER_TYPE_FLUSH));
    double start = milliseconds();
    CHECK(vip_run_network(runner->network));
    double end = milliseconds();
    *npu_ms = end - start;
    CHECK(vip_flush_buffer(runner->buffer[1], VIP_BUFFER_OPER_TYPE_INVALIDATE));
    mapped = vip_map_buffer(runner->buffer[1]);
    if (!mapped) {
        strcpy(error, "Output buffer map failed");
        return -1;
    }
    memcpy(output, mapped, output_bytes);
    vip_unmap_buffer(runner->buffer[1]);
    if (transfer_ms) {
        transfer_ms[0] = start - upload_start;
        transfer_ms[1] = milliseconds() - end;
    }
    return 0;
failed:
    return -1;
}

int floor_npu_run(Runner *runner, const void *input, size_t supplied_bytes, void *output, double *npu_ms) {
    return run_network(runner, input, supplied_bytes, output, npu_ms, NULL);
}

int floor_npu_run_profiled(Runner *runner, const void *input, size_t supplied_bytes, void *output,
                           double *npu_ms, double *transfer_ms) {
    return run_network(runner, input, supplied_bytes, output, npu_ms, transfer_ms);
}
