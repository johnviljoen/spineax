#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>
#include <complex>
#include <type_traits>
#include "cuda_runtime_api.h"
#include "nanobind/nanobind.h"
#include "xla/ffi/api/ffi.h"
#include "cudss.h"
#include <mutex>
#include <map>
#include <atomic>
#include <cstdlib>
#include <list>
#include <string>

namespace ffi = xla::ffi;
namespace nb = nanobind;

// Helper function for data types ==============================================
template <ffi::DataType T> cudaDataType_t get_cudss_data_type();
template<> cudaDataType_t get_cudss_data_type<ffi::F32>() { return CUDA_R_32F; }
template<> cudaDataType_t get_cudss_data_type<ffi::F64>() { return CUDA_R_64F; }
template<> cudaDataType_t get_cudss_data_type<ffi::C64>() { return CUDA_C_32F; }
template<> cudaDataType_t get_cudss_data_type<ffi::C128>() { return CUDA_C_64F; }

template <ffi::DataType T>
struct get_native_data_type;
template<> struct get_native_data_type<ffi::F32> { using type = float; };
template<> struct get_native_data_type<ffi::F64> { using type = double; };
template<> struct get_native_data_type<ffi::C64> { using type = std::complex<float>; };
template<> struct get_native_data_type<ffi::C128> { using type = std::complex<double>; };

template <ffi::DataType T>
constexpr ffi::DataType real_data_type =
    (T == ffi::F64 || T == ffi::C128) ? ffi::F64 : ffi::F32;

#define CUDSS_TOKEN_CHECK(call, msg) \
    do { \
        cudssStatus_t s_ = (call); \
        if (s_ != CUDSS_STATUS_SUCCESS) { \
            return ffi::Error::Internal( \
                std::string("spineax pbatch token: cuDSS call failed (status ") + \
                std::to_string(static_cast<int>(s_)) + "): " msg); \
        } \
    } while (0)

#define CUDA_TOKEN_CHECK(call)                                  \
  do {                                                          \
    cudaError_t err_ = (call);                                  \
    if (err_ != cudaSuccess) {                                  \
      return ffi::Error::Internal(                              \
          std::string("spineax pbatch token: CUDA call failed: ") + \
          cudaGetErrorString(err_));                            \
    }                                                           \
  } while (0)

// The GPU XLA runs this call on (it makes that device current), i.e. the one
// holding the arrays.
static ffi::Error calling_device(int* device) {
    cudaError_t status = cudaGetDevice(device);
    if (status != cudaSuccess) {
        return ffi::Error::Internal(
            std::string("spineax token: cudaGetDevice failed: ") +
            cudaGetErrorString(status));
    }
    return ffi::Error::Success();
}

struct BatchFactorEntry {
    std::mutex operation_mu;
    cudssHandle_t handle = nullptr;
    cudssConfig_t config = nullptr;
    cudssData_t   data   = nullptr;
    cudssMatrix_t A = nullptr;
    cudssMatrix_t x_dummy = nullptr;
    cudssMatrix_t b_dummy = nullptr;
    // Our copy of the CSR columns, or null. For general matrices with matching
    // and scaling, cuDSS 1.0 factorizes from the columns pointer it saw at
    // analysis and ignores a new one; XLA may have freed that buffer by then.
    int32_t* columns = nullptr;
    // The GPUs the handle spans, the calling GPU first (cudssCreateMg wants it
    // at index 0). One GPU unless `mg`; MG mode also runs on a single GPU.
    std::vector<int> devices;
    bool mg = false;               // cuDSS MG mode
    std::vector<cudaStream_t> mg_streams;  // MG only: one per GPU, ours, given to cuDSS
    cudaStream_t stream = nullptr; // XLA's stream at analysis; cuDSS stays on it
    cudaEvent_t done = nullptr;    // recorded after each phase; the destructor waits for it
    uint32_t fp[2] = {0, 0};       // structure fingerprint from analysis
    int64_t block_n = 0, block_nnz = 0, batch = 0;  // system N = batch*block_n
    size_t elem_size = 0;
    cudaDataType_t dtype = CUDA_R_64F;
    cudssMatrixType_t mtype = CUDSS_MTYPE_SYMMETRIC;
    cudssMatrixViewType_t mview = CUDSS_MVIEW_UPPER;

    // MG work runs on mg_streams; wait for it on the CPU before XLA goes on.
    // The CPU, not an event on XLA's stream: see openxla/xla#52488.
    cudaError_t wait_mg() const {
        for (cudaStream_t s : mg_streams)
            if (cudaError_t err = cudaStreamSynchronize(s)) return err;
        return cudaSuccess;
    }

    ~BatchFactorEntry() {
        int previous_device = -1;
        cudaGetDevice(&previous_device);
        if (!devices.empty()) cudaSetDevice(devices[0]);
        if (done) {
            cudaEventSynchronize(done);  // an in-progress phase must finish
            cudaEventDestroy(done);      // before the factors are freed below
        }
        wait_mg();
        if (A) cudssMatrixDestroy(A);
        if (b_dummy) cudssMatrixDestroy(b_dummy);
        if (x_dummy) cudssMatrixDestroy(x_dummy);
        if (data && handle) cudssDataDestroy(handle, data);
        if (config) cudssConfigDestroy(config);
        if (handle) cudssDestroy(handle);
        if (columns) cudaFree(columns);
        for (cudaStream_t s : mg_streams) cudaStreamDestroy(s);
        if (previous_device >= 0) cudaSetDevice(previous_device);
    }
};

// An id names ONE immutable numeric state, forever: analyze mints an id,
// every numeric phase gives its entry a fresh id (release + insert), and a call
// arriving with an id that is no longer resident — renamed away or LRU-
// evicted, the same thing from here — rebuilds the state it describes from
// its own operands (every phase call carries the full CSR data, zero-copy).
struct BatchTokenRegistry {
    std::mutex mu;
    std::map<int32_t, std::shared_ptr<BatchFactorEntry>> entries;
    std::list<int32_t> lru;  // front = most recently used
    std::atomic<int32_t> next_id{1};
    std::atomic<int64_t> rebuilds{0};

    static BatchTokenRegistry& instance() {
        static BatchTokenRegistry r;
        return r;
    }
    static size_t capacity() {
        const char* e = std::getenv("SPINEAX_FACTOR_CACHE");
        if (e) { try { return std::stoul(e); } catch (...) {} }
        return 8;
    }
    // caller holds mu. The counter wraps (int32, ~2^31 mints); 0 and live
    // ids are skipped, so an id stays unique for as long as any plausible
    // token citing it survives.
    int32_t fresh_id_locked() {
        int32_t id;
        do { id = next_id.fetch_add(1); } while (id == 0 || entries.count(id));
        return id;
    }
    // Register under `id` (0 = mint fresh), evicting LRU overflow.
    // Evicted entries are destroyed AFTER `mu` is released: their destructor
    // waits for the entry's GPU work, which must not stall every other
    // caller of the registry.
    int32_t insert(std::shared_ptr<BatchFactorEntry> entry, int32_t id = 0) {
        std::vector<std::shared_ptr<BatchFactorEntry>> victims;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (id == 0) id = fresh_id_locked();
            auto found = entries.find(id);
            if (found != entries.end()) {
                // Already there: two threads healed the same evicted id.
                // Both built the same state, so replace it in place; the
                // cache does not grow and nothing else needs evicting.
                victims.push_back(std::move(found->second));
                found->second = std::move(entry);
                lru.remove(id);
            } else {
                // New id: make room first.
                while (entries.size() >= capacity() && !lru.empty()) {
                    int32_t old = lru.back();
                    lru.pop_back();
                    auto it = entries.find(old);
                    if (it != entries.end()) {
                        victims.push_back(std::move(it->second));
                        entries.erase(it);
                    }
                }
                entries[id] = std::move(entry);
            }
            lru.push_front(id);
        }
        return id;  // victims destroyed here, outside the lock
    }
    bool release(int32_t id) {
        std::shared_ptr<BatchFactorEntry> victim;
        bool found;
        {
            std::lock_guard<std::mutex> lk(mu);
            lru.remove(id);
            auto it = entries.find(id);
            found = it != entries.end();
            if (found) { victim = std::move(it->second); entries.erase(it); }
        }
        return found;  // victim destroyed here, outside the lock
    }
    bool maps_to(int32_t id, const std::shared_ptr<BatchFactorEntry>& entry) {
        std::lock_guard<std::mutex> lk(mu);
        auto found = entries.find(id);
        return found != entries.end() && found->second == entry;
    }
    size_t size() {
        std::lock_guard<std::mutex> lk(mu);
        return entries.size();
    }
};

struct PhaseLease {
    std::shared_ptr<BatchFactorEntry> entry;
    std::unique_lock<std::mutex> operation_lk;
    int32_t token_id = 0;
};

template <ffi::DataType T>
static ffi::Error token_begin_phase(cudaStream_t stream,
                                    ffi::Buffer<ffi::S32>& token_buf,
                                    PhaseLease* out) {
    int device = -1;
    if (auto err = calling_device(&device); err.failure()) return err;
    int64_t count = token_buf.element_count();
    std::vector<int32_t> ids(count);
    CUDA_TOKEN_CHECK(cudaMemcpyAsync(ids.data(), token_buf.typed_data(),
                                     count * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream));
    CUDA_TOKEN_CHECK(cudaStreamSynchronize(stream));
    for (int64_t i = 1; i < count; ++i) {
        if (ids[i] != ids[0]) {
            return ffi::Error::Internal(
                "spineax pbatch token: batched token ids differ (" +
                std::to_string(ids[0]) + " vs " + std::to_string(ids[i]) +
                ") — stacked distinct single-system tokens cannot be batch-"
                "operated. Batch them at analysis time (vmap(analyze) or "
                "batch-shaped values) so they share one block-diagonal entry.");
        }
    }
    out->token_id = ids[0];
    while (true) {
        std::shared_ptr<BatchFactorEntry> e;
        auto& r = BatchTokenRegistry::instance();
        {
            std::lock_guard<std::mutex> lk(r.mu);
            auto it = r.entries.find(ids[0]);
            if (it != r.entries.end()) {
                r.lru.remove(ids[0]);
                r.lru.push_front(ids[0]);
                e = it->second;
            }
        }
        // Not resident (renamed away or evicted) is not an error: the caller
        // rebuilds from its own operands.
        if (!e) return ffi::Error::Success();

        std::unique_lock<std::mutex> operation_lk(e->operation_mu);
        // A numeric phase may have renamed this entry while this thread was
        // waiting. Retry the lookup so a diverged token rebuilds its own state.
        if (!r.maps_to(ids[0], e)) continue;
        if (e->devices[0] != device) {
            return ffi::Error::Internal(
                "spineax token: the factorization is on GPU " +
                std::to_string(e->devices[0]) + " but the call runs on GPU " +
                std::to_string(device));
        }
        if (e->dtype != get_cudss_data_type<T>()) {
            return ffi::Error::Internal(
                "spineax pbatch token: dtype mismatch for token " +
                std::to_string(ids[0]));
        }
        if (count != 1 && count != e->batch) {
            return ffi::Error::Internal(
                "spineax pbatch token: got " + std::to_string(count) +
                " token ids for an entry with batch size " +
                std::to_string(e->batch));
        }
        // cuDSS 1.0 ignores cudssSetStream after analysis (CUDSS-1632). XLA
        // uses one compute stream per GPU, so this never triggers today; if
        // it did, XLA could read results before cuDSS has written them.
        if (stream != e->stream) {
            return ffi::Error::Internal(
                "spineax token: called on a different CUDA stream than the "
                "analysis; cuDSS cannot switch streams");
        }
        out->entry = std::move(e);
        out->operation_lk = std::move(operation_lk);
        return ffi::Error::Success();
    }
}

template <ffi::DataType T>
static ffi::Error batch_token_repoint(
    BatchFactorEntry* e, cudaStream_t stream,
    ffi::Buffer<ffi::S32>& offsets_buf,     // (B*n + 1,) expanded
    ffi::Buffer<ffi::S32>& columns_buf,     // (B*nnz,) expanded
    ffi::Buffer<ffi::U32>& fingerprint_buf, // uint32[2] structure checksum
    ffi::Buffer<T>& values_buf              // (B*nnz,) block values
) {
    const int64_t N = e->batch * e->block_n;
    const int64_t NNZ = e->batch * e->block_nnz;
    if ((int64_t)offsets_buf.element_count() != N + 1 ||
        (int64_t)columns_buf.element_count() != NNZ) {
        return ffi::Error::Internal(
            "spineax pbatch token: structure size (" +
            std::to_string(offsets_buf.element_count()) + ", " +
            std::to_string(columns_buf.element_count()) +
            ") != expanded block system (" + std::to_string(N + 1) + ", " +
            std::to_string(NNZ) + ")");
    }
    if ((int64_t)values_buf.element_count() != NNZ) {
        return ffi::Error::Internal(
            "spineax pbatch token: values size " +
            std::to_string(values_buf.element_count()) + " != batch*nnz = " +
            std::to_string(NNZ));
    }
    uint32_t fp[2] = {0, 0};
    CUDA_TOKEN_CHECK(cudaMemcpyAsync(fp, fingerprint_buf.typed_data(),
                                     sizeof(fp), cudaMemcpyDeviceToHost,
                                     stream));
    CUDA_TOKEN_CHECK(cudaStreamSynchronize(stream));
    if (fp[0] != e->fp[0] || fp[1] != e->fp[1]) {
        return ffi::Error::Internal(
            "spineax token: CSR structure fingerprint mismatch — the "
            "offsets/columns behind this token differ from the pattern that "
            "was analyzed. A FactorToken's structure is immutable (cuDSS's "
            "analysis and pivot order are tied to it); analyze the new "
            "pattern instead of editing the token's leaves.");
    }
    CUDSS_TOKEN_CHECK(cudssMatrixSetCsrPointers(e->A,
        offsets_buf.typed_data(), NULL,
        e->columns ? e->columns : columns_buf.typed_data(),
        values_buf.typed_data()), "cudssMatrixSetCsrPointers");
    return ffi::Error::Success();
}

// entry construction: cuDSS objects + block ANALYSIS ==========================
// The Python wrappers hand over the ALREADY-EXPANDED block-diagonal structure.
// Shared by analyze and by every phase's rebuild-on-miss path.
template <ffi::DataType T>
static ffi::Error create_entry(
    cudaStream_t stream,
    ffi::Buffer<T>& csr_values_buf,          // (B*nnz,) contiguous == block values
    ffi::Buffer<ffi::S32>& offsets_buf,      // (B*n + 1,) expanded
    ffi::Buffer<ffi::S32>& columns_buf,      // (B*nnz,) expanded
    ffi::Buffer<ffi::U32>& fingerprint_buf,  // uint32[2] structure checksum
    const int64_t batch_size,
    ffi::Span<const int64_t> devices,
    const int64_t mtype_id,
    const int64_t mview_id,
    const int64_t reordering_id,
    const int64_t memory_id,
    const int64_t emulation_bits,
    const int64_t downcast_id,
    const int64_t solve_only,
    const int64_t pivot_id,
    const int64_t matching_id,
    std::shared_ptr<BatchFactorEntry>* out
) {
    using nat = typename get_native_data_type<T>::type;
    int device = -1;
    if (auto err = calling_device(&device); err.failure()) return err;

    auto e = std::make_shared<BatchFactorEntry>();
    CUDA_TOKEN_CHECK(cudaEventCreateWithFlags(&e->done, cudaEventDisableTiming));
    e->stream = stream;
    // The calling GPU leads, since cudssCreateMg requires it at index 0;
    // cuDSS >= 1.0 accepts any order for the rest (CUDSS-1167).
    // `devices` empty = the plain single-GPU path; one device = MG mode on it.
    e->devices.push_back(device);
    for (int64_t d : devices)
        if (d != device) e->devices.push_back(static_cast<int>(d));
    e->mg = devices.size() > 0;
    if (e->mg && std::find(devices.begin(), devices.end(), device) == devices.end()) {
        return ffi::Error::Internal(
            "spineax token: devices must include GPU " +
            std::to_string(device) + ", which holds the arrays");
    }
    // The analyzed pattern's fingerprint: every later phase verifies its
    // structure content against this (see batch_token_repoint).
    CUDA_TOKEN_CHECK(cudaMemcpyAsync(e->fp, fingerprint_buf.typed_data(),
                                     sizeof(e->fp), cudaMemcpyDeviceToHost,
                                     stream));
    if (mtype_id == 0 && (matching_id == CUDSS_MATCHING_ALG_AUTO ||
                          matching_id == CUDSS_MATCHING_ALG_MAX_DIAG_PRODUCT)) {
        CUDA_TOKEN_CHECK(cudaMalloc(reinterpret_cast<void**>(&e->columns),
                                    columns_buf.size_bytes()));
        CUDA_TOKEN_CHECK(cudaMemcpyAsync(e->columns, columns_buf.typed_data(),
                                         columns_buf.size_bytes(),
                                         cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_TOKEN_CHECK(cudaStreamSynchronize(stream));
    e->batch = batch_size;
    const int64_t N = offsets_buf.element_count() - 1;
    const int64_t NNZ = columns_buf.element_count();
    if (batch_size < 1 || N % batch_size != 0 || NNZ % batch_size != 0) {
        return ffi::Error::Internal(
            "spineax pbatch token: expanded structure (" + std::to_string(N) +
            ", " + std::to_string(NNZ) + ") is not divisible by batch_size " +
            std::to_string(batch_size));
    }
    e->block_n = N / batch_size;
    e->block_nnz = NNZ / batch_size;
    if ((int64_t)csr_values_buf.element_count() != NNZ) {
        return ffi::Error::Internal(
            "spineax pbatch token: values size " +
            std::to_string(csr_values_buf.element_count()) + " != batch*nnz = " +
            std::to_string(NNZ));
    }
    e->elem_size = sizeof(nat);
    e->dtype = get_cudss_data_type<T>();

    switch (mtype_id) {
        case 0: e->mtype = CUDSS_MTYPE_GENERAL; break;
        case 1: e->mtype = CUDSS_MTYPE_SYMMETRIC; break;
        case 2: e->mtype = CUDSS_MTYPE_HERMITIAN; break;
        case 3: e->mtype = CUDSS_MTYPE_SPD; break;
        case 4: e->mtype = CUDSS_MTYPE_HPD; break;
        default: return ffi::Error::Internal(
            "spineax pbatch token: invalid mtype_id (0 general, 1 symmetric, 2 hermitian, 3 spd, 4 hpd)");
    }
    switch (mview_id) {
        case 0: e->mview = CUDSS_MVIEW_FULL; break;
        case 1: e->mview = CUDSS_MVIEW_UPPER; break;
        case 2: e->mview = CUDSS_MVIEW_LOWER; break;
        default: return ffi::Error::Internal(
            "spineax pbatch token: invalid mview_id (0 full, 1 upper, 2 lower)");
    }

    if (e->mg) {
        // cuDSS MG mode: one process, the listed GPUs of one node. The CSR, rhs
        // and solution stay on the XLA device; cuDSS distributes the work on
        // streams we give it. No event between them and XLA's stream: every
        // phase starts after the host has waited for `stream` (see
        // token_begin_phase and below), so its inputs are ready, and ends with
        // the host waiting for our streams (wait_mg), so its outputs are
        // written before XLA reads them.
        const int count = static_cast<int>(e->devices.size());
        CUDSS_TOKEN_CHECK(cudssCreateMg(&e->handle, count, e->devices.data()),
                          "cudssCreateMg (do all GPUs in devices exist?)");
        for (int d : e->devices) {
            CUDA_TOKEN_CHECK(cudaSetDevice(d));
            e->mg_streams.push_back(nullptr);
            CUDA_TOKEN_CHECK(cudaStreamCreateWithFlags(&e->mg_streams.back(),
                                                       cudaStreamNonBlocking));
        }
        CUDA_TOKEN_CHECK(cudaSetDevice(e->devices[0]));
        CUDSS_TOKEN_CHECK(cudssSetMgStreams(e->handle, e->mg_streams.data(), count),
                          "cudssSetMgStreams");
        CUDSS_TOKEN_CHECK(cudssConfigCreate(&e->config), "cudssConfigCreate");
        // cuDSS >= 1.0: count before indices, and both must match the handle
        // (required explicitly when hybrid memory is on).
        CUDSS_TOKEN_CHECK(cudssConfigSet(e->config, CUDSS_CONFIG_DEVICE_COUNT,
                                         &count, sizeof(count)),
                          "cudssConfigSet device count");
        CUDSS_TOKEN_CHECK(cudssConfigSet(e->config, CUDSS_CONFIG_DEVICE_INDICES,
                                         e->devices.data(), count * sizeof(int)),
                          "cudssConfigSet device indices");
    } else {
        CUDSS_TOKEN_CHECK(cudssCreate(&e->handle), "cudssCreate");
        CUDSS_TOKEN_CHECK(cudssSetStream(e->handle, stream), "cudssSetStream");
        CUDSS_TOKEN_CHECK(cudssConfigCreate(&e->config), "cudssConfigCreate");
    }
    int bits = static_cast<int>(emulation_bits);
    CUDSS_TOKEN_CHECK(cudssConfigSet(e->config, CUDSS_CONFIG_EMULATION_MANTISSA_BIT_COUNT,
        &bits, sizeof(bits)), "cudssConfigSet emulation precision");
    auto downcast = static_cast<cudssDowncastFactorsMode_t>(downcast_id);
    CUDSS_TOKEN_CHECK(cudssConfigSet(e->config, CUDSS_CONFIG_DOWNCAST_FACTORS,
        &downcast, sizeof(downcast)), "cudssConfigSet factor precision");
    auto optimization = solve_only ? CUDSS_MEMORY_OPTIMIZATION_SOLVE_ONLY
                                   : CUDSS_MEMORY_OPTIMIZATION_DEFAULT;
    CUDSS_TOKEN_CHECK(cudssConfigSet(e->config, CUDSS_CONFIG_MEMORY_OPTIMIZATION_SETTING,
        &optimization, sizeof(optimization)), "cudssConfigSet memory optimization");
    auto pivot = static_cast<cudssPivotType_t>(pivot_id);
    CUDSS_TOKEN_CHECK(cudssConfigSet(e->config, CUDSS_CONFIG_PIVOT_TYPE,
        &pivot, sizeof(pivot)), "cudssConfigSet pivot type");
    auto matching = static_cast<cudssMatchingAlg_t>(matching_id);
    CUDSS_TOKEN_CHECK(cudssConfigSet(e->config, CUDSS_CONFIG_MATCHING_ALG,
        &matching, sizeof(matching)), "cudssConfigSet matching");
    if (reordering_id < 0 || reordering_id > CUDSS_REORDERING_ALG_NONE) {
        return ffi::Error::Internal(
            "spineax pbatch token: invalid reordering_id (cudssReorderingAlg_t: "
            "0 default, 1 btf_colamd, 2 colamd, 3 amd, 4 nested_dissection, 5 none)");
    }
    if (reordering_id) {
        auto alg = static_cast<cudssReorderingAlg_t>(reordering_id);
        CUDSS_TOKEN_CHECK(cudssConfigSet(e->config, CUDSS_CONFIG_REORDERING_ALG,
                                         &alg, sizeof(alg)), "cudssConfigSet reordering");
    }
    if (memory_id != 0 && memory_id != 1) {
        return ffi::Error::Internal(
            "spineax pbatch token: invalid memory_id (0 device, 1 hybrid host+device)");
    }
    if (memory_id) {
        int hybrid = 1;
        CUDSS_TOKEN_CHECK(cudssConfigSet(e->config, CUDSS_CONFIG_HYBRID_MEMORY_MODE,
                                         &hybrid, sizeof(hybrid)), "cudssConfigSet hybrid memory");
    }
    CUDSS_TOKEN_CHECK(cudssDataCreate(e->handle, &e->data), "cudssDataCreate");

    // Point the descriptor at THIS call's buffers; every later phase repoints
    // at its own call's buffers before executing (zero-copy discipline).
    CUDSS_TOKEN_CHECK(cudssMatrixCreateCsr(&e->A, N, N, NNZ,
        const_cast<int32_t*>(offsets_buf.typed_data()), NULL,
        e->columns ? e->columns : const_cast<int32_t*>(columns_buf.typed_data()),
        const_cast<nat*>(csr_values_buf.typed_data()),
        CUDA_R_32I, CUDA_R_32I, e->dtype,
        e->mtype, e->mview, CUDSS_BASE_ZERO), "cudssMatrixCreateCsr");

    // Placeholder dense descriptors: ANALYSIS/FACTORIZATION never dereference
    // x/b data, but the API requires the objects. The (stale after this call)
    // pointer is never read.
    CUDSS_TOKEN_CHECK(cudssMatrixCreateDn(&e->b_dummy, N, 1, N,
        const_cast<nat*>(csr_values_buf.typed_data()),
        e->dtype, CUDSS_LAYOUT_COL_MAJOR), "cudssMatrixCreateDn b (dummy)");
    CUDSS_TOKEN_CHECK(cudssMatrixCreateDn(&e->x_dummy, N, 1, N,
        const_cast<nat*>(csr_values_buf.typed_data()),
        e->dtype, CUDSS_LAYOUT_COL_MAJOR), "cudssMatrixCreateDn x (dummy)");

    CUDSS_TOKEN_CHECK(cudssExecute(e->handle, CUDSS_PHASE_ANALYSIS,
        e->config, e->data, e->A, e->x_dummy, e->b_dummy), "cudssExecute analysis");
    *out = std::move(e);
    return ffi::Error::Success();
}

// Write `id` to every slot of the token result buffer (1 or B equal copies).
static ffi::Error token_write_id(cudaStream_t stream,
                                 ffi::ResultBuffer<ffi::S32>& token_buf,
                                 int32_t id) {
    std::vector<int32_t> ids(token_buf->element_count(), id);
    CUDA_TOKEN_CHECK(cudaMemcpyAsync(token_buf->typed_data(), ids.data(),
                                     ids.size() * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));
    CUDA_TOKEN_CHECK(cudaStreamSynchronize(stream));  // ids is a stack local
    return ffi::Error::Success();
}

// analyze: fresh entry, ANALYSIS only =========================================
template <ffi::DataType T>
static ffi::Error PbatchTokenAnalyze(
    cudaStream_t stream,
    ffi::Buffer<T> csr_values_buf,
    ffi::Buffer<ffi::S32> offsets_buf,
    ffi::Buffer<ffi::S32> columns_buf,
    ffi::Buffer<ffi::U32> fingerprint_buf,
    ffi::ResultBuffer<ffi::S32> token_buf,  // int32[1]
    const int64_t batch_size,
    ffi::Span<const int64_t> devices,
    const int64_t mtype_id,
    const int64_t mview_id,
    const int64_t reordering_id,
    const int64_t memory_id,
    const int64_t emulation_bits,
    const int64_t downcast_id,
    const int64_t solve_only,
    const int64_t pivot_id,
    const int64_t matching_id
) {
    std::shared_ptr<BatchFactorEntry> e;
    if (auto err = create_entry<T>(stream, csr_values_buf, offsets_buf,
                                   columns_buf, fingerprint_buf, batch_size,
                                   devices, mtype_id, mview_id,
                                   reordering_id, memory_id, emulation_bits,
                                   downcast_id, solve_only, pivot_id,
                                   matching_id, &e);
        err.failure()) return err;
    CUDA_TOKEN_CHECK(e->wait_mg());
    CUDA_TOKEN_CHECK(cudaEventRecord(e->done, stream));
    int32_t id = BatchTokenRegistry::instance().insert(std::move(e));
    return token_write_id(stream, token_buf, id);
}

// factorize / refactorize: block numeric phase ================================
template <ffi::DataType T, bool kRefactorize>
static ffi::Error PbatchTokenNumeric(
    cudaStream_t stream,
    ffi::Buffer<ffi::S32> token_in,         // 1 or B equal ids
    ffi::Buffer<ffi::S32> offsets_buf,      // (B*n + 1,) expanded
    ffi::Buffer<ffi::S32> columns_buf,      // (B*nnz,) expanded
    ffi::Buffer<ffi::U32> fingerprint_buf,  // uint32[2] structure checksum
    ffi::Buffer<T> csr_values_buf,          // (B*nnz,)
    ffi::ResultBuffer<ffi::S32> token_out,  // same count, FRESH id
    ffi::Span<const int64_t> devices,
    const int64_t mtype_id,
    const int64_t mview_id,
    const int64_t reordering_id,
    const int64_t memory_id,
    const int64_t emulation_bits,
    const int64_t downcast_id,
    const int64_t solve_only,
    const int64_t pivot_id,
    const int64_t matching_id
) {
    auto& r = BatchTokenRegistry::instance();
    PhaseLease lease;
    if (auto err = token_begin_phase<T>(stream, token_in, &lease);
        err.failure()) return err;
    auto& e = lease.entry;

    const bool rebuilt = !e;
    if (rebuilt) {
        // Input state not resident: rebuild from this call's own buffers.
        // The old pivot order went with the old entry, so a refactorize
        // rebuild is a fresh full factorization too. The expanded structure
        // IS the system here, hence batch_size 1.
        if (auto err = create_entry<T>(stream, csr_values_buf, offsets_buf,
                                       columns_buf, fingerprint_buf, 1,
                                       devices, mtype_id, mview_id,
                                       reordering_id, memory_id, emulation_bits,
                                       downcast_id, solve_only, pivot_id,
                                       matching_id, &e);
            err.failure()) return err;
        r.rebuilds.fetch_add(1);
    } else {
        if (auto err = batch_token_repoint<T>(e.get(), stream, offsets_buf,
                                              columns_buf, fingerprint_buf,
                                              csr_values_buf); err.failure()) return err;
    }
    // A numeric phase consumes its input state's name. Take the entry out of
    // the cache BEFORE its factors are overwritten: if the phase fails, no id
    // names the half-written factors, and the old token rebuilds its state.
    if (!rebuilt) r.release(lease.token_id);
    cudssStatus_t status = cudssExecute(e->handle,
        (kRefactorize && !rebuilt) ? CUDSS_PHASE_REFACTORIZATION
                                   : CUDSS_PHASE_FACTORIZATION,
        e->config, e->data, e->A, e->x_dummy, e->b_dummy);
    if (status != CUDSS_STATUS_SUCCESS) {
        // The entry is destroyed on return; work it did launch must finish.
        cudaStreamSynchronize(stream);
        return ffi::Error::Internal(
            "spineax pbatch token: cuDSS factorization failed (status " +
            std::to_string(static_cast<int>(status)) + ")");
    }
    CUDA_TOKEN_CHECK(e->wait_mg());
    CUDA_TOKEN_CHECK(cudaEventRecord(e->done, stream));

    // Back in under a fresh id, so every id ever handed out names one
    // immutable state. insert() makes room, which keeps the cache bounded.
    return token_write_id(stream, token_out, r.insert(e));
}

// solve: block SOLVE (multi-RHS via the layout identity on the block system)
template <ffi::DataType T>
static ffi::Error PbatchTokenSolve(
    cudaStream_t stream,
    ffi::Buffer<ffi::S32> token_in,         // 1 or B equal ids
    ffi::Buffer<ffi::S32> offsets_buf,      // (B*n + 1,) expanded
    ffi::Buffer<ffi::S32> columns_buf,      // (B*nnz,) expanded
    ffi::Buffer<ffi::U32> fingerprint_buf,  // uint32[2] structure checksum
    ffi::Buffer<T> csr_values_buf,          // (B*nnz,) — last-factorized values
    ffi::Buffer<T> b_values_buf,            // (B*n,) or (R, B*n) row-major
    ffi::ResultBuffer<T> out_values_buf,
    ffi::Span<const int64_t> devices,
    const int64_t mtype_id,
    const int64_t mview_id,
    const int64_t reordering_id,
    const int64_t memory_id,
    const int64_t emulation_bits,
    const int64_t downcast_id,
    const int64_t solve_only,
    const int64_t pivot_id,
    const int64_t matching_id,
    const int64_t solve_mode
) {
    PhaseLease lease;
    if (auto err = token_begin_phase<T>(stream, token_in, &lease);
        err.failure()) return err;
    auto& e = lease.entry;

    if (!e) {
        // Not resident: rebuild the token's state — its values buffer is by
        // contract the values that produced its factors — and heal in place
        // under the caller's id, so later solves of this token hit.
        if (auto err = create_entry<T>(stream, csr_values_buf, offsets_buf,
                                       columns_buf, fingerprint_buf, 1,
                                       devices, mtype_id, mview_id,
                                       reordering_id, memory_id, emulation_bits,
                                       downcast_id, solve_only, pivot_id,
                                       matching_id, &e);
            err.failure()) return err;
        lease.operation_lk = std::unique_lock<std::mutex>(e->operation_mu);
        CUDSS_TOKEN_CHECK(cudssExecute(e->handle, CUDSS_PHASE_FACTORIZATION,
            e->config, e->data, e->A, e->x_dummy, e->b_dummy),
            "cudssExecute factorization (rebuild)");
        auto& r = BatchTokenRegistry::instance();
        r.rebuilds.fetch_add(1);
        // Published while this thread holds operation_mu, so a concurrent
        // call with the same id waits for the rest of this phase instead of
        // driving the handle alongside it.
        r.insert(e, lease.token_id);
    } else {
        // SOLVE never reads A's values (spineax runs cuDSS-internal IR
        // permanently OFF; refinement is JAX-side in _refined_solve), but
        // repointing at this call's live buffers keeps every path
        // zero-copy-safe and fingerprint-checked.
        if (auto err = batch_token_repoint<T>(e.get(), stream, offsets_buf,
                                              columns_buf, fingerprint_buf,
                                              csr_values_buf); err.failure()) return err;
    }
    const int64_t N = e->batch * e->block_n;
    if (N == 0 || (int64_t)b_values_buf.element_count() % N != 0) {
        return ffi::Error::Internal(
            "spineax pbatch token: rhs size " +
            std::to_string(b_values_buf.element_count()) +
            " is not a multiple of batch*n = " + std::to_string(N));
    }
    int64_t nrhs = b_values_buf.element_count() / N;

    // Set every solve under the entry lock; transformed tokens share factors.
    auto mode = static_cast<cudssSolveMode_t>(solve_mode);
    CUDSS_TOKEN_CHECK(cudssConfigSet(e->config, CUDSS_CONFIG_SOLVE_MODE,
        &mode, sizeof(mode)), "cudssConfigSet solve mode");

    cudssMatrix_t bmat = nullptr, xmat = nullptr;
    CUDSS_TOKEN_CHECK(cudssMatrixCreateDn(&bmat, N, nrhs, N,
        const_cast<typename get_native_data_type<T>::type*>(b_values_buf.typed_data()),
        e->dtype, CUDSS_LAYOUT_COL_MAJOR), "cudssMatrixCreateDn b (solve)");
    CUDSS_TOKEN_CHECK(cudssMatrixCreateDn(&xmat, N, nrhs, N,
        out_values_buf->typed_data(), e->dtype, CUDSS_LAYOUT_COL_MAJOR),
        "cudssMatrixCreateDn x (solve)");

    cudssStatus_t solve_status = cudssExecute(e->handle, CUDSS_PHASE_SOLVE,
        e->config, e->data, e->A, xmat, bmat);
    cudssMatrixDestroy(bmat);
    cudssMatrixDestroy(xmat);
    if (solve_status != CUDSS_STATUS_SUCCESS) {
        // cuDSS does not allow its data object to be used again after a
        // failure. Finish the work it did launch, then drop the entry: the
        // next call with this token rebuilds it.
        cudaStreamSynchronize(stream);
        e->wait_mg();
        BatchTokenRegistry::instance().release(lease.token_id);
        return ffi::Error::Internal(
            "spineax pbatch token: cuDSS solve failed (status " +
            std::to_string(static_cast<int>(solve_status)) + ")");
    }
    CUDA_TOKEN_CHECK(e->wait_mg());
    CUDA_TOKEN_CHECK(cudaEventRecord(e->done, stream));
    return ffi::Error::Success();
}

// query: read every cuDSS data item from a factorized token ===================
static constexpr int64_t kNdPartitionTreeSize = (1 << 10) - 1;  // nd_nlevels=10 default

template <ffi::DataType T>
static ffi::Error PbatchTokenQuery(
    cudaStream_t stream,
    ffi::Buffer<ffi::S32> token_in,                    // 1 or B equal ids
    ffi::Buffer<ffi::S32> offsets_buf,                 // (B*n + 1,) expanded
    ffi::Buffer<ffi::S32> columns_buf,                 // (B*nnz,) expanded
    ffi::Buffer<ffi::U32> fingerprint_buf,             // uint32[2] structure checksum
    ffi::Buffer<T> csr_values_buf,                     // (B*nnz,) — last-factorized values
    ffi::ResultBuffer<ffi::S64> lu_nnz_buf,            // [1]
    ffi::ResultBuffer<ffi::S32> npivots_buf,           // [1]
    ffi::ResultBuffer<ffi::S32> inertia_buf,           // [2] cuDSS native (block-global)
    ffi::ResultBuffer<ffi::S32> perm_reorder_row_buf,  // [N]
    ffi::ResultBuffer<ffi::S32> perm_reorder_col_buf,  // [N]
    ffi::ResultBuffer<ffi::S32> perm_row_buf,          // [N] (reordering alg 1/2 only)
    ffi::ResultBuffer<ffi::S32> perm_col_buf,          // [N] (reordering alg 1/2 only)
    ffi::ResultBuffer<ffi::S32> perm_matching_buf,     // [N]
    ffi::ResultBuffer<T> diag_buf,                     // [N]
    ffi::ResultBuffer<real_data_type<T>> scale_row_buf, // [N]
    ffi::ResultBuffer<real_data_type<T>> scale_col_buf, // [N]
    ffi::ResultBuffer<ffi::S32> nd_partition_tree_buf, // [kNdPartitionTreeSize]
    ffi::ResultBuffer<ffi::S32> nsuperpanels_buf,      // [1]
    ffi::ResultBuffer<ffi::S64> schur_shape_buf,       // [2]
    ffi::Span<const int64_t> devices,
    const int64_t mtype_id,
    const int64_t mview_id,
    const int64_t reordering_id,
    const int64_t memory_id,
    const int64_t emulation_bits,
    const int64_t downcast_id,
    const int64_t solve_only,
    const int64_t pivot_id,
    const int64_t matching_id
) {
    PhaseLease lease;
    if (auto err = token_begin_phase<T>(stream, token_in, &lease);
        err.failure()) return err;
    auto& e = lease.entry;

    if (!e) {
        // Same heal as solve: rebuild the token's factorized state from its
        // own buffers, in place under the caller's id.
        if (auto err = create_entry<T>(stream, csr_values_buf, offsets_buf,
                                       columns_buf, fingerprint_buf, 1,
                                       devices, mtype_id, mview_id,
                                       reordering_id, memory_id, emulation_bits,
                                       downcast_id, solve_only, pivot_id,
                                       matching_id, &e);
            err.failure()) return err;
        lease.operation_lk = std::unique_lock<std::mutex>(e->operation_mu);
        CUDSS_TOKEN_CHECK(cudssExecute(e->handle, CUDSS_PHASE_FACTORIZATION,
            e->config, e->data, e->A, e->x_dummy, e->b_dummy),
            "cudssExecute factorization (rebuild)");
        auto& r = BatchTokenRegistry::instance();
        r.rebuilds.fetch_add(1);
        // Published while this thread holds operation_mu, so a concurrent
        // call with the same id waits for the rest of this phase instead of
        // driving the handle alongside it.
        r.insert(e, lease.token_id);
    } else {
        // repoint = size + structure-fingerprint validation (query reads no
        // buffers itself, but should reject tampered tokens like every phase)
        if (auto err = batch_token_repoint<T>(e.get(), stream, offsets_buf,
                                              columns_buf, fingerprint_buf,
                                              csr_values_buf); err.failure()) return err;
    }

    const int64_t N = e->batch * e->block_n;
    // The output buffers are sized by the caller's static token metadata; a
    // mismatch (e.g. query of a vmap-minted batch token from inside vmap)
    // must fail loudly rather than overrun the buffers.
    if ((int64_t)diag_buf->element_count() != N) {
        return ffi::Error::Internal(
            "spineax token: query output size " +
            std::to_string(diag_buf->element_count()) +
            " != block system dimension " + std::to_string(N) +
            " (query is an eager/outer-level operation — call it outside "
            "vmap with batch-shaped token metadata)");
    }
    size_t written = 0;

    // host-side scalars: dataGet to host, then H2D into the result buffer;
    // Use a sentinel for unavailable inertia so it cannot look like zero counts.
    #define QUERY_HOST_SCALAR(PARAM, TYPE, COUNT, BUF, FALLBACK) \
        do { \
            TYPE tmp_[COUNT] = {}; \
            if (cudssDataGet(e->handle, e->data, PARAM, tmp_, sizeof(tmp_), \
                             &written) != CUDSS_STATUS_SUCCESS) { \
                for (int i_ = 0; i_ < (COUNT); ++i_) tmp_[i_] = FALLBACK; \
            } \
            CUDA_TOKEN_CHECK(cudaMemcpyAsync((BUF)->typed_data(), tmp_, \
                                             sizeof(tmp_), \
                                             cudaMemcpyHostToDevice, stream)); \
        } while (0)

    // device-side arrays: dataGet writes the device buffer directly
    #define QUERY_DEVICE_ARRAY(PARAM, BUF, BYTES) \
        do { \
            if (cudssDataGet(e->handle, e->data, PARAM, (BUF)->typed_data(), \
                             (BYTES), &written) != CUDSS_STATUS_SUCCESS) { \
                CUDA_TOKEN_CHECK(cudaMemsetAsync((BUF)->typed_data(), 0, \
                                                 (BYTES), stream)); \
            } \
        } while (0)

    QUERY_HOST_SCALAR(CUDSS_DATA_LU_NNZ, int64_t, 1, lu_nnz_buf, 0);
    QUERY_HOST_SCALAR(CUDSS_DATA_NPIVOTS, int32_t, 1, npivots_buf, 0);
    QUERY_HOST_SCALAR(CUDSS_DATA_INERTIA, int32_t, 2, inertia_buf, -1);
    QUERY_HOST_SCALAR(CUDSS_DATA_NSUPERPANELS, int32_t, 1, nsuperpanels_buf, 0);
    QUERY_HOST_SCALAR(CUDSS_DATA_SCHUR_SHAPE, int64_t, 2, schur_shape_buf, 0);

    QUERY_DEVICE_ARRAY(CUDSS_DATA_PERM_REORDER_ROW, perm_reorder_row_buf, N * sizeof(int32_t));
    QUERY_DEVICE_ARRAY(CUDSS_DATA_PERM_REORDER_COL, perm_reorder_col_buf, N * sizeof(int32_t));
    QUERY_DEVICE_ARRAY(CUDSS_DATA_PERM_ROW, perm_row_buf, N * sizeof(int32_t));
    QUERY_DEVICE_ARRAY(CUDSS_DATA_PERM_COL, perm_col_buf, N * sizeof(int32_t));
    QUERY_DEVICE_ARRAY(CUDSS_DATA_PERM_MATCHING, perm_matching_buf, N * sizeof(int32_t));
    QUERY_DEVICE_ARRAY(CUDSS_DATA_DIAG, diag_buf, N * (int64_t)e->elem_size);
    QUERY_DEVICE_ARRAY(CUDSS_DATA_SCALE_ROW, scale_row_buf, scale_row_buf->size_bytes());
    QUERY_DEVICE_ARRAY(CUDSS_DATA_SCALE_COL, scale_col_buf, scale_col_buf->size_bytes());
    // cuDSS >= 0.8 removed CUDSS_DATA_ELIMINATION_TREE; the nested-dissection
    // partition tree is its successor and exposes the same reordering structure.
    QUERY_DEVICE_ARRAY(CUDSS_DATA_ND_PARTITION_TREE, nd_partition_tree_buf,
                       kNdPartitionTreeSize * sizeof(int32_t));

    #undef QUERY_HOST_SCALAR
    #undef QUERY_DEVICE_ARRAY
    // cudssDataGet is not documented to write on the MG streams: wait for the
    // whole GPU.
    if (e->mg) CUDA_TOKEN_CHECK(cudaDeviceSynchronize());
    CUDA_TOKEN_CHECK(cudaEventRecord(e->done, stream));
    return ffi::Error::Success();
}

// token FFI handler definitions ===============================================
#define DEFINE_PBATCH_TOKEN_FFI_HANDLERS(TypeName, DataType) \
    XLA_FFI_DEFINE_HANDLER(kPbatchTokenAnalyze##TypeName, PbatchTokenAnalyze<DataType>, \
        ffi::Ffi::Bind() \
            .Ctx<ffi::PlatformStream<cudaStream_t>>() \
            .Arg<ffi::Buffer<DataType>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::U32>>() \
            .Ret<ffi::Buffer<ffi::S32>>() \
            .Attr<int64_t>("batch_size") \
            .Attr<ffi::Span<const int64_t>>("devices") \
            .Attr<int64_t>("mtype_id") \
            .Attr<int64_t>("mview_id") \
            .Attr<int64_t>("reordering_id") \
            .Attr<int64_t>("memory_id") \
            .Attr<int64_t>("emulation_bits") \
            .Attr<int64_t>("downcast_id") \
            .Attr<int64_t>("solve_only") \
            .Attr<int64_t>("pivot_id") \
            .Attr<int64_t>("matching_id")); \
    \
    XLA_FFI_DEFINE_HANDLER(kPbatchTokenFactorize##TypeName, (PbatchTokenNumeric<DataType, false>), \
        ffi::Ffi::Bind() \
            .Ctx<ffi::PlatformStream<cudaStream_t>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::U32>>() \
            .Arg<ffi::Buffer<DataType>>() \
            .Ret<ffi::Buffer<ffi::S32>>() \
            .Attr<ffi::Span<const int64_t>>("devices") \
            .Attr<int64_t>("mtype_id") \
            .Attr<int64_t>("mview_id") \
            .Attr<int64_t>("reordering_id") \
            .Attr<int64_t>("memory_id") \
            .Attr<int64_t>("emulation_bits") \
            .Attr<int64_t>("downcast_id") \
            .Attr<int64_t>("solve_only") \
            .Attr<int64_t>("pivot_id") \
            .Attr<int64_t>("matching_id")); \
    \
    XLA_FFI_DEFINE_HANDLER(kPbatchTokenRefactorize##TypeName, (PbatchTokenNumeric<DataType, true>), \
        ffi::Ffi::Bind() \
            .Ctx<ffi::PlatformStream<cudaStream_t>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::U32>>() \
            .Arg<ffi::Buffer<DataType>>() \
            .Ret<ffi::Buffer<ffi::S32>>() \
            .Attr<ffi::Span<const int64_t>>("devices") \
            .Attr<int64_t>("mtype_id") \
            .Attr<int64_t>("mview_id") \
            .Attr<int64_t>("reordering_id") \
            .Attr<int64_t>("memory_id") \
            .Attr<int64_t>("emulation_bits") \
            .Attr<int64_t>("downcast_id") \
            .Attr<int64_t>("solve_only") \
            .Attr<int64_t>("pivot_id") \
            .Attr<int64_t>("matching_id")); \
    \
    XLA_FFI_DEFINE_HANDLER(kPbatchTokenSolve##TypeName, PbatchTokenSolve<DataType>, \
        ffi::Ffi::Bind() \
            .Ctx<ffi::PlatformStream<cudaStream_t>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::U32>>() \
            .Arg<ffi::Buffer<DataType>>() \
            .Arg<ffi::Buffer<DataType>>() \
            .Ret<ffi::Buffer<DataType>>() \
            .Attr<ffi::Span<const int64_t>>("devices") \
            .Attr<int64_t>("mtype_id") \
            .Attr<int64_t>("mview_id") \
            .Attr<int64_t>("reordering_id") \
            .Attr<int64_t>("memory_id") \
            .Attr<int64_t>("emulation_bits") \
            .Attr<int64_t>("downcast_id") \
            .Attr<int64_t>("solve_only") \
            .Attr<int64_t>("pivot_id") \
            .Attr<int64_t>("matching_id") \
            .Attr<int64_t>("solve_mode")); \
    \
    XLA_FFI_DEFINE_HANDLER(kPbatchTokenQuery##TypeName, PbatchTokenQuery<DataType>, \
        ffi::Ffi::Bind() \
            .Ctx<ffi::PlatformStream<cudaStream_t>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::U32>>() \
            .Arg<ffi::Buffer<DataType>>() \
            .Ret<ffi::Buffer<ffi::S64>>() \
            .Ret<ffi::Buffer<ffi::S32>>() \
            .Ret<ffi::Buffer<ffi::S32>>() \
            .Ret<ffi::Buffer<ffi::S32>>() \
            .Ret<ffi::Buffer<ffi::S32>>() \
            .Ret<ffi::Buffer<ffi::S32>>() \
            .Ret<ffi::Buffer<ffi::S32>>() \
            .Ret<ffi::Buffer<ffi::S32>>() \
            .Ret<ffi::Buffer<DataType>>() \
            .Ret<ffi::Buffer<real_data_type<DataType>>>() \
            .Ret<ffi::Buffer<real_data_type<DataType>>>() \
            .Ret<ffi::Buffer<ffi::S32>>() \
            .Ret<ffi::Buffer<ffi::S32>>() \
            .Ret<ffi::Buffer<ffi::S64>>() \
            .Attr<ffi::Span<const int64_t>>("devices") \
            .Attr<int64_t>("mtype_id") \
            .Attr<int64_t>("mview_id") \
            .Attr<int64_t>("reordering_id") \
            .Attr<int64_t>("memory_id") \
            .Attr<int64_t>("emulation_bits") \
            .Attr<int64_t>("downcast_id") \
            .Attr<int64_t>("solve_only") \
            .Attr<int64_t>("pivot_id") \
            .Attr<int64_t>("matching_id"));

DEFINE_PBATCH_TOKEN_FFI_HANDLERS(f32, ffi::F32);
DEFINE_PBATCH_TOKEN_FFI_HANDLERS(f64, ffi::F64);
DEFINE_PBATCH_TOKEN_FFI_HANDLERS(c64, ffi::C64);
DEFINE_PBATCH_TOKEN_FFI_HANDLERS(c128, ffi::C128);

#define EXPORT_PBATCH_TOKEN_HANDLERS(m, TypeName) \
    m.def("token_handlers_" #TypeName, []() { \
        nb::dict d; \
        d["analyze"] = nb::capsule(reinterpret_cast<void*>(kPbatchTokenAnalyze##TypeName)); \
        d["factorize"] = nb::capsule(reinterpret_cast<void*>(kPbatchTokenFactorize##TypeName)); \
        d["refactorize"] = nb::capsule(reinterpret_cast<void*>(kPbatchTokenRefactorize##TypeName)); \
        d["solve"] = nb::capsule(reinterpret_cast<void*>(kPbatchTokenSolve##TypeName)); \
        d["query"] = nb::capsule(reinterpret_cast<void*>(kPbatchTokenQuery##TypeName)); \
        return d; \
    });

void register_csr_transpose_handlers(nb::module_& m);

// generate all nanobind modules! :)
NB_MODULE(pbatch_solve, m) {

    EXPORT_PBATCH_TOKEN_HANDLERS(m, f32);
    EXPORT_PBATCH_TOKEN_HANDLERS(m, f64);
    EXPORT_PBATCH_TOKEN_HANDLERS(m, c64);
    EXPORT_PBATCH_TOKEN_HANDLERS(m, c128);
    register_csr_transpose_handlers(m);

    m.def("token_release", [](int32_t id) {
        return BatchTokenRegistry::instance().release(id);
    });
    m.def("token_registry_size", []() {
        return BatchTokenRegistry::instance().size();
    });
    m.def("token_cache_capacity", []() {
        return BatchTokenRegistry::instance().capacity();
    });
    m.def("token_rebuild_count", []() {
        return BatchTokenRegistry::instance().rebuilds.load();
    });
    m.def("nd_partition_tree_size", []() {
        return kNdPartitionTreeSize;
    });
}
