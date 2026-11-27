// TinyInfer - a small CPU inference engine.
// tensor.h: 64-byte aligned buffers and a minimal dense float tensor.
#pragma once

#include <cstddef>
#include <cstdint>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace ti {

// 64-byte alignment = one cache line and enough for AVX2/AVX-512/NEON loads.
template <typename T, std::size_t Align = 64>
struct AlignedAllocator {
    using value_type = T;
    AlignedAllocator() noexcept = default;
    template <class U>
    AlignedAllocator(const AlignedAllocator<U, Align>&) noexcept {}
    template <class U>
    struct rebind { using other = AlignedAllocator<U, Align>; };

    T* allocate(std::size_t n) {
        std::size_t bytes = ((n * sizeof(T) + Align - 1) / Align) * Align;
        if (bytes == 0) bytes = Align;
        return static_cast<T*>(::operator new(bytes, std::align_val_t(Align)));
    }
    void deallocate(T* p, std::size_t) noexcept {
        ::operator delete(p, std::align_val_t(Align));
    }
    template <class U>
    bool operator==(const AlignedAllocator<U, Align>&) const noexcept { return true; }
    template <class U>
    bool operator!=(const AlignedAllocator<U, Align>&) const noexcept { return false; }
};

template <typename T>
using avec = std::vector<T, AlignedAllocator<T>>;

inline int64_t numel_of(const std::vector<int64_t>& shape) {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
}

std::string shape_str(const std::vector<int64_t>& shape);

// Row-major float tensor. Deliberately simple: the engine's runners own their
// scratch buffers, so Tensor is mainly the public input/output type.
struct Tensor {
    std::vector<int64_t> shape;
    avec<float> data;

    Tensor() = default;
    explicit Tensor(std::vector<int64_t> s) : shape(std::move(s)), data(static_cast<size_t>(numel_of(shape))) {}

    int64_t numel() const { return numel_of(shape); }
    int ndim() const { return static_cast<int>(shape.size()); }
    int64_t dim(int i) const {
        if (i < 0) i += ndim();
        if (i < 0 || i >= ndim()) throw std::out_of_range("Tensor::dim");
        return shape[static_cast<size_t>(i)];
    }
    float* ptr() { return data.data(); }
    const float* ptr() const { return data.data(); }

    void reshape(std::vector<int64_t> s) {
        if (numel_of(s) != numel()) throw std::runtime_error("reshape: numel mismatch " + shape_str(shape) + " -> " + shape_str(s));
        shape = std::move(s);
    }
};

}  // namespace ti
