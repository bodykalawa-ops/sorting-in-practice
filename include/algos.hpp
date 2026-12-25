// Our own implementations: textbook quicksort and LSD radix sort.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

struct Rec { std::uint64_t key, val; };
inline std::uint64_t key_of(std::uint32_t x) { return x; }
inline std::uint64_t key_of(std::uint64_t x) { return x; }
inline std::uint64_t key_of(const Rec& r) { return r.key; }
struct ByKey { template <class T> bool operator()(const T& a, const T& b) const { return key_of(a) < key_of(b); } };

template <class T> void insertion_sort(T* a, std::ptrdiff_t n) {
  for (std::ptrdiff_t i = 1; i < n; ++i) {
    T x = a[i]; std::ptrdiff_t j = i;
    for (; j > 0 && key_of(x) < key_of(a[j - 1]); --j) a[j] = a[j - 1];
    a[j] = x;
  }
}

// Hoare partition. Recurses on the smaller side so stack depth is O(log n).
template <class T> void quick_sort(T* a, std::ptrdiff_t n, int cutoff, bool median3) {
  while (n > std::max(cutoff, 2)) {
    std::ptrdiff_t m = n / 2;
    if (median3) {
      if (key_of(a[m]) < key_of(a[0])) std::swap(a[m], a[0]);
      if (key_of(a[n - 1]) < key_of(a[0])) std::swap(a[n - 1], a[0]);
      if (key_of(a[n - 1]) < key_of(a[m])) std::swap(a[n - 1], a[m]);
    }
    const std::uint64_t p = key_of(a[m]);
    std::ptrdiff_t i = -1, j = n;
    for (;;) {
      do ++i; while (key_of(a[i]) < p);
      do --j; while (p < key_of(a[j]));
      if (i >= j) break;
      std::swap(a[i], a[j]);
    }
    std::ptrdiff_t left = j + 1;
    if (left < n - left) { quick_sort(a, left, cutoff, median3); a += left; n -= left; }
    else { quick_sort(a + left, n - left, cutoff, median3); n = left; }
  }
  if (n == 2) { if (key_of(a[1]) < key_of(a[0])) std::swap(a[0], a[1]); }
  else insertion_sort(a, n);
}

// Stable LSD radix sort. All histograms are built in one pass.
// skip=true omits a pass when every key has the same digit.
template <class T, int KeyBits> void radix_sort(T* a, std::size_t n, int r, bool skip) {
  if (n < 2) return;
  const int passes = (KeyBits + r - 1) / r;
  const std::size_t B = std::size_t(1) << r, mask = B - 1;
  std::vector<std::size_t> h(B * passes, 0);
  for (std::size_t i = 0; i < n; ++i) {
    std::uint64_t k = key_of(a[i]);
    for (int p = 0; p < passes; ++p) ++h[p * B + ((k >> (p * r)) & mask)];
  }
  std::unique_ptr<T[]> buf(new T[n]);
  T *src = a, *dst = buf.get();
  for (int p = 0; p < passes; ++p) {
    std::size_t* c = &h[p * B];
    if (skip && c[(key_of(src[0]) >> (p * r)) & mask] == n) continue;
    std::size_t sum = 0;
    for (std::size_t b = 0; b < B; ++b) { std::size_t t = c[b]; c[b] = sum; sum += t; }
    for (std::size_t i = 0; i < n; ++i) dst[c[(key_of(src[i]) >> (p * r)) & mask]++] = src[i];
    std::swap(src, dst);
  }
  if (src != a) std::copy(src, src + n, a);
}
