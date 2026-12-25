// Usage:
//   bench test
//   bench run TYPE DIST N SEED REPS ALGO[,ALGO...]     TYPE = u32|u64|rec
//   bench once TYPE DIST N SEED ALGO                   (for cachegrind; ALGO=none for baseline)
// DIST = uniform|zipf|nearly|few|sorted|reverse|file:PATH (SOSD binary format)
#include <pdqsort.h>
#include <ips4o.hpp>
#include <boost/sort/spreadsort/spreadsort.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include "algos.hpp"

using u32 = std::uint32_t; using u64 = std::uint64_t;
template <class T> constexpr int bits_of() { return sizeof(T) == 4 ? 32 : 64; }

static u64 mix(u64 x) { x += 0x9e3779b97f4a7c15ULL; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; return x ^ (x >> 31); }

template <class K> std::vector<K> read_sosd(const std::string& path, std::size_t n, u64 seed) {
  std::ifstream f(path, std::ios::binary); u64 total = 0;
  if (!f.read(reinterpret_cast<char*>(&total), 8)) throw std::runtime_error("cannot read " + path);
  if (total < n) throw std::runtime_error("file too small");
  std::vector<K> all(total); f.read(reinterpret_cast<char*>(all.data()), total * sizeof(K));
  std::mt19937_64 g(seed);
  if (path.find("_raw_") != std::string::npos) {   // keep real record order: take a contiguous window
    const std::size_t off = g() % (total - n + 1);
    return std::vector<K>(all.begin() + off, all.begin() + off + n);
  }
  std::shuffle(all.begin(), all.end(), g);
  all.resize(n); return all;
}

static std::vector<u64> keys(const std::string& d, std::size_t n, u64 seed, int bits) {
  if (d.rfind("file:", 0) == 0) {
    if (bits == 32) { auto v = read_sosd<u32>(d.substr(5), n, seed); return {v.begin(), v.end()}; }
    return read_sosd<u64>(d.substr(5), n, seed);
  }
  std::mt19937_64 g(seed); std::vector<u64> v(n);
  const u64 m = bits == 32 ? 0xffffffffULL : ~0ULL;
  if (d == "zipf") {
    const int U = 1 << 20; std::vector<double> cdf(U); double s = 0;
    for (int i = 0; i < U; ++i) cdf[i] = (s += 1.0 / (i + 1));
    std::uniform_real_distribution<double> u(0, s);
    for (auto& x : v) x = mix(std::lower_bound(cdf.begin(), cdf.end(), u(g)) - cdf.begin()) & m;
    return v;
  }
  if (d == "few") { for (auto& x : v) x = mix(g() % 16) & m; return v; }
  if (d != "uniform" && d != "nearly" && d != "sorted" && d != "reverse") throw std::runtime_error("bad dist " + d);
  for (auto& x : v) x = g() & m;
  if (d != "uniform") std::sort(v.begin(), v.end());
  if (d == "reverse") std::reverse(v.begin(), v.end());
  if (d == "nearly") for (std::size_t i = 0; i < n / 100; ++i) std::swap(v[g() % n], v[g() % n]);
  return v;
}

template <class T> T make(u64 k, u64 i) { (void)i; return static_cast<T>(k); }
template <> Rec make<Rec>(u64 k, u64 i) { return {k, i}; }

// Tuned values come from the environment (set by scripts/run.py after tuning).
static int env(const char* n, int d) { const char* s = std::getenv(n); return s ? std::atoi(s) : d; }

template <class T, int Bits> void run_algo(const std::string& s, T* a, std::size_t n) {
  const int cut = env("QS_CUTOFF", 16), r = env("RADIX_BITS", 8);
  if (s == "std") std::sort(a, a + n, ByKey());
  else if (s == "pdq") {                       // branchless block partition
    if constexpr (std::is_integral_v<T>) pdqsort(a, a + n);
    else pdqsort_branchless(a, a + n, ByKey());
  }
  else if (s == "pdq_branchy") pdqsort(a, a + n, ByKey());   // ablation
  else if (s == "ips4o") ips4o::sort(a, a + n, ByKey());
  else if (s == "spread") {
    if constexpr (std::is_integral_v<T>) boost::sort::spreadsort::integer_sort(a, a + n);
    else boost::sort::spreadsort::integer_sort(a, a + n,
           [](const Rec& x, unsigned o) { return x.key >> o; }, ByKey());
  }
  else if (s == "quick") quick_sort(a, n, cut, true);
  else if (s == "quick_nomed3") quick_sort(a, n, cut, false);
  else if (s == "quick_noins") quick_sort(a, n, 1, true);
  else if (s.rfind("quick_c", 0) == 0) quick_sort(a, n, std::stoi(s.substr(7)), true);
  else if (s == "radix") radix_sort<T, Bits>(a, n, r, true);
  else if (s == "radix_noskip") radix_sort<T, Bits>(a, n, r, false);
  else if (s.rfind("radix_b", 0) == 0) radix_sort<T, Bits>(a, n, std::stoi(s.substr(7)), true);
  else if (s != "none") throw std::runtime_error("unknown algorithm " + s);
}

// Correct = keys in order AND same multiset of (key,val) as the input.
template <class T> bool correct(std::vector<T> out, std::vector<T> in) {
  if (!std::is_sorted(out.begin(), out.end(), ByKey())) return false;
  auto full = [](const T& a, const T& b) {
    if constexpr (std::is_same_v<T, Rec>) return std::pair(a.key, a.val) < std::pair(b.key, b.val);
    else return a < b; };
  std::sort(out.begin(), out.end(), full); std::sort(in.begin(), in.end(), full);
  return std::memcmp(out.data(), in.data(), in.size() * sizeof(T)) == 0;
}

template <class T> std::vector<T> input(const std::string& d, std::size_t n, u64 seed) {
  auto k = keys(d, n, seed, bits_of<std::conditional_t<std::is_same_v<T, u32>, u32, u64>>());
  std::vector<T> v(n); for (std::size_t i = 0; i < n; ++i) v[i] = make<T>(k[i], i); return v;
}

template <class T> int go(int argc, char** argv) {
  constexpr int Bits = std::is_same_v<T, u32> ? 32 : 64;
  const std::string mode = argv[1], type = argv[2], dist = argv[3];
  const std::size_t n = std::stoull(argv[4]); const u64 seed = std::stoull(argv[5]);
  const auto in = input<T>(dist, n, seed);
  if (mode == "once") { auto w = in; run_algo<T, Bits>(argv[6], w.data(), n); return key_of(w[n / 2]) == 42 ? 3 : 0; }
  const int reps = std::stoi(argv[6]); std::stringstream ss(argv[7]); std::string algo;
  std::vector<T> w(n);
  while (std::getline(ss, algo, ',')) {
    for (int r = -1; r < reps; ++r) {          // r = -1 is the warm-up
      std::copy(in.begin(), in.end(), w.begin());
      auto t0 = std::chrono::steady_clock::now();
      run_algo<T, Bits>(algo, w.data(), n);
      auto t1 = std::chrono::steady_clock::now();
      if (r < 0) { if (!correct(w, in)) { std::fprintf(stderr, "WRONG: %s\n", algo.c_str()); return 1; } continue; }
      std::printf("%s,%s,%zu,%llu,%s,%d,%lld\n", type.c_str(), dist.c_str(), n, (unsigned long long)seed, algo.c_str(), r,
        (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    }
  }
  return 0;
}

template <class T> int test_type(const char* name) {
  const char* algos[] = {"std","pdq","pdq_branchy","ips4o","spread","quick","quick_nomed3","quick_noins","quick_c64",
                         "radix","radix_noskip","radix_b11","radix_b16"};
  int cases = 0;
  for (const char* d : {"uniform","zipf","nearly","few","sorted","reverse"})
    for (std::size_t n : {0,1,2,3,15,16,17,100,1000,4097,100000}) {
      auto in = input<T>(d, n, 7 + n);
      for (const char* a : algos) {
        auto w = in; run_algo<T, std::is_same_v<T, u32> ? 32 : 64>(a, w.data(), n);
        if (!correct(w, in)) { std::printf("FAIL %s %s %s n=%zu\n", name, a, d, n); return 1; }
        ++cases;
      }
    }
  std::printf("%s: %d cases passed\n", name, cases); return 0;
}

int main(int argc, char** argv) try {
  if (argc >= 2 && std::string(argv[1]) == "test")
    return test_type<u32>("u32") | test_type<u64>("u64") | test_type<Rec>("rec");
  if (argc < 7) { std::fprintf(stderr, "see usage in src/bench.cpp\n"); return 2; }
  const std::string t = argv[2];
  return t == "u32" ? go<u32>(argc, argv) : t == "u64" ? go<u64>(argc, argv) : go<Rec>(argc, argv);
} catch (const std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 1; }
